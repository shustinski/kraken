"""One real HTTP server, two machine identities and native plugin subprocesses."""

from contextlib import contextmanager
import os
import json
import socket
import subprocess
import sys
import threading
import time

import pytest
import uvicorn

from kraken_agent.runner import PluginProcessSpec, PluginRegistry
from kraken_agent.compute_daemon import host_identifier
from kraken_agent.server_worker import ServerAgentWorker
from kraken_hub.infrastructure.remote.client import RemoteAuth, RemoteServerProjectService
from kraken_manager.domain.project import RepresentationKind, RepresentationPurpose
from kraken_server.agent_auth import PostgresAgentTokenStore
from kraken_server.app import SessionPrincipal, create_app
from tests.test_server_workspace_inputs import _desktop_job


@contextmanager
def serving(app):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 8
            while not server.started and time.monotonic() < deadline:
                time.sleep(0.02)
            assert server.started
            yield url
        finally:
            server.should_exit = True
            thread.join(timeout=10)


@contextmanager
def native_daemon(plugin, url, token, tmp_path):
    profile = tmp_path / "daemon.json"
    profile.write_text(
        json.dumps(
            {
                "server_url": url,
                "resources": {
                    "cpu_threads": 2,
                    "workers": 1,
                    "memory_mb": 4096,
                    "device": "cpu",
                    "vram_mb": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    command = [
        sys.executable,
        "-m",
        "kraken_agent",
        "--daemon",
        plugin,
        "--profile",
        str(profile),
        "--data-dir",
        str(tmp_path / "daemon-data"),
    ]
    with subprocess.Popen(
        command,
        env={**os.environ, "KRAKEN_AGENT_TOKEN": token},
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    ) as daemon:
        try:
            yield daemon
        finally:
            daemon.terminate()
            daemon.wait(timeout=15)


def publish_cpu_model(local, owner, project, layer, tmp_path):
    from neuralimage.model.NeuralNetwork import create_model
    from neuralimage.model.NeuralNetwork.model_io import save_model_artifact

    checkpoint = tmp_path / "functional.pth"
    save_model_artifact(create_model("S 660k", 1), checkpoint, model_name="S 660k", input_channels=1)
    return publish_attachment(local, owner, project, layer, checkpoint, "model", "application/octet-stream")


def publish_attachment(local, owner, project, layer, path, role, media_type):
    from kraken_manager.application.dto import AddArtifactVersionCommand, CommandContext
    from kraken_manager.application.use_cases import AddArtifactVersionHandler
    from kraken_manager.domain.artifacts import ArtifactScope

    series = local.create_artifact_series(
        principal=owner,
        project_id=project.id,
        layer_id=layer.id,
        scope=ArtifactScope.LAYER_ATTACHMENT,
        name=f"Functional {role}",
        idempotency_key="series",
    )
    return AddArtifactVersionHandler(local._uow(str(project.id)), local.profiles, local.clock)(
        AddArtifactVersionCommand(
            context=CommandContext(actor=owner, idempotency_key="model"),
            project_id=project.id,
            series_id=series.id,
            filename=path.name,
            media_type=media_type,
            parameters={"artifact_role": role},
            expected_series_revision=local.artifact_stream_revision(project.id, series.id),
        ),
        (path.read_bytes(),),
    )


@pytest.mark.parametrize(
    "plugin,operation,module",
    [
        ("contour", "frames.vectorize.v1", "contour.worker"),
        pytest.param(
            "neuralimage",
            "frames.binary-segment.v2",
            "neuralimage",
            marks=pytest.mark.skipif(
                os.environ.get("KRAKEN_RUN_MODEL_FUNCTIONAL") != "1", reason="explicit CPU model test"
            ),
        ),
    ],
)
def test_native_workers_publish_one_project_job_in_reverse_completion_order(
    tmp_path, monkeypatch, plugin, operation, module
):
    server, local, session, project, layer, target, gateway, _ = _desktop_job(tmp_path, "frames.vectorize.v1")
    source_id = target.source_image_representation_id
    tokens = PostgresAgentTokenStore(gateway.engine)
    tokens.metadata.create_all(gateway.engine)
    gateway.tokens = tokens
    options = {
        "execution_host": "server",
        "input_transport": "server",
        "execution_mode": "headless",
        "compute_host_ids": [host_identifier(), "pc-b"],
        "compute_batch_size": 1,
    }
    if plugin == "neuralimage":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
        monkeypatch.setenv("NEURALIMAGE_TORCH_COMPILE", "0")
        model = publish_cpu_model(local, session.principal, project, layer, tmp_path)
        options.update(model_version_id=model.id, patch_size=32, batch_size=1, overlap=0)
        target = local.create_representation(
            principal=session.principal,
            project=project,
            layer=layer,
            name="Pool masks",
            kind=RepresentationKind.IMAGE,
            purpose=RepresentationPurpose.BINARY,
            source_image_representation_id=source_id,
            idempotency_key="mask-target",
        )
    app = create_app(
        services=server,
        agent_token_store=tokens,
        agent_gateway=gateway,
        session_resolver=lambda t: SessionPrincipal(str(session.principal.id), "local", t) if t == "owner" else None,
    )
    with serving(app) as url:
        hub = RemoteServerProjectService(url, auth=RemoteAuth("owner", session.principal), data_dir=tmp_path / "hub")
        registry = PluginRegistry({operation: PluginProcessSpec(operation, (sys.executable, "-m", module))})
        workers = {}
        for name in ("pc-b", "pc-excluded"):
            _, token = tokens.create(name, frozenset({operation}))
            worker = ServerAgentWorker(server_url=url, token=token, data_dir=tmp_path / name, registry=registry)
            worker._request(
                "POST",
                "/api/v1/agent/presence",
                {
                    "plugin_id": plugin,
                    "host_id": name,
                    "hostname": name,
                    "hardware": {},
                    "resources": {"cpu_threads": 1, "workers": 1, "memory_mb": 4096, "device": "cpu", "vram_mb": 0},
                },
            )
            workers[name] = worker
        assert {h["host_id"] for h in hub.compute_hosts() if h["state"] == "ready"} == set(workers)
        job = hub.submit_plugin_job(
            principal=session.principal,
            gateway=None,
            project_id=project.id,
            layer_id=layer.id,
            source_representation_id=source_id,
            target_representation_id=target.id,
            coordinates=((1, 1), (1, 2)),
            capability=operation,
            parameters=options,
            idempotency_key="two-batches",
        )

        def take(name):
            return workers[name]._request(
                "POST",
                "/api/v1/agent/lease",
                {
                    "plugin_id": plugin,
                    "host_id": name,
                    "capabilities": [operation],
                },
            )["job"]

        assert take("pc-excluded") is None
        first = take("pc-b")
        assert first
        _, token = tokens.create("native-daemon", frozenset({operation}))
        with native_daemon(plugin, url, token, tmp_path) as daemon:
            deadline = time.monotonic() + 50
            while time.monotonic() < deadline:
                with gateway.engine.connect() as connection:
                    states = connection.execute(gateway.jobs.select()).mappings().all()
                if any(r["state"] == "completed" for r in states):
                    break
                assert daemon.poll() is None
                assert not any(r["state"] == "failed" for r in states), [r["last_error"] for r in states]
                time.sleep(0.1)
            else:
                pytest.fail("The daemon did not finish its batch")
            assert any(h["host_id"] == host_identifier() for h in hub.compute_hosts())
            workers["pc-b"].run_leased_job(first)
            from kraken_server.plugin_batch_queue import reconcile_batches

            reconcile_batches(gateway, server._import_agent_publications)
        saved = local.plugin_job(project.id, job.id)
        assert saved.state.value == "succeeded", saved.error
        assert {(c.x, c.y) for c in local.frame_cells(project.id, layer.id, target.id)} == {(1, 1), (1, 2)}
        assert take("pc-b") is None


@pytest.mark.skipif(os.environ.get("KRAKEN_RUN_MODEL_FUNCTIONAL") != "1", reason="explicit CPU training test")
def test_selected_neuralimage_host_trains_one_model_with_staged_validation(tmp_path, monkeypatch):
    from zipfile import ZipFile
    from tests.test_beta_palette_train_live import _bounded_dataset

    monkeypatch.setenv("NEURALIMAGE_TORCH_COMPILE", "0")
    server, local, session, project, layer, target, gateway, _ = _desktop_job(tmp_path, "frames.vectorize.v1")
    actor = session.principal
    archive_path = tmp_path / "train-validation.zip"
    with ZipFile(_bounded_dataset(tmp_path)) as original, ZipFile(archive_path, "w") as destination:
        for name in original.namelist():
            prefix = "validation/" if "/2." in name else ""
            destination.writestr(prefix + name, original.read(name))
    dataset = publish_attachment(local, actor, project, layer, archive_path, "dataset", "application/zip")
    tokens = PostgresAgentTokenStore(gateway.engine)
    tokens.metadata.create_all(gateway.engine)
    gateway.tokens = tokens
    operation = "dataset.model.train.v1"
    _, token = tokens.create("training-host", frozenset({operation}))
    app = create_app(
        services=server,
        agent_token_store=tokens,
        agent_gateway=gateway,
        session_resolver=lambda t: SessionPrincipal(str(actor.id), "local", t) if t == "owner" else None,
    )
    source = target.source_image_representation_id
    with serving(app) as url:
        hub = RemoteServerProjectService(url, auth=RemoteAuth("owner", actor), data_dir=tmp_path / "hub")
        job = hub.submit_plugin_job(
            principal=actor,
            gateway=None,
            project_id=project.id,
            layer_id=layer.id,
            source_representation_id=source,
            target_representation_id=source,
            coordinates=((1, 1), (1, 2)),
            capability=operation,
            idempotency_key="train",
            parameters=dict(
                dataset_version_id=dataset.id,
                execution_host="server",
                execution_mode="headless",
                input_transport="server",
                compute_host_ids=[host_identifier()],
                training=dict(
                    epochs=1,
                    seed=1234,
                    validation_relative_root="validation",
                    settings=dict(
                        model="S 660k",
                        sample_size=[128, 128],
                        train_patch_size=[128, 128],
                        step=128,
                        batch_size=2,
                        train_batch_size=2,
                        use_validation=True,
                        validation_source="external",
                        dataloader_num_workers=0,
                    ),
                ),
            ),
        )
        with native_daemon("neuralimage", url, token, tmp_path) as daemon:
            deadline = time.monotonic() + 150
            while time.monotonic() < deadline:
                saved = local.plugin_job(project.id, job.id)
                if saved.state.value in {"succeeded", "failed", "partial"}:
                    break
                assert daemon.poll() is None
                time.sleep(0.25)
            assert saved.state.value == "succeeded", saved.error
        [(_, _, model)] = local.artifact_version_catalog(project.id, "model", layer_id=layer.id)
        assert dataset.id in model.input_version_ids
