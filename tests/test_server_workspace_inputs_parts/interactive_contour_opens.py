"""test_server_workspace_inputs: test interactive contour opens."""
from __future__ import annotations
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from kraken_hub.presentation.qt.manager_app import DesktopController
from kraken_hub.infrastructure.remote.client import RemoteAuth, RemoteServerProjectService
from kraken_server.app import SessionPrincipal, create_app
from kraken_server.services import CommandContext

from test_server_workspace_inputs_parts.desktop_job import _desktop_job

# Regression test for defect D11 (docs/quality/defects.md): the interactive
# Contour subprocess must run against an isolated settings profile whose only
# pre-existing state is a persisted host CIF directory, and the managed job
# must still open with its own vector context and return result.json.
kraken_defect = "D11"

# D14: the harness must point the plugin subprocess at this repository's own
# source roots. The previous parents[1] computed <repo>/tests/... paths that
# do not exist, so the subprocess silently fell through to the venv's
# editable install and bisect/worktree runs tested the installed tree.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_PLUGIN_SOURCE_ROOTS = (
    _REPO_ROOT / "src",
    _REPO_ROOT / "plugins" / "contour" / "src",
    _REPO_ROOT / "plugins" / "neuralimage" / "src",
)


def _plugin_pythonpath() -> str:
    return os.pathsep.join(str(root) for root in _PLUGIN_SOURCE_ROOTS)


def test_subprocess_resolves_contour_from_harness_pythonpath():
    """D14: the harness PYTHONPATH must resolve the plugins from this repo's sources."""
    roots = _plugin_pythonpath().split(os.pathsep)
    assert all(Path(root).is_dir() for root in roots), roots
    completed = subprocess.run(
        [sys.executable, "-c", "import contour; print(contour.__file__)"],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": _plugin_pythonpath()},
    )
    assert completed.stdout.strip().startswith(str(_REPO_ROOT / "plugins" / "contour" / "src"))

@pytest.mark.parametrize("transfer_mode", ["proxy", "gateway"])
@pytest.mark.parametrize("capability,partial", [
    ("frames.vectorize.v1", False), ("frames.dataset.prepare.v1", False), ("frames.vectorize.v1", True),
])
def test_interactive_contour_opens_with_images_and_returns_results(tmp_path, monkeypatch, capability, transfer_mode, partial):
    import os
    import hashlib
    import socket
    import sys
    import threading
    import time
    import uvicorn
    from kraken_agent.runner import PluginProcessSpec, PluginRegistry
    from kraken_agent.server_worker import ServerAgentWorker
    from kraken_manager.infrastructure.filesystem._codec import decode_model
    from kraken_manager.domain.workflows import PluginJob

    monkeypatch.setenv("PYTHONPATH", _plugin_pythonpath())
    # Isolate the plugin subprocess from the host user's QSettings profile
    # (Windows registry by default) and seed it with a persisted host CIF
    # directory: the managed job's vector index must stay job-scoped even
    # when the host session state references unrelated CIF files.
    settings_dir = tmp_path / "contour-settings"
    settings_dir.mkdir()
    host_cif = tmp_path / "host-cif"
    host_cif.mkdir()
    (host_cif / "host-stray.cif").write_text("L M1; E;\n", encoding="utf-8")
    (settings_dir / "ViaLaNet_Contour.ini").write_text(
        "[paths]\ncif_directory = {0}\n".format(str(host_cif).replace("\\", "/")),
        encoding="utf-8",
    )
    monkeypatch.setenv("VIALANET_SETTINGS_DIR", str(settings_dir))

    server, local, session, project, layer, target, gateway, payload = _desktop_job(tmp_path, capability)
    if capability == "frames.dataset.prepare.v1":
        from kraken_manager.domain.project import RepresentationKind

        vectors = local.create_representation(
            principal=session.principal, project=project, layer=layer, name="Latest CIF",
            kind=RepresentationKind.VECTOR, source_image_representation_id=target.id,
            active=True, idempotency_key="latest-cif",
        )
        cif_directory = tmp_path / "latest-cif"
        cif_directory.mkdir()
        for name in ("1_1.cif", "1_2.cif"):
            (cif_directory / name).write_text("DS 1 1 1; L M1; ( S 16 12 ); P 0 0 8 0 8 8 0 8; DF; E;\n", encoding="utf-8")
        local.commit_managed_import(
            principal=session.principal, project=project, layer=layer, representation=vectors,
            plan=local.plan_import_directory(project=project, directory=cif_directory, kind=RepresentationKind.VECTOR),
            idempotency_key="latest-cif-import",
        )
        payload = server.submit_plugin_job(
            str(project.id),
            {"layer_id": str(layer.id), "source_representation_id": str(target.id),
             "target_representation_id": str(target.id), "coordinates": [[1, 1], [1, 2]],
             "capability": capability, "parameters": {"execution_host": "desktop", "input_transport": "server",
                                                       "vector_representation_id": str(vectors.id)}},
            CommandContext(str(session.principal.id), "dataset-pinned-cif", None),
        )
        # Updating the representation after submission must not change the
        # immutable CIF versions delivered to the already-created job.
        for name in ("1_1.cif", "1_2.cif"):
            (cif_directory / name).write_text("DS 1 1 1; L M1; ( S 16 12 ); P 0 0 3 0 3 3 0 3; DF; E;\n", encoding="utf-8")
        local.commit_managed_import(
            principal=session.principal, project=project, layer=layer, representation=vectors,
            plan=local.plan_import_directory(project=project, directory=cif_directory, kind=RepresentationKind.VECTOR),
            idempotency_key="newer-cif-import",
        )
    source_root, derived_root = tmp_path / "workspace-source", tmp_path / "workspace-derived"
    source_root.mkdir()
    derived_root.mkdir()
    workspace = local.bind_project_workspace(
        principal=session.principal, project=project, source_root=source_root,
        derived_root=derived_root, idempotency_key="workspace",
    )
    downloads = []
    input_tickets = []
    original_request = ServerAgentWorker._request
    contour_job_id = str(payload["id"])
    attempt_fingerprints = set()

    def request_with_ticket_check(worker, method, path, payload=None, **options):
        response = original_request(worker, method, path, payload, **options)
        if path.startswith(f"/api/v1/agent/jobs/{contour_job_id}/"):
            attempt_fingerprints.add(hashlib.sha256(worker.headers["X-Kraken-Lease-Claim"].encode()).hexdigest())
        if path.endswith("/download-ticket"):
            version_id = path.split("/")[-2]
            metadata = server.get_artifact_version(str(project.id), version_id)
            assert response["media_type"] == metadata["media_type"]
            input_tickets.append(response)
        return response

    monkeypatch.setattr(ServerAgentWorker, "_request", request_with_ticket_check)

    def transfer_ticket(operation, _digest, _size, *, context):
        if operation != "download":
            return {"mode": "proxy"}
        return {"mode": "gateway", "url": f"{base_url}/test-blobs/{context['version']}", "token": "test-transfer"}

    blob_transfer = SimpleNamespace(ticket=transfer_ticket) if transfer_mode == "gateway" else None
    app = create_app(
        services=server,
        session_resolver=lambda token: (
            SessionPrincipal(str(session.principal.id), "local", token) if token == "owner" else None
        ),
        agent_gateway=gateway,
        blob_gateway=blob_transfer,
    )
    from fastapi.responses import StreamingResponse

    @app.get("/test-blobs/{version_id}")
    def raw_blob(version_id: str):
        downloads.append(version_id)
        return StreamingResponse(
            server.iter_artifact_bytes(str(project.id), version_id), media_type="application/octet-stream"
        )

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    base_url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    http_server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
    thread = threading.Thread(target=lambda: http_server.run(sockets=[sock]), daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not http_server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert http_server.started
    script = tmp_path / "contour_interactive.py"
    script.write_text(
        f"PARTIAL = {partial!r}\n" + """
import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import faulthandler
faulthandler.enable()
if os.name == "nt":
    import ctypes
    ctypes.windll.kernel32.SetErrorMode(3)
from pathlib import Path
from zipfile import ZipFile
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QMessageBox
from contour.kraken_bridge import prepare_contour_launch
from contour.application import bootstrap
from contour.application.cli import main
session, arguments = prepare_contour_launch([])
assert len(session.input_paths) == 2
original_build = bootstrap.build_application
def build(argv):
    global app, window
    app, window = original_build([*argv, "--no-qss", "--log-file", str(session.staging_root / "contour.log")])
    stale = session.staging_root / "0000.cif"
    stale.write_text("L OLD; E;", encoding="utf-8")
    window._widget._workspace.set_cif_index({"0000": str(stale)})
    window._widget._pending_restore_vector_paths = [str(stale)]
    QTimer.singleShot(1000, publish)
    return app, window
bootstrap.build_application = build
def publish():
    try:
        assert window.isVisible()
        assert window._widget._image_list_model.rowCount() == 2
        index = window._widget._workspace.cif_paths_by_stem
        if session.manifest.operation == "frames.dataset.prepare.v1":
            assert set(index) == {"0000", "0002"}, index
            def _pinned_cif(path_str):
                # A server-streamed job keeps its pinned CIFs in the authenticated stream, not
                # on disk; read the vector through the same source the job uses.
                local = Path(path_str)
                if session.server_source is None:
                    return local.read_text(encoding="utf-8")
                with session.server_source.open(local.relative_to(session.staging_root).as_posix()) as stream:
                    return stream.read().decode("utf-8")
            assert all("8 8" in _pinned_cif(path) for path in index.values())
        else:
            assert not index, index
        window.grab().save(str(session.staging_root / "contour-window.png"))
        if session.manifest.operation == "frames.vectorize.v1":
            for image in (session.input_paths[:1] if PARTIAL else session.input_paths):
                (session.output_directory / (image.stem + ".cif")).write_text(
                    "DS 1 1 1;\\nL M1;\\n( S 16 16 );\\nP 0 0 10 0 10 10 0 10;\\nDF;\\nE\\n", encoding="utf-8")
        else:
            import shutil
            (session.output_directory / "images").mkdir(exist_ok=True)
            (session.output_directory / "cif").mkdir(exist_ok=True)
            for image in session.input_paths:
                image_output = session.output_directory / "images" / image.name
                if session.server_source is not None:
                    with session.server_source.open(image.relative_to(session.staging_root).as_posix()) as stream:
                        image_output.write_bytes(stream.read())
                else:
                    shutil.copyfile(image, image_output)
                (session.output_directory / "cif" / (image.stem + ".cif")).write_text(
                    "DS 1 1 1;\\nL M1;\\n( S 16 16 );\\nDF;\\nE\\n", encoding="utf-8")
        QMessageBox.information = lambda *args: QMessageBox.StandardButton.Ok
        QMessageBox.question = lambda *args: QMessageBox.StandardButton.Yes
        # A critical dialog is modal; offscreen it would block the event loop forever and
        # turn a real return failure into a hang. Surface the reason instead so the job
        # ends without a result and the test fails with the underlying message.
        QMessageBox.critical = lambda *args: (print(f"CONTOUR_RETURN_FAILED: {args[2] if len(args) > 2 else args}", flush=True), QMessageBox.StandardButton.Ok)[1]
        window._kraken_return_action.trigger()
    finally:
        app.quit()
main([])
""",
        encoding="utf-8",
    )
    registry = PluginRegistry(
        {capability: PluginProcessSpec(capability, (sys.executable, str(script)), interactive=True)}
    )
    remote = RemoteServerProjectService(
        base_url, auth=RemoteAuth("owner", session.principal), data_dir=tmp_path / "desktop"
    )
    try:
        result = remote.run_interactive_job(project.id, payload["id"], registry=registry)
        assert result["imported"]["job"]["state"] == ("partial" if partial else "succeeded")
        # Streamed inputs are read by the Contour subprocess. Vectorize jobs have no
        # server-known media type for their images, so the worker probes two download tickets
        # and the gateway streams the two images; their bytes go through this endpoint.
        # Dataset jobs stream their pinned CIF labels over HTTP too (7de49bbc) and the worker
        # no longer pre-downloads any eager input, so it requests no ticket and the launch
        # window fetches nothing through the test gateway endpoint.
        eager_probe = capability == "frames.vectorize.v1"
        assert len(downloads) == (2 if (eager_probe and transfer_mode == "gateway") else 0)
        assert len(input_tickets) == (2 if eager_probe else 0)
        assert result["imported"]["requires_partial_confirmation"] is partial
        # D13: a managed run must not persist job staging paths into the host
        # settings profile; the isolated profile is the host profile stand-in.
        profile_text = (settings_dir / "ViaLaNet_Contour.ini").read_text(encoding="utf-8")
        staging_prefix = (
            str(remote.data_dir / "desktop-jobs" / str(payload["id"]) / "staging").replace("\\", "/") + "/"
        )
        assert staging_prefix not in profile_text.replace("\\\\", "\\").replace("\\", "/")
        if partial:
            assert not result["imported"]["versions"]
            assert not local.frame_cells(project.id, layer.id, target.id)
            assert str(payload["id"]) not in local.workspace_registry.plugin_result_directories(str(project.id))
            approved = remote.confirm_partial_plugin_job(
                principal=session.principal, job=decode_model(PluginJob, result["imported"]["job"]),
                idempotency_key="accept-partial",
            )
            assert approved["requires_partial_confirmation"] is False
            assert len(approved["versions"]) == 1
        if capability == "frames.vectorize.v1":
            relative = local.workspace_registry.plugin_result_directories(str(project.id))[str(payload["id"])]
            output = Path(workspace.derived_project_dir) / relative
            assert str(payload["id"]) not in output.name
            assert output.name.startswith("Contour — ")
            assert len(list(output.glob("*.cif"))) == (1 if partial else 2)
            assert all(path.read_bytes() for path in output.glob("*.cif"))
        if partial:
            assert len(local.frame_cells(project.id, layer.id, target.id)) == 1
            return
        job = decode_model(PluginJob, payload)
        cells = local.frame_cells(project.id, layer.id, target.id)
        assert len(cells) == 2
        versions = result["imported"]["versions"]
        assert len(versions) == (2 if capability == "frames.vectorize.v1" else 1)
        assert all(local.read_project_blob(project.id, version["sha256"]) for version in versions)
        if capability == "frames.dataset.prepare.v1":
            assert all(
                local.get_artifact_version(project.id, cell.artifact_version_id).media_type == "image/jpeg"
                for cell in cells
            )
            series = local._projection(project.id).get_artifact_series(versions[0]["series_id"])
            assert series.scope.value == "layer_attachment"
            assert len(versions[0]["input_version_ids"]) == 4
            training = server.submit_plugin_job(
                str(project.id),
                {
                    "layer_id": str(layer.id),
                    "source_representation_id": str(target.id),
                    "target_representation_id": str(target.id),
                    "coordinates": [[1, 1], [1, 2]],
                    "capability": "dataset.model.train.v1",
                    "parameters": {"execution_host": "desktop", "dataset_version_id": versions[0]["id"]},
                },
                CommandContext(str(session.principal.id), "train", None),
            )
            train_script = tmp_path / "training.py"
            train_script.write_text(
                """
import os
from neuralimage.kraken_bridge import load_session_from_values
session = load_session_from_values(job_manifest=None, result_manifest=None, staging_root=None)
images, labels = session.prepare_dataset()
assert len(list(images.glob('*.jpg'))) == 2
assert len(list(labels.glob('*.cif'))) == 2
(session.output_directory / 'weights.pth').write_bytes(b'test-model')
session.publish_model()
""",
                encoding="utf-8",
            )
            train_registry = PluginRegistry(
                {
                    "dataset.model.train.v1": PluginProcessSpec(
                        "dataset.model.train.v1", (sys.executable, str(train_script)), interactive=True
                    )
                }
            )
            trained = remote.run_interactive_job(project.id, training["id"], registry=train_registry)
            assert trained["imported"]["job"]["state"] == "succeeded"
            assert len(trained["imported"]["versions"]) == 1
            controller = object.__new__(DesktopController)
            controller.service = local
            snapshot = controller._pipeline_snapshot(project.id, layer.id)
            output_nodes = [node for lane in snapshot.lanes for node in lane.nodes if node.kind in {"dataset", "model"}]
            assert len(output_nodes) == 2
            assert all(node.details["artifact_version_ids"] for node in output_nodes)

            for model in trained["imported"]["versions"]:
                model_series = local._projection(project.id).get_artifact_series(model["series_id"])
                assert model_series.scope.value == "layer_attachment"
            assert all(
                local.get_artifact_version(project.id, cell.artifact_version_id).media_type == "image/jpeg"
                for cell in local.frame_cells(project.id, layer.id, target.id)
            )

        assert len(attempt_fingerprints) == 1
        assert (
            remote.data_dir / "desktop-jobs" / str(job.id) / "staging" / next(iter(attempt_fingerprints))
            / str(job.id) / "contour-window.png"
        ).is_file()
    finally:
        http_server.should_exit = True
        thread.join(timeout=5)
        sock.close()
