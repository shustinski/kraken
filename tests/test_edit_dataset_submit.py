"""``edit_of`` turns a ``frames.dataset.prepare.v1`` submit into выборка editing.

The server resolves the edited выборка composition from ``dataset_member``, makes
the member frames the job inputs (their active CIFs pinned with an explicit
``frame_id``), refuses unknown targets, and — via the manifest's canonical
``edit_of`` — the result import must publish into the existing artifact series:
one logical выборка, two versions, one matrix entry naming the newest.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
import sqlalchemy as sa

from kraken_core.plugin_protocol import PluginFrameOutput, PluginResultManifest
from kraken_manager.domain.artifacts import deterministic_frame_series_id
from kraken_manager.domain.project import RepresentationKind
from kraken_server.dataset_members import dataset_member_table
from kraken_server.services import CommandContext
from test_server_workspace_inputs_parts.desktop_job import _desktop_job

NO_MEMBERS_TEXT = "Состав выборки неизвестен: она создана до появления редактирования"

CIF_BODY = "L M1; P 0 0 10 0 10 10 0 10; E;\n"


def _dataset_zip(manifest: str | None) -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        if manifest is not None:
            archive.writestr("manifest/frames.json", manifest)
        archive.writestr("images/a.png", b"pixels")
        archive.writestr("cif/a.cif", b"contour")
    return stream.getvalue()


def _manifest(*frame_ids: str) -> str:
    return json.dumps(
        {
            "schema_version": 1,
            "items": [
                {"frame_id": frame_id, "image": f"images/{index}.png", "cif": f"cif/{index}.cif"}
                for index, frame_id in enumerate(frame_ids)
            ],
        }
    )


def _import_publication(server, job_id: str, content: bytes, frame_id: str) -> dict:
    stored = server.uow_factory.blobs.put((content,)).blob
    publication = PluginResultManifest(
        job_id=job_id,
        outcome="succeeded",
        plugin_id="Contour",
        plugin_version="1",
        outputs=(
            PluginFrameOutput(
                output_id=str(uuid4()),
                frame_id=frame_id,
                relative_path="outputs/dataset.zip",
                sha256=hashlib.sha256(content).hexdigest(),
                media_type="application/zip",
                role="dataset",
            ),
        ),
    )
    server.agent_gateway = SimpleNamespace(
        publications_for=lambda *_: [publication.to_dict()],
        output_blob=lambda *_: stored,
        completed_publications_for=lambda *_: [publication.to_dict()],
    )
    return server.import_agent_result(job_id, object())


def _published_dataset(tmp_path, monkeypatch, *, composition: str = "all"):
    """A desktop submit whose publication was imported: the editable выборка v1.

    ``composition`` selects which frames the publication manifest lists:
    ``all``/``subset`` (one frame)/``none`` (legacy plugin, no manifest).
    """
    server, local, session, project, layer, source, gateway, job = _desktop_job(
        tmp_path, "frames.dataset.prepare.v1"
    )
    monkeypatch.setattr(
        "kraken_server.persistent_services_parts.import_agent_result.materialize_plugin_result",
        lambda *_args, **_kwargs: tmp_path,
    )
    engine = sa.create_engine("sqlite://")
    table = dataset_member_table(sa.MetaData())
    table.create(engine)
    server.engine = engine
    frame_ids = [
        str(coordinate.frame_id(project.id))
        for coordinate in local.plugin_jobs()[0].selection.iter_coordinates()
    ]
    assert frame_ids
    members = (
        frame_ids if composition == "all"
        else frame_ids[:1] if composition == "subset"
        else frame_ids
    )
    content = _dataset_zip(None if composition == "none" else _manifest(*members))
    imported = _import_publication(server, str(job["id"]), content, frame_ids[0])
    version = imported["versions"][0]
    return SimpleNamespace(
        server=server, local=local, session=session, project=project, layer=layer,
        source=source, gateway=gateway, version=version, frame_ids=frame_ids,
    )


def _edit_submit(env, *, version=None, series=None, parameters=None, coordinates=((1, 1), (1, 2))):
    version = env.version if version is None else version
    series = series if series is not None else version["series_id"]
    payload = {
        "layer_id": str(env.layer.id),
        "source_representation_id": str(env.source.id),
        "target_representation_id": str(env.source.id),
        "coordinates": [[x, y] for x, y in coordinates],
        "capability": "frames.dataset.prepare.v1",
        "parameters": {
            "execution_host": "desktop",
            "input_transport": "server",
            "edit_of": {"artifact_version_id": str(version["id"]), "artifact_series_id": str(series)},
            **(parameters or {}),
        },
    }
    return env.server.submit_plugin_job(
        str(env.project.id), payload,
        CommandContext(str(env.session.principal.id), f"edit-{uuid4()}", None),
    )


def _queued_manifest(env, job_id: str) -> dict:
    with env.gateway.engine.connect() as connection:
        return connection.execute(
            sa.select(env.gateway.jobs.c.payload).where(env.gateway.jobs.c.job_id == job_id)
        ).scalar_one()


def test_edit_submit_inputs_are_members_and_cifs_carry_frame_ids(tmp_path, monkeypatch) -> None:
    env = _published_dataset(tmp_path, monkeypatch, composition="subset")
    frame_a = env.frame_ids[0]  # cell (1, 1); the published выборка holds only this frame
    vectors = env.local.create_representation(
        principal=env.session.principal,
        project=env.project,
        layer=env.layer,
        name="CIF — Исходные изображения",
        kind=RepresentationKind.VECTOR,
        source_image_representation_id=env.source.id,
        idempotency_key="edit-vectors",
    )
    cif_dir = tmp_path / "member-cifs"
    cif_dir.mkdir()
    for name in ("1_1.cif", "1_2.cif"):
        (cif_dir / name).write_text(CIF_BODY, encoding="utf-8")
    cif_versions = env.local.commit_managed_import(
        principal=env.session.principal,
        project=env.project,
        layer=env.layer,
        representation=vectors,
        plan=env.local.plan_import_directory(project=env.project, directory=cif_dir, kind=RepresentationKind.VECTOR),
        idempotency_key="member-cifs",
    )

    created = _edit_submit(env, parameters={"vector_representation_id": str(vectors.id)})

    manifest = _queued_manifest(env, created["id"])
    assert manifest["parameters"]["edit_of"] == {
        "artifact_version_id": str(env.version["id"]),
        "artifact_series_id": str(env.version["series_id"]),
    }
    # The selection shrank to the published composition: frame (1, 2) is not a member.
    assert {item["frame_id"] for item in manifest["inputs"]} == {frame_a}
    pinned = manifest["parameters"]["vector_inputs"]
    assert len(pinned) == 1
    assert pinned[0]["frame_id"] == frame_a
    assert pinned[0]["artifact_version_id"] in {str(item.id) for item in cif_versions.versions}
    # The pinned file follows the member frame's image stem, like a normal prepare job.
    assert [item["relative_path"] for item in pinned] == ["inputs/vectors/0000.cif"]


def test_edit_submit_keeps_images_as_regular_frame_inputs(tmp_path, monkeypatch) -> None:
    env = _published_dataset(tmp_path, monkeypatch, composition="all")
    created = _edit_submit(env)
    manifest = _queued_manifest(env, created["id"])
    assert manifest["parameters"]["edit_of"] == {
        "artifact_version_id": str(env.version["id"]),
        "artifact_series_id": str(env.version["series_id"]),
    }
    assert {item["frame_id"] for item in manifest["inputs"]} == set(env.frame_ids)
    assert "vector_inputs" not in manifest["parameters"]


def test_edit_of_without_recorded_composition_is_rejected(tmp_path, monkeypatch) -> None:
    env = _published_dataset(tmp_path, monkeypatch, composition="none")
    with pytest.raises(RuntimeError, match=re.escape(NO_MEMBERS_TEXT)):
        _edit_submit(env)


def test_edit_of_must_reference_a_dataset_version(tmp_path, monkeypatch) -> None:
    env = _published_dataset(tmp_path, monkeypatch)
    image_version = env.local.get_artifact_version(env.project.id, env.version["input_version_ids"][0])
    assert image_version is not None and image_version.media_type != "application/zip"
    with pytest.raises(RuntimeError, match="[Dd]ataset"):
        _edit_submit(env, version={"id": str(image_version.id), "series_id": str(image_version.series_id)})


def test_edit_of_of_another_projects_dataset_is_rejected(tmp_path, monkeypatch) -> None:
    env = _published_dataset(tmp_path, monkeypatch)
    (tmp_path / "foreign").mkdir()
    foreign = _published_dataset(tmp_path / "foreign", monkeypatch)
    with pytest.raises(RuntimeError, match="[Dd]ataset"):
        _edit_submit(env, version=foreign.version)


def test_edit_of_with_mismatched_series_is_rejected(tmp_path, monkeypatch) -> None:
    env = _published_dataset(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="layer|series"):
        _edit_submit(env, series=str(uuid4()))


def test_edit_import_publishes_a_second_version_in_the_same_series(tmp_path, monkeypatch) -> None:
    """The hard requirement: one выборка stays one artifact series across edits."""
    env = _published_dataset(tmp_path, monkeypatch, composition="all")
    frame_a = env.frame_ids[0]
    first = env.version

    created = _edit_submit(env)
    # The edit re-publishes the выборка without frame_b.
    content = _dataset_zip(_manifest(frame_a))
    imported = _import_publication(env.server, created["id"], content, frame_a)
    second = imported["versions"][0]

    assert str(second["series_id"]) == str(first["series_id"])
    assert str(second["parent_version_id"]) == str(first["id"])
    series_versions = env.server.projections.list_artifact_versions_for_series((str(first["series_id"]),))
    assert sorted(str(item.id) for item in series_versions[str(first["series_id"])]) == sorted(
        [str(first["id"]), str(second["id"])]
    )

    viewport = env.server.matrix_viewport(
        str(env.project.id),
        layer_id=str(env.layer.id),
        representation_ids=(str(env.source.id),),
        x1=1,
        y1=1,
        x2=2,
        y2=2,
        lod=0,
        include_missing=False,
    )
    cells = {(cell["x"], cell["y"]): cell for cell in viewport["cells"]}
    # The matrix names one выборка: the newest version only.
    assert [entry["id"] for entry in cells[(1, 1)]["datasets"]] == [str(second["id"])]
    # A frame dropped by the edit stops reporting the выборка.
    assert "datasets" not in cells[(1, 2)]


# --- resilient membership resolution (final fix wave) -------------------------


def _deactivate_image(env, frame_id: str) -> None:
    series_id = deterministic_frame_series_id(env.source.id, frame_id)
    active = env.server.projections.get_active_artifact_version(series_id)
    assert active is not None
    env.server.projections.save_artifact_version(active, activate=False)


def _commit_member_cifs(env, tmp_path):
    vectors = env.local.create_representation(
        principal=env.session.principal,
        project=env.project,
        layer=env.layer,
        name="CIF — Исходные изображения",
        kind=RepresentationKind.VECTOR,
        source_image_representation_id=env.source.id,
        idempotency_key="fix-vectors",
    )
    cif_dir = tmp_path / "member-cifs"
    cif_dir.mkdir()
    for name in ("1_1.cif", "1_2.cif"):
        (cif_dir / name).write_text(CIF_BODY, encoding="utf-8")
    env.local.commit_managed_import(
        principal=env.session.principal,
        project=env.project,
        layer=env.layer,
        representation=vectors,
        plan=env.local.plan_import_directory(project=env.project, directory=cif_dir, kind=RepresentationKind.VECTOR),
        idempotency_key="member-cifs",
    )
    return vectors


def test_edit_submit_drops_members_that_lost_their_active_version(tmp_path, monkeypatch) -> None:
    env = _published_dataset(tmp_path, monkeypatch, composition="all")
    _deactivate_image(env, env.frame_ids[1])

    created = _edit_submit(env)

    manifest = _queued_manifest(env, created["id"])
    # The surviving member keeps a deterministic single-frame job instead of a
    # hard «Missing input artifact versions» failure for the whole выборка.
    assert {item["frame_id"] for item in manifest["inputs"]} == {env.frame_ids[0]}
    assert [(row["y"], row["x_start"], row["x_end"]) for row in manifest["selection"]["row_ranges"]] == [(1, 1, 1)]


def test_edit_submit_reports_a_selection_without_available_frames(tmp_path, monkeypatch) -> None:
    env = _published_dataset(tmp_path, monkeypatch, composition="all")
    for frame_id in env.frame_ids:
        _deactivate_image(env, frame_id)

    with pytest.raises(RuntimeError, match=re.escape("В выборке не осталось доступных кадров")):
        _edit_submit(env)


def test_edit_of_an_older_version_uses_the_newest_membership(tmp_path, monkeypatch) -> None:
    env = _published_dataset(tmp_path, monkeypatch, composition="subset")  # v1: only frame_a
    first = env.version
    vectors = _commit_member_cifs(env, tmp_path)
    # v2 in the same series, published without a composition manifest; its
    # catalog membership says the newest выборка holds only frame_b.
    created = _edit_submit(env, parameters={"vector_representation_id": str(vectors.id)})
    imported = _import_publication(env.server, created["id"], _dataset_zip(None), env.frame_ids[0])
    second = imported["versions"][0]
    table = dataset_member_table(sa.MetaData())
    with env.server.engine.begin() as connection:
        connection.execute(
            sa.insert(table).values(
                dataset_artifact_version_id=str(second["id"]),
                frame_id=env.frame_ids[1],
                created_at=datetime.now(UTC),
            )
        )

    remapped = _edit_submit(
        env, version=first, parameters={"vector_representation_id": str(vectors.id)}
    )

    manifest = _queued_manifest(env, remapped["id"])
    # Inputs and pinned CIFs follow the newest version's membership, and the new
    # publication will parent onto the newest version, not the stale target.
    assert manifest["parameters"]["edit_of"] == {
        "artifact_version_id": str(second["id"]),
        "artifact_series_id": str(first["series_id"]),
    }
    assert {item["frame_id"] for item in manifest["inputs"]} == {env.frame_ids[1]}
    assert [item["frame_id"] for item in manifest["parameters"]["vector_inputs"]] == [env.frame_ids[1]]


def test_edit_recovers_membership_from_the_published_archive(tmp_path, monkeypatch) -> None:
    env = _published_dataset(tmp_path, monkeypatch, composition="all")
    table = dataset_member_table(sa.MetaData())
    with env.server.engine.begin() as connection:
        connection.execute(sa.delete(table))

    created = _edit_submit(env)

    # The catalog row loss is healed from the version blob's manifest/frames.json.
    manifest = _queued_manifest(env, created["id"])
    assert {item["frame_id"] for item in manifest["inputs"]} == set(env.frame_ids)
    with env.server.engine.connect() as connection:
        recovered = {
            str(frame_id)
            for frame_id in connection.execute(
                sa.select(table.c.frame_id).where(
                    table.c.dataset_artifact_version_id == str(env.version["id"])
                )
            ).scalars()
        }
    assert recovered == set(env.frame_ids)


# --- controller / UI wiring -------------------------------------------------


def _controller():
    from kraken_hub.presentation.qt.parts.layer_manager_action import LayerManagerActionMixin
    from kraken_hub.presentation.qt.parts.run_remote_interactive_job import RunRemoteInteractiveJobMixin
    from kraken_hub.presentation.qt.parts.submit_agent_action import SubmitAgentActionMixin

    class Controller(LayerManagerActionMixin, RunRemoteInteractiveJobMixin, SubmitAgentActionMixin):
        def __init__(self):
            self._project_id = "project"
            self._workspace = None
            self._layer_dialog = None
            self.session = SimpleNamespace(principal=object())
            self.submitted, self.recorded, self.errors = [], [], []
            self.agent_runtime = SimpleNamespace(interactive_registry=lambda _capability: "registry")
            self.shell = SimpleNamespace(statusBar=lambda: SimpleNamespace(showMessage=lambda *_args: None))
            self.service = SimpleNamespace(
                get_project=lambda pid: SimpleNamespace(id=pid, frame_id_at=lambda x, y: f"{x}:{y}"),
                is_remote_project=lambda _pid: True,
                artifact_version=lambda _pid, identifier: SimpleNamespace(
                    id=str(identifier), series_id="series-9"
                ),
                frame_cells=lambda *_args, **_kwargs: [
                    SimpleNamespace(x=x, y=y) for x, y in ((1, 1), (2, 1), (1, 2), (2, 2))
                ],
                list_representations=lambda *_args, **_kwargs: (
                    SimpleNamespace(
                        id="cif-1", kind=RepresentationKind.VECTOR, active=True,
                        source_image_representation_id="source-b",
                        created_at=datetime(2026, 1, 1, tzinfo=UTC),
                    ),
                ),
                submit_plugin_job=lambda **kw: self.submitted.append(kw) or SimpleNamespace(id="job"),
                record_layer_pipeline_action=lambda **kw: self.recorded.append(kw),
            )

        def _error(self, message):
            self.errors.append(message)

        def _action_availability(self, _action):
            return True, ""

        def _pipeline_snapshot(self, project_id, layer_id):
            from kraken_manager.presentation.qt import LayerPipelineSnapshot, PipelineLane, PipelineNode

            dataset = PipelineNode(
                "job:dataset", "Выборка Contour", "dataset", state="succeeded",
                details={"job_id": "job", "artifact_version_ids": ("version-2",)},
            )
            lane = PipelineLane(
                "source-b", "Images",
                (PipelineNode("source-b", "Images", "source", "", "source-b"), dataset),
                (("source-b", "job"), ("job", "job:dataset")),
            )
            return LayerPipelineSnapshot(project_id, layer_id, (lane,))

        def _ensure_agent_source_ready(self, **_kwargs):
            return True

        def _run_remote_interactive_job(self, *_args, **_kwargs):
            return None

    return Controller()


def _dataset_node(**overrides):
    from kraken_manager.presentation.qt import PipelineNode

    details = {"job_id": "job", "artifact_version_ids": ("version-2",)}
    property_events = (
        SimpleNamespace(
            event_type="PluginJobCreated",
            payload={"manifest": {"parameters": {"vector_representation_id": "cif-1"}}},
        ),
    )
    options = {"details": details, "property_events": property_events}
    options.update(overrides)
    return PipelineNode("job:dataset", "Выборка Contour", "dataset", state="succeeded", **options)


def test_edit_dataset_action_submits_edit_of_onto_the_same_block() -> None:
    from kraken_hub.presentation.qt.parts.run_remote_interactive_job import RunRemoteInteractiveJobMixin

    assert RunRemoteInteractiveJobMixin._action_requirement("edit_dataset") == (
        "contour", "frames.dataset.prepare.v1", "interactive",
    )
    controller = _controller()
    controller._layer_manager_action("b", _dataset_node(), "edit_dataset")
    assert controller.errors == []
    (job,) = controller.submitted
    assert job["source_representation_id"] == "source-b"
    assert job["parameters"]["edit_of"] == {"artifact_version_id": "version-2", "artifact_series_id": "series-9"}
    # The edited выборка keeps the CIF representation of its original prepare job.
    assert job["parameters"]["vector_representation_id"] == "cif-1"
    assert controller.recorded[0]["action"] == "edit_dataset"
    assert str(controller.recorded[0]["parameters"]["edit_of"]["artifact_series_id"]) == "series-9"


def test_edit_dataset_action_requires_a_published_version() -> None:
    controller = _controller()
    node = _dataset_node(details={"job_id": "job"})
    controller._layer_manager_action("b", node, "edit_dataset")
    assert controller.submitted == []
    assert controller.errors and "Выборка" in controller.errors[0]
