"""Apply a BDT stitch-layout to the frames of a local representation."""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from kraken_hub.composition import EmbeddedProjectService
from kraken_manager.application.errors import ConflictError
from kraken_manager.application.imports import ImportMappingMode
from kraken_manager.domain.artifacts import ArtifactScope
from kraken_manager.domain.project import (
    GridOrientation,
    LayerType,
    RepresentationKind,
)
from kraken_manager.domain.stitching import StitchingKind, stitching_series_id
from kraken_manager.domain.work_orders import WorkOrderState

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _service(tmp_path):
    return EmbeddedProjectService(tmp_path / "data")


def _setup(tmp_path, *, width=2, height=2):
    local = _service(tmp_path)
    session = local.create_initial_account("owner", "Owner", "")
    project = local.create_project(
        principal=session.principal, name="BDT layer", width=width, height=height,
        orientation=GridOrientation.Y_DOWN, idempotency_key="project",
    )
    layer = local.create_layer(
        principal=session.principal, project=project, name="M1",
        layer_type=LayerType.METAL, order=0, idempotency_key="layer",
    )
    images = local.create_representation(
        principal=session.principal, project=project, layer=layer, name="Images",
        kind=RepresentationKind.IMAGE, active=True, idempotency_key="images",
    )
    return local, session, project, layer, images


def _layout_bytes(records) -> bytes:
    lines = ["SizeFX=  2000 SizeFY=  2000 LMa=   66 NameBDF=TEST"]
    for name, i, j in records:
        lines.append(f"Type=  4(bmp256) NameFile=X:\\data\\{name}")
        lines.append("X=      0 Y=      0 *Scale=   1.000 Calculate=  4 Capt Level=   1.000")
        lines.append(f"J,I={j:6d}{i:6d}")
    return ("\r\n".join(lines) + "\r\n").encode("latin-1")


def _import(local, session, project, layer, images, placements: dict[str, tuple[int, int]], key="import"):
    """Place named files at coordinates via a managed BDT-mode import from disk."""
    root = local.data_dir / f"import-{key}"
    root.mkdir()
    for name in placements:
        (root / name).write_bytes(f"content-of-{name}".encode("utf-8"))
    layout = local.data_dir / f"layout-{key}.bdt"
    layout.write_bytes(_layout_bytes([(name, x, y) for name, (x, y) in placements.items()]))
    plan = local.plan_import_directory(
        project=project, directory=root, mode=ImportMappingMode.BDT, bdt_path=layout,
        kind=RepresentationKind.IMAGE,
    )
    assert plan.ready, plan.issues
    return local.commit_managed_import(
        principal=session.principal, project=project, layer=layer, representation=images,
        plan=plan, idempotency_key=f"commit-{key}",
    )


def _bdt_version(local, session, project, layer, records, *, filename="layer.bdt"):
    lines = ["SizeFX=  2000 SizeFY=  2000 LMa=   66 NameBDF=TEST"]
    for name, i, j in records:
        lines.append(f"Type=  4(bmp256) NameFile=X:\\data\\{name}")
        lines.append("X=      0 Y=      0 *Scale=   1.000 Calculate=  4 Capt Level=   1.000")
        lines.append(f"J,I={j:6d}{i:6d}")
    path = local.data_dir / filename
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("latin-1"))
    series_id = stitching_series_id(layer.id, StitchingKind.INTRA_LAYER)
    local.create_artifact_series(
        principal=session.principal, project_id=project.id, layer_id=layer.id,
        scope=ArtifactScope.LAYER_ATTACHMENT, name=StitchingKind.INTRA_LAYER.title,
        series_id=series_id, idempotency_key="stitching-series",
    )
    return local.add_managed_artifact_version(
        principal=session.principal, project_id=project.id, series_id=series_id,
        source=path, idempotency_key=f"bdt-file:{filename}",
    )


def _placement(local, project, layer, images):
    """coordinate -> (filename, version_id, series_id) for frames with coordinates."""
    placement = {}
    for series in local.list_artifact_series(project.id, layer_id=layer.id, representation_id=images.id):
        version = local.active_artifact_version(project.id, series.id)
        if version is None:
            continue
        parameters = version.parameters or {}
        x, y = parameters.get("x"), parameters.get("y")
        if isinstance(x, int) and isinstance(y, int):
            placement[(x, y)] = (version.filename, str(version.id), str(series.id))
    return placement


def _apply(local, session, project, layer, images, version, *, dry_run=False, key=None):
    return local.apply_stitching_layout(
        principal=session.principal, project_id=project.id, layer_id=layer.id,
        representation_id=images.id, stitching_version_id=str(version.id),
        dry_run=dry_run, idempotency_key=key or str(uuid4()),
    )


# ---------------------------------------------------------------------------
# Core reconciliation
# ---------------------------------------------------------------------------


def test_cycle_scramble_is_restored_to_the_bdt_layout(tmp_path) -> None:
    local, session, project, layer, images = _setup(tmp_path)
    _import(local, session, project, layer, images, {"a.jpg": (1, 1), "b.jpg": (2, 1), "c.jpg": (1, 2)})
    version = _bdt_version(local, session, project, layer, [("a.jpg", 1, 2), ("c.jpg", 2, 1), ("b.jpg", 1, 1)])

    preview = _apply(local, session, project, layer, images, version, dry_run=True)
    history_before = local.history(project.id)
    assert preview["blocking_conflicts"] == []
    assert (preview["matched"], preview["moved"], preview["unchanged"]) == (3, 3, 0)
    assert local.history(project.id) == history_before  # dry run never writes

    report = _apply(local, session, project, layer, images, version)
    assert (report["matched"], report["moved"], report["unchanged"]) == (3, 3, 0)
    placement = _placement(local, project, layer, images)
    assert {coordinate: item[0] for coordinate, item in placement.items()} == {
        (1, 1): "b.jpg", (2, 1): "c.jpg", (1, 2): "a.jpg",
    }
    for x, y in ((1, 1), (2, 1), (1, 2)):
        parameters = local.artifact_version(project.id, placement[(x, y)][1]).parameters
        assert (parameters["x"], parameters["y"]) == (x, y)
        assert parameters["mapping"] == "bdt-relayout"


def test_reapplied_layout_is_a_no_op_and_unchanged_frames_keep_versions(tmp_path) -> None:
    local, session, project, layer, images = _setup(tmp_path)
    _import(local, session, project, layer, images, {"a.jpg": (1, 1), "b.jpg": (2, 1), "x.jpg": (1, 2)})
    layout = [("a.jpg", 2, 1), ("b.jpg", 1, 1)]
    first = _bdt_version(local, session, project, layer, layout)
    report = _apply(local, session, project, layer, images, first)
    assert (report["moved"], report["unmatched_frames"], len(report["unmatched_bdt_records"])) == (2, 1, 0)
    after_first = _placement(local, project, layer, images)
    stayed = after_first[(1, 2)]

    second = _bdt_version(local, session, project, layer, layout, filename="again.bdt")
    replay = _apply(local, session, project, layer, images, second)
    assert (replay["moved"], replay["unchanged"], replay["blocking_conflicts"]) == (0, 2, [])
    after_second = _placement(local, project, layer, images)
    assert after_second[(1, 2)] == stayed  # the frame outside the layout kept its version


def test_idempotent_replay_returns_the_stored_report(tmp_path) -> None:
    local, session, project, layer, images = _setup(tmp_path)
    _import(local, session, project, layer, images, {"a.jpg": (1, 1), "b.jpg": (2, 1)})
    version = _bdt_version(local, session, project, layer, [("a.jpg", 2, 1), ("b.jpg", 1, 1)])
    key = "bdt-layout-once"
    first = _apply(local, session, project, layer, images, version, key=key)
    history = local.history(project.id)
    again = _apply(local, session, project, layer, images, version, key=key)
    assert again == first
    assert local.history(project.id) == history


def test_vacated_coordinates_become_empty_frames(tmp_path) -> None:
    local, session, project, layer, images = _setup(tmp_path)
    _import(local, session, project, layer, images, {"a.jpg": (1, 1), "b.jpg": (2, 1)})
    version = _bdt_version(local, session, project, layer, [("a.jpg", 2, 2), ("b.jpg", 1, 1)])
    report = _apply(local, session, project, layer, images, version)
    assert report["blocking_conflicts"] == []
    placement = _placement(local, project, layer, images)
    assert {coordinate: item[0] for coordinate, item in placement.items()} == {(2, 2): "a.jpg", (1, 1): "b.jpg"}


def test_frame_stems_are_unique_and_match_by_name(tmp_path) -> None:
    local, session, project, layer, images = _setup(tmp_path)
    _import(local, session, project, layer, images, {"a.jpg": (1, 1), "a2.jpg": (2, 1)})
    version = _bdt_version(local, session, project, layer, [("a.JPG", 2, 1), ("a2.jpg", 1, 1)])
    report = _apply(local, session, project, layer, images, version)
    assert report["blocking_conflicts"] == []
    placement = _placement(local, project, layer, images)
    # Matching ignores letter case; the moved frame keeps its original filename.
    assert {coordinate: item[0] for coordinate, item in placement.items()} == {(2, 1): "a.jpg", (1, 1): "a2.jpg"}


# ---------------------------------------------------------------------------
# Refusals and reports
# ---------------------------------------------------------------------------


def test_layout_is_refused_while_an_issued_order_covers_an_affected_frame(tmp_path) -> None:
    local, session, project, layer, images = _setup(tmp_path)
    _import(local, session, project, layer, images, {"a.jpg": (1, 1), "b.jpg": (2, 1)})
    version = _bdt_version(local, session, project, layer, [("a.jpg", 2, 1), ("b.jpg", 1, 1)])
    performer = local.create_manual_performer(name="Исполнитель", color="#336699")
    destination = tmp_path / "usb"
    destination.mkdir()
    local.issue_work(
        principal=session.principal, project_id=project.id, layer_id=layer.id, kind="vectorize",
        placement="external", assignee_id=performer.id, coordinates=((2, 1),),
        image_representation_id=str(images.id), vector_representation_id="",
        destination_parent=destination, idempotency_key="issue",
    )
    preview = _apply(local, session, project, layer, images, version, dry_run=True)
    assert any("задание" in conflict for conflict in preview["blocking_conflicts"])
    with pytest.raises(ConflictError, match="отклонена"):
        _apply(local, session, project, layer, images, version)


def test_layout_is_refused_while_a_review_batch_is_open(tmp_path) -> None:
    local, session, project, layer, images = _setup(tmp_path)
    _import(local, session, project, layer, images, {"a.jpg": (1, 1), "b.jpg": (2, 1)})
    vectors = local.create_representation(
        principal=session.principal, project=local.get_project(project.id), layer=layer,
        name="CIF", kind=RepresentationKind.VECTOR,
        source_image_representation_id=images.id, active=True, idempotency_key="vectors",
    )
    cif_dir = tmp_path / "cif"
    cif_dir.mkdir()
    (cif_dir / "1_1.cif").write_text("DS 1 1 1;\nDF;\nE\n", encoding="utf-8")
    local.commit_managed_import(
        principal=session.principal, project=local.get_project(project.id), layer=layer,
        representation=vectors,
        plan=local.plan_import_directory(
            project=project, directory=cif_dir, kind=RepresentationKind.VECTOR,
        ),
        idempotency_key="import-cif",
    )
    performer = local.create_manual_performer(name="Ревизор", color="#993366")
    local.create_review_batch(
        principal=session.principal, project_id=project.id, layer_id=layer.id,
        image_representation_id=str(images.id), vector_representation_id=str(vectors.id),
        coordinates=((1, 1),), assignee_id=performer.id, instructions="review open",
        due_at=None, idempotency_key="review",
    )
    layout_version = _bdt_version(local, session, project, layer, [("a.jpg", 2, 1), ("b.jpg", 1, 1)])
    preview = _apply(local, session, project, layer, images, layout_version, dry_run=True)
    assert any("проверка" in conflict for conflict in preview["blocking_conflicts"])
    with pytest.raises(ConflictError, match="отклонена"):
        _apply(local, session, project, layer, images, layout_version)


def test_terminal_work_history_stays_intactable_after_layout(tmp_path) -> None:
    local, session, project, layer, images = _setup(tmp_path)
    _import(local, session, project, layer, images, {"a.jpg": (1, 1), "b.jpg": (2, 1)})
    performer = local.create_manual_performer(name="Исполнитель", color="#336699")
    destination = tmp_path / "usb"
    destination.mkdir()
    order = local.issue_work(
        principal=session.principal, project_id=project.id, layer_id=layer.id, kind="vectorize",
        placement="external", assignee_id=performer.id, coordinates=((1, 1), (2, 1)),
        image_representation_id=str(images.id), vector_representation_id="",
        destination_parent=destination, idempotency_key="issue",
    )
    cancelled = local.cancel_work_order(order, principal=session.principal, idempotency_key="cancel")
    assert cancelled.state is WorkOrderState.CANCELLED
    version = _bdt_version(local, session, project, layer, [("a.jpg", 2, 1), ("b.jpg", 1, 1)])
    report = _apply(local, session, project, layer, images, version)
    assert report["blocking_conflicts"] == []
    assert report["moved"] == 2
    stored = local._projection(project.id).get_work_order(order.id)
    assert stored.state is WorkOrderState.CANCELLED


def test_target_held_by_an_unmapped_frame_is_a_blocking_conflict(tmp_path) -> None:
    local, session, project, layer, images = _setup(tmp_path)
    _import(local, session, project, layer, images, {"a.jpg": (1, 1), "x.jpg": (2, 1)})
    version = _bdt_version(local, session, project, layer, [("a.jpg", 2, 1)])
    preview = _apply(local, session, project, layer, images, version, dry_run=True)
    assert any("x.jpg" in conflict for conflict in preview["blocking_conflicts"])
    with pytest.raises(ConflictError, match="отклонена"):
        _apply(local, session, project, layer, images, version)


def test_grid_mismatch_is_reported_then_refused(tmp_path) -> None:
    local, session, project, layer, images = _setup(tmp_path, width=1, height=1)
    _import(local, session, project, layer, images, {"a.jpg": (1, 1)})
    version = _bdt_version(local, session, project, layer, [("a.jpg", 1, 3)])
    preview = _apply(local, session, project, layer, images, version, dry_run=True)
    assert any("bdt_grid_mismatch" in conflict for conflict in preview["blocking_conflicts"])
    with pytest.raises(ConflictError, match="bdt_grid_mismatch"):
        _apply(local, session, project, layer, images, version)


def test_unmatched_bdt_records_are_reported_not_errors(tmp_path) -> None:
    local, session, project, layer, images = _setup(tmp_path)
    _import(local, session, project, layer, images, {"a.jpg": (1, 1)})
    version = _bdt_version(local, session, project, layer, [("a.jpg", 1, 1), ("ghost.jpg", 2, 2)])
    report = _apply(local, session, project, layer, images, version)
    assert report["blocking_conflicts"] == []
    assert report["moved"] == 0 and report["unchanged"] == 1
    assert report["unmatched_bdt_records"] == [{"stem": "ghost", "x": 2, "y": 2}]


def test_layout_requires_an_intra_layer_stitching_file(tmp_path) -> None:
    local, session, project, layer, images = _setup(tmp_path)
    _import(local, session, project, layer, images, {"a.jpg": (1, 1), "b.jpg": (2, 1)})
    image_version_id = _placement(local, project, layer, images)[(1, 1)][1]
    with pytest.raises(ValueError, match="Сначала загрузите"):
        local.apply_stitching_layout(
            principal=session.principal, project_id=project.id, layer_id=layer.id,
            representation_id=images.id, stitching_version_id=image_version_id,
            dry_run=True, idempotency_key="wrong-file",
        )


# ---------------------------------------------------------------------------
# HTTP endpoint semantics
# ---------------------------------------------------------------------------


def test_apply_stitching_layout_route_validates_auth_and_headers() -> None:
    from fastapi.testclient import TestClient

    from kraken_server.app import create_app
    from kraken_server.services import InMemoryServerServices

    calls = []

    class Services(InMemoryServerServices):
        def apply_stitching_layout(self, project_id, layer_id, representation_id, payload, context):
            calls.append((project_id, layer_id, representation_id, payload, context))
            return {"matched": 2, "moved": 2, "unchanged": 0, "unmatched_frames": 0,
                    "unmatched_bdt_records": [], "blocking_conflicts": []}

    client = TestClient(create_app(services=Services(), development=True))
    url = "/api/v1/projects/p/layers/l/representations/r/apply-stitching-layout"
    body = {"stitching_version_id": "version", "dry_run": True}
    assert client.post(url, json=body).status_code == 401
    auth = {"Authorization": "Bearer developer"}
    assert client.post(url, json=body, headers=auth).status_code == 422  # Idempotency-Key required
    key = {**auth, "Idempotency-Key": "layout"}
    # If-Match is an optional guard now, exactly like the embedded backend.
    response = client.post(url, json=body, headers=key)
    assert response.status_code == 200
    assert calls[-1][-1].expected_revision is None
    both = {**key, "If-Match": "7"}
    response = client.post(url, json=body, headers=both)
    assert response.status_code == 200
    assert response.json()["moved"] == 2
    assert calls[-1][-1].expected_revision == 7
    assert client.post(url, json={"dry_run": "yes", "stitching_version_id": "v"}, headers=both).status_code == 422
    assert client.post(url, json={"dry_run": False}, headers=both).status_code == 422

    bare = TestClient(create_app(services=InMemoryServerServices(), development=True))
    assert bare.post(url, json=body, headers=both).status_code == 503


# ---------------------------------------------------------------------------
# Stitching dialog enable rule
# ---------------------------------------------------------------------------


def test_stitching_dialog_enables_layout_button_only_for_active_bdt(tmp_path, monkeypatch) -> None:
    from time import monotonic

    from PyQt6.QtWidgets import QApplication, QFileDialog, QMainWindow
    from PyQt6.QtTest import QTest

    from kraken_hub.presentation.qt.stitching_dialog import StitchingDialog

    app = QApplication.instance() or QApplication([])
    local, session, project, layer, _images = _setup(tmp_path)
    shell = QMainWindow()
    controller = SimpleNamespace(
        shell=shell, service=local, session=session, _project_id=project.id,
        _refresh_layer_pipeline=lambda *_: None,
    )
    dialog = StitchingDialog(controller, str(layer.id))
    assert not dialog.apply_layout.isEnabled()

    def upload(name: str):
        path = tmp_path / name
        path.write_bytes(b"layout-by-name")
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args, **_kwargs: (str(path), ""))
        dialog._upload(StitchingKind.INTRA_LAYER)
        deadline = monotonic() + 10
        while dialog._worker is not None and monotonic() < deadline:
            QTest.qWait(20)
        assert dialog._worker is None

    upload("stitching-layout.bdt")
    assert dialog.apply_layout.isEnabled()
    upload("stitching-layout.txt")  # the newest version becomes primary
    assert not dialog.apply_layout.isEnabled()
    dialog.close()
    shell.close()
    app.processEvents()


def test_layout_applied_event_is_written_to_the_layer_stream(tmp_path) -> None:
    local, session, project, layer, images = _setup(tmp_path)
    _import(local, session, project, layer, images, {"a.jpg": (1, 1), "b.jpg": (2, 1)})
    version = _bdt_version(local, session, project, layer, [("a.jpg", 2, 1), ("b.jpg", 1, 1)])
    report = _apply(local, session, project, layer, images, version)
    events = [
        event for event in local.history(project.id)
        if event.event_type == "LayerBdtLayoutAppliedV1"
    ]
    assert len(events) == 1
    payload = events[0].payload
    assert payload["representation_id"] == str(images.id)
    assert payload["moved"] == report["moved"] == 2


# ---------------------------------------------------------------------------
# Reviewer regressions: vacate guard, If-Match ordering, archived states
# ---------------------------------------------------------------------------


def test_frame_moved_away_from_an_unmatched_record_coordinate_stays_single(tmp_path) -> None:
    """A coordinate claimed only by an unmatched BDT record must still be vacated."""
    local, session, project, layer, images = _setup(tmp_path)
    _import(local, session, project, layer, images, {"a.jpg": (1, 1), "b.jpg": (2, 1)})
    # a.jpg really moves to (2, 2); (1, 1) is claimed only by the ghost record,
    # which places no content there.
    version = _bdt_version(local, session, project, layer, [("a.jpg", 2, 2), ("ghost.jpg", 1, 1)])
    report = _apply(local, session, project, layer, images, version)
    assert report["blocking_conflicts"] == []
    placement = _placement(local, project, layer, images)
    assert {coordinate: item[0] for coordinate, item in placement.items()} == {
        (2, 2): "a.jpg", (2, 1): "b.jpg",
    }
    # Exactly one active copy per stem: the vacated (1, 1) must not keep a.jpg.
    stems = sorted(item[0] for item in placement.values())
    assert stems == ["a.jpg", "b.jpg"]
    # A later apply is not permanently blocked by a duplicate-stem conflict.
    again = _bdt_version(
        local, session, project, layer, [("a.jpg", 2, 2), ("ghost.jpg", 1, 1)], filename="again.bdt"
    )
    second = _apply(local, session, project, layer, images, again)
    assert second["blocking_conflicts"] == []
    assert (second["moved"], second["unchanged"]) == (0, 1)


def test_stale_expected_revision_refuses_the_layout_without_mutating(tmp_path) -> None:
    from kraken_manager.application.errors import ConcurrencyError
    from kraken_manager.infrastructure.filesystem import FilesystemEventStore

    local, session, project, layer, images = _setup(tmp_path)
    _import(local, session, project, layer, images, {"a.jpg": (1, 1), "b.jpg": (2, 1)})
    version = _bdt_version(local, session, project, layer, [("a.jpg", 2, 1), ("b.jpg", 1, 1)])
    events = FilesystemEventStore(local.catalog_root, str(project.id))
    fresh = events.current_revision(f"layer-pipeline:{layer.id}")
    applied = local.apply_stitching_layout(
        principal=session.principal, project_id=project.id, layer_id=layer.id,
        representation_id=images.id, stitching_version_id=str(version.id),
        idempotency_key="layout-guarded", expected_revision=fresh,
    )
    assert applied["moved"] == 2
    placement = _placement(local, project, layer, images)
    history = local.history(project.id)
    # The same (now stale) revision must not change the placement at all and
    # must not write a completion event either.
    with pytest.raises(ConcurrencyError):
        local.apply_stitching_layout(
            principal=session.principal, project_id=project.id, layer_id=layer.id,
            representation_id=images.id, stitching_version_id=str(version.id),
            idempotency_key="layout-stale", expected_revision=fresh,
        )
    assert _placement(local, project, layer, images) == placement
    assert local.history(project.id) == history


def test_archived_layer_refuses_the_layout(tmp_path) -> None:
    local, session, project, layer, images = _setup(tmp_path)
    _import(local, session, project, layer, images, {"a.jpg": (1, 1), "b.jpg": (2, 1)})
    version = _bdt_version(local, session, project, layer, [("a.jpg", 2, 1), ("b.jpg", 1, 1)])
    current = next(item for item in local.list_layers(project.id) if item.id == layer.id)
    local.archive_layer(
        principal=session.principal, project=local.get_project(project.id),
        layer=current, idempotency_key="archive-layer",
    )
    with pytest.raises(ConflictError, match="Archived layer is read-only"):
        _apply(local, session, project, layer, images, version)


def test_archived_layer_refuses_the_layout_on_the_server_path(tmp_path) -> None:
    from kraken_server.services import CommandContext
    from kraken_server.services import ConflictError as ServerConflictError
    from test_server_workspace_inputs_parts.server_layer import _unbound_server_layer

    server, local, session, project, layer, representation, _context = _unbound_server_layer(tmp_path)
    server.profiles, server.identities = local.profiles, local.identities
    current = next(item for item in local.list_layers(project.id) if item.id == layer.id)
    local.archive_layer(
        principal=session.principal, project=local.get_project(project.id),
        layer=current, idempotency_key="archive-layer",
    )
    with pytest.raises(ServerConflictError, match="Archived layer is read-only"):
        server.apply_stitching_layout(
            str(project.id), str(layer.id), str(representation.id),
            {"stitching_version_id": str(uuid4()), "dry_run": True},
            CommandContext(str(session.principal.id), "layout", None),
        )


def test_layout_can_reuse_a_coordinate_vacated_by_an_earlier_layout(tmp_path) -> None:
    local, session, project, layer, images = _setup(tmp_path)
    _import(local, session, project, layer, images, {"a.jpg": (1, 1), "b.jpg": (2, 1)})
    first = _bdt_version(local, session, project, layer, [("a.jpg", 2, 2), ("b.jpg", 2, 1)])
    report = _apply(local, session, project, layer, images, first)
    assert report["blocking_conflicts"] == []
    assert {c: item[0] for c, item in _placement(local, project, layer, images).items()} == {
        (2, 2): "a.jpg", (2, 1): "b.jpg",
    }
    # (1, 1) is now an empty frame whose deterministic series is archived; a
    # second layout placing a frame there must restore the series, not refuse.
    second = _bdt_version(
        local, session, project, layer, [("a.jpg", 1, 1), ("b.jpg", 2, 1)], filename="back.bdt"
    )
    again = _apply(local, session, project, layer, images, second)
    assert again["blocking_conflicts"] == []
    assert again["moved"] == 1
    assert {c: item[0] for c, item in _placement(local, project, layer, images).items()} == {
        (1, 1): "a.jpg", (2, 1): "b.jpg",
    }
    assert any(
        event.event_type == "ArtifactSeriesUnarchived" for event in local.history(project.id)
    )
