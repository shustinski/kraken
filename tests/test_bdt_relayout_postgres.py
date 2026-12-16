"""BDT relayout must stay read-consistent on the PostgreSQL server path.

The relayout engine reads the placement through
``PostgresProjectionStore.list_active_artifact_versions`` (the
``projections_current`` active-version projection), while the readable
``images`` catalog and HTTP ``GET /frames`` are a second read path over the
same writes.  When the relayout committed each frame in its own transaction, a
reader between commits saw a torn placement (a stem active at two coordinates,
or a coordinate holding neither the old nor the new content), and a failure
part-way left the layer permanently inconsistent.  These tests pin that the
whole relayout is one atomic unit of work on the real server service and that
the two read paths agree.
"""
from __future__ import annotations

from uuid import uuid4

import pytest
import sqlalchemy as sa

from kraken_manager.domain.artifacts import (
    ArtifactScope,
    deterministic_frame_series_id,
)
from kraken_manager.domain.project import deterministic_frame_id
from kraken_manager.domain.stitching import StitchingKind, stitching_series_id
from kraken_server.services import CommandContext

pytest_plugins = ["tests.test_admin_project_workflows"]

pytestmark = pytest.mark.skipif(
    __import__("os").environ.get("KRAKEN_TEST_POSTGRES_URL") is None,
    reason="KRAKEN_TEST_POSTGRES_URL is not configured",
)


def _bdt_bytes(records) -> bytes:
    lines = ["SizeFX=  2000 SizeFY=  2000 LMa=   66 NameBDF=TEST"]
    for name, x, y in records:
        lines.append(f"Type=  4(bmp256) NameFile=X:\\data\\{name}")
        lines.append("X=      0 Y=      0 *Scale=   1.000 Calculate=  4 Capt Level=   1.000")
        lines.append(f"J,I={y:6d}{x:6d}")
    return ("\r\n".join(lines) + "\r\n").encode("latin-1")


def _placed(service, project_id, layer_id, representation_id) -> dict[tuple[int, int], str]:
    """coordinate -> file stem, read through the engine's active-version projection."""
    series_list = service.projections.list_artifact_series(
        project_id, layer_id=layer_id, representation_id=representation_id
    )
    active = service.projections.list_active_artifact_versions(series.id for series in series_list)
    placed: dict[tuple[int, int], str] = {}
    for series in series_list:
        version = active.get(str(series.id))
        if version is None:
            continue
        parameters = version.parameters or {}
        x, y = parameters.get("x"), parameters.get("y")
        if isinstance(x, int) and isinstance(y, int):
            placed[(x, y)] = version.filename.rsplit(".", 1)[0].casefold()
    return placed


def _catalog_placement(service, project_id, layer_id, representation_id) -> dict[tuple[int, int], str]:
    """coordinate -> file stem, read through the readable ``images`` catalog table."""
    with service.engine.connect() as connection:
        rows = connection.execute(
            sa.text(
                "SELECT x, y, filename FROM images "
                "WHERE project_id = CAST(:project AS uuid) AND layer_id = CAST(:layer AS uuid) "
                "AND representation_id = CAST(:representation AS uuid)"
            ),
            {"project": str(project_id), "layer": str(layer_id), "representation": str(representation_id)},
        ).all()
    return {(row.x, row.y): row.filename.rsplit(".", 1)[0].casefold() for row in rows}


@pytest.fixture
def relayout_setup(database):
    """A 2x2 project with one image representation holding four placed frames."""
    services, _accounts, owner, _config = database

    def ctx(key, revision=None):
        return CommandContext(str(owner.id), key, revision)

    project = services.create_project({"name": "Relayout", "width": 2, "height": 2}, ctx("project"))
    project_id = project["project_id"]
    layer = services.create_layer(
        project_id, {"name": "M1", "type": "metal", "order": 0}, ctx("layer", services.get_project(project_id)["revision"])
    )
    layer_id = layer["layer_id"]
    images = services.create_representation(
        project_id, layer_id, {"name": "Images", "kind": "image", "active": True},
        ctx("images", services.projections.get_layer(layer_id).revision),
    )
    representation_id = images["representation_id"]
    initial = {"a.jpg": (1, 1), "b.jpg": (2, 1), "c.jpg": (1, 2), "d.jpg": (2, 2)}
    for name, (x, y) in initial.items():
        frame_id = deterministic_frame_id(project_id, x, y)
        series_id = deterministic_frame_series_id(representation_id, frame_id)
        services.create_artifact_series(
            project_id,
            {"series_id": str(series_id), "scope": "frame_representation", "name": name,
             "layer_id": layer_id, "representation_id": representation_id, "frame_id": str(frame_id)},
            ctx(f"series-{name}"),
        )
        services.add_managed_artifact_version(
            project_id, str(series_id),
            {"filename": name, "media_type": "application/octet-stream", "parameters": {"x": x, "y": y}},
            (f"content-of-{name}".encode(),),
            ctx(f"version-{name}", services.artifact_stream_revision(project_id, str(series_id))),
        )
    return services, owner, project_id, layer_id, representation_id


def _upload_stitching(services, owner, project_id, layer_id, records, key) -> str:
    series_id = stitching_series_id(layer_id, StitchingKind.INTRA_LAYER)
    try:
        services.create_artifact_series(
            project_id,
            {"series_id": str(series_id), "scope": "layer_attachment", "name": StitchingKind.INTRA_LAYER.title,
             "layer_id": layer_id},
            CommandContext(str(owner.id), key + ":series", None),
        )
    except Exception:  # noqa: BLE001 - the series is created once per layer
        pass
    created = services.add_managed_artifact_version(
        project_id, str(series_id),
        {"filename": key + ".bdt", "media_type": "application/octet-stream"},
        (_bdt_bytes(records),),
        CommandContext(str(owner.id), key, services.artifact_stream_revision(project_id, str(series_id))),
    )
    return str(created["id"])


def _apply(services, owner, project_id, layer_id, representation_id, version_id, key, *, dry=False):
    return services.apply_stitching_layout(
        project_id, layer_id, representation_id,
        {"stitching_version_id": version_id, "dry_run": dry},
        CommandContext(str(owner.id), key, None),
    )


def test_two_successive_different_layouts_report_moves_and_converge(relayout_setup) -> None:
    services, owner, project_id, layer_id, representation_id = relayout_setup

    layout1 = [("a.jpg", 2, 1), ("b.jpg", 1, 1), ("c.jpg", 2, 2), ("d.jpg", 1, 2)]
    layout2 = [("a.jpg", 1, 2), ("b.jpg", 2, 2), ("c.jpg", 2, 1), ("d.jpg", 1, 1)]

    v1 = _upload_stitching(services, owner, project_id, layer_id, layout1, "st1")
    report1 = _apply(services, owner, project_id, layer_id, representation_id, v1, "apply-1")
    assert report1["moved"] > 0 and not report1["blocking_conflicts"]
    want1 = {(x, y): name.rsplit(".", 1)[0].casefold() for name, x, y in layout1}
    assert _placed(services, project_id, layer_id, representation_id) == want1
    # the engine read path and the readable catalog must agree immediately.
    assert _catalog_placement(services, project_id, layer_id, representation_id) == want1

    v2 = _upload_stitching(services, owner, project_id, layer_id, layout2, "st2")
    report2 = _apply(services, owner, project_id, layer_id, representation_id, v2, "apply-2")
    assert report2["moved"] > 0 and not report2["blocking_conflicts"]
    want2 = {(x, y): name.rsplit(".", 1)[0].casefold() for name, x, y in layout2}
    assert _placed(services, project_id, layer_id, representation_id) == want2
    assert _catalog_placement(services, project_id, layer_id, representation_id) == want2

    # fixpoint: re-applying layout2 must report nothing to move.
    v2b = _upload_stitching(services, owner, project_id, layer_id, layout2, "st2b")
    report3 = _apply(services, owner, project_id, layer_id, representation_id, v2b, "apply-3")
    assert report3["moved"] == 0 and report3["unchanged"] == 4


def test_relayout_writes_in_a_single_commit(relayout_setup, monkeypatch) -> None:
    """The whole relayout must be one transaction so readers never see torn placement."""
    from kraken_manager.infrastructure.postgres import unit_of_work as pg_uow

    services, owner, project_id, layer_id, representation_id = relayout_setup
    v1 = _upload_stitching(
        services, owner, project_id, layer_id,
        [("a.jpg", 2, 1), ("b.jpg", 1, 1), ("c.jpg", 2, 2), ("d.jpg", 1, 2)], "atom-st",
    )

    commits: list[int] = []
    original = pg_uow.PostgresUnitOfWork.commit

    def counting_commit(self):  # noqa: ANN001
        commits.append(1)
        original(self)

    monkeypatch.setattr(pg_uow.PostgresUnitOfWork, "commit", counting_commit)
    report = _apply(services, owner, project_id, layer_id, representation_id, v1, "atom-apply")
    assert report["moved"] > 0
    assert len(commits) == 1, f"relayout must commit once, committed {len(commits)} times"


def test_a_failed_relayout_leaves_placement_unchanged(relayout_setup, monkeypatch) -> None:
    """A failure part-way through the writes must roll the relayout back completely."""
    from kraken_manager.application.bdt_layout import AddArtifactVersionHandler

    services, owner, project_id, layer_id, representation_id = relayout_setup
    before = _placed(services, project_id, layer_id, representation_id)
    v1 = _upload_stitching(
        services, owner, project_id, layer_id,
        [("a.jpg", 2, 1), ("b.jpg", 1, 1), ("c.jpg", 2, 2), ("d.jpg", 1, 2)], "fail-st",
    )

    calls = {"n": 0}
    original = AddArtifactVersionHandler.record

    def explode(self, uow, command, stored, **kwargs):  # noqa: ANN001
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("injected mid-relayout failure")
        return original(self, uow, command, stored, **kwargs)

    monkeypatch.setattr(AddArtifactVersionHandler, "record", explode)
    with pytest.raises(RuntimeError):
        _apply(services, owner, project_id, layer_id, representation_id, v1, "fail-apply")
    # The two committed writes must not survive: placement is byte-for-byte the same.
    assert _placed(services, project_id, layer_id, representation_id) == before
