"""The matrix viewport reports which datasets (выборки) contain each frame.

Cells get a ``datasets`` list resolved from ``dataset_member`` joined against the
dataset-role artifact versions: one entry per выборка (the newest version of the
dataset's artifact series), sorted by ``created_at`` descending.  Frames without
membership omit the key entirely.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import sqlalchemy as sa

from kraken_manager.domain.artifacts import ArtifactScope
from kraken_manager.domain.project import LayerType
from kraken_server.dataset_members import dataset_member_table

from test_server_workspace_inputs_parts.server_layer import _server_layer


def _service(tmp_path: Path):
    """A server projection over materialized frames plus an empty membership catalog."""
    server, local, session, project, layer, _binding, source, context = _server_layer(tmp_path)
    server.materialize_representation_inputs(str(project.id), str(layer.id), str(source.id), context)
    engine = sa.create_engine("sqlite://")
    table = dataset_member_table(sa.MetaData())
    table.create(engine)
    server.engine = engine
    return server, local, session, project, layer, source, engine, table


def _publish(local, monkeypatch, session, project, layer, tmp_path, key: str, created_at: datetime,
             series=None, parent=None):
    """One dataset publication: its own artifact series (the выборка pipeline block) + a version."""
    if series is None:
        series = local.create_artifact_series(
            principal=session.principal,
            project_id=project.id,
            layer_id=layer.id,
            scope=ArtifactScope.LAYER_ATTACHMENT,
            name=f"{key}.zip",
            idempotency_key=f"{key}-series",
        )
    blob = tmp_path / f"{key}.zip"
    blob.write_bytes(b"PK\x03\x04 dataset archive")
    monkeypatch.setattr(local.clock, "now", lambda: created_at)
    version = local.add_managed_artifact_version(
        principal=session.principal,
        project_id=project.id,
        series_id=series.id,
        source=blob,
        parent_version_id=None if parent is None else parent.id,
        idempotency_key=f"{key}-version",
    )
    return series, version


def _record(table, engine, version_id, frame_ids) -> None:
    with engine.begin() as connection:
        connection.execute(
            sa.insert(table),
            [
                {
                    "dataset_artifact_version_id": str(version_id),
                    "frame_id": frame_id,
                    "created_at": datetime.now(UTC),
                }
                for frame_id in frame_ids
            ],
        )


def _cells(server, project, layer, source) -> dict[tuple[int, int], dict]:
    viewport = server.matrix_viewport(
        str(project.id),
        layer_id=str(layer.id),
        representation_ids=(str(source.id),),
        x1=1,
        y1=1,
        x2=2,
        y2=2,
        lod=0,
        include_missing=False,
    )
    return {(cell["x"], cell["y"]): cell for cell in viewport["cells"]}


def _label(stamp: datetime) -> str:
    return f"Выборка от {stamp.astimezone().strftime('%d.%m.%Y')}"


def test_frame_in_two_datasets_reports_both_newest_first(tmp_path: Path, monkeypatch) -> None:
    server, local, session, project, layer, source, engine, table = _service(tmp_path)
    frame_a = _cells(server, project, layer, source)[(1, 1)]["frame_id"]
    frame_b = _cells(server, project, layer, source)[(1, 2)]["frame_id"]
    older, newer = datetime(2026, 12, 10, 12, 0, tzinfo=UTC), datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
    _series_old, version_old = _publish(local, monkeypatch, session, project, layer, tmp_path, "dataset-old", older)
    _series_new, version_new = _publish(local, monkeypatch, session, project, layer, tmp_path, "dataset-new", newer)
    _record(table, engine, version_old.id, [frame_a, frame_b])
    _record(table, engine, version_new.id, [frame_a])

    cells = _cells(server, project, layer, source)
    datasets = cells[(1, 1)]["datasets"]
    assert [entry["id"] for entry in datasets] == [str(version_new.id), str(version_old.id)]
    assert datasets[0]["label"] == _label(newer)
    assert datasets[0]["created_at"] == newer.isoformat()
    assert datasets[1]["label"] == _label(older)
    assert [entry["id"] for entry in cells[(1, 2)]["datasets"]] == [str(version_old.id)]


def test_two_versions_of_one_dataset_report_only_the_newest(tmp_path: Path, monkeypatch) -> None:
    server, local, session, project, layer, source, engine, table = _service(tmp_path)
    frame_a = _cells(server, project, layer, source)[(1, 1)]["frame_id"]
    first, second = datetime(2026, 12, 10, 12, 0, tzinfo=UTC), datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    series, version_first = _publish(local, monkeypatch, session, project, layer, tmp_path, "edit-first", first)
    _ignored, version_second = _publish(
        local, monkeypatch, session, project, layer, tmp_path, "edit-second", second,
        series=series, parent=version_first,
    )
    # The same frame is recorded in both versions of the same выборка.
    _record(table, engine, version_first.id, [frame_a])
    _record(table, engine, version_second.id, [frame_a])

    datasets = _cells(server, project, layer, source)[(1, 1)]["datasets"]
    assert [entry["id"] for entry in datasets] == [str(version_second.id)]
    assert datasets[0]["created_at"] == second.isoformat()


def test_newest_version_wins_by_created_at_not_by_record_order(tmp_path: Path, monkeypatch) -> None:
    server, local, session, project, layer, source, engine, table = _service(tmp_path)
    frame_a = _cells(server, project, layer, source)[(1, 1)]["frame_id"]
    newer, older = datetime(2026, 12, 20, 12, 0, tzinfo=UTC), datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
    series, version_newer = _publish(local, monkeypatch, session, project, layer, tmp_path, "lead-newer", newer)
    _ignored, version_older = _publish(
        local, monkeypatch, session, project, layer, tmp_path, "lag-older", older,
        series=series, parent=version_newer,
    )
    # The older version is published after the newer one; the newest stamp still wins.
    _record(table, engine, version_older.id, [frame_a])
    _record(table, engine, version_newer.id, [frame_a])

    datasets = _cells(server, project, layer, source)[(1, 1)]["datasets"]
    assert [entry["id"] for entry in datasets] == [str(version_newer.id)]


def test_frame_dropped_by_a_later_version_stops_reporting_the_dataset(tmp_path: Path, monkeypatch) -> None:
    """The newest version of the выборка defines its composition, not old membership rows."""
    server, local, session, project, layer, source, engine, table = _service(tmp_path)
    cells = _cells(server, project, layer, source)
    frame_a, frame_b = cells[(1, 1)]["frame_id"], cells[(1, 2)]["frame_id"]
    first, second = datetime(2026, 12, 10, 12, 0, tzinfo=UTC), datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    series, version_first = _publish(local, monkeypatch, session, project, layer, tmp_path, "edit-base", first)
    _ignored, version_second = _publish(
        local, monkeypatch, session, project, layer, tmp_path, "edit-drops-frame", second,
        series=series, parent=version_first,
    )
    # The edit re-publishes the выборка without frame_b: only frame_a stays a member
    # of the newest version, and frame_b's row points at a superseded version.
    _record(table, engine, version_first.id, [frame_a, frame_b])
    _record(table, engine, version_second.id, [frame_a])

    cells = _cells(server, project, layer, source)
    assert [entry["id"] for entry in cells[(1, 1)]["datasets"]] == [str(version_second.id)]
    assert "datasets" not in cells[(1, 2)]


def test_frame_without_membership_has_no_datasets_key(tmp_path: Path, monkeypatch) -> None:
    server, local, session, project, layer, source, engine, table = _service(tmp_path)
    frame_a = _cells(server, project, layer, source)[(1, 1)]["frame_id"]
    stamp = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
    _series, version = _publish(local, monkeypatch, session, project, layer, tmp_path, "one-dataset", stamp)
    _record(table, engine, version.id, [frame_a])

    cells = _cells(server, project, layer, source)
    assert "datasets" in cells[(1, 1)]
    assert "datasets" not in cells[(1, 2)]


def test_membership_rows_point_at_nothing_are_ignored(tmp_path: Path, monkeypatch) -> None:
    server, local, session, project, layer, source, engine, table = _service(tmp_path)
    frame_a = _cells(server, project, layer, source)[(1, 1)]["frame_id"]
    stamp = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
    _series, version = _publish(local, monkeypatch, session, project, layer, tmp_path, "kept-dataset", stamp)
    _record(table, engine, version.id, [frame_a])
    _record(table, engine, str(uuid4()), [frame_a])  # dangling membership row

    datasets = _cells(server, project, layer, source)[(1, 1)]["datasets"]
    assert [entry["id"] for entry in datasets] == [str(version.id)]


def test_membership_of_another_layers_dataset_is_not_reported(tmp_path: Path, monkeypatch) -> None:
    server, local, session, project, layer, source, engine, table = _service(tmp_path)
    other_layer = local.create_layer(
        principal=session.principal, project=local.get_project(project.id), name="Coating",
        layer_type=LayerType.CONTACT, order=2, idempotency_key="other-layer",
    )
    frame_a = _cells(server, project, layer, source)[(1, 1)]["frame_id"]
    stamp = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
    _series, version = _publish(
        local, monkeypatch, session, project, other_layer, tmp_path, "other-layer-dataset", stamp,
    )
    _record(table, engine, version.id, [frame_a])

    assert "datasets" not in _cells(server, project, layer, source)[(1, 1)]


def test_membership_is_resolved_with_a_single_bounded_query(tmp_path: Path, monkeypatch) -> None:
    """The hot path must batch the membership lookup for the whole viewport frame set."""
    server, local, session, project, layer, source, engine, table = _service(tmp_path)
    frame_a = _cells(server, project, layer, source)[(1, 1)]["frame_id"]
    frame_b = _cells(server, project, layer, source)[(1, 2)]["frame_id"]
    stamp = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
    _series, version = _publish(local, monkeypatch, session, project, layer, tmp_path, "batched-dataset", stamp)
    _record(table, engine, version.id, [frame_a, frame_b])

    main_thread = threading.get_ident()
    statements: list[str] = []

    def _observe(connection, cursor, statement, *rest) -> None:
        # Background tile rebuilds run matrix_viewport on their own threads (each with
        # a fresh SQLite connection); only the responding viewport render is under test.
        if threading.get_ident() == main_thread:
            statements.append(statement)

    sa.event.listen(engine, "before_cursor_execute", _observe)
    try:
        cells = _cells(server, project, layer, source)
    finally:
        sa.event.remove(engine, "before_cursor_execute", _observe)

    member_reads = [statement for statement in statements if "dataset_member" in statement]
    assert len(member_reads) == 1
    for coordinate in ((1, 1), (1, 2)):
        assert [entry["id"] for entry in cells[coordinate]["datasets"]] == [str(version.id)]
