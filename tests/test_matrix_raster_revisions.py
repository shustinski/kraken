"""Raster manifest generations follow committed changes to their projection scope."""

from datetime import UTC, datetime
from uuid import uuid4

pytest_plugins = ["tests.test_admin_project_workflows"]


def test_raster_revision_is_transactional_and_scoped(database):
    server, _, _, _ = database
    store = server.projections
    table = store.current
    project, other_project, first, second = (str(uuid4()) for _ in range(4))

    def row(pid, layer):
        return {
            "kind": "artifact_version",
            "entity_id": str(uuid4()),
            "project_id": pid,
            "layer_id": layer,
            "revision": 1,
            "payload": {},
            "updated_at": datetime.now(UTC),
        }

    a, b = row(project, first), row(project, first)
    assert store.matrix_raster_revision(project, first) == ()
    with server.engine.begin() as conn:
        conn.execute(table.insert().values([a, b]))
    initial = store.matrix_raster_revision(project, first)
    assert len(initial) == 1 and initial[0][1] == 1
    assert store.matrix_raster_revision(project, second) == ()
    with server.engine.begin() as conn:
        conn.execute(table.insert().values(row(other_project, first)))
    assert store.matrix_raster_revision(project, first) == initial
    with server.engine.connect() as conn:
        conn.execute(table.delete().where(table.c.entity_id == a["entity_id"]))
        conn.rollback()
    assert store.matrix_raster_revision(project, first) == initial
    with server.engine.begin() as conn:
        conn.execute(table.update().where(table.c.entity_id == a["entity_id"]).values(layer_id=second))
    assert store.matrix_raster_revision(project, first)[0][1] == 2
    assert store.matrix_raster_revision(project, second)[0][1] == 1
    with server.engine.begin() as conn:
        conn.execute(table.delete().where(table.c.entity_id == a["entity_id"]))
    assert store.matrix_raster_revision(project, second)[0][1] == 2
    with server.engine.begin() as conn:
        conn.execute(table.insert().values(row(project, None) | {"kind": "project", "entity_id": project}))
    assert len(store.matrix_raster_revision(project, first)) == 2
