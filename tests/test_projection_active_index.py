"""Regression: parent/active-version lookups must use the index, not a seq scan.

``projections_current`` is keyed ``(kind, entity_id)``; every active-version
lookup queries ``(kind, parent_id)``.  The index for that used to be partial
(``WHERE active``), which made two of the three query shapes fall back to a
sequential scan of the whole (growing) table:

* ``column.active.is_(True)`` reads render ``active IS true``, which PostgreSQL
  could not prove is implied by the bare ``active`` index predicate.
* the previous-version deactivation, ``UPDATE ... WHERE kind = ? AND parent_id = ?``
  (no ``active`` predicate), can never use a partial index.

Both seq scans made image preparation grow super-linearly with the number of
stored frames.  A plain ``(kind, parent_id)`` index makes all shapes index
scans.  These tests pin the plan, not just the index definition.
"""
from __future__ import annotations

import os
import uuid

import pytest
import sqlalchemy as sa
from sqlalchemy import event


@pytest.fixture
def migrated_engine():
    url = os.environ.get("KRAKEN_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("KRAKEN_TEST_POSTGRES_URL is not configured")
    from alembic import command
    from alembic.config import Config

    base = sa.create_engine(url)
    schema = "idx_test_" + uuid.uuid4().hex
    with base.begin() as connection:
        connection.execute(sa.text(f'CREATE SCHEMA "{schema}"'))
    scoped = sa.engine.make_url(url).update_query_dict({"options": f"-csearch_path={schema}"})
    previous = os.environ.get("KRAKEN_DATABASE_URL")
    os.environ["KRAKEN_DATABASE_URL"] = scoped.render_as_string(hide_password=False)
    engine = sa.create_engine(scoped)
    try:
        command.upgrade(Config("alembic.ini", attributes={"configure_logger": False}), "head")
        yield engine
    finally:
        engine.dispose()
        with base.begin() as connection:
            connection.execute(sa.text(f'DROP SCHEMA "{schema}" CASCADE'))
        base.dispose()
        if previous is None:
            os.environ.pop("KRAKEN_DATABASE_URL", None)
        else:
            os.environ["KRAKEN_DATABASE_URL"] = previous


def _seed_versions(engine, count: int) -> list[str]:
    """Insert ``count`` active artifact_version rows across many series."""
    parents = [str(uuid.uuid5(uuid.NAMESPACE_OID, f"series-{n}")) for n in range(count)]
    with engine.begin() as connection:
        connection.execute(
            sa.text(
                "INSERT INTO projections_current (kind, entity_id, project_id, parent_id, "
                "revision, active, archived, sort_order, payload, updated_at) VALUES "
                "('artifact_version', :entity_id, :project_id, :parent_id, 1, true, false, 0, "
                "'{}'::json, now())"
            ),
            [
                {
                    "entity_id": str(uuid.uuid5(uuid.NAMESPACE_OID, f"version-{index}")),
                    "project_id": str(uuid.uuid5(uuid.NAMESPACE_OID, "project")),
                    "parent_id": parent,
                }
                for index, parent in enumerate(parents)
            ],
        )
        connection.execute(sa.text("ANALYZE projections_current"))
    return parents


def _plan(connection, statement: str, parameters: dict | None = None) -> str:
    rows = connection.exec_driver_sql(f"EXPLAIN {statement}", parameters or {}).fetchall()
    return "\n".join(row[0] for row in rows)


def _assert_index_scan(plan: str, statement: str) -> None:
    assert "Seq Scan" not in plan, f"planner chose a sequential scan:\n{plan}\nSQL: {statement}"
    assert "Index Scan" in plan, f"planner did not use an index:\n{plan}\nSQL: {statement}"


def test_get_active_version_uses_index_scan(migrated_engine) -> None:
    from kraken_manager.infrastructure.postgres.projection_store import PostgresProjectionStore

    parents = _seed_versions(migrated_engine, 2000)
    store = PostgresProjectionStore(migrated_engine)
    captured: list[tuple[str, dict]] = []

    @event.listens_for(migrated_engine, "before_cursor_execute")
    def _capture(connection, cursor, statement, parameters, context, executemany):  # noqa: ANN001
        if "projections_current" in statement and "parent_id" in statement:
            captured.append((statement, parameters))

    try:
        with migrated_engine.connect() as connection:
            store.connection = connection
            store.get_active_artifact_version(parents[0])
    except Exception:
        pass  # seeded payloads are minimal; we only need the emitted SQL captured above
    finally:
        event.remove(migrated_engine, "before_cursor_execute", _capture)

    assert captured, "get_active_artifact_version did not query projections_current"
    statement, parameters = captured[-1]
    with migrated_engine.connect() as connection:
        _assert_index_scan(_plan(connection, statement, parameters), statement)


def test_previous_version_deactivation_uses_index_scan(migrated_engine) -> None:
    _seed_versions(migrated_engine, 2000)
    statement = (
        "UPDATE projections_current SET active = false "
        "WHERE kind = 'artifact_version' AND parent_id = "
        "CAST('00000000-0000-0000-0000-000000000000' AS uuid)"
    )
    with migrated_engine.connect() as connection:
        # EXPLAIN (without ANALYZE) only plans, it does not modify rows.
        _assert_index_scan(_plan(connection, statement), statement)
