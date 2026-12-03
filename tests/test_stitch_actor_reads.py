"""Original stitch request authors are selected without decoding physical histories."""

from dataclasses import replace
from datetime import UTC, datetime
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
import sqlalchemy as sa

from kraken_manager.domain.events import ActorSnapshot, EventEnvelope
from kraken_manager.domain.identity import Principal
from kraken_manager.infrastructure.filesystem.event_store import FilesystemEventStore
from kraken_manager.infrastructure.filesystem.unit_of_work import _StagedEventStore
from kraken_manager.infrastructure.postgres.event_store import PostgresEventStore, _event_values
from tests.test_scheduler_scoped_reads import _physical_snapshot


def event(project_id, job_id, principal, revision):
    payload = _physical_snapshot(project_id, revision, "requested")
    payload["model"]["stitch_renders"][0]["job_id"] = job_id
    return EventEnvelope.create(
        project_id=project_id,
        stream_id="multilayer:" + project_id,
        revision=revision,
        event_type="MultilayerModelChangedV1",
        payload=payload,
        actor=ActorSnapshot.from_principal(principal),
        recorded_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


@pytest.fixture(params=("filesystem", "sqlite", "postgres"))
def storage(request, tmp_path, monkeypatch):
    project_id = str(uuid4())
    if request.param == "filesystem":
        store = FilesystemEventStore(tmp_path, project_id)

        def append(value):
            store.append(value.stream_id, expected_revision=value.revision - 1, events=(value,))

        monkeypatch.setattr(store, "_decode", lambda *_: pytest.fail("Decoded full event"))
    else:
        if request.param == "postgres":
            url = os.environ.get("KRAKEN_TEST_POSTGRES_URL")
            if not url:
                pytest.skip("KRAKEN_TEST_POSTGRES_URL is not set")
            schema = "stitch_actor_" + uuid4().hex
            admin = sa.create_engine(url, connect_args={"connect_timeout": 5})
            with admin.begin() as connection:
                connection.execute(sa.schema.CreateSchema(schema))
            engine = sa.create_engine(url, connect_args={"options": f"-csearch_path={schema}", "connect_timeout": 5})

            def cleanup():
                engine.dispose()
                with admin.begin() as connection:
                    connection.execute(sa.schema.DropSchema(schema, cascade=True))
                admin.dispose()

            request.addfinalizer(cleanup)
        else:
            engine = sa.create_engine("sqlite://")
            request.addfinalizer(engine.dispose)
        store = PostgresEventStore(engine, create_schema_for_tests=True)
        position = 0

        def append(value):
            nonlocal position
            position += 1
            with engine.begin() as connection:
                connection.execute(sa.insert(store.events), _event_values(value) | {"position": position})

        import kraken_manager.infrastructure.postgres.event_store as module

        monkeypatch.setattr(module, "_event_from_row", lambda *_: pytest.fail("Decoded full event"))
    return SimpleNamespace(store=store, append=append, project_id=project_id, backend=request.param)


def test_actor_is_first_exact_matching_revision_not_latest_or_timestamp(storage):
    project_id, job_id, other_job = storage.project_id, str(uuid4()), str(uuid4())
    author = Principal.local(subject="original", display_name="Original name")
    other = Principal.local(subject="other", display_name="Another actor")
    values = [
        event(project_id, other_job, author, 1),
        event(project_id, job_id, other, 2),
        event(project_id, job_id, author, 3),
        event(project_id, job_id, replace(author, display_name="Later name"), 4),
    ]
    # SQL rows are deliberately inserted out of revision order, with identical times.
    for value in values if storage.backend == "filesystem" else reversed(values):
        storage.append(value)
    assert storage.store.stitch_request_actor(project_id, job_id, str(author.id)) == values[2].actor
    assert storage.store.stitch_request_actor(project_id, job_id, str(other.id)) == values[1].actor
    assert storage.store.stitch_request_actor(project_id, str(uuid4()), str(author.id)) is None
    assert storage.store.stitch_request_actor(project_id, job_id, str(uuid4())) is None
    assert storage.store.stitch_request_actor(str(uuid4()), job_id, str(author.id)) is None


@pytest.mark.parametrize("persisted_match", (False, True))
def test_staged_actor_lookup_keeps_persisted_precedence_and_rollback(tmp_path, persisted_match):
    project_id, job_id = str(uuid4()), str(uuid4())
    author = Principal.local(subject="author", display_name="Persisted name")
    other = Principal.local(subject="other", display_name="Other")
    backing = FilesystemEventStore(tmp_path, project_id)
    first = event(project_id, job_id, author if persisted_match else other, 1)
    backing.append(first.stream_id, expected_revision=0, events=(first,))
    staged = _StagedEventStore(backing)
    second = event(project_id, job_id, replace(author, display_name="Pending name"), 2)
    third = event(project_id, job_id, replace(author, display_name="Later pending name"), 3)
    staged.append(first.stream_id, expected_revision=1, events=(second, third))
    assert staged.stitch_request_actor(project_id, job_id, str(author.id)) == (
        first.actor if persisted_match else second.actor
    )
    assert staged.stitch_request_actor(str(uuid4()), job_id, str(author.id)) is None
    staged.rollback()
    assert staged.stitch_request_actor(project_id, job_id, str(author.id)) == (first.actor if persisted_match else None)


@pytest.mark.parametrize("storage", ("sqlite", "postgres"), indirect=True)
def test_sql_actor_lookup_sees_current_transaction_and_discards_rollback(storage):
    author = Principal.local(subject="actor", display_name="Transaction actor")
    job_id = str(uuid4())
    value = event(storage.project_id, job_id, author, 1)
    with storage.store.engine.connect() as connection:
        transaction = connection.begin()
        connection.execute(sa.insert(storage.store.events), _event_values(value) | {"position": 1})
        transactional = PostgresEventStore(storage.store.engine, connection=connection)
        assert transactional.stitch_request_actor(storage.project_id, job_id, str(author.id)) == value.actor
        if storage.backend == "postgres":
            assert storage.store.stitch_request_actor(storage.project_id, job_id, str(author.id)) is None
        transaction.rollback()
    assert storage.store.stitch_request_actor(storage.project_id, job_id, str(author.id)) is None
