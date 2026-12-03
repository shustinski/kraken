"""Quality lookups select current heads before filtering, including staged writes."""

from dataclasses import replace
from datetime import UTC, datetime
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
import sqlalchemy as sa

from kraken_manager.application.errors import NotFoundError
from kraken_manager.domain.planning import WorkScope
from kraken_manager.application.quality import QualityService
from kraken_manager.domain.common import DomainValidationError
from kraken_manager.domain.events import ActorSnapshot, EventEnvelope
from kraken_manager.domain.identity import Principal
from kraken_manager.domain.quality import QualityIssue, QualityReview
from kraken_manager.infrastructure.filesystem.event_store import FilesystemEventStore
from kraken_manager.infrastructure.filesystem.unit_of_work import _StagedEventStore
from kraken_manager.infrastructure.postgres.event_store import PostgresEventStore, _event_values
from kraken_manager.infrastructure.quality_events import list_quality_issues, quality_history


@pytest.fixture(params=("filesystem", "sqlite", "postgres"))
def store(request, tmp_path):
    project_id = str(uuid4())
    principal = Principal.local(subject="quality-reader", display_name="Reader")
    decoded = []
    if request.param == "filesystem":
        events = FilesystemEventStore(tmp_path, project_id)
        original = events._decode
        events._decode = lambda event: (decoded.append(event.stream_id), original(event))[1]

        def append(event):
            events.append(event.stream_id, expected_revision=event.revision - 1, events=(event,))
    else:
        if request.param == "postgres":
            url = os.environ.get("KRAKEN_TEST_POSTGRES_URL")
            if not url:
                pytest.skip("KRAKEN_TEST_POSTGRES_URL is not set")
            schema = "quality_reads_" + uuid4().hex
            admin = sa.create_engine(url, connect_args={"connect_timeout": 5})
            with admin.begin() as connection:
                connection.execute(sa.schema.CreateSchema(schema))
            engine = sa.create_engine(url, connect_args={"options": f"-csearch_path={schema}", "connect_timeout": 5})

            def drop_schema():
                engine.dispose()
                with admin.begin() as connection:
                    connection.execute(sa.schema.DropSchema(schema, cascade=True))
                admin.dispose()

            request.addfinalizer(drop_schema)
        else:
            engine = sa.create_engine("sqlite://")
            request.addfinalizer(engine.dispose)
        events = PostgresEventStore(engine, create_schema_for_tests=True)
        position = 0

        def append(event):
            nonlocal position
            position += 1
            with events._scope(write=True) as connection:
                connection.execute(sa.insert(events.events), _event_values(event) | {"position": position})

        # Count decoded envelopes: a scoped read must not materialize unrelated heads.
        import kraken_manager.infrastructure.postgres.event_store as module

        patch = pytest.MonkeyPatch()
        original = module._event_from_row

        def decode(row):
            decoded.append(row["stream_id"])
            # SQLite drops timezone information; production PostgreSQL preserves it.
            timestamp = row["recorded_at"]
            return original(
                dict(row) | {"recorded_at": timestamp if timestamp.tzinfo else timestamp.replace(tzinfo=UTC)}
            )

        patch.setattr(module, "_event_from_row", decode)
        request.addfinalizer(patch.undo)

    def issue(**changes):
        now = datetime.now(UTC)
        return replace(
            QualityIssue(
                id=str(uuid4()),
                project_id=project_id,
                title="Defect",
                description="Needs repair",
                severity="major",
                scope=WorkScope(layer_ids=(str(uuid4()),), frame_ids=(str(uuid4()),)),
                source_version_ids=(str(uuid4()),),
                created_by=str(principal.id),
                created_at=now,
                updated_at=now,
            ),
            **changes,
        )

    def envelope(value):
        return EventEnvelope.create(
            stream_id=QualityService.stream_id(value.id),
            project_id=project_id,
            revision=value.revision + 1,
            event_type="quality.create" if value.revision == 0 else "quality.assign",
            payload={"issue": value.to_dict()},
            actor=ActorSnapshot.from_principal(principal),
        )

    return SimpleNamespace(
        events=events, append=append, issue=issue, envelope=envelope, project_id=project_id, decoded=decoded
    )


@pytest.mark.parametrize("field", ("frame_id", "artifact_version_id"))
def test_scoped_lookup_decodes_only_current_matching_heads(store, field):
    issue = store.issue()
    latest = replace(issue, revision=1)
    for value in (issue, latest, *(store.issue() for _ in range(20))):
        store.append(store.envelope(value))
    reference = issue.scope.frame_ids[0] if field == "frame_id" else issue.source_version_ids[0]
    assert list_quality_issues(store.events, store.project_id, **{field: reference}) == (latest,)
    assert store.decoded == [QualityService.stream_id(issue.id)]


@pytest.mark.parametrize("field", ("frame_id", "artifact_version_id"))
def test_removed_reference_does_not_resurrect_an_old_revision(store, field):
    issue = store.issue()
    reference = issue.scope.frame_ids[0] if field == "frame_id" else issue.source_version_ids[0]
    current = replace(
        issue,
        revision=1,
        scope=WorkScope(layer_ids=(str(uuid4()),), frame_ids=(str(uuid4()),)),
        source_version_ids=(str(uuid4()),),
    )
    for value in (issue, current):
        store.append(store.envelope(value))
    assert list_quality_issues(store.events, store.project_id, **{field: reference}) == ()
    assert store.decoded == []


def test_lookup_matches_corrections_and_review_evidence_but_not_notes(store):
    issue = store.issue(correction_version_ids=(str(uuid4()),))
    evidence, note_only = str(uuid4()), str(uuid4())
    issue = replace(
        issue,
        reviews=(
            QualityReview(
                action="recheck",
                actor_id=issue.created_by,
                at=issue.updated_at,
                note=note_only,
                evidence_version_ids=(evidence,),
                passed=True,
            ),
        ),
    )
    store.append(store.envelope(issue))
    for version in (*issue.source_version_ids, *issue.correction_version_ids, evidence):
        assert list_quality_issues(
            store.events, store.project_id, artifact_version_id=version, frame_id=issue.scope.frame_ids[0]
        ) == (issue,)
        assert (
            list_quality_issues(store.events, store.project_id, artifact_version_id=version, frame_id=str(uuid4()))
            == ()
        )
    assert list_quality_issues(store.events, store.project_id, artifact_version_id=note_only) == ()
    assert list_quality_issues(store.events, str(uuid4())) == ()


def test_unfiltered_lookup_returns_only_current_heads(store):
    issue = store.issue()
    current = replace(issue, revision=1)
    for value in (issue, current):
        store.append(store.envelope(value))
    assert list_quality_issues(store.events, store.project_id) == (current,)
    assert store.decoded == [QualityService.stream_id(issue.id)]


@pytest.mark.parametrize("field", ("frame_id", "artifact_version_id"))
def test_invalid_lookup_identifier_is_rejected_before_reading(store, field):
    with pytest.raises(DomainValidationError):
        list_quality_issues(store.events, store.project_id, **{field: "invalid"})
    assert store.decoded == []


@pytest.mark.parametrize("store", ("filesystem",), indirect=True)
def test_pending_head_can_add_or_remove_lookup_reference(store):
    issue = store.issue()
    store.append(store.envelope(issue))
    staged = _StagedEventStore(store.events)
    current = replace(issue, revision=1, scope=WorkScope(layer_ids=(str(uuid4()),), frame_ids=(str(uuid4()),)))
    staged.append(QualityService.stream_id(issue.id), expected_revision=1, events=(store.envelope(current),))
    assert list_quality_issues(staged, store.project_id, frame_id=issue.scope.frame_ids[0]) == ()
    assert list_quality_issues(staged, store.project_id, frame_id=current.scope.frame_ids[0]) == (current,)


@pytest.mark.parametrize("store", ("postgres",), indirect=True)
def test_sql_transaction_reads_pending_head_and_rollback_restores_reference(store):
    issue = store.issue()
    store.append(store.envelope(issue))
    current = replace(issue, revision=1, source_version_ids=(str(uuid4()),))
    with store.events.engine.connect() as connection:
        transaction = connection.begin()
        store.events.connection = connection
        try:
            store.append(store.envelope(current))
            assert (
                list_quality_issues(store.events, store.project_id, artifact_version_id=issue.source_version_ids[0])
                == ()
            )
            assert list_quality_issues(
                store.events, store.project_id, artifact_version_id=current.source_version_ids[0]
            ) == (current,)
        finally:
            transaction.rollback()
            store.events.connection = None
    assert list_quality_issues(store.events, store.project_id, artifact_version_id=issue.source_version_ids[0]) == (
        issue,
    )


def test_history_reads_stream_once_and_validates_ownership(store):
    issue = store.issue()
    store.append(store.envelope(issue))
    calls = []

    def load(stream_id):
        calls.append(stream_id)
        return store.events.load_stream(stream_id)

    proxy = SimpleNamespace(load_stream=load)
    history = quality_history(proxy, store.project_id, issue.id)
    assert len(calls) == 1
    assert history[0]["issue"]["id"] == issue.id
    with pytest.raises(NotFoundError):
        quality_history(proxy, str(uuid4()), issue.id)
    with pytest.raises(NotFoundError):
        quality_history(proxy, store.project_id, str(uuid4()))


def test_history_rejects_revision_mismatch(store):
    issue = store.issue(revision=3)
    event = replace(store.envelope(issue), revision=1)
    store.append(event)
    with pytest.raises(DomainValidationError, match="identity/revision"):
        quality_history(store.events, store.project_id, issue.id)
