"""SQLAlchemy 2-style PostgreSQL event store with outbox and idempotency."""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, Iterator
from uuid import uuid4

from kraken_manager.application.errors import ConcurrencyError
from kraken_manager.domain.common import PerformerId, PrincipalId, ProjectId
from kraken_manager.domain.events import ActorSnapshot, EventEnvelope, ProgramSnapshot
from kraken_manager.domain.identity import PrincipalProvider


class PostgresRevisionConflict(ConcurrencyError):
    pass


_DIRECTORY_PROJECT_ID = "00000000-0000-0000-0000-000000000000"


def enqueue_notice(
    connection: Any, project_id: str, event_type: str, entity_kind: str, entity_id: str
) -> None:
    """Add a wake for a write that does not have a domain event."""
    sa, _ = _sqlalchemy()
    # The lightweight SQLite server used by local tests has no WebSocket
    # publisher or transactional outbox. Keep that existing mode usable.
    if (
        getattr(getattr(connection, "dialect", None), "name", None) == "sqlite"
        and not sa.inspect(connection).has_table("transactional_outbox")
    ):
        return
    statement = sa.text("""
        INSERT INTO transactional_outbox
            (event_id, project_id, event_type, payload, created_at)
        VALUES (:event_id, :project_id, :event_type, :payload, :created_at)
    """).bindparams(sa.bindparam("payload", type_=sa.JSON))
    connection.execute(statement, {
        "event_id": str(uuid4()), "project_id": str(project_id), "event_type": event_type,
        "payload": {"entity_kind": entity_kind, "entity_id": str(entity_id)},
        "created_at": datetime.now(UTC),
    })


def enqueue_directory_notice(connection: Any, entity_kind: str, entity_id: str) -> None:
    enqueue_notice(connection, _DIRECTORY_PROJECT_ID, f"directory.{entity_kind}_changed", entity_kind, entity_id)


def _sqlalchemy() -> Any:
    try:
        import sqlalchemy as sa
        from sqlalchemy.dialects.postgresql import insert as pg_insert
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("Install Kraken with the 'postgres' extra") from exc
    return sa, pg_insert


def _tables() -> tuple[Any, Any, Any, Any, Any]:
    sa, _ = _sqlalchemy()
    metadata = sa.MetaData()
    streams = sa.Table(
        "event_streams",
        metadata,
        sa.Column("stream_id", sa.Text, primary_key=True),
        sa.Column("project_id", sa.Uuid(as_uuid=False), nullable=False, index=True),
        sa.Column("revision", sa.BigInteger, nullable=False, server_default="0"),
    )
    events = sa.Table(
        "domain_events",
        metadata,
        sa.Column("position", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("event_id", sa.Uuid(as_uuid=False), nullable=False, unique=True),
        sa.Column("stream_id", sa.Text, nullable=False),
        sa.Column("project_id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("revision", sa.BigInteger, nullable=False),
        sa.Column("event_type", sa.Text, nullable=False),
        sa.Column("schema_version", sa.Integer, nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("effective_at", sa.DateTime(timezone=True)),
        sa.Column("actor", sa.JSON, nullable=False),
        sa.Column("performer_id", sa.Uuid(as_uuid=False)),
        sa.Column("program", sa.JSON),
        sa.Column("correlation_id", sa.Uuid(as_uuid=False)),
        sa.Column("causation_id", sa.Uuid(as_uuid=False)),
        sa.Column("idempotency_key", sa.Text),
        sa.Column("payload", sa.JSON, nullable=False),
        sa.UniqueConstraint("stream_id", "revision", name="uq_domain_events_stream_revision"),
    )
    sa.Index("ix_domain_events_project_time", events.c.project_id, events.c.recorded_at)
    sa.Index("ix_domain_events_project_type_time", events.c.project_id, events.c.event_type, events.c.recorded_at)
    sa.Index("ix_domain_events_project_idempotency", events.c.project_id, events.c.idempotency_key)
    command_keys = sa.Table(
        "command_idempotency",
        metadata,
        sa.Column("project_id", sa.Uuid(as_uuid=False), primary_key=True),
        sa.Column("idempotency_key", sa.Text, primary_key=True),
        sa.Column("event_ids", sa.JSON, nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
    )
    outbox = sa.Table(
        "transactional_outbox",
        metadata,
        sa.Column("outbox_id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("event_id", sa.Uuid(as_uuid=False), nullable=False, unique=True),
        sa.Column("project_id", sa.Uuid(as_uuid=False), nullable=False),
        sa.Column("event_type", sa.Text, nullable=False),
        sa.Column("payload", sa.JSON, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("published_at", sa.DateTime(timezone=True)),
    )
    return metadata, streams, events, command_keys, outbox


@functools.cache
def _shared_tables() -> Any:
    """Table objects are immutable; build them once per process, not per unit of work."""
    return _tables()


def _actor_dict(actor: ActorSnapshot) -> dict[str, Any]:
    return {
        "principal_id": str(actor.principal_id),
        "provider": actor.provider.value,
        "subject": actor.subject,
        "display_name": actor.display_name,
    }


def _program_dict(program: ProgramSnapshot | None) -> dict[str, Any] | None:
    return None if program is None else {"name": program.name, "version": program.version}


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def _event_values(event: EventEnvelope) -> dict[str, Any]:
    return {
        "event_id": event.event_id,
        "stream_id": event.stream_id,
        "project_id": str(event.project_id),
        "revision": event.revision,
        "event_type": event.event_type,
        "schema_version": event.schema_version,
        "recorded_at": event.recorded_at,
        "effective_at": event.effective_at,
        "actor": _actor_dict(event.actor),
        "performer_id": None if event.performer_id is None else str(event.performer_id),
        "program": _program_dict(event.program),
        "correlation_id": event.correlation_id,
        "causation_id": event.causation_id,
        "idempotency_key": event.idempotency_key,
        "payload": _plain(event.payload),
    }


def _event_from_row(row: Mapping[str, Any]) -> EventEnvelope:
    actor = row["actor"]
    program = row.get("program")
    return EventEnvelope(
        event_id=str(row["event_id"]),
        stream_id=str(row["stream_id"]),
        project_id=ProjectId(str(row["project_id"])),
        revision=int(row["revision"]),
        event_type=str(row["event_type"]),
        payload=dict(row["payload"]),
        schema_version=int(row["schema_version"]),
        recorded_at=row["recorded_at"],
        effective_at=row.get("effective_at"),
        actor=ActorSnapshot(
            principal_id=PrincipalId(str(actor["principal_id"])),
            provider=PrincipalProvider(str(actor["provider"])),
            subject=str(actor["subject"]),
            display_name=str(actor["display_name"]),
        ),
        performer_id=None if row.get("performer_id") is None else PerformerId(str(row["performer_id"])),
        program=None
        if program is None
        else ProgramSnapshot(name=str(program["name"]), version=program.get("version")),
        correlation_id=None if row.get("correlation_id") is None else str(row["correlation_id"]),
        causation_id=None if row.get("causation_id") is None else str(row["causation_id"]),
        idempotency_key=row.get("idempotency_key"),
    )


class PostgresEventStore:
    """Canonical event storage. Alembic, not this class, owns production DDL."""

    def __init__(self, engine: Any, *, connection: Any | None = None, create_schema_for_tests: bool = False) -> None:
        self.engine = engine
        self.connection = connection
        self.metadata, self.streams, self.events, self.command_keys, self.outbox = _shared_tables()
        if create_schema_for_tests:
            self.metadata.create_all(engine)

    @contextmanager
    def _scope(self, *, write: bool = False) -> Iterator[Any]:
        if self.connection is not None:
            yield self.connection
            return
        context = self.engine.begin() if write else self.engine.connect()
        with context as connection:
            yield connection

    def load_stream(
        self,
        stream_id: str,
        *,
        after_revision: int = 0,
        as_of: datetime | None = None,
        event_types: tuple[str, ...] | None = None,
        latest_only: bool = False,
        payload_match: tuple[str, str] | None = None,
        through_revision: int | None = None,
    ) -> tuple[EventEnvelope, ...]:
        sa, _ = _sqlalchemy()
        statement = sa.select(self.events).where(
            self.events.c.stream_id == stream_id,
            self.events.c.revision > after_revision,
        )
        if as_of is not None:
            statement = statement.where(self.events.c.recorded_at <= as_of)
        if event_types is not None:
            statement = statement.where(self.events.c.event_type.in_(event_types))
        if payload_match is not None:
            key, value = payload_match
            statement = statement.where(self.events.c.payload[key].as_string() == value)
        if through_revision is not None:
            statement = statement.where(self.events.c.revision <= through_revision)
        if latest_only:
            statement = statement.order_by(self.events.c.revision.desc()).limit(1)
        else:
            statement = statement.order_by(self.events.c.revision)
        with self._scope() as connection:
            rows = connection.execute(statement).mappings().all()
        return tuple(_event_from_row(row) for row in rows)

    def current_revision(self, stream_id: str) -> int:
        sa, _ = _sqlalchemy()
        with self._scope() as connection:
            value = connection.execute(
                sa.select(self.streams.c.revision).where(self.streams.c.stream_id == stream_id)
            ).scalar_one_or_none()
        return 0 if value is None else int(value)

    def append(
        self,
        stream_id: str,
        *,
        expected_revision: int,
        events: Sequence[EventEnvelope],
    ) -> int:
        if expected_revision < 0:
            raise ValueError("expected_revision cannot be negative")
        if not events:
            actual = self.current_revision(stream_id)
            if actual != expected_revision:
                raise PostgresRevisionConflict(f"Expected {expected_revision}, found {actual}")
            return actual
        project_ids = {str(event.project_id) for event in events}
        if len(project_ids) != 1 or any(event.stream_id != stream_id for event in events):
            raise ValueError("All events must belong to the supplied stream and one project")
        expected_event_revisions = list(range(expected_revision + 1, expected_revision + len(events) + 1))
        if [event.revision for event in events] != expected_event_revisions:
            raise ValueError("Event envelope revisions do not continue expected_revision")
        project_id = next(iter(project_ids))
        sa, pg_insert = _sqlalchemy()
        with self._scope(write=True) as connection:
            connection.execute(
                pg_insert(self.streams)
                .values(stream_id=stream_id, project_id=project_id, revision=0)
                .on_conflict_do_nothing(index_elements=[self.streams.c.stream_id])
            )
            stream_row = connection.execute(
                sa.select(self.streams).where(self.streams.c.stream_id == stream_id).with_for_update()
            ).mappings().one()
            actual = int(stream_row["revision"])
            if actual != expected_revision:
                raise PostgresRevisionConflict(f"Expected {expected_revision}, found {actual}")

            keys = {event.idempotency_key for event in events if event.idempotency_key is not None}
            if len(keys) > 1:
                raise ValueError("One append cannot contain multiple idempotency keys")
            if keys:
                key = next(iter(keys))
                inserted = connection.execute(
                    pg_insert(self.command_keys)
                    .values(
                        project_id=project_id,
                        idempotency_key=key,
                        event_ids=[event.event_id for event in events],
                        recorded_at=events[0].recorded_at,
                    )
                    .on_conflict_do_nothing(
                        index_elements=[self.command_keys.c.project_id, self.command_keys.c.idempotency_key]
                    )
                    .returning(self.command_keys.c.idempotency_key)
                ).first()
                if inserted is None:
                    raise PostgresRevisionConflict("Idempotency key was already committed")
            values = [_event_values(event) for event in events]
            connection.execute(sa.insert(self.events), values)
            connection.execute(
                sa.insert(self.outbox),
                [
                    {
                        "event_id": event.event_id,
                        "project_id": str(event.project_id),
                        "event_type": event.event_type,
                        "payload": _plain(event.payload),
                        "created_at": event.recorded_at,
                    }
                    for event in events
                ],
            )
            connection.execute(
                sa.update(self.streams)
                .where(self.streams.c.stream_id == stream_id)
                .values(revision=expected_revision + len(events))
            )
        return expected_revision + len(events)

    def find_by_idempotency_key(
        self, project_id: ProjectId, idempotency_key: str
    ) -> tuple[EventEnvelope, ...]:
        sa, _ = _sqlalchemy()
        statement = (
            sa.select(self.events)
            .where(
                self.events.c.project_id == str(project_id),
                self.events.c.idempotency_key == idempotency_key,
            )
            .order_by(self.events.c.position)
        )
        with self._scope() as connection:
            rows = connection.execute(statement).mappings().all()
        return tuple(_event_from_row(row) for row in rows)

    def project_stream_revision(self, project_id: ProjectId, stream_id: str) -> int:
        """Head revision of one stream, or zero when this project has no such stream."""
        sa, _ = _sqlalchemy()
        with self._scope() as connection:
            value = connection.execute(
                sa.select(self.streams.c.revision).where(
                    self.streams.c.stream_id == stream_id,
                    self.streams.c.project_id == str(project_id),
                )
            ).scalar_one_or_none()
        return 0 if value is None else int(value)

    def get_project_event(
        self, project_id: ProjectId, event_id: str
    ) -> tuple[int, EventEnvelope] | None:
        from uuid import UUID

        try:
            UUID(str(event_id))
        except (TypeError, ValueError):
            return None
        sa, _ = _sqlalchemy()
        statement = sa.select(self.events).where(
            self.events.c.project_id == str(project_id),
            self.events.c.event_id == str(event_id),
        )
        with self._scope() as connection:
            row = connection.execute(statement).mappings().first()
        if row is None:
            return None
        return int(row["position"]), _event_from_row(row)

    def _latest_karakal_statement(self, project_id, layer_id, *, as_of=None):
        sa, _ = _sqlalchemy()
        statement = sa.select(self.events).where(
            self.events.c.project_id == str(project_id),
            self.events.c.event_type == "KarakalAnalysisPublished",
            self.events.c.payload["layer_id"].as_string() == str(layer_id),
        )
        if as_of is not None:
            statement = statement.where(self.events.c.recorded_at <= as_of)
        return statement.order_by(self.events.c.position.desc()).limit(1)

    def latest_karakal_event(self, project_id, layer_id, *, as_of=None):
        with self._scope() as connection:
            row = connection.execute(self._latest_karakal_statement(project_id, layer_id, as_of=as_of)).mappings().first()
        return None if row is None else _event_from_row(row)

    def karakal_frame_confidence(self, project_id, layer_id, frame_ids, *, as_of=None):
        selected = tuple(set(frame_ids))
        if not selected:
            return {}
        sa, _ = _sqlalchemy()
        latest = self._latest_karakal_statement(project_id, layer_id, as_of=as_of).subquery()
        with self._scope() as connection:
            values = latest.c.payload["frame_confidence"]
            if connection.dialect.name == "postgresql":
                from sqlalchemy.dialects.postgresql import ARRAY, JSONB
                entries = sa.func.jsonb_each_text(sa.cast(values, JSONB)).table_valued("key", "value")
                matches = entries.c.key == sa.any_(sa.cast(list(selected), ARRAY(sa.Text)))
            else:
                import json
                entries = sa.func.json_each(values).table_valued("key", "value")
                requested = sa.func.json_each(json.dumps(selected)).table_valued("value")
                matches = entries.c.key.in_(sa.select(requested.c.value))
            statement = sa.select(entries.c.key, entries.c.value).select_from(latest.join(entries, sa.true()))
            rows = connection.execute(statement.where(matches)).all()
        return {str(key): float(value) for key, value in rows}

    def accepted_review_versions(self, project_id, version_ids, *, as_of=None):
        selected = set(version_ids)
        if not selected:
            return set()
        sa, _ = _sqlalchemy()
        candidates = self.events.c.payload["candidate_version_ids"]
        statement = sa.select(candidates).where(
            self.events.c.project_id == str(project_id), self.events.c.event_type == "ReviewBatchAccepted",
        )
        if as_of is not None:
            statement = statement.where(self.events.c.recorded_at <= as_of)
        with self._scope() as connection:
            if connection.dialect.name == "postgresql":
                from sqlalchemy.dialects.postgresql import ARRAY, JSONB
                statement = statement.where(sa.cast(candidates, JSONB).has_any(sa.cast(list(selected), ARRAY(sa.Text))))
            rows = connection.execute(statement).scalars().all()
        return {str(identifier) for values in rows if values is not None for identifier in values if identifier in selected}

    def latest_project_payloads(self, project_id, *, stream_prefix, event_types, fields=()):
        sa, _ = _sqlalchemy()
        e = self.events
        heads = sa.select(e.c.stream_id, sa.func.max(e.c.revision).label("revision")).where(
            e.c.project_id == str(project_id), e.c.stream_id.startswith(stream_prefix),
            e.c.event_type.in_(event_types),
        ).group_by(e.c.stream_id).subquery()
        columns = [e.c.payload[path].as_string().label(path[-1]) for path in fields] or [e.c.payload]
        query = sa.select(*columns).join(heads, sa.and_(e.c.stream_id == heads.c.stream_id,
                                                e.c.revision == heads.c.revision))
        with self._scope() as connection:
            rows = connection.execute(query)
            return tuple(dict(row) for row in rows.mappings()) if fields else tuple(rows.scalars())

    def list_quality_issue_events(
        self, project_id: str, *, frame_id: str | None = None, artifact_version_id: str | None = None,
    ) -> tuple[EventEnvelope, ...]:
        """Select current heads before narrowing by a referenced frame or version."""
        sa, _ = _sqlalchemy()
        heads = sa.select(
            self.events.c.stream_id, sa.func.max(self.events.c.revision).label("revision"),
        ).where(
            self.events.c.project_id == str(project_id),
            self.events.c.stream_id.startswith("quality-issue:"),
        ).group_by(self.events.c.stream_id).subquery()
        statement = sa.select(self.events).join(heads, sa.and_(
            self.events.c.stream_id == heads.c.stream_id,
            self.events.c.revision == heads.c.revision,
        )).where(self.events.c.project_id == str(project_id))
        issue = self.events.c.payload["issue"]
        if frame_id is not None:
            statement = statement.where(sa.cast(issue["scope"]["frame_ids"], sa.Text).contains(frame_id))
        if artifact_version_id is not None:
            statement = statement.where(sa.or_(
                sa.cast(issue["source_version_ids"], sa.Text).contains(artifact_version_id),
                sa.cast(issue["correction_version_ids"], sa.Text).contains(artifact_version_id),
                sa.cast(issue["reviews"], sa.Text).contains(artifact_version_id),
            ))
        # JSON text predicates narrow candidates portably; the application checks
        # exact membership (a review note can also contain a version identifier).
        with self._scope() as connection:
            rows = connection.execute(statement).mappings().all()
        return tuple(_event_from_row(row) for row in rows)

    def stitch_request_actor(self, project_id: str, job_id: str, actor_id: str) -> ActorSnapshot | None:
        """Original matching actor snapshot, without transferring physical-model history."""
        sa, _ = _sqlalchemy()
        renders = self.events.c.payload[("model", "stitch_renders")]
        if self.engine.dialect.name == "postgresql":
            items = sa.func.json_array_elements(renders).table_valued("value")
            identifier = sa.cast(items.c.value, sa.JSON)["job_id"].as_string()
        else:
            items = sa.func.json_each(renders).table_valued("value")
            identifier = sa.func.json_extract(items.c.value, "$.job_id")
        query = sa.select(self.events.c.actor).where(
            self.events.c.project_id == str(project_id),
            self.events.c.stream_id == f"multilayer:{project_id}",
            self.events.c.actor["principal_id"].as_string() == str(actor_id),
            sa.select(1).select_from(items).where(identifier == str(job_id)).exists(),
        ).order_by(self.events.c.revision).limit(1)
        with self._scope() as connection:
            actor = connection.execute(query).scalar_one_or_none()
        return None if actor is None else ActorSnapshot(**actor)

    def latest_pipeline_workflows(self) -> tuple[EventEnvelope, ...]:
        """Current executable workflow snapshots, including completed stale-input checks."""
        sa, _ = _sqlalchemy()
        heads = sa.select(
            self.events.c.stream_id, sa.func.max(self.events.c.revision).label("revision"),
        ).where(
            self.events.c.stream_id.startswith("layer-pipeline:"),
            self.events.c.event_type == "LayerPipelineWorkflowV1",
        ).group_by(self.events.c.stream_id).subquery()
        status = self.events.c.payload["workflow"]["status"].as_string()
        statement = sa.select(self.events).join(heads, sa.and_(
            self.events.c.stream_id == heads.c.stream_id,
            self.events.c.revision == heads.c.revision,
        )).where(sa.or_(status.not_in(("draft", "cancelled")), status.is_(None)))
        with self._scope() as connection:
            rows = connection.execute(statement).mappings().all()
        return tuple(_event_from_row(row) for row in rows)

    def stitch_project_ids(self) -> tuple[str, ...]:
        """Projects with current stitch intents, including terminal reconciliation."""
        sa, _ = _sqlalchemy()
        heads = sa.select(
            self.events.c.stream_id, sa.func.max(self.events.c.revision).label("revision"),
        ).where(
            self.events.c.stream_id.startswith("multilayer:"),
        ).group_by(self.events.c.stream_id).subquery()
        statement = sa.select(self.events.c.project_id).join(heads, sa.and_(
            self.events.c.stream_id == heads.c.stream_id,
            self.events.c.revision == heads.c.revision,
        )).where(sa.func.json_array_length(self.events.c.payload[("model", "stitch_renders")]) > 0).distinct()
        with self._scope() as connection:
            return tuple(str(identifier) for identifier in connection.execute(statement).scalars())

    def iter_planning_events(self, project_id, *, event_types, as_of=None, plan_ids=(), layer_ids=()):
        """Page complete selected plan histories and scoped pipeline facts."""
        sa, _ = _sqlalchemy()
        statement = sa.select(self.events).where(
            self.events.c.project_id == str(project_id), self.events.c.event_type.in_(tuple(event_types)),
        )
        pipeline = self.events.c.event_type == "LayerPipelineWorkflowV1"
        plan_scope = sa.not_(pipeline)
        if plan_ids:
            plan_scope = sa.and_(plan_scope, self.events.c.stream_id.in_(tuple(f"work-plan:{value}" for value in plan_ids)))
        pipeline_scope = pipeline
        if layer_ids:
            pipeline_scope = sa.and_(pipeline, self.events.c.payload["workflow"]["layer_id"].as_string().in_(layer_ids))
        statement = statement.where(sa.or_(plan_scope, pipeline_scope))
        if as_of is not None:
            statement = statement.where(self.events.c.recorded_at <= as_of)
        position = 0
        while True:
            page = statement.where(self.events.c.position > position).order_by(self.events.c.position).limit(1000)
            with self._scope() as connection:
                rows = connection.execute(page).mappings().all()
            if not rows:
                return
            for row in rows:
                position = int(row["position"])
                yield _event_from_row(row)

    def profile_plan_facts(self, project_id, stream_id, principal_id, item_ids):
        """Read command metadata, never historical plan snapshots, for visible tasks."""
        if not item_ids:
            return {"created": (), "updated": {}, "recent": ()}
        sa, _ = _sqlalchemy()
        e = self.events
        item = e.c.payload[("command", "arguments", "item_id")].as_string()
        operation = e.c.payload[("command", "operation")].as_string()
        scope = (e.c.project_id == str(project_id), e.c.stream_id == stream_id, item.in_(tuple(item_ids)))
        own = e.c.actor["principal_id"].as_string() == str(principal_id)
        with self._scope() as connection:
            created = tuple(connection.execute(sa.select(item).where(*scope, own, operation == "add_item")).scalars())
            updated = dict(connection.execute(sa.select(item, sa.func.max(e.c.recorded_at)).where(*scope).group_by(item)).all())
            recent = connection.execute(sa.select(item.label("item_id"), operation.label("action"),
                                                  e.c.recorded_at.label("updated_at")).where(*scope, own)
                                        .order_by(e.c.recorded_at.desc(), e.c.position.desc()).limit(5)).mappings().all()
        return {"created": created, "updated": {key: value.isoformat() for key, value in updated.items()},
                "recent": tuple({**row, "updated_at": row["updated_at"].isoformat()} for row in recent)}

    def recent_actor_events(self, project_id: ProjectId, principal_id: str) -> tuple[tuple[int, EventEnvelope], ...]:
        """Bound profile history in SQL before copying or decoding event payloads."""
        sa, _ = _sqlalchemy()
        statement = sa.select(self.events).where(
            self.events.c.project_id == str(project_id),
            self.events.c.actor["principal_id"].as_string() == principal_id,
        ).order_by(self.events.c.recorded_at.desc(), self.events.c.position.desc()).limit(5)
        with self._scope() as connection:
            rows = connection.execute(statement).mappings().all()
        return tuple((int(row["position"]), _event_from_row(row)) for row in rows)

    def list_project_events(
        self,
        project_id: ProjectId,
        *,
        after_position: int = 0,
        limit: int = 100,
        as_of: datetime | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        event_types: Sequence[str] | None = None,
        stream_id: str | None = None,
        scope_id: str | None = None,
    ) -> tuple[tuple[int, EventEnvelope], ...]:
        """Cursor-friendly history across every stream of one project."""
        if after_position < 0:
            raise ValueError("after_position cannot be negative")
        if limit < 1 or limit > 1000:
            raise ValueError("limit must be between 1 and 1000")
        selected = None if event_types is None else tuple(event_types)
        if selected is not None and not selected:
            return ()
        sa, _ = _sqlalchemy()
        statement = sa.select(self.events).where(
            self.events.c.project_id == str(project_id),
            self.events.c.position > after_position,
        )
        if selected is not None:
            statement = statement.where(self.events.c.event_type.in_(selected))
        if stream_id is not None:
            statement = statement.where(self.events.c.stream_id == stream_id)
        if scope_id:
            # Older review lifecycle events only carry the batch ID. Resolve
            # membership through its immutable creation snapshot, also for a
            # file series whose ID is not present in that snapshot.
            created = self.events.alias("review_created")
            version = self.events.alias("review_file_version")
            series_stream = f"artifact-series:{scope_id}"
            with self._scope() as connection:
                is_series = connection.execute(sa.select(self.events.c.position).where(
                    self.events.c.project_id == str(project_id),
                    self.events.c.stream_id == series_stream,
                ).limit(1)).first() is not None
            version_scope = version.c.stream_id == series_stream if is_series else sa.or_(
                version.c.stream_id.contains(scope_id), sa.cast(version.c.payload, sa.Text).contains(scope_id)
            )
            version_match = sa.select(version.c.position).where(
                version.c.project_id == str(project_id),
                version.c.event_type == "ArtifactVersionCreated",
                version_scope,
                sa.cast(created.c.payload, sa.Text).contains(version.c.payload["artifact_version_id"].as_string()),
            )
            if as_of is not None:
                version_match = version_match.where(version.c.recorded_at <= as_of)
            related_batches = sa.select(created.c.payload["review_batch_id"].as_string()).where(
                created.c.project_id == str(project_id),
                created.c.event_type == "ReviewBatchCreated",
                sa.or_(
                    sa.cast(created.c.payload, sa.Text).contains(scope_id),
                    version_match.exists(),
                ),
            )
            if as_of is not None:
                related_batches = related_batches.where(created.c.recorded_at <= as_of)
            direct_match = sa.or_(
                self.events.c.stream_id.contains(scope_id),
                sa.cast(self.events.c.payload, sa.Text).contains(scope_id),
            )
            if is_series:
                # Artifact events belong to their exact series stream. CASE
                # avoids fetching/serializing every other file's provenance;
                # generic references from other domains still match as before.
                artifact_events = (
                    "ArtifactSeriesCreated", "ArtifactSeriesRenamed", "ArtifactSeriesArchived",
                    "ArtifactSeriesUnarchived",
                    "ArtifactVersionCreated", "ArtifactVersionActivated", "ExternalArtifactVersionAdded",
                    "ArtifactVersionReviewConfirmed",
                )
                direct_match = sa.case(
                    (self.events.c.stream_id == series_stream, True),
                    (self.events.c.event_type.in_(artifact_events), False),
                    else_=direct_match,
                )
            statement = statement.where(sa.or_(
                direct_match,
                sa.case(
                    (self.events.c.event_type.startswith("Review"),
                     self.events.c.payload["review_batch_id"].as_string().in_(related_batches)),
                    else_=False,
                ),
            ))
        if as_of is not None:
            statement = statement.where(self.events.c.recorded_at <= as_of)
        if start is not None:
            statement = statement.where(self.events.c.recorded_at >= start)
        if end is not None:
            statement = statement.where(self.events.c.recorded_at <= end)
        statement = statement.order_by(self.events.c.position).limit(limit)
        with self._scope() as connection:
            rows = connection.execute(statement).mappings().all()
        return tuple((int(row["position"]), _event_from_row(row)) for row in rows)


__all__ = ["PostgresEventStore", "PostgresRevisionConflict"]
