from __future__ import annotations

import dataclasses
import copy
import json
import os
import re
import threading
import uuid
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from kraken_manager.domain.events import ActorSnapshot

from ._atomic import atomic_write_bytes
from .layout import FileProjectLayout
from .locking import ProjectFileLock


_SEGMENT_NAME = re.compile(r"^(?P<first>[0-9]{20})-(?P<last>[0-9]{20})\.jsonl$")


@dataclasses.dataclass
class _VerifiedLog:
    signatures: tuple[tuple[int, int, str, int, int, int, int, int], ...] = ()
    events: list[StoredEvent] = dataclasses.field(default_factory=list)
    streams: dict[str, list[StoredEvent]] = dataclasses.field(default_factory=dict)
    keys: dict[str, list[StoredEvent]] = dataclasses.field(default_factory=dict)
    ids: set[str] = dataclasses.field(default_factory=set)
    revisions: dict[str, int] = dataclasses.field(default_factory=dict)


# A disposable, process-local acceleration only. Each lock hold checks segment
# identities once; changed/deleted segments force canonical validation. The budget
# measures encoded log bytes, not a promise about Python object/RSS overhead.
_READ_CACHE: OrderedDict[tuple[str, str], _VerifiedLog] = OrderedDict()
_READ_CACHE_LOCK = threading.RLock()
_READ_CACHE_BYTES = 128 * 1024 * 1024


def _reset_inherited_read_cache() -> None:
    global _READ_CACHE, _READ_CACHE_LOCK
    # A vanished parent thread may own the inherited RLock. Cached object
    # graphs and lock-hold memos are disposable; the child revalidates the log.
    _READ_CACHE = OrderedDict()
    _READ_CACHE_LOCK = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_inherited_read_cache)


class EventStreamConflict(RuntimeError):
    def __init__(self, stream_id: str, expected_revision: int, actual_revision: int) -> None:
        super().__init__(
            f"stream {stream_id!r} revision conflict: expected {expected_revision}, actual {actual_revision}"
        )
        self.stream_id = stream_id
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision


class CorruptEventLogError(RuntimeError):
    pass


def _json_compatible(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return _json_compatible(value.value)
    if isinstance(value, (datetime, date)):
        if isinstance(value, datetime) and value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: _json_compatible(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_compatible(item) for item in value]
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _json_compatible(to_dict())
    raise TypeError(f"event value {type(value).__name__} is not JSON serializable")


def _default_encode(event: Any) -> dict[str, Any]:
    encoded = _json_compatible(event)
    if not isinstance(encoded, dict):
        raise TypeError("an event must encode to a JSON object")
    return encoded


def _validate_stream_id(stream_id: str) -> str:
    if not isinstance(stream_id, str) or not stream_id.strip() or len(stream_id) > 512 or "\x00" in stream_id:
        raise ValueError("stream_id must be a non-empty string of at most 512 characters")
    return stream_id


def _parse_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        raise ValueError("event timestamp must be an ISO-8601 string")
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


@dataclasses.dataclass(frozen=True, slots=True)
class StoredEvent(Mapping[str, Any]):
    data: Mapping[str, Any]
    global_position: int

    @property
    def project_id(self) -> str:
        return str(self.data["project_id"])

    @property
    def stream_id(self) -> str:
        return str(self.data["stream_id"])

    @property
    def revision(self) -> int:
        return int(self.data["revision"])

    @property
    def event_id(self) -> str:
        return str(self.data["event_id"])

    def to_dict(self, *, include_storage_metadata: bool = False) -> dict[str, Any]:
        value = dict(self.data)
        if include_storage_metadata:
            value["_storage"] = {"global_position": self.global_position}
        return value

    def __getitem__(self, key: str) -> Any:
        if key == "global_position":
            return self.global_position
        return self.data[key]

    def __iter__(self) -> Iterator[str]:
        yield from self.data

    def __len__(self) -> int:
        return len(self.data)


def decode_event_envelope(stored: StoredEvent) -> Any:
    """Decode canonical domain envelopes while retaining generic-event support."""

    required = {"event_type", "payload", "schema_version", "recorded_at", "actor"}
    if not required.issubset(stored.data):
        return stored

    from kraken_manager.domain.events import ActorSnapshot, EventEnvelope, ProgramSnapshot
    from kraken_manager.domain.identity import PrincipalProvider

    value = dict(stored.data)
    actor_value = value["actor"]
    if not isinstance(actor_value, Mapping):
        raise CorruptEventLogError(f"event {stored.event_id!r} has an invalid actor snapshot")
    actor = ActorSnapshot(
        principal_id=actor_value["principal_id"],
        provider=PrincipalProvider(actor_value["provider"]),
        subject=str(actor_value["subject"]),
        display_name=str(actor_value["display_name"]),
    )
    program_value = value.get("program")
    program = None
    if isinstance(program_value, Mapping):
        program = ProgramSnapshot(name=str(program_value["name"]), version=program_value.get("version"))
    return EventEnvelope(
        event_id=str(value["event_id"]),
        stream_id=str(value["stream_id"]),
        project_id=value["project_id"],
        revision=int(value["revision"]),
        event_type=str(value["event_type"]),
        payload=value["payload"],
        schema_version=int(value["schema_version"]),
        recorded_at=_parse_datetime(value["recorded_at"]),
        actor=actor,
        effective_at=(None if value.get("effective_at") is None else _parse_datetime(value["effective_at"])),
        performer_id=value.get("performer_id"),
        program=program,
        correlation_id=value.get("correlation_id"),
        causation_id=value.get("causation_id"),
        idempotency_key=value.get("idempotency_key"),
    )


class FilesystemEventStore:
    """Project-scoped append-only JSONL event store.

    Every append creates a new immutable segment through an atomic rename.  Thus a
    multi-event append is visible in full or not at all after a process or machine
    failure.  The event log, not the optional SQLite index, is authoritative.
    """

    def __init__(
        self,
        catalog_root: str | Path,
        project_id: str,
        *,
        encoder: Callable[[Any], Mapping[str, Any]] | None = None,
        decoder: Callable[[StoredEvent], Any] | None = None,
        lock_timeout: float | None = 10.0,
    ) -> None:
        self.layout = FileProjectLayout(Path(catalog_root), project_id)
        self.layout.ensure_directories()
        self.project_id = project_id
        self._encode = encoder or _default_encode
        self._decode = decoder or decode_event_envelope
        self.lock_timeout = lock_timeout
        self.lock = ProjectFileLock(self.layout.lock_path)
        self._verified_hold: tuple[str, _VerifiedLog] | None = None

    def append(
        self,
        stream_id: str,
        *,
        expected_revision: int,
        events: Sequence[Any] | Iterable[Any],
    ) -> int:
        _validate_stream_id(stream_id)
        if expected_revision < 0:
            raise ValueError("expected_revision must be zero or greater")
        batch = list(events)

        with self.lock.hold(self.lock_timeout):
            verified = self._verified_log()
            actual_revision = verified.revisions.get(stream_id, 0)
            if actual_revision != expected_revision:
                raise EventStreamConflict(stream_id, expected_revision, actual_revision)
            if not batch:
                return actual_revision

            known_event_ids = set()
            next_position = len(verified.events) + 1
            records: list[dict[str, Any]] = []
            for offset, event in enumerate(batch, start=1):
                value = dict(self._encode(event))
                if "_storage" in value:
                    raise ValueError("event field '_storage' is reserved")
                self._assert_or_set(value, "project_id", self.project_id)
                self._assert_or_set(value, "stream_id", stream_id)
                self._assert_or_set(value, "revision", expected_revision + offset)
                event_id = str(value.get("event_id") or uuid.uuid4())
                if event_id in known_event_ids or event_id in verified.ids:
                    raise ValueError(f"duplicate event_id {event_id!r}")
                known_event_ids.add(event_id)
                value["event_id"] = event_id
                position = next_position + offset - 1
                value["_storage"] = {"global_position": position}
                records.append(value)

            self._write_segment(records, next_position)
            return expected_revision + len(records)

    def append_preserved(self, events: Sequence[Any] | Iterable[Any]) -> int:
        """Append migrated envelopes while preserving their IDs and revisions.

        This method is intentionally stricter than :meth:`append`: every envelope
        must already contain its identity and may carry the canonical ``_storage``
        position.  A whole import chunk is published atomically.
        """

        batch = list(events)
        if not batch:
            return self.last_global_position()
        with self.lock.hold(self.lock_timeout):
            verified = self._verified_log()
            next_position = len(verified.events) + 1
            known_event_ids = set()
            stream_revisions: dict[str, int] = {}

            records: list[dict[str, Any]] = []
            for offset, event in enumerate(batch):
                value = dict(self._encode(event))
                storage = value.pop("_storage", None)
                position = next_position + offset
                if storage is not None:
                    supplied = storage.get("global_position") if isinstance(storage, Mapping) else None
                    if supplied != position:
                        raise ValueError(
                            f"migrated event global position mismatch: expected {position}, found {supplied}"
                        )
                if value.get("project_id") != self.project_id:
                    raise ValueError("migrated event belongs to another project")
                try:
                    stream_id = str(value["stream_id"])
                    revision = int(value["revision"])
                    event_id = str(value["event_id"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError("migrated event has an incomplete envelope") from exc
                _validate_stream_id(stream_id)
                expected_revision = stream_revisions.get(stream_id, verified.revisions.get(stream_id, 0)) + 1
                if revision != expected_revision:
                    raise EventStreamConflict(stream_id, expected_revision - 1, revision - 1)
                if event_id in known_event_ids or event_id in verified.ids:
                    raise ValueError(f"duplicate event_id {event_id!r}")
                known_event_ids.add(event_id)
                stream_revisions[stream_id] = revision
                value["_storage"] = {"global_position": position}
                records.append(value)

            self._write_segment(records, next_position)
            return next_position + len(records) - 1

    def _write_segment(self, records: Sequence[Mapping[str, Any]], first_position: int) -> None:
        self._verified_hold = None
        last_position = first_position + len(records) - 1
        segment_path = self.layout.events_dir / f"{first_position:020d}-{last_position:020d}.jsonl"
        payload = b"".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
            for record in records
        )
        try:
            atomic_write_bytes(segment_path, payload, overwrite=False)
        except FileExistsError as exc:
            raise CorruptEventLogError(f"event segment already exists: {segment_path.name}") from exc

    @staticmethod
    def _assert_or_set(value: dict[str, Any], field: str, expected: Any) -> None:
        if field in value and value[field] != expected:
            raise ValueError(f"event {field} {value[field]!r} does not match {expected!r}")
        value[field] = expected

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
    ) -> tuple[Any, ...]:
        _validate_stream_id(stream_id)
        result: list[Any] = []
        history = self._verified_log().streams.get(stream_id, ())
        for event in reversed(history) if latest_only else history:
            if event.revision <= after_revision:
                continue
            if through_revision is not None and event.revision > through_revision:
                continue
            if event_types is not None and event.data.get("event_type", event.data.get("type")) not in event_types:
                continue
            if payload_match is not None and event.data.get("payload", {}).get(payload_match[0]) != payload_match[1]:
                continue
            if as_of is not None:
                recorded_at = event.data.get("recorded_at")
                if recorded_at is None or _parse_datetime(recorded_at) > as_of:
                    continue
            result.append(self._decode(copy.deepcopy(event)))
            if latest_only:
                break
        return tuple(result)

    read_stream = load_stream

    def stitch_request_actor(self, project_id: str, job_id: str, actor_id: str) -> ActorSnapshot | None:
        if str(project_id) != self.project_id:
            return None
        for event in self._verified_log().streams.get(f"multilayer:{project_id}", ()):
            actor = event.data.get("actor")
            if actor is not None and str(actor["principal_id"]) == str(actor_id):
                renders = event.data["payload"]["model"].get("stitch_renders", ())
                if any(render["job_id"] == job_id for render in renders):
                    return ActorSnapshot(**actor)
        return None

    def _latest_karakal_record(self, project_id, layer_id, *, as_of=None):
        if str(project_id) != self.project_id:
            return None
        # Match payload ownership as well as event type: imported legacy events
        # need not use today's per-layer stream naming convention.
        return next((event for event in reversed(self._verified_log().events)
                     if event.data.get("event_type") == "KarakalAnalysisPublished"
                     and str(event.data["payload"].get("layer_id", "")) == str(layer_id)
                     and (as_of is None or _parse_datetime(event.data["recorded_at"]) <= as_of)), None)

    def latest_karakal_event(self, project_id, layer_id, *, as_of=None):
        event = self._latest_karakal_record(project_id, layer_id, as_of=as_of)
        if event is None:
            return None
        decoded = self._decode(copy.deepcopy(event))
        if isinstance(decoded, StoredEvent):
            from .history import GenericHistoryEvent
            return GenericHistoryEvent.from_stored(decoded)
        return decoded

    def karakal_frame_confidence(self, project_id, layer_id, frame_ids, *, as_of=None):
        selected = set(frame_ids)
        if not selected:
            return {}
        event = self._latest_karakal_record(project_id, layer_id, as_of=as_of)
        values = {} if event is None else event.data["payload"].get("frame_confidence", {})
        return {identifier: float(values[identifier]) for identifier in selected if identifier in values}

    def accepted_review_versions(self, project_id, version_ids, *, as_of=None):
        selected = set(version_ids)
        if not selected or str(project_id) != self.project_id:
            return set()
        accepted = set()
        for event in self._verified_log().events:
            if (event.data.get("event_type") == "ReviewBatchAccepted"
                    and (as_of is None or _parse_datetime(event.data["recorded_at"]) <= as_of)):
                accepted.update(selected.intersection(event.data["payload"].get("candidate_version_ids", ())))
        return accepted

    def latest_project_payloads(self, project_id, *, stream_prefix, event_types, fields=()):
        if str(project_id) != self.project_id:
            return ()
        selected = frozenset(event_types)
        result = []
        for stream, records in self._verified_log().streams.items():
            if stream.startswith(stream_prefix):
                for event in reversed(records):
                    if event.data.get("event_type", event.data.get("type")) in selected:
                        payload = event.data["payload"]
                        if fields:
                            selected_fields = {}
                            for path in fields:
                                value = payload
                                for key in path:
                                    value = value[key]
                                selected_fields[path[-1]] = copy.deepcopy(value)
                            result.append(selected_fields)
                        else:
                            result.append(copy.deepcopy(payload))
                        break
        return tuple(result)

    def list_quality_issue_events(
        self, project_id: str, *, frame_id: str | None = None, artifact_version_id: str | None = None,
    ) -> tuple[Any, ...]:
        """Decode matching current quality heads, never superseded snapshots."""
        if str(project_id) != self.project_id:
            return ()
        result = []
        for stream_id, history in self._verified_log().streams.items():
            if not stream_id.startswith("quality-issue:"):
                continue
            event = history[-1]
            issue = event.data["payload"]["issue"]
            if frame_id is not None and frame_id not in issue["scope"]["frame_ids"]:
                continue
            if artifact_version_id is not None:
                versions = set(issue["source_version_ids"]) | set(issue["correction_version_ids"])
                versions.update(v for review in issue["reviews"] for v in review["evidence_version_ids"])
                if artifact_version_id not in versions:
                    continue
            result.append(self._decode(copy.deepcopy(event)))
        return tuple(result)

    def iter_planning_events(self, project_id, *, event_types, as_of=None, plan_ids=(), layer_ids=()):
        if str(project_id) != self.project_id:
            return
        selected_types = set(event_types)
        streams = {f"work-plan:{identifier}" for identifier in plan_ids}
        layers = set(layer_ids)
        for event in self._verified_log().events:
            data = event.data
            if data.get("event_type") not in selected_types:
                continue
            if data["event_type"] == "LayerPipelineWorkflowV1":
                if layers and str(data["payload"].get("workflow", {}).get("layer_id", "")) not in layers:
                    continue
            elif streams and event.stream_id not in streams:
                continue
            if as_of is not None and _parse_datetime(data["recorded_at"]) > as_of:
                continue
            yield copy.deepcopy(data)

    def profile_plan_facts(self, project_id, stream_id, principal_id, item_ids):
        """Read only compact command metadata for the selected visible plan items."""
        from heapq import nlargest

        result = {"created": set(), "updated": {}, "recent": []}
        if str(project_id) != self.project_id or not item_ids:
            return result
        selected = frozenset(item_ids)
        recent = []
        for stored in self._verified_log().streams.get(stream_id, ()):
            event = stored.data
            command = event.get("payload", {}).get("command", {})
            item_id = command.get("arguments", {}).get("item_id")
            if item_id not in selected:
                continue
            at = _parse_datetime(event["recorded_at"])
            previous = result["updated"].get(item_id)
            if previous is None or at > _parse_datetime(previous):
                result["updated"][item_id] = at.isoformat()
            if (event.get("actor") or {}).get("principal_id") != str(principal_id):
                continue
            operation = command.get("operation", "")
            if operation == "add_item":
                result["created"].add(item_id)
            recent.append((at, stored.global_position, item_id, operation))
        result["recent"] = [{"item_id": item_id, "action": operation, "updated_at": at.isoformat()}
                            for at, _, item_id, operation in nlargest(5, recent)]
        return result

    def recent_actor_events(self, principal_id: str) -> tuple[StoredEvent, ...]:
        """Select profile events before copying/decoding their payloads."""
        from heapq import nlargest

        selected = (event for event in self._verified_log().events
                    if (event.data.get("actor") or {}).get("principal_id") == principal_id)
        ordered = nlargest(5, selected, key=lambda event: (
            _parse_datetime(event.data["recorded_at"]), event.global_position,
        ))
        return tuple(copy.deepcopy(event) for event in ordered)

    def recent_audit_rows(self, limit: int) -> tuple[tuple[datetime, str, str], ...]:
        """Read only the display metadata of the most recent audit entries."""
        from heapq import nlargest

        ordered = nlargest(limit, self._verified_log().events,
                           key=lambda event: _parse_datetime(event.data["recorded_at"]))
        result = []
        for event in ordered:
            actor = event.data.get("actor") or {}
            result.append((_parse_datetime(event.data["recorded_at"]), event.data["event_type"],
                           str(actor.get("display_name") or actor.get("principal_id") or "")))
        return tuple(result)

    def iter_project(
        self, *, after_global_position: int = 0, event_types: Iterable[str] | None = None,
        as_of: datetime | None = None,
    ) -> Iterator[StoredEvent]:
        selected = None if event_types is None else frozenset(event_types)
        for event in self._verified_log().events[max(0, after_global_position) :]:
            if selected is not None and event.data.get("event_type", event.data.get("type")) not in selected:
                continue
            if as_of is not None and _parse_datetime(event.data["recorded_at"]) > as_of:
                continue
            yield copy.deepcopy(event)

    def current_revision(self, stream_id: str) -> int:
        _validate_stream_id(stream_id)
        return self._verified_log().revisions.get(stream_id, 0)

    def find_by_idempotency_key(self, project_id: Any, idempotency_key: str) -> tuple[Any, ...]:
        if project_id is not None and str(project_id) != self.project_id:
            return ()
        if not isinstance(idempotency_key, str) or not idempotency_key:
            raise ValueError("idempotency_key must be non-empty")
        return tuple(self._decode(copy.deepcopy(event)) for event in self._verified_log().keys.get(idempotency_key, ()))

    def last_global_position(self) -> int:
        """Return the position encoded by the contiguous immutable segment names.

        Reading or verifying events validates their contents.  This metadata-only
        lookup is used for inexpensive projection checkpoint comparisons.
        """

        last_position = 0
        ranges = []
        with os.scandir(self.layout.events_dir) as directory:
            for entry in directory:
                if not entry.name.endswith(".jsonl"):
                    continue
                match = _SEGMENT_NAME.fullmatch(entry.name)
                if match is None or int(match["last"]) < int(match["first"]):
                    raise CorruptEventLogError(f"invalid event segment name/range: {entry.name}")
                ranges.append((int(match["first"]), int(match["last"]), entry.name))
        for first, last, name in sorted(ranges):
            if first != last_position + 1:
                raise CorruptEventLogError(
                    f"event position gap or overlap before {name}: expected {last_position + 1}, found {first}"
                )
            last_position = last
        return last_position

    def _segment_paths(self) -> list[tuple[int, int, Path]]:
        result: list[tuple[int, int, Path]] = []
        for path in self.layout.events_dir.glob("*.jsonl"):
            match = _SEGMENT_NAME.fullmatch(path.name)
            if match is None:
                raise CorruptEventLogError(f"unrecognized event segment name: {path.name}")
            first = int(match.group("first"))
            last = int(match.group("last"))
            if last < first:
                raise CorruptEventLogError(f"invalid event segment range: {path.name}")
            result.append((first, last, path))
        result.sort(key=lambda item: item[0])
        return result

    def _verified_log(self) -> _VerifiedLog:
        held_token = self.lock.held_token
        if held_token and self._verified_hold and self._verified_hold[0] == held_token:
            return self._verified_hold[1]
        key = (str(self.layout.events_dir), self.project_id)
        with _READ_CACHE_LOCK:
            paths = []
            with os.scandir(self.layout.events_dir) as directory:
                for entry in directory:
                    if not entry.name.endswith(".jsonl"):
                        continue
                    match = _SEGMENT_NAME.fullmatch(entry.name)
                    if match is None or entry.is_symlink() or not entry.is_file():
                        raise CorruptEventLogError(f"invalid event segment: {entry.name}")
                    if int(match["last"]) < int(match["first"]):
                        raise CorruptEventLogError(f"invalid event segment range: {entry.name}")
                    stat = entry.stat()
                    paths.append(
                        (
                            int(match["first"]),
                            int(match["last"]),
                            entry.name,
                            stat.st_size,
                            stat.st_mtime_ns,
                            stat.st_ctime_ns,
                            stat.st_dev,
                            stat.st_ino,
                        )
                    )
            paths.sort(key=lambda item: item[0])
            signatures = tuple(paths)
            cached = _READ_CACHE.pop(key, None)
            if cached is None or signatures[: len(cached.signatures)] != cached.signatures:
                cached = _VerifiedLog()
            # Pop-before-validation ensures a partial/failed tail cannot remain
            # cached. An explicit verify() always rereads the entire canonical log.
            tail = [
                (first, last, self.layout.events_dir / name)
                for first, last, name, *_ in paths[len(cached.signatures) :]
            ]
            for event in self._iter_stored_unlocked(
                segments=tail,
                expected_position=len(cached.events) + 1,
                seen_event_ids=cached.ids,
                stream_revisions=cached.revisions,
            ):
                cached.events.append(event)
                cached.streams.setdefault(event.stream_id, []).append(event)
                identity = event.data.get("idempotency_key")
                if isinstance(identity, str) and identity:
                    cached.keys.setdefault(identity, []).append(event)
            cached.signatures = signatures
            if sum(item[3] for item in signatures) <= _READ_CACHE_BYTES:
                _READ_CACHE[key] = cached
                while (
                    len(_READ_CACHE) > 4
                    or sum(sum(item[3] for item in value.signatures) for value in _READ_CACHE.values())
                    > _READ_CACHE_BYTES
                ):
                    _READ_CACHE.popitem(last=False)
            if held_token:
                self._verified_hold = (held_token, cached)
            return cached

    def _iter_stored_unlocked(
        self,
        *,
        segments: Sequence[tuple[int, int, Path]] | None = None,
        expected_position: int = 1,
        seen_event_ids: set[str] | None = None,
        stream_revisions: dict[str, int] | None = None,
    ) -> Iterator[StoredEvent]:
        seen_event_ids = set() if seen_event_ids is None else seen_event_ids
        stream_revisions = {} if stream_revisions is None else stream_revisions

        for first, last, path in self._segment_paths() if segments is None else segments:
            if first != expected_position:
                raise CorruptEventLogError(
                    f"event position gap or overlap before {path.name}: expected {expected_position}, found {first}"
                )
            count = 0
            try:
                stream = path.open("r", encoding="utf-8", newline="")
                with stream:
                    for line_number, line in enumerate(stream, start=1):
                        if not line.endswith("\n"):
                            raise CorruptEventLogError(f"truncated final record in {path.name}:{line_number}")
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise CorruptEventLogError(f"invalid JSON in {path.name}:{line_number}") from exc
                        if not isinstance(record, dict):
                            raise CorruptEventLogError(f"event record is not an object in {path.name}:{line_number}")
                        storage = record.pop("_storage", None)
                        position = storage.get("global_position") if isinstance(storage, dict) else None
                        if position != expected_position:
                            raise CorruptEventLogError(
                                f"invalid global position in {path.name}:{line_number}; expected {expected_position}"
                            )
                        try:
                            project_id = str(record["project_id"])
                            stream_id = str(record["stream_id"])
                            revision = int(record["revision"])
                            event_id = str(record["event_id"])
                        except (KeyError, TypeError, ValueError) as exc:
                            raise CorruptEventLogError(
                                f"incomplete event envelope in {path.name}:{line_number}"
                            ) from exc
                        if project_id != self.project_id:
                            raise CorruptEventLogError(
                                f"event belongs to project {project_id!r}, not {self.project_id!r}"
                            )
                        expected_revision = stream_revisions.get(stream_id, 0) + 1
                        if revision != expected_revision:
                            raise CorruptEventLogError(
                                f"stream {stream_id!r} revision gap: expected {expected_revision}, found {revision}"
                            )
                        if event_id in seen_event_ids:
                            raise CorruptEventLogError(f"duplicate event_id {event_id!r}")
                        seen_event_ids.add(event_id)
                        stream_revisions[stream_id] = revision
                        yield StoredEvent(record, expected_position)
                        expected_position += 1
                        count += 1
            except UnicodeDecodeError as exc:
                raise CorruptEventLogError(f"event segment is not valid UTF-8: {path.name}") from exc
            if count != last - first + 1 or expected_position - 1 != last:
                raise CorruptEventLogError(f"event count does not match segment range in {path.name}")

    def verify(self) -> tuple[int, int]:
        count = 0
        streams: set[str] = set()
        for event in self._iter_stored_unlocked():
            count += 1
            streams.add(event.stream_id)
        return count, len(streams)
