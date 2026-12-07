"""Project-shared board views stored in one optimistic, durable event stream."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TypedDict

from kraken_manager.application.authorization import AuthorizationPolicy
from kraken_manager.application.errors import AuthorizationError, ConcurrencyError, ConflictError, NotFoundError
from kraken_manager.application.ports import EventStore, StorageProfile
from kraken_manager.domain.common import DomainValidationError, ProjectId, require_non_empty, validate_uuid
from kraken_manager.domain.events import ActorSnapshot, EventEnvelope
from kraken_manager.domain.identity import Permission, Principal, ProjectRole
from kraken_manager.domain.planning import WorkItemState


class SharedWorkView(TypedDict):
    id: str
    name: str
    filters: dict[str, object]


class SharedWorkViews(TypedDict):
    project_id: str
    revision: int
    items: list[SharedWorkView]


def validate_filters(project_id: str, value: Mapping[str, object]) -> dict[str, object]:
    """Validate the board's existing saved-state format without coercing input."""
    if not isinstance(value, Mapping):
        raise DomainValidationError("filters must be an object")
    identifiers = {"project_id", "plan_ids", "layer_ids", "performer_ids"}
    periods = {"start", "end", "as_of"}
    flags = {"live", "end_follows_now", "include_archive"}
    if set(value) - identifiers - periods - flags - {"states", "search", "view"}:
        raise DomainValidationError("unknown board filter")
    result = dict(value)
    for key in identifiers:
        item = result.get(key)
        if item is not None:
            if not isinstance(item, str):
                raise DomainValidationError(f"{key} must be a UUID or null")
            result[key] = validate_uuid(item, field=key)
    if result.get("project_id") not in (None, project_id):
        raise DomainValidationError("saved view belongs to another project")
    result["project_id"] = project_id
    for key in periods:
        item = result.get(key)
        if key in result and (type(item) is not int or not 0 <= item <= 253402300799000):
            raise DomainValidationError(f"{key} must be an epoch timestamp in milliseconds")
    start, end = result.get("start"), result.get("end")
    if isinstance(start, int) and isinstance(end, int) and start > end:
        raise DomainValidationError("period start must not follow end")
    for key in flags:
        if key in result and type(result[key]) is not bool:
            raise DomainValidationError(f"{key} must be boolean")
    if result.get("states") is not None and result["states"] not in tuple(state.value for state in WorkItemState):
        raise DomainValidationError("unknown work state")
    if "view" in result and result["view"] not in ("board", "plan", "workload", "analytics", "list", "calendar"):
        raise DomainValidationError("unknown board tab")
    search = result.get("search")
    if "search" in result and (not isinstance(search, str) or len(search) > 2000):
        raise DomainValidationError("search must be a string of at most 2000 characters")
    return result


class SharedWorkViewsService:
    def __init__(self, events: EventStore, authorization: AuthorizationPolicy | None = None) -> None:
        self.events = events
        self.authorization = authorization or AuthorizationPolicy()

    @staticmethod
    def stream_id(project_id: str) -> str:
        return f"work-views:{validate_uuid(project_id, field='project_id')}"

    def _authorize(
        self,
        principal: Principal,
        storage: StorageProfile,
        roles: tuple[ProjectRole, ...],
        verified: bool,
        permission: Permission,
    ) -> None:
        if self.authorization.access_mode == "acl" and not roles:
            raise AuthorizationError("Project membership is required")
        self.authorization.require(
            principal=principal,
            storage=storage,
            roles=roles,
            permission=permission,
            gitlab_identity_verified=verified,
        )

    @staticmethod
    def _snapshot(event: EventEnvelope) -> SharedWorkViews:
        payload = event.payload
        if payload["project_id"] != event.project_id or payload["revision"] != event.revision:
            raise DomainValidationError("shared views stream identity/revision mismatch")
        raw_items = payload["items"]
        if not isinstance(raw_items, (list, tuple)):
            raise DomainValidationError("shared views items must be a sequence")
        items: list[SharedWorkView] = []
        for item in raw_items:
            if (
                not isinstance(item, Mapping)
                or not isinstance(item.get("id"), str)
                or not isinstance(item.get("name"), str)
            ):
                raise DomainValidationError("invalid shared view identity")
            filters = item.get("filters")
            if not isinstance(filters, Mapping):
                raise DomainValidationError("invalid shared view filters")
            items.append(SharedWorkView(id=item["id"], name=item["name"], filters=dict(filters)))
        return {
            "project_id": str(event.project_id),
            "revision": event.revision,
            "items": items,
        }

    def _load(self, project_id: str) -> SharedWorkViews:
        events = self.events.load_stream(self.stream_id(project_id), latest_only=True)
        if not events:
            return {"project_id": project_id, "revision": 0, "items": []}
        if events[-1].project_id != project_id:
            raise DomainValidationError("shared views project mismatch")
        return self._snapshot(events[-1])

    def list(
        self,
        project_id: str,
        *,
        principal: Principal,
        storage: StorageProfile,
        roles: tuple[ProjectRole, ...] = (),
        gitlab_identity_verified: bool = False,
    ) -> SharedWorkViews:
        self._authorize(principal, storage, roles, gitlab_identity_verified, Permission.VIEW_PROJECT)
        return self._load(validate_uuid(project_id, field="project_id"))

    def save(
        self,
        project_id: str,
        view_id: str,
        *,
        name: str,
        filters: Mapping[str, object],
        expected_revision: int,
        principal: Principal,
        storage: StorageProfile,
        roles: tuple[ProjectRole, ...] = (),
        gitlab_identity_verified: bool = False,
        idempotency_key: str | None = None,
    ) -> SharedWorkViews:
        self._authorize(principal, storage, roles, gitlab_identity_verified, Permission.ASSIGN_WORK)
        project_id = validate_uuid(project_id, field="project_id")
        view_id = validate_uuid(view_id, field="view_id")
        if not isinstance(name, str):
            raise DomainValidationError("name must be a string")
        name = require_non_empty(name, field="name", maximum=120)
        filters = validate_filters(project_id, filters)
        command = {
            "operation": "save",
            "view_id": view_id,
            "name": name,
            "filters": filters,
            "expected_revision": expected_revision,
        }
        view = SharedWorkView(id=view_id, name=name, filters=dict(filters))
        return self._mutate(project_id, view_id, command, principal, expected_revision, idempotency_key, view)

    def delete(
        self,
        project_id: str,
        view_id: str,
        *,
        expected_revision: int,
        principal: Principal,
        storage: StorageProfile,
        roles: tuple[ProjectRole, ...] = (),
        gitlab_identity_verified: bool = False,
        idempotency_key: str | None = None,
    ) -> SharedWorkViews:
        self._authorize(principal, storage, roles, gitlab_identity_verified, Permission.ASSIGN_WORK)
        project_id = validate_uuid(project_id, field="project_id")
        view_id = validate_uuid(view_id, field="view_id")
        command = {"operation": "delete", "view_id": view_id, "expected_revision": expected_revision}
        return self._mutate(project_id, view_id, command, principal, expected_revision, idempotency_key, None)

    def _mutate(
        self,
        project_id: str,
        view_id: str,
        command: dict[str, object],
        principal: Principal,
        expected_revision: int,
        idempotency_key: str | None,
        view: SharedWorkView | None,
    ) -> SharedWorkViews:
        if type(expected_revision) is not int or expected_revision < 0:
            raise DomainValidationError("expected_revision must be a nonnegative integer")
        if idempotency_key is not None:
            if not isinstance(idempotency_key, str):
                raise DomainValidationError("idempotency_key must be a string")
            idempotency_key = require_non_empty(idempotency_key, field="idempotency_key")
            replay = self.events.find_by_idempotency_key(ProjectId(project_id), idempotency_key)
            if replay:
                if (
                    replay[0].stream_id != self.stream_id(project_id)
                    or replay[0].actor.principal_id != principal.id
                    or replay[0].payload.get("command") != command
                ):
                    raise ConflictError("Idempotency key belongs to another command")
                return self._snapshot(replay[0])
        snapshot = self._load(project_id)
        if snapshot["revision"] != expected_revision:
            raise ConcurrencyError(f"Expected revision {expected_revision}, found {snapshot['revision']}")
        items = snapshot["items"]
        index = next((i for i, item in enumerate(items) if item["id"] == view_id), None)
        if view is None:
            if index is None:
                raise NotFoundError("Shared work view not found")
            del items[index]
        else:
            if any(item["id"] != view_id and item["name"].casefold() == view["name"].casefold() for item in items):
                raise ConflictError("A shared view with this name already exists")
            if index is None:
                items.append(view)
            else:
                items[index] = view
        snapshot["revision"] += 1
        event = EventEnvelope.create(
            stream_id=self.stream_id(project_id),
            project_id=ProjectId(project_id),
            revision=snapshot["revision"],
            event_type=f"work_views.{'saved' if command['operation'] == 'save' else 'deleted'}",
            payload={**snapshot, "command": command},
            actor=ActorSnapshot.from_principal(principal),
            idempotency_key=idempotency_key,
        )
        self.events.append(event.stream_id, expected_revision=expected_revision, events=(event,))
        return snapshot
