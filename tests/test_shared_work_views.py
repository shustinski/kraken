from dataclasses import replace
from uuid import uuid4

import pytest

from kraken_manager.application.authorization import AuthorizationPolicy
from kraken_manager.application.dto import StorageBackendKind, StorageScope
from kraken_manager.application.errors import AuthorizationError, ConcurrencyError, ConflictError, NotFoundError
from kraken_manager.application.ports import StorageCapabilities, StorageProfile
from kraken_manager.application.shared_work_views import SharedWorkViewsService
from kraken_manager.domain.common import DomainValidationError
from kraken_manager.domain.identity import Principal, ProjectRole
from kraken_manager.infrastructure.filesystem.event_store import FilesystemEventStore


@pytest.fixture
def setup(tmp_path):
    project = str(uuid4())
    service = SharedWorkViewsService(FilesystemEventStore(tmp_path, project), AuthorizationPolicy("acl"))
    auth = dict(
        principal=Principal.local(subject="manager", display_name="Manager"),
        storage=StorageProfile(
            "shared",
            "Shared",
            StorageBackendKind.FILESYSTEM,
            "filesystem",
            StorageScope.SHARED,
            StorageCapabilities(True, True, True, True, True, None),
        ),
        roles=(ProjectRole.ADMIN,),
    )
    return service, project, auth, tmp_path


def test_durable_shared_crud_filters_and_replay(setup):
    service, project, auth, path = setup
    view = str(uuid4())
    filters = dict(
        project_id=project,
        plan_ids=str(uuid4()),
        layer_ids=str(uuid4()),
        performer_ids=str(uuid4()),
        states="running",
        search="bridge",
        view="workload",
        start=1000,
        end=2000,
        as_of=2000,
        live=False,
        end_follows_now=False,
        include_archive=True,
    )
    original = service.save(
        project, view, name=" Team ", filters=filters, expected_revision=0, idempotency_key="save-1", **auth
    )
    assert original == {
        "project_id": project,
        "revision": 1,
        "items": [{"id": view, "name": "Team", "filters": filters}],
    }
    service = SharedWorkViewsService(FilesystemEventStore(path, project), AuthorizationPolicy("acl"))
    reader = {
        **auth,
        "principal": Principal.local(subject="reader", display_name="Reader"),
        "roles": (ProjectRole.VIEWER,),
    }
    assert service.list(project, **reader) == original
    assert (
        service.save(project, view, name="Team", filters=filters, expected_revision=0, idempotency_key="save-1", **auth)
        == original
    )
    updated = service.save(project, view, name="Renamed", filters={"view": "list"}, expected_revision=1, **auth)
    assert updated["revision"] == 2
    assert updated["items"][0]["name"] == "Renamed"
    deleted = service.delete(project, view, expected_revision=2, idempotency_key="delete-1", **auth)
    assert deleted["items"] == [] and deleted["revision"] == 3
    assert service.delete(project, view, expected_revision=2, idempotency_key="delete-1", **auth) == deleted
    assert service.events.current_revision(service.stream_id(project)) == 3
    assert service.list(project, **reader) == deleted


def test_stale_writes_idempotency_conflicts_and_unique_names(setup):
    service, project, auth, _ = setup
    view = str(uuid4())
    service.save(project, view, name="Team", filters={}, expected_revision=0, idempotency_key="key", **auth)
    with pytest.raises(ConcurrencyError):
        service.save(project, view, name="Changed", filters={}, expected_revision=0, **auth)
    with pytest.raises(ConcurrencyError):
        service.delete(project, view, expected_revision=0, **auth)
    with pytest.raises(ConflictError):
        service.save(project, view, name="Changed", filters={}, expected_revision=0, idempotency_key="key", **auth)
    with pytest.raises(ConflictError):
        service.save(project, str(uuid4()), name="TEAM", filters={}, expected_revision=1, **auth)
    with pytest.raises(NotFoundError):
        service.delete(project, str(uuid4()), expected_revision=1, **auth)
    assert service.list(project, **auth)["revision"] == 1


@pytest.mark.parametrize(
    "filters",
    [
        {"project_id": str(uuid4())},
        {"plan_ids": []},
        {"layer_ids": "bad"},
        {"states": "unknown"},
        {"states": []},
        {"start": True},
        {"start": -1},
        {"end": 253402300799001},
        {"start": 2, "end": 1},
        {"view": "unknown"},
        {"search": 42},
        {"live": "true"},
        {"include_archive": 1},
        {"unknown": "value"},
        [],
    ],
)
def test_invalid_filters_do_not_write(setup, filters):
    service, project, auth, _ = setup
    with pytest.raises(DomainValidationError):
        service.save(project, str(uuid4()), name="Team", filters=filters, expected_revision=0, **auth)
    assert service.list(project, **auth)["revision"] == 0


@pytest.mark.parametrize("name", [None, 42, "", "x" * 121])
def test_invalid_names_do_not_write(setup, name):
    service, project, auth, _ = setup
    with pytest.raises(DomainValidationError):
        service.save(project, str(uuid4()), name=name, filters={}, expected_revision=0, **auth)
    assert service.list(project, **auth)["revision"] == 0


def test_authorization_before_read_write_and_replay(setup):
    service, project, auth, _ = setup
    view = str(uuid4())
    service.save(project, view, name="Team", filters={}, expected_revision=0, idempotency_key="key", **auth)
    for denied in ({**auth, "roles": ()}, {**auth, "principal": replace(auth["principal"], active=False)}):
        with pytest.raises(AuthorizationError):
            service.list(project, **denied)
        with pytest.raises(AuthorizationError):
            service.save(project, view, name="Team", filters={}, expected_revision=0, idempotency_key="key", **denied)
        with pytest.raises(AuthorizationError):
            service.delete(project, view, expected_revision=1, **denied)
    reader = {**auth, "roles": (ProjectRole.VIEWER,)}
    assert len(service.list(project, **reader)["items"]) == 1
    with pytest.raises(AuthorizationError):
        service.save(project, view, name="Team", filters={}, expected_revision=1, **reader)
    with pytest.raises(AuthorizationError):
        service.delete(project, view, expected_revision=1, **reader)


def test_project_streams_are_isolated(setup):
    service, project, auth, path = setup
    other = str(uuid4())
    service.save(project, str(uuid4()), name="Team", filters={}, expected_revision=0, **auth)
    other_service = SharedWorkViewsService(FilesystemEventStore(path, other), AuthorizationPolicy("acl"))
    assert other_service.list(other, **auth) == {"project_id": other, "revision": 0, "items": []}


def test_http_routes_require_membership_headers_and_forward_identity(setup):
    from fastapi.testclient import TestClient

    from kraken_server.interface.http.context import build_http_context
    from kraken_server.interface.http.routes.shared_work_views import register
    from kraken_server.interface.session import SessionPrincipal

    service, project, auth, _ = setup
    actor = SessionPrincipal(str(auth["principal"].id), "development", "")
    calls = []

    class Backend:
        def list_shared_work_views(self, project_id, principal_id):
            calls.append(("list", project_id, principal_id))
            return service.list(project_id, **auth)

        def save_shared_work_view(self, project_id, view_id, payload, context):
            calls.append(("save", project_id, context.actor_id))
            return service.save(
                project_id,
                view_id,
                **payload,
                expected_revision=context.expected_revision,
                idempotency_key=context.idempotency_key,
                **auth,
            )

        def delete_shared_work_view(self, project_id, view_id, context):
            calls.append(("delete", project_id, context.actor_id))
            return service.delete(
                project_id,
                view_id,
                expected_revision=context.expected_revision,
                idempotency_key=context.idempotency_key,
                **auth,
            )

    ctx = build_http_context(
        services=None,
        account_store=None,
        session_resolver=None,
        live_gitlab_verifier=None,
        project_access_mode="acl",
        development=True,
        connection_hub=None,
        outbox_publisher=None,
        agent_token_store=None,
        agent_gateway=None,
        blob_gateway=None,
    )
    ctx.backend = Backend()
    ctx.app.dependency_overrides[ctx.principal] = lambda: actor
    ctx.app.dependency_overrides[ctx.shared_mutation_actor] = lambda: actor
    register(ctx)
    client = TestClient(ctx.app)
    url = f"/api/v1/projects/{project}/work-views"
    target = f"{url}/{uuid4()}"
    payload = {"name": "Shared", "filters": {"view": "board"}}
    assert client.get(url).json()["items"] == []
    assert client.put(target, json=payload).status_code == 422
    assert client.put(target, json=payload, headers={"Idempotency-Key": "save"}).status_code == 422
    headers = {"Idempotency-Key": "save", "If-Match": '"0"'}
    saved = client.put(target, json=payload, headers=headers)
    assert saved.status_code == 200 and saved.json()["revision"] == 1
    assert client.put(target, json=payload, headers=headers).json() == saved.json()
    assert client.get(url).json() == saved.json()
    ctx.has_project_access = lambda project_id, subject: False
    before = len(calls)
    assert client.put(target, json=payload, headers=headers).status_code == 403
    assert client.delete(target, headers={"Idempotency-Key": "delete", "If-Match": "1"}).status_code == 403
    assert len(calls) == before
    ctx.has_project_access = lambda project_id, subject: True
    deleted = client.delete(target, headers={"Idempotency-Key": "delete", "If-Match": "1"})
    assert deleted.status_code == 200 and deleted.json()["items"] == []
    assert all(entry[1:] == (project, actor.principal_id) for entry in calls)
