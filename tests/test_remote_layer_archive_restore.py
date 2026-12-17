"""Remote client wire routes for the layer archive reason and restore."""
from types import SimpleNamespace

from kraken_hub.infrastructure.remote.client import RemoteServerProjectService

_LAYER_ID = "11111111-1111-1111-1111-111111111111"
_PROJECT_ID = "22222222-2222-2222-2222-222222222222"


def _layer_response(state: str) -> dict[str, object]:
    return {
        "layer_id": _LAYER_ID,
        "name": "Metal",
        "type": "metal",
        "order": 2,
        "state": state,
        "revision": 4,
    }


def _remote(calls: list[tuple]) -> RemoteServerProjectService:
    def call(method, path, *, payload=None, idempotency_key=None, if_match=None):
        calls.append((method, path, payload, idempotency_key, if_match))
        return _layer_response("archived" if path.endswith("/archive") else "active")

    remote = object.__new__(RemoteServerProjectService)
    remote._call = call
    return remote


def test_remote_archive_layer_sends_reason_payload() -> None:
    calls: list[tuple] = []
    remote = _remote(calls)
    layer = SimpleNamespace(id=_LAYER_ID, revision=3)

    archived = remote.archive_layer(
        principal=None,
        project=SimpleNamespace(id=_PROJECT_ID),
        layer=layer,
        idempotency_key="archive-1",
        reason="переработка",
    )

    assert calls == [
        (
            "POST",
            f"/api/v1/projects/{_PROJECT_ID}/layers/{_LAYER_ID}/archive",
            {"reason": "переработка"},
            "archive-1",
            3,
        )
    ]
    assert archived.state.value == "archived"
    assert archived.revision == 4


def test_remote_archive_layer_defaults_reason_to_empty_payload() -> None:
    calls: list[tuple] = []
    remote = _remote(calls)

    remote.archive_layer(
        principal=None,
        project=SimpleNamespace(id=_PROJECT_ID),
        layer=SimpleNamespace(id=_LAYER_ID, revision=3),
        idempotency_key="archive-1",
    )

    assert calls[0][2] == {"reason": ""}


def test_remote_restore_layer_posts_restore_route() -> None:
    calls: list[tuple] = []
    remote = _remote(calls)

    restored = remote.restore_layer(
        principal=None,
        project=SimpleNamespace(id=_PROJECT_ID),
        layer=SimpleNamespace(id=_LAYER_ID, revision=4),
        idempotency_key="restore-1",
    )

    assert calls == [
        (
            "POST",
            f"/api/v1/projects/{_PROJECT_ID}/layers/{_LAYER_ID}/restore",
            {},
            "restore-1",
            4,
        )
    ]
    assert restored.state.value == "active"
