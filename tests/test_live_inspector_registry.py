"""Live control discovery must never silently select a stale or wrong process."""

from __future__ import annotations

import json

import pytest

from kraken_inspector.live_registry import LiveRegistry, read_live_session


def test_registry_keeps_distinct_plugins_and_revokes_session(tmp_path) -> None:
    registry = LiveRegistry(tmp_path)
    session = registry.start_hub("hub-socket")
    first = registry.register_process("contour", "contour-one")
    second = registry.register_process("contour", "contour-two")

    assert session.token
    assert first.process_id != second.process_id
    assert {item.socket_name for item in read_live_session(tmp_path).processes} == {
        "hub-socket",
        "contour-one",
        "contour-two",
    }

    registry.close()
    assert read_live_session(tmp_path) is None


def test_registry_rejects_stale_session_or_wrong_kind(tmp_path) -> None:
    registry = LiveRegistry(tmp_path)
    session = registry.start_hub("hub-socket")
    with pytest.raises(ValueError):
        registry.register_process("kraken_admin", "admin-socket")
    registry.close()

    stale_dir = tmp_path / session.session_id
    stale_dir.mkdir(exist_ok=True)
    (stale_dir / "stale.json").write_text(json.dumps({"kind": "contour", "socket_name": "stale"}))
    assert read_live_session(tmp_path) is None


def test_plugin_can_join_only_the_current_session(tmp_path) -> None:
    hub = LiveRegistry(tmp_path)
    session = hub.start_hub("hub-socket")
    plugin = LiveRegistry(tmp_path)
    plugin.join_session(session.session_id)
    registration = plugin.register_process("neuralimage", "neural-socket")
    assert registration.process_id in {item.process_id for item in read_live_session(tmp_path).processes}

    plugin.close()
    assert read_live_session(tmp_path) is not None
    with pytest.raises(ConnectionError):
        LiveRegistry(tmp_path).join_session("other-session")
    hub.close()


def test_corrupt_plugin_registration_does_not_hide_live_hub(tmp_path) -> None:
    hub = LiveRegistry(tmp_path)
    session = hub.start_hub("hub-socket")
    (tmp_path / session.session_id / "corrupt.json").write_text("{", encoding="utf-8")
    try:
        assert [item.kind for item in read_live_session(tmp_path).processes] == ["hub"]
    finally:
        hub.close()


def test_registry_rejects_parent_directory_as_session_id(tmp_path) -> None:
    root = tmp_path / "registry"
    root.mkdir()
    (root / "current.json").write_text(json.dumps({"session_id": "..", "token": "guess"}), encoding="utf-8")
    (tmp_path / "fake.json").write_text(
        json.dumps({"process_id": "fake", "kind": "hub", "socket_name": "fake", "pid": 1}),
        encoding="utf-8",
    )
    assert read_live_session(root) is None
