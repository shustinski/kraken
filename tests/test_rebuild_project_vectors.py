from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from kraken_manager.domain.project import StructureState


def test_rebuild_replays_existing_batches_then_publishes_each_layer_once(monkeypatch):
    from kraken_server import rebuild_vectors

    store = Mock()
    service = SimpleNamespace(projections=store, workspace_files=Mock(), events=Mock())
    store.get_project.return_value = SimpleNamespace(id="project")
    store.list_layers.return_value = (
        SimpleNamespace(id="metal", state=StructureState.ACTIVE),
        SimpleNamespace(id="via", state=StructureState.ACTIVE),
        SimpleNamespace(id="deleted", state=StructureState.ARCHIVED),
    )
    service.events.load_stream.return_value = (object(),)
    store.list_review_batches.return_value = (
        SimpleNamespace(id="review", layer_id="metal"),
        SimpleNamespace(id="old", layer_id="deleted"),
    )
    calls = []
    monkeypatch.setattr(
        rebuild_vectors, "sync_review_archive", lambda *args, **options: calls.append((args[2], options))
    )
    monkeypatch.setattr(
        rebuild_vectors, "synchronize_vector_layer", lambda *args, **options: calls.append((args[2], options))
    )
    rebuild_vectors.rebuild_project_vectors(service, "project")
    assert calls == [
        ("review", {"synchronize_layer": False}),
        ("metal", {"include_all_sets": True}),
        ("via", {"include_all_sets": True}),
    ]


def test_rebuild_unknown_project_fails_before_writing():
    from kraken_server import rebuild_vectors

    store = Mock()
    store.get_project.return_value = None
    with pytest.raises(ValueError, match="Проект"):
        rebuild_vectors.rebuild_project_vectors(SimpleNamespace(projections=store), "missing")
    store.list_layers.assert_not_called()
