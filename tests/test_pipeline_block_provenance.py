"""Each pipeline block must reveal WHEN it was created and BY WHOM.

Covers the provenance model (``pipeline_snapshot``): every provenance-capable
node carries a creation timestamp and the creator's display name. The creator
of a representation/series node is taken from the matching ``RepresentationCreated``
event, the creator of an artifact-series output node is mirrored from the job
event that published it. Where the source data has no creator the author is
omitted rather than fabricated.
"""
from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

from kraken_hub.presentation.qt.parts.pipeline_snapshot import (
    PipelineSnapshotMixin,
    _PIPELINE_HISTORY_TYPES,
)
from kraken_manager.domain.project import RepresentationKind, RepresentationPurpose

NOW = datetime(2026, 12, 9, 15, 4, 5, tzinfo=UTC)


def _representation(identifier, name, kind, purpose, *, source_image=None):
    return SimpleNamespace(
        id=identifier,
        name=name,
        note="",
        kind=kind,
        purpose=purpose,
        active=True,
        source="managed-import",
        source_image_representation_id=source_image,
        created_at=NOW,
    )


def _created_representation(identifier, display_name):
    return SimpleNamespace(
        event_type="RepresentationCreated",
        event_id=f"created:{identifier}",
        recorded_at=NOW,
        actor=SimpleNamespace(display_name=display_name),
        payload={"representation_id": identifier, "created_at": NOW.isoformat()},
    )


def _job(job_id, capability, *, target="source", state="succeeded", parameters=None, display_name="Owner"):
    return SimpleNamespace(
        event_type="PluginJobCreated",
        event_id=f"event:{job_id}",
        recorded_at=NOW,
        actor=SimpleNamespace(display_name=display_name),
        payload={
            "plugin_job_id": job_id,
            "job": {"layer_id": "layer", "state": state},
            "manifest": {
                "layer_id": "layer",
                "capability": capability,
                "target_representation_id": target,
                "parameters": {"source_representation_id": "source", **(parameters or {})},
            },
        },
    )


def _snapshot(representations, events):
    controller = PipelineSnapshotMixin()
    controller.service = SimpleNamespace(
        list_representations=lambda *_args: tuple(representations),
        history=lambda *_args, **_kwargs: tuple(events),
        list_derived_runs=lambda *_args: (),
        latest_karakal_analysis=lambda *_args: None,
    )
    return controller._pipeline_snapshot("project", "layer")


def _node(snapshot, node_id):
    return next(node for lane in snapshot.lanes for node in lane.nodes if node.node_id == node_id)


def test_history_requests_representation_created_events():
    # Representation creators can only be derived if their creation events are fetched.
    assert "RepresentationCreated" in _PIPELINE_HISTORY_TYPES


def test_source_node_carries_creation_and_author():
    source = _representation("source", "Images", RepresentationKind.IMAGE, RepresentationPurpose.SOURCE)
    snapshot = _snapshot([source], [_created_representation("source", "Марк")])
    node = _node(snapshot, "source")
    assert node.details["создан"] == NOW.isoformat()
    assert node.details["автор"] == "Марк"


def test_vector_series_node_carries_author_from_creation_event():
    source = _representation("source", "Images", RepresentationKind.IMAGE, RepresentationPurpose.SOURCE)
    cif = _representation(
        "cif", "CIF — Исходные изображения", RepresentationKind.VECTOR, RepresentationPurpose.VECTOR,
        source_image="source",
    )
    events = [_created_representation("source", "Марк"), _created_representation("cif", "Иван")]
    snapshot = _snapshot([source, cif], events)
    node = _node(snapshot, "cif")
    assert node.details["создан"] == NOW.isoformat()
    assert node.details["автор"] == "Иван"


def test_binary_series_node_carries_author_from_creation_event():
    source = _representation("source", "Images", RepresentationKind.IMAGE, RepresentationPurpose.SOURCE)
    binary = _representation(
        "binary", "Binary", RepresentationKind.IMAGE, RepresentationPurpose.BINARY, source_image="source",
    )
    events = [_created_representation("source", "Марк"), _created_representation("binary", "Ольга")]
    snapshot = _snapshot([source, binary], events)
    node = _node(snapshot, "binary")
    assert node.details["автор"] == "Ольга"


def test_artifact_series_output_node_carries_creation_and_author():
    source = _representation("source", "Images", RepresentationKind.IMAGE, RepresentationPurpose.SOURCE)
    events = [
        _created_representation("source", "Марк"),
        _job("dataset-job", "frames.dataset.prepare.v1", display_name="Пётр"),
    ]
    snapshot = _snapshot([source], events)
    node = _node(snapshot, "dataset-job:dataset")
    assert node.details["создан"] == NOW.isoformat()
    assert node.details["автор"] == "Пётр"


def test_job_node_carries_author_and_creation_timestamp():
    source = _representation("source", "Images", RepresentationKind.IMAGE, RepresentationPurpose.SOURCE)
    events = [
        _created_representation("source", "Марк"),
        _job("vectorize-job", "frames.vectorize.v1", display_name="Сидор"),
    ]
    snapshot = _snapshot([source], events)
    node = _node(snapshot, "vectorize-job")
    assert node.details["автор"] == "Сидор"
    assert node.details.get("создан") or node.details.get("время")


def test_series_node_without_creation_event_omits_author_gracefully():
    # No RepresentationCreated event for the source: author is left blank, never fabricated,
    # while the creation timestamp is still exposed.
    source = _representation("source", "Images", RepresentationKind.IMAGE, RepresentationPurpose.SOURCE)
    snapshot = _snapshot([source], [])
    node = _node(snapshot, "source")
    assert node.details["создан"] == NOW.isoformat()
    assert not node.details.get("автор")
