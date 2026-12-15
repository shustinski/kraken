"""Frame decorations read only selected data and retain historical publications."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from tests.test_quality_scoped_reads import store as store
from tests.test_work_orders import _project_with_frames, _service


@pytest.mark.parametrize("store", ("filesystem",), indirect=True)
def test_latest_analysis_keeps_generic_legacy_envelopes(store):
    from kraken_manager.application.frame_queries import latest_karakal_analysis

    layer, frame, run = (str(uuid4()) for _ in range(3))
    store.events.append(
        "legacy-publications",
        expected_revision=0,
        events=(
            {
                "event_type": "KarakalAnalysisPublished",
                "recorded_at": "2026-01-01T00:00:00+00:00",
                "payload": {
                    "run_id": run,
                    "layer_id": layer,
                    "publication_sequence": 1,
                    "frame_confidence": {frame: 0.5},
                },
            },
        ),
    )
    result = latest_karakal_analysis(None, store.project_id, layer, latest_event=store.events.latest_karakal_event)
    assert result.run_id == run and result.frame_confidence == {frame: 0.5}


def test_confidence_reads_latest_matching_publication_and_only_selected_keys(store):
    layer, frame, other = (str(uuid4()) for _ in range(3))
    start = datetime(2026, 1, 1, tzinfo=UTC)

    def publish(day, values, *, layer_id=layer):
        event = replace(
            store.envelope(store.issue()),
            stream_id=f"legacy-analysis:{uuid4()}",
            event_type="KarakalAnalysisPublished",
            recorded_at=start + timedelta(days=day),
            payload={"layer_id": layer_id, "frame_confidence": values},
        )
        store.append(event)
        return event

    first = publish(0, {frame: 0.2, other: 0.8})
    latest = publish(2, {other: 0.6})
    publish(3, {frame: 1.0}, layer_id=str(uuid4()))
    assert store.events.karakal_frame_confidence(store.project_id, layer, (frame,)) == {}
    assert store.events.karakal_frame_confidence(store.project_id, layer, (other,)) == {other: 0.6}
    assert store.events.karakal_frame_confidence(
        store.project_id,
        layer,
        (frame,),
        as_of=start + timedelta(days=1),
    ) == {frame: 0.2}
    assert store.events.karakal_frame_confidence(str(uuid4()), layer, (frame,)) == {}
    assert store.events.karakal_frame_confidence(store.project_id, layer, ()) == {}
    assert store.decoded == []
    assert store.events.latest_karakal_event(store.project_id, layer).event_id == latest.event_id
    assert (
        store.events.latest_karakal_event(
            store.project_id,
            layer,
            as_of=start + timedelta(days=1),
        ).event_id
        == first.event_id
    )
    assert len(store.decoded) == 2


def test_accepted_versions_respect_selection_and_cutoff_without_decoding_events(store):
    first, second, absent = (str(uuid4()) for _ in range(3))
    start = datetime(2026, 1, 1, tzinfo=UTC)
    store.append(replace(store.envelope(store.issue()), event_type="ReviewBatchAccepted", payload={}))
    for day, identifier in enumerate((first, second)):
        store.append(
            replace(
                store.envelope(store.issue()),
                event_type="ReviewBatchAccepted",
                recorded_at=start + timedelta(days=day),
                payload={"candidate_version_ids": [identifier]},
            )
        )
    assert store.events.accepted_review_versions(store.project_id, (second, absent)) == {second}
    assert store.events.accepted_review_versions(store.project_id, (first, second), as_of=start) == {first}
    assert store.events.accepted_review_versions(str(uuid4()), (first, second)) == set()
    assert store.events.accepted_review_versions(store.project_id, ()) == set()
    assert store.decoded == []


def test_single_frame_scopes_performers_batches_and_analysis(tmp_path, monkeypatch):
    from kraken_manager.domain.workflows import ReviewBatch
    from kraken_manager.infrastructure.filesystem import projection_store

    service = _service(tmp_path)
    owner, performer, project, layer, images, vectors = _project_with_frames(service, tmp_path / "source")
    target, other = (str(project.frame_id_at(x, 1)) for x in (1, 2))
    for x in (1, 2):
        service.create_review_batch(
            principal=owner.principal,
            project_id=project.id,
            layer_id=layer.id,
            image_representation_id=images.id,
            vector_representation_id=vectors.id,
            coordinates=((x, 1),),
            assignee_id=performer.id,
            instructions="Check",
            due_at=None,
            idempotency_key=f"review:{x}",
        )
    service.publish_karakal_analysis(
        principal=owner.principal,
        project_id=project.id,
        layer_id=layer.id,
        frame_confidence={target: 0.75, other: 0.25},
        report={},
        parameters={},
        plugin_version="test",
        idempotency_key="analysis",
    )
    expected = next(c for c in service.frame_cells(project.id, layer.id, vectors.id) if c.frame_id == target)
    original = projection_store.decode_model
    decoded = []

    def decode(model, payload):
        if model is ReviewBatch:
            assert any(item["frame_id"] == target for item in payload["items"])
            decoded.append(payload["id"])
        return original(model, payload)

    performers = service.list_performers
    calls = []

    def selected_performers(**filters):
        calls.append(filters)
        # A frame-scoped read must restrict every performer lookup (version authors by
        # principal, frame reviewers by performer); it must never load the whole roster.
        assert "principal_ids" in filters or "performer_ids" in filters, filters
        if "principal_ids" in filters:
            assert set(filters["principal_ids"]) == {str(owner.principal.id)}
        return performers(**filters)

    def no_history(*args, **kwargs):
        raise AssertionError("Frame reads must not replay project history")

    monkeypatch.setattr(service, "list_performers", selected_performers)
    monkeypatch.setattr(service, "history", no_history)
    monkeypatch.setattr(projection_store, "decode_model", decode)
    for options in ({"frame_id": target}, {"bounds": (1, 1, 1, 1)}):
        assert service.frame_cells(project.id, layer.id, vectors.id, **options) == (expected,)
    assert len(decoded) == 2
    assert calls, "a selected-frame read must query performers, not load nothing"
    queried = len(calls)
    assert service.frame_cells(project.id, layer.id, vectors.id, frame_id=str(uuid4())) == ()
    assert len(calls) == queried


@pytest.mark.parametrize("store", ("filesystem", "postgres"), indirect=True)
def test_review_frame_filter_applies_after_historical_head_selection(store, tmp_path):
    from kraken_manager.domain.selection import FrameRowRange, FrameSelectionV1
    from kraken_manager.domain.workflows import ReviewBatch, ReviewItem
    from kraken_manager.infrastructure.filesystem import SQLiteProjectionStore
    from kraken_manager.infrastructure.filesystem.event_store import FilesystemEventStore
    from kraken_manager.infrastructure.filesystem.unit_of_work import _StagedEventStore, _StagedProjectionStore
    from kraken_manager.infrastructure.postgres.projection_store import PostgresProjectionStore

    if isinstance(store.events, FilesystemEventStore):
        projection = SQLiteProjectionStore(tmp_path, store.project_id)

        def save(model, at):
            projection._save_typed("review_batch", model, recorded_at=at)
    else:
        projection = PostgresProjectionStore(store.events.engine)
        projection.metadata.create_all(store.events.engine)

        def save(model, at):
            projection._save("review_batch", model, recorded_at=at)

    start = datetime(2026, 1, 1, tzinfo=UTC)
    frame, other = str(uuid4()), str(uuid4())
    batch = ReviewBatch.create(
        project_id=store.project_id,
        layer_id=str(uuid4()),
        selection=FrameSelectionV1(row_ranges=(FrameRowRange(y=1, x_start=1, x_end=1),)),
        items=(ReviewItem(frame_id=frame, vector_version_id=str(uuid4()), vector_sha256="a" * 64),),
        assignee_id=str(uuid4()),
        created_by=str(uuid4()),
        created_at=start,
    )
    current = replace(
        batch, revision=1, items=(replace(batch.items[0], frame_id=other),), updated_at=start + timedelta(days=2)
    )
    save(batch, start)
    save(current, current.updated_at)
    cutoff = start + timedelta(days=1)
    assert projection.list_review_batches(store.project_id, frame_ids=(frame,)) == ()
    assert projection.list_review_batches(store.project_id, frame_ids=(other,)) == (current,)
    assert projection.list_review_batches(store.project_id, frame_ids=(frame,), as_of=cutoff) == (batch,)
    assert projection.list_review_batches(store.project_id, frame_ids=(other,), as_of=cutoff) == ()
    assert projection.list_review_batches(store.project_id, frame_ids=()) == ()
    if isinstance(projection, SQLiteProjectionStore):
        staged = _StagedProjectionStore(projection, _StagedEventStore(store.events))
        staged.save_review_batch(batch)
        assert staged.list_review_batches(store.project_id, frame_ids=(other,)) == ()
        assert staged.list_review_batches(store.project_id, frame_ids=(frame,)) == (batch,)
