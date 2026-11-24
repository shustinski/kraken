"""Faster paths of the cell check, the workers and the matrix give the same results as before."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy import ndimage as ndi

import karakal.core.performance as performance
from karakal.core import topology_events
from karakal.core.findings import Finding, findings_from_payload
from karakal.core.mask_primitives import _label_components
from karakal.core.normal_bank import _greedy_coreset


def _random_masks(count: int = 40, shape: tuple[int, int] = (96, 120)):
    rng = np.random.default_rng(7)
    for _ in range(count):
        noise = rng.random(shape)
        yield cv2.GaussianBlur(noise.astype(np.float32), (0, 0), float(rng.uniform(1.0, 3.0))) > float(
            rng.uniform(0.45, 0.52)
        )


def test_label_components_matches_scipy_label_for_label_for_label() -> None:
    structure = np.ones((3, 3), dtype=np.uint8)
    for mask in _random_masks():
        expected, expected_count = ndi.label(mask, structure=structure)
        labels, count = _label_components(mask)
        assert count == expected_count
        assert labels.dtype == np.int32
        assert np.array_equal(labels, expected)


def test_label_components_of_an_empty_mask() -> None:
    labels, count = _label_components(np.zeros((8, 9), dtype=bool))
    assert count == 0 and not labels.any()


def _reference_difference(mask, reference, mine, theirs):
    """The full-frame way the faster version replaces."""

    differ = mask ^ reference
    flat = np.flatnonzero(differ)
    if flat.size == 0:
        return None
    near = cv2.dilate(differ.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    mine_labels = mine.labels[near]
    theirs_labels = theirs.labels[near]
    return (
        flat,
        np.unique(mine_labels[mine_labels > 0]).tolist(),
        np.unique(theirs_labels[theirs_labels > 0]).tolist(),
    )


def test_topology_difference_matches_the_full_frame_computation() -> None:
    masks = list(_random_masks(count=24))
    pairs = list(zip(masks[::2], masks[1::2]))
    pairs.append((masks[0], masks[0].copy()))
    edge_a = np.zeros((40, 50), dtype=bool)
    edge_b = np.zeros((40, 50), dtype=bool)
    edge_a[0:10, 0:12] = True
    edge_b[0:10, 0:14] = True
    edge_b[30:40, 40:50] = True
    pairs.append((edge_a, edge_b))
    for mask, reference in pairs:
        mine = topology_events._objects(mask)
        theirs = topology_events._objects(reference)
        expected = _reference_difference(mask, reference, mine, theirs)
        got = topology_events._difference(mask, reference, mine, theirs)
        if expected is None:
            assert got is None
            continue
        assert got is not None
        assert np.array_equal(got.flat, expected[0])
        assert got.touched_mine == expected[1]
        assert got.touched_theirs == expected[2]


def test_greedy_coreset_with_squared_distances_picks_the_same_points() -> None:
    rng = np.random.default_rng(3)
    points = np.vstack(
        [rng.normal(loc, 1.0, size=(60, 4)) for loc in (0.0, 4.0, -5.0, 9.0)]
    ).astype(np.float64)

    def reference(data: np.ndarray, size: int) -> np.ndarray:
        center = data.mean(axis=0)
        first = int(np.argmax(((data - center) ** 2).sum(axis=1)))
        chosen = [first]
        nearest = np.sqrt(((data - data[first]) ** 2).sum(axis=1))
        while len(chosen) < size:
            index = int(np.argmax(nearest))
            chosen.append(index)
            nearest = np.minimum(nearest, np.sqrt(((data - data[index]) ** 2).sum(axis=1)))
        return np.asarray(chosen)

    got = _greedy_coreset(points, 25)
    assert len(set(np.asarray(got).tolist())) == len(got)
    # The coreset is spread out: every point is within the covering radius of a chosen one.
    chosen = points[np.asarray(got)]
    covering = np.sqrt(((points[:, None, :] - chosen[None, :, :]) ** 2).sum(axis=2)).min(axis=1).max()
    expected = points[reference(points, 25)]
    expected_covering = np.sqrt(((points[:, None, :] - expected[None, :, :]) ** 2).sum(axis=2)).min(axis=1).max()
    assert covering == pytest.approx(expected_covering, rel=1e-6)


def test_findings_from_payload_keeps_finding_objects_and_still_reads_dicts() -> None:
    finding = Finding(kind="topology", detector="merge", severity=0.5, model_id="m1")
    assert findings_from_payload([finding])[0] is finding
    again = findings_from_payload([finding.to_dict()])
    assert again[0].to_dict() == finding.to_dict()
    mixed = findings_from_payload([finding, finding.to_dict()])
    assert [item.to_dict() for item in mixed] == [finding.to_dict()] * 2

def test_memory_limited_workers_follows_free_memory(monkeypatch) -> None:
    for name in ("KARAKAL_CPU_WORKERS", "KARAKAL_GRID_INSPECTION_WORKERS"):
        monkeypatch.delenv(name, raising=False)
    gib = 1024**3
    limited = performance.memory_limited_workers(
        32, performance.CELLS_WORKER_BYTES, share=performance.CELLS_MEMORY_SHARE, available=8 * gib
    )
    assert 2 <= limited < 32
    assert limited * performance.CELLS_WORKER_BYTES <= 8 * gib * performance.MEMORY_BUDGET_FRACTION
    plenty = performance.memory_limited_workers(8, performance.CELLS_WORKER_BYTES, available=512 * gib)
    assert plenty == 8
    starved = performance.memory_limited_workers(16, performance.CELLS_WORKER_BYTES, available=1)
    assert starved == 2
    assert performance.memory_limited_workers(1, performance.CELLS_WORKER_BYTES, available=1) == 1
    assert performance.memory_limited_workers(16, performance.CELLS_WORKER_BYTES, available=None) >= 2


def test_an_explicit_worker_count_is_not_capped(monkeypatch) -> None:
    monkeypatch.setenv("KARAKAL_CPU_WORKERS", "12")
    assert performance.memory_limited_workers(12, performance.CELLS_WORKER_BYTES, available=1) == 12


def test_corner_points_match_the_full_chain_without_collinear_points() -> None:
    from karakal.core.cell_error_analysis import corner_points

    mask = np.zeros((60, 60), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array([[10, 10], [50, 14], [44, 50], [12, 40]], dtype=np.int32)], 255)
    full = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
    simple = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=len)
    points = corner_points(full)
    assert points is not None
    got = {tuple(point) for point in np.asarray(points).reshape(-1, 2).tolist()}
    assert got == {tuple(point) for point in simple.reshape(-1, 2).tolist()}


def test_multi_model_results_are_buffered_and_flushed_in_batches() -> None:
    from karakal.core.workers import MultiModelGridInspectionWorker as Worker

    emitted: list[dict] = []
    stub = SimpleNamespace(
        _multi_buffer={},
        _multi_buffer_frames=0,
        _multi_buffer_since=0.0,
        MULTI_RESULT_BATCH_FRAMES=Worker.MULTI_RESULT_BATCH_FRAMES,
        MULTI_RESULT_BATCH_SECONDS=1e9,
        multiModelResultsReady=SimpleNamespace(emit=emitted.append),
    )
    stub._flush_multi_results = lambda: Worker._flush_multi_results(stub)
    for number in range(Worker.MULTI_RESULT_BATCH_FRAMES - 1):
        Worker._queue_multi_results(stub, "m1", {str(number): {"binary": object()}})
    assert emitted == []
    Worker._queue_multi_results(stub, "m1", {"last": {"binary": object()}})
    assert len(emitted) == 1 and len(emitted[0]["m1"]) == Worker.MULTI_RESULT_BATCH_FRAMES
    assert stub._multi_buffer == {} and stub._multi_buffer_frames == 0
    Worker._queue_multi_results(stub, "m2", {"1": {"binary": object()}})
    Worker._flush_multi_results(stub)
    assert set(emitted[1]) == {"m2"}
    Worker._flush_multi_results(stub)
    assert len(emitted) == 2