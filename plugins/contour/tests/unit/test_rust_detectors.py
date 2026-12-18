from contour._native import backend


def test_native_topology_rows_and_sites():
    assert callable(getattr(backend, "topology_rows", None))
    centers = {1: (0.0, 0.0), 2: (10.0, 0.0), 3: (30.0, 0.0), 4: (40.0, 0.0)}
    assert backend.topology_rows(centers, 0, 1.0) == [[1, 2, 3, 4]]
    assert ((20.0, 0.0), 10.0, 2, 2) in backend.topology_array_sites([1, 2, 3, 4], centers, centers, 0)


def test_native_trace_query_rejects_invalid_distance():
    import pytest
    from shapely import box

    from contour.topology_trace import TraceIndex

    index = TraceIndex([])
    for distance in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            index.query("M1", box(0, 0, 1, 1), distance)
    assert index.query("M1", box(0, 0, 1, 1), 0) == ()


def test_reference_iterator_stops_before_later_shape_and_cancels_on_resume():
    from concurrent.futures import CancelledError

    import pytest
    from shapely import box

    from contour.topology_evidence import GeometryObservation, TopologyEvidence

    calls = []

    def cancelled():
        calls.append(True)
        return len(calls) >= 3

    observation = GeometryObservation("empty", {"M1": {}}, box(-10, -10, 100, 100))
    engine = TopologyEvidence({"M1": {1: box(0, 0, 2, 2), 2: box(10, 0, 12, 2)}}, references=[observation])
    iterator = engine.reference_differences(cancelled=cancelled)
    assert calls == []
    assert next(iterator).kind == "extra_metal"
    assert len(calls) == 2
    with pytest.raises(CancelledError):
        next(iterator)


def test_peer_iterator_does_not_evaluate_next_cell_before_resume():
    from concurrent.futures import CancelledError

    import pytest
    from shapely import box

    from contour.topology_evidence import CellInstance, TopologyEvidence

    cells = [CellInstance("pair", str(i), box(40 * i, 0, 40 * i + 30, 20), "r0") for i in range(3)]
    shapes = {}
    for i in range(3):
        x = 40 * i
        shapes[3 * i + 1] = box(x + 2, 2, x + 26, 6)
        shapes[3 * i + 2] = box(x + 2, 9, x + 15, 13)
        if i:
            shapes[3 * i + 3] = box(x + 8, 6, x + 12, 9)
    calls = []

    def cancelled():
        calls.append(True)
        return len(calls) >= 3

    engine = TopologyEvidence({"M1": shapes}, cells=cells)
    iterator = engine.peer_differences(cancelled=cancelled)
    assert calls == []
    assert next(iterator).kind == "extra_metal"
    assert len(calls) == 2
    with pytest.raises(CancelledError):
        next(iterator)


def test_peer_iterator_yields_before_computing_second_residual_in_same_cell():
    from shapely import box

    from contour.topology_evidence import CellInstance, TopologyEvidence

    cells = [
        CellInstance("pair", "source", box(0, 0, 30, 20), "r0"),
        CellInstance("pair", "target", box(40, 0, 70, 20), "r0"),
    ]
    shapes = {
        1: box(2, 2, 26, 6),
        2: box(2, 9, 15, 13),
        3: box(42, 2, 66, 6),
        4: box(42, 9, 55, 13),
        5: box(48, 6, 50, 9),
        6: box(52, 6, 54, 9),
    }
    engine = TopologyEvidence({"M1": shapes}, cells=cells)
    original = engine._data.hits
    calls = []

    def hits(layer, patch):
        calls.append(patch.bounds)
        return original(layer, patch)

    engine._data.hits = hits
    iterator = engine.peer_differences()
    assert next(iterator).kind == "extra_metal"
    assert len(calls) == 1
    assert next(iterator).kind == "extra_metal"
    assert len(calls) == 2


def test_detector_accepts_read_only_mapping_inputs():
    from types import MappingProxyType

    from contour.topology_detectors import detect_topology

    assert detect_topology(MappingProxyType({}), MappingProxyType({})) == []
