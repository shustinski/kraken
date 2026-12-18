import importlib.util


def get_backend():
    assert importlib.util.find_spec("contour._native.backend") is not None, "Rust backend is required"
    from contour._native import backend

    return backend


def test_native_metrics_degenerate_and_closed_bounds():
    backend = get_backend()
    assert hasattr(backend, "polygon_metrics")
    assert backend.polygon_metrics([]) == (0.0, 0.0, (0, 0, 0, 0))
    assert backend.polygon_metrics([(2.2, -1.2)]) == (0.0, 0.0, (2, -2, 1, 1))
    assert backend.polygon_metrics([(0.0, 0.0), (3.0, 4.0)]) == (0.0, 10.0, (0, 0, 3, 4))
    assert backend.polygon_metrics([(0.0, 0.0), (3.0, 0.0), (3.0, 4.0), (0.0, 4.0)]) == (12.0, 14.0, (0, 0, 4, 5))


def test_native_grid_mutation_and_negative_boundary():
    backend = get_backend()
    assert hasattr(backend, "PolygonSpatialIndex")
    index = backend.PolygonSpatialIndex(10.0)
    index.upsert(5, (-10.0, -10.0, 10.0, 10.0))
    assert index.query_bbox((0.0, 0.0, 1.0, 1.0), 0.0) == {5}
    index.upsert(5, (100.0, 100.0, 1.0, 1.0))
    assert index.query_bbox((0.0, 0.0, 1.0, 1.0), 0.0) == set()
    assert index.query_point(100.0, 100.0, 0.0) == {5}
    index.remove(5)
    assert index.query_point(100.0, 100.0, 0.0) == set()
    index.upsert(6, (0.0, 0.0, 1.0, 1.0))
    index.clear()
    assert index.query_point(0.0, 0.0, 0.0) == set()


def test_native_ring_operations():
    backend = get_backend()
    assert hasattr(backend, "ring_valid_small")
    square = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
    assert backend.ring_valid_small(square)
    assert not backend.ring_valid_small([(0.0, 0.0), (4.0, 4.0), (0.0, 4.0), (4.0, 0.0)])
    assert backend.ring_repeated([*square, square[0]]) is False
    assert backend.ring_repeated([*square, square[1]]) is True
    assert backend.ring_vertex_move(square, -1) is False
    assert backend.ring_vertex_move(square, 1) is True
    assert backend.ring_edge_move(square, 1) is True
    assert backend.ring_open_last([(0.0, 0.0), (4.0, 4.0), (0.0, 4.0), (4.0, 0.0)]) is False
    assert backend.ring_collapse([(0.0, 0.0), (2.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)], True, 3) == square


def test_native_contacts_overlap_distance_and_edge_touch():
    backend = get_backend()
    assert hasattr(backend, "ContactSpatialIndex")
    index = backend.ContactSpatialIndex(10.0, 64.0)
    index.add(0.0, 0.0, (-1.0, -1.0, 2.0, 2.0))
    assert index.conflicts(9.0, 0.0, (8.0, -1.0, 2.0, 2.0))
    assert not index.conflicts(10.0, 0.0, (9.0, -1.0, 2.0, 2.0))
    index = backend.ContactSpatialIndex(0.0, 64.0)
    index.add(0.0, 0.0, (-1.0, -1.0, 2.0, 2.0))
    assert not index.conflicts(2.0, 0.0, (1.0, -1.0, 2.0, 2.0))
    assert index.conflicts(1.0, 0.0, (0.0, -1.0, 2.0, 2.0))
    assert not index.conflicts(0.0, 0.0, (0.0, 0.0, 0.0, 0.0))


def test_native_geos_offset_and_large_ring_validation():
    backend = get_backend()
    assert hasattr(backend, "buffer_ring")
    ring = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
    assert set(backend.buffer_ring(ring, 1.0)) == {(-1.0, -1.0), (-1.0, 5.0), (5.0, 5.0), (5.0, -1.0)}
    assert backend.buffer_ring(ring, -3.0) is None
    assert backend.ring_valid_geos(ring)
    assert not backend.ring_valid_geos([(0.0, 0.0), (4.0, 4.0), (0.0, 4.0), (4.0, 0.0)])


def test_native_hover_preserves_holes_and_smallest_area():
    from contour.domain import PolygonData

    backend = get_backend()
    assert hasattr(backend, "resolve_hover")
    outer = PolygonData(1, [(0, 0), (10, 0), (10, 10), (0, 10)], area=100)
    hole = PolygonData(2, [(2, 2), (8, 2), (8, 8), (2, 8)], is_hole=True, parent_id=1, area=36)
    assert backend.resolve_hover({1: outer, 2: hole}, {1: [hole]}, 3.0, 3.0, None) == 2
    assert backend.resolve_hover({1: outer, 2: hole}, {1: [hole]}, 1.0, 1.0, None) == 1
    assert backend.resolve_hover({1: outer, 2: hole}, {1: [hole]}, 20.0, 20.0, None) is None


def test_native_offset_preserves_metadata_and_category():
    from contour.domain import PolygonData

    backend = get_backend()
    assert hasattr(backend, "offset_conductors")
    ring = [(0, 0), (4, 0), (4, 4), (0, 4)]
    polygons = [PolygonData(1, ring, recognition_score=92), PolygonData(2, ring, category="via")]
    result = backend.offset_conductors(polygons, 1.0)
    assert result[0].area == 36
    assert result[0].recognition_score == 92
    assert result[1].points == ring
    assert result[1] is not polygons[1]
    assert polygons[0].points == ring


def test_native_integer_points_preserves_rounding_and_integer_fast_path():
    backend = get_backend()
    assert hasattr(backend, "integer_points")
    assert backend.integer_points([(0.5, 1.5), (2.5, -1.5)]) == [(0, 2), (2, -2)]
    assert backend.integer_points([(0.9999999999, 2.0)]) == [(0, 2)]
    assert backend.integer_points([(10**30, 0)]) == [(10**30, 0)]


def test_native_repeated_vertices_keep_large_finite_coordinates_distinct():
    backend = get_backend()
    assert not backend.ring_repeated([(1e15, 0.0), (2e15, 0.0), (3e15, 1.0)])
