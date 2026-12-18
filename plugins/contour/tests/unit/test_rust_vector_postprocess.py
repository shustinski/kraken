import importlib

from contour.domain import PolygonData


def test_native_orphan_filter_preserves_island_order_and_identity():
    backend = importlib.import_module("contour._native.backend")
    root = PolygonData(id=8, points=[(0, 0), (10, 0), (0, 10)])
    hole = PolygonData(id=9, points=[(1, 1), (2, 1), (1, 2)], is_hole=True, parent_id=8)
    orphan = PolygonData(id=10, points=[(1, 1), (2, 1), (1, 2)], is_hole=True, parent_id=99)
    result = backend.pp_drop_orphans([root, orphan, hole])
    assert len(result) == 2
    assert result[0] is root
    assert result[1] is hole


def test_native_root_resolution_handles_missing_parent_and_cycles():
    backend = importlib.import_module("contour._native.backend")
    polygons = [PolygonData(id=i, parent_id=parent, points=[]) for i, parent in [(1, 2), (2, 1), (3, 99)]]
    assert backend.pp_root_map(polygons) == {1: 1, 2: 1, 3: 3}


def test_native_spike_cull_preserves_three_vertices():
    backend = importlib.import_module("contour._native.backend")
    ring = [(0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 3.0)]
    assert backend.pp_remove_spikes(ring, 100.0) == ring[1:]
