from contour._native import backend


def test_native_frame_neighbors_preserve_order_and_deduplicate():
    assert hasattr(backend, "frame_neighbors")
    assert backend.frame_neighbors(4, 12, 2, True, 3, 2) == [4, 3, 5, 2, 6, 1, 7, 10]
    assert backend.frame_neighbors(-1, 12, 2, True, 3, 2) == []


def test_native_frame_spatial_queries_and_radial_order():
    assert hasattr(backend, "frame_intersections")
    assert backend.frame_intersections(9, 3, (12, 12), (12.0, 0.0, 10.0, 10.0), 0) == [1]
    assert backend.frame_at_point((12.0, 5.0), (12, 12), (10, 10), (9, 3)) == 1
    assert backend.frame_at_point((11.0, 5.0), (12, 12), (10, 10), (9, 3)) is None
    assert backend.frame_radial_order([8, 0, 4, 1], 4, 3) == [4, 0, 1, 8]


def test_native_frame_follow_hysteresis_and_viewport_center_tie():
    assert hasattr(backend, "frame_follow")
    rects = [(0.0, 0.0, 10.0, 10.0), (10.0, 0.0, 10.0, 10.0)]
    assert backend.frame_follow(rects, (4.0, 0.0, 12.0, 10.0), 0, (1.10, 1e-6)) is None
    assert backend.frame_follow(rects, (7.0, 0.0, 12.0, 10.0), 0, (1.10, 1e-6)) == 1
