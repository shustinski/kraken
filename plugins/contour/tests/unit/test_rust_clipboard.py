from shapely.geometry import box

from contour._native import backend


def test_clipboard_native_clipping_and_merge_preserve_geos_coordinates():
    assert hasattr(backend, "clipboard_clip")
    source = box(-2, -2, 8, 8).difference(box(2, 2, 4, 4))
    expected = source.intersection(box(0, 0, 6, 6))
    from shapely import make_valid, unary_union

    assert backend.clipboard_clip(source, (0.0, 0.0, 6.0, 6.0)).wkb == unary_union(make_valid(expected)).wkb
    other = box(5, 5, 9, 9)
    assert backend.clipboard_merge(source, other).wkb == unary_union(make_valid(source.union(other))).wkb


def test_clipboard_grid_negative_and_inclusive_boundary():
    assert hasattr(backend, "clipboard_grid")
    assert backend.clipboard_grid((-10, -10, 10, 10), 10.0, 0.0) == [(-1, -1), (-1, 0), (0, -1), (0, 0)]


def test_clipboard_buffered_intersection():
    assert hasattr(backend, "clipboard_buffered")
    shape = box(0, 0, 2, 2)
    assert backend.clipboard_buffered(shape).wkb == shape.buffer(1e-7).wkb
    assert backend.clipboard_intersects(shape, box(2, 0, 3, 1))


def test_clipboard_geometry_helpers():
    assert backend.clipboard_distance((2.0, 3.0), (0.0, 0.0), (4.0, 0.0)) == 3.0
    assert backend.clipboard_points_rect([(2.0, 3.0), (7.0, 9.0)], (0, 0, 0, 0)) == (2.0, 3.0, 5.0, 6.0)
    assert backend.clipboard_center([(-5, -5, 10, 10), (10, 10, 2, 2)]) == (3.5, 3.5)
    assert backend.clipboard_bbox_distance((0, 0, 1, 1), (4, 5, 1, 1)) == 25.0
    assert backend.clipboard_label((0.0, 0.0), (10.0, 0.0)) == (5.0, -14.0)
    assert backend.clipboard_label((2.0, 3.0), (2.0, 3.0)) == (8.0, -13.0)
    assert backend.clipboard_centered((5.0, 5.0), 0.0, 4.0) == (4.5, 3.0, 1.0, 4.0)
    assert backend.clipboard_clip_bbox((-5, -5, 20, 20), (0.0, 0.0, 10.0, 10.0)) == (0, 0, 10, 10)


def test_clipboard_color_assignment_is_deterministic():
    assert hasattr(backend, "clipboard_colors")
    from types import SimpleNamespace

    items = [
        SimpleNamespace(id=i, bbox=(0, 0, 2, 2), is_hole=False, category="conductor", parent_id=None) for i in (1, 2)
    ]
    items.append(SimpleNamespace(id=3, bbox=(0, 0, 1, 1), is_hole=True, category="conductor", parent_id=1))
    assert backend.clipboard_colors(items, (100.0, 100.0), ["#000000", "#ffffff"]) == {
        1: "#ffffff",
        2: "#000000",
        3: "#ffffff",
    }
