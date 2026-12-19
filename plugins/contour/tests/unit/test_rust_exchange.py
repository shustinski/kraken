"""CIF/CV geometry and cancellation contracts."""

from types import SimpleNamespace

import numpy as np
import pytest

from contour._native import backend

pytestmark = pytest.mark.fast


def test_linked_hole_split_does_not_need_python_geometry():
    points = [(0, 0), (10, 0), (10, 10), (8, 8), (8, 6), (6, 6), (6, 8), (8, 8), (10, 10), (0, 10)]
    outer, holes = backend.cif_split_rings(points)
    assert abs(backend.cif_signed_area(outer)) == 100
    assert [abs(backend.cif_signed_area(hole)) for hole in holes] == [4]


def test_closed_integer_and_float_rings_keep_original_rounding():
    assert backend.clean_ring([(0, 0), (0.75, 0), (1.5, 2), (0, 0)]) == [(0, 0), (1, 2)]
    assert backend.clean_ring([(0.0, 0.0), (0.75, 0), (1.5, 2), (0, 0)]) == [(0.0, 0.0), (0.75, 0), (1.5, 2)]
    assert backend.cv_ring([(1.5, -2.5), (2.5, 1), (0, 0)]) == [[2, -2], [2, 1], [0, 0], [2, -2]]
    assert backend.cv_box((-1.2, -1.8, 4.1, 5.0)) == (1, 1, 5, 7)
    assert backend.pixel_bounds(1.0, 5.0) == (-1.0, 4.0)


def test_stamp_clips_each_side_even_for_strided_views():
    parent = np.ones((8, 10), np.uint8)
    view = parent[::2, ::2]
    paint = np.full((3, 4), 255, np.uint8)
    backend.stamp_winding(view, paint, (-2, 2), 0)
    assert np.all(view[2:, :2] == 0)
    assert np.count_nonzero(parent == 0) == 4
    backend.stamp_winding(view, paint, (8, 8), 127)
    assert parent.max() == 1


def test_hole_comparison_ignores_out_of_frame_centers():
    cut = np.zeros((4, 5), np.uint8)
    drawn = np.ones_like(cut)
    holes = [SimpleNamespace(id=i, bbox=b) for i, b in enumerate([(0, 0, 1, 1), (-20, 0, 2, 2), (50, 1, 3, 3)])]
    assert backend.filled_hole_count(holes, cut, drawn) == 1


def test_cif_repair_batch_reports_changed_and_failed_and_checks_stop():
    from threading import Event

    stop = Event()
    published = []

    def worker(i):
        if i == 2:
            stop.set()
        return SimpleNamespace(
            changed=i == 1,
            error="decode" if i == 2 else None,
            checked_families=2,
            fixed_families=1,
            fixed_hole_regions=2,
            skipped_klayout_keyholes=0,
        )

    counts = backend.repair_cif_batch([0, 1, 2, 3], worker, stop, lambda i, r: published.append((i, r.changed)))
    assert published == [(1, False), (2, True), (3, False)]
    assert counts == (3, 6, 1, 1, 2, 0, 2, True)


def test_cif_body_preserves_orphans_boxes_and_stable_parent_order():
    from contour.domain import PolygonData
    from contour.serializers_parts.encode_parent_holes_link import _encode_parent_with_holes_link_path

    outer = PolygonData(2, [(0, 0), (20, 0), (20, 20), (0, 20)])
    hole = PolygonData(5, [(2, 2), (4, 2), (4, 4), (2, 4)], True, 2)
    other = PolygonData(4, [(12, 2), (14, 2), (14, 4), (12, 4)], True, 2)
    orphan = PolygonData(0, [(1, 0), (2, 1), (2, 0)], True)
    box = PolygonData(1, [(0, 0), (3, 0), (3, 5), (0, 5)], shape_hint="box")
    linked = _encode_parent_with_holes_link_path(outer, [other, hole])
    assert backend.cif_body([hole, orphan, other, outer, box], (20, 20), 8, lambda *_: None, lambda **_: None) == (
        "B 3 5 1 18;\n" + backend.cif_line(linked, False, 20, 20) + "\nP 1 20 2 19 2 20 1 20;\n"
    )
    assert backend.svg_ellipse(box) == (1.5, 2.5, 1.5, 2.5)


def test_integer_domain_keeps_fast_path_and_python_numeric_contract():
    large = 2**80 + 1
    points = [(large, 1), (2 - 1e-10, -2 + 1e-10)]
    assert backend.integer_points(points) == [(large, 1), (1, -1)]
    assert backend.integer_points([*points, (0.5, 1.5)]) == [(large, 1), (2, -2), (0, 2)]
    assert backend.integer_point((large, 0)) == (large, 0)
    assert backend.integer_point(("1.5", np.float32(-2.5))) == (2, -2)
    assert backend.json_points([(2 - 1e-10, -1.5)]) == [[2, -2]]
    assert backend.integer_coord(2**85) == 2**85
    with pytest.raises(ValueError):
        backend.integer_coord(float("nan"))
    with pytest.raises(OverflowError):
        backend.integer_points([(float("inf"), 1)])
