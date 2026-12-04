from __future__ import annotations

import math

import pytest
from shapely import box, union_all
from shapely.affinity import rotate

from contour.topology_detectors import detect_topology


def _wire_fixture():
    return {
        1: box(0, 0, 16, 5),
        2: box(18, 0, 35, 5),
        3: box(50, 0, 70, 5),
        4: box(58, 7, 63, 24),
        5: union_all([box(0, 40, 16, 52), box(16, 45, 22, 47), box(22, 40, 37, 52)]),
        6: box(50, 40, 65, 50),
        7: box(65, 50, 80, 60),
        # Valid parallel rails, a wide unbroken trace and a nearby unrelated corner.
        8: box(0, 70, 80, 75),
        9: box(0, 77, 80, 82),
        10: box(82, 84, 98, 91),
    }


def test_wire_fixture_localization_recall_false_positives_and_top_precision():
    labels = {"collinear_gap": (17, 2.5), "t_gap": (60.5, 6), "narrow_bridge": (19, 46), "point_touch": (65, 50)}
    findings = detect_topology({"M1": _wire_fixture()}, {})
    matched = [f for f in findings if f.kind in labels and math.dist(f.xy, labels[f.kind]) < 1]
    recall = len({f.kind for f in matched}) / len(labels)
    false_positives = len(findings) - len(matched)
    assert recall == 1
    assert false_positives == 0
    assert sum(f in matched for f in findings[:3]) / 3 == 1
    assert all(f.patch.area > 0 and f.layer == "M1" and f.evidence for f in findings)
    gap = next(f for f in findings if f.kind == "collinear_gap")
    assert union_all([_wire_fixture()[1], gap.patch, _wire_fixture()[2]]).geom_type == "Polygon"
    bridge = next(f for f in findings if f.kind == "narrow_bridge")
    assert len(_wire_fixture()[5].difference(bridge.patch).geoms) == 2


def test_rotated_tracks_and_a_valid_thin_spur():
    metal = {i: rotate(g, 27, origin=(0, 0)) for i, g in _wire_fixture().items() if i <= 4}
    metal[11] = union_all([box(80, 80, 100, 100), box(100, 91, 110, 93)])
    assert sorted(f.kind for f in detect_topology({"M": metal}, {})) == ["collinear_gap", "t_gap"]


def _via(x, y):
    return box(x - 2, y - 2, x + 2, y + 2)


@pytest.mark.parametrize("transpose", [False, True])
def test_array_missing_shifted_and_unsupported_via(transpose):
    def coord(x, y):
        return (y, x) if transpose else (x, y)

    sites = [(0, 0), (10, 0), (30, 0), (40, 0), (0, 20), (10, 20), (22, 23), (30, 20), (40, 20), (60, 60)]
    vias = {i: _via(*coord(*site)) for i, site in enumerate(sites)}
    layers = {"M1": {0: box(-10, -10, 80, 80)}, "M2": {1: box(-8, -8, 48, 48)}}
    findings = detect_topology(layers, vias, via_layers=("M1", "M2"), via_layer="V12")
    assert sorted(f.kind for f in findings) == ["extra_via", "missing_via", "shifted_via"]
    missing, shifted, extra = (
        next(f for f in findings if f.kind == kind) for kind in ("missing_via", "shifted_via", "extra_via")
    )
    assert missing.xy == pytest.approx(coord(20, 0)) and missing.polygon_ids == ()
    assert shifted.xy == pytest.approx(coord(20, 20)) and shifted.old_xy == pytest.approx(coord(22, 23))
    assert shifted.polygon_ids == (6,) and extra.polygon_ids == (9,)
    assert all(f.layer == "V12" for f in findings)


def test_array_shift_along_pitch_and_unknown_adjacent_layer():
    vias = {i: _via(x, 0) for i, x in enumerate([0, 10, 22, 30, 40])}
    vias[99] = _via(80, 80)
    findings = detect_topology({"M1": {0: box(-10, -10, 50, 10)}}, vias, via_layers=("M1", "M2"))
    assert [(f.kind, f.xy) for f in findings] == [("shifted_via", (20, 0))]


def test_regular_contacts_and_no_array_extrapolation():
    vias = {i: _via(x, y) for i, (x, y) in enumerate([(0, 0), (10, 0), (20, 0), (0, 10), (10, 10)])}
    coverage = {0: box(-5, -5, 30, 30)}
    assert detect_topology({"M1": coverage, "M2": coverage}, vias, via_layers=("M1", "M2")) == []


def test_via_coverage_uses_footprint_and_subtracts_pad_holes():
    lower = box(-25, -25, 30, 30).difference(box(0, 0, 12, 12))
    upper = box(-25, -25, 30, 30)
    findings = detect_topology(
        {"L": {1: lower}, "U": {2: upper}}, {7: _via(-1, 6), 8: _via(6, 6)}, via_layers=("L", "U")
    )
    assert {(f.kind, f.polygon_ids) for f in findings} == {("shifted_via", (7,)), ("extra_via", (8,))}
    shifted = next(f for f in findings if f.kind == "shifted_via")
    assert lower.covers(shifted.patch)


def test_rotated_array_and_extra_contact_inside_an_established_pitch():
    sites = [(0, 0), (10, 0), (30, 0), (40, 0), (0, 30), (10, 30), (15, 30), (20, 30), (30, 30)]
    vias = {key: rotate(_via(*site), 31, origin=(0, 0)) for key, site in enumerate(sites)}
    findings = detect_topology({}, vias)
    assert sorted(f.kind for f in findings) == ["extra_via", "missing_via"]
    assert next(f for f in findings if f.kind == "extra_via").polygon_ids == (6,)


def test_partial_support_on_an_exactly_fitting_track_still_offers_shift():
    findings = detect_topology(
        {"L": {1: box(-10, -2, 10, 2)}, "U": {2: box(-10, -10, 10, 10)}}, {7: _via(0, 1)}, via_layers=("L", "U")
    )
    assert [(f.kind, f.xy) for f in findings] == [("shifted_via", (0, 0))]


def test_cancelled_scan_returns_no_partial_review():
    from concurrent.futures import CancelledError

    with pytest.raises(CancelledError):
        detect_topology({"M": _wire_fixture()}, {}, cancelled=lambda: True)


def test_bridge_encoded_as_a_separate_cif_polygon_between_two_tracks():
    metal = {1: box(0, 0, 70, 6), 2: box(0, 12, 70, 18), 3: box(30, 5, 32, 13)}
    findings = detect_topology({"M1": metal}, {}, bridge_width=3)
    bridges = [f for f in findings if f.kind == "narrow_bridge"]
    assert len(bridges) == 1
    assert bridges[0].polygon_ids == (3,)
    assert bridges[0].patch.equals(box(30, 6, 32, 12))


def test_partly_covered_oversized_via_is_reviewed_even_if_no_shift_can_fit():
    findings = detect_topology(
        {"L": {1: box(-10, -1, 10, 1)}, "U": {2: box(-10, -10, 10, 10)}}, {7: _via(0, 0)}, via_layers=("L", "U")
    )
    assert [(f.kind, f.evidence["pad_coverage"]) for f in findings] == [("extra_via", 0.5)]
