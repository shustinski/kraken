import numpy as np
import pytest
from shapely import LineString, box

from contour.topology_evidence import (
    CellInstance,
    FunctionPin,
    GeometryObservation,
    MaskObservation,
    ShiftObservation,
    TopologyEvidence,
    systematic_seam_offsets,
)


def test_reference_finds_normal_width_bridge_and_enclosed_extra_via():
    actual = {"M1": {1: box(0, 0, 12, 4)}, "V1": {2: box(5, 1, 7, 3)}}
    intended = {"M1": {3: box(0, 0, 4, 4), 4: box(8, 0, 12, 4)}, "V1": {}}
    ref = GeometryObservation("registered CIF", intended, box(-12, -12, 24, 16))
    engine = TopologyEvidence(actual, via_layer="V1", references=[ref])
    found = {f.kind: f for f in engine.reference_differences()}
    assert set(found) == {"extra_metal", "extra_via"}
    assert found["extra_metal"].patch.equals(box(4, 0, 8, 4))
    assert found["extra_metal"].polygon_ids == (1,)
    evidence = engine.assess("extra_via", "V1", found["extra_via"].patch)
    assert evidence["support_count"] == 1
    assert evidence["matches"][0]["source"] == "registered CIF"


def test_missing_layer_or_partial_coverage_never_votes_for_absence():
    via = box(4, 1, 6, 3)
    actual = {"M1": {1: box(0, 0, 12, 4)}, "V1": {2: via}}
    missing_layer = GeometryObservation("unknown via layer", {"M1": actual["M1"]}, box(-5, -5, 20, 10))
    partial = GeometryObservation("partial frame", {"M1": actual["M1"], "V1": {}}, box(0, 0, 5, 5))
    engine = TopologyEvidence(actual, via_layer="V1", references=[missing_layer, partial])
    assert list(engine.reference_differences()) == []
    assert engine.assess("extra_via", "V1", via)["support_count"] == 0


def test_repeated_cell_matches_rotated_geometry_outside_mask_and_counts_independent_instances():
    # First cell has an L in its upper left corner. Its peer has the same L
    # rotated a quarter turn clockwise about its own centre (30, 10).
    wires = {
        1: box(2, 2, 5, 12),
        2: box(2, 9, 10, 12),
        3: box(28, 2, 38, 5),
        4: box(28, 2, 31, 10),
    }
    layers = {"M1": wires, "V1": {9: box(35, 2, 37, 4)}}
    cells = [CellInstance("shape-A", "u1", box(0, 0, 20, 20)), CellInstance("shape-A", "u2", box(20, 0, 40, 20))]
    pin = FunctionPin("u1", "A", "input", "V1", (3, 4))
    engine = TopologyEvidence(layers, via_layer="V1", cells=cells, pins=[pin])
    evidence = engine.assess("missing_via", "V1", box(2, 3, 4, 5))
    assert evidence["support_count"] == 1
    assert evidence["matches"][0]["source"] == "u2"
    assert evidence["matches"][0]["context_iou"] == pytest.approx(1.0)
    assert evidence["pins"] == [{"instance": "u1", "name": "A", "role": "input"}]


def test_independent_mask_distinguishes_presence_absence_and_nodata():
    site = box(3, 3, 5, 5)
    foreground = np.zeros((8, 8), dtype=bool)
    foreground[3:5, 3:5] = True
    valid = np.ones_like(foreground)
    valid[3, 3] = False
    engine = TopologyEvidence(
        {"M1": {}},
        observations=[
            MaskObservation("mask", "M1", foreground),
            MaskObservation("unknown", "M1", foreground, valid=valid),
            MaskObservation("clear", "M1", ~foreground),
        ],
    )
    evidence = engine.assess("collinear_gap", "M1", site)
    assert evidence["support_count"] == 1
    assert evidence["contradiction_count"] == 1
    assert {m["source"] for m in evidence["matches"]} == {"mask", "clear"}


def test_seam_requires_multiple_distinct_sites_with_consistent_offsets():
    seam = LineString([(10, 0), (10, 40)])
    shifts = [ShiftObservation((10, y), (12, y)) for y in (5, 15, 25)]
    shifts.extend([ShiftObservation((10, 35), (8, 35)), ShiftObservation((22, 10), (24, 10)), shifts[0]])
    groups = systematic_seam_offsets(shifts, {"seam": seam}, distance=2, tolerance=0.25)
    assert len(groups) == 1
    assert groups[0]["offset"] == (2, 0)
    assert groups[0]["sites"] == [(10, 5), (10, 15), (10, 25)]


def test_search_finds_reflected_defective_cell_and_transfers_typed_pin():
    from contour.topology_evidence import find_cell_instances, transfer_pins

    layers = {
        "M1": {1: box(2, 3, 8, 5), 2: box(3, 5, 5, 12), 3: box(52, 3, 58, 5), 4: box(55, 5, 57, 12)},
        "V1": {5: box(3, 3, 4, 4)},
    }
    exemplar = CellInstance("layout-A", "original", box(0, 0, 20, 20))
    copies = find_cell_instances(layers, exemplar, limit=None)
    assert len(copies) == 1
    copy = copies[0]
    assert copy.bounds.equals(box(40, 0, 60, 20))
    assert copy.orientation == "mirror_r0"
    pin = FunctionPin("original", "Y", "output", "M1", (3, 4))
    assert transfer_pins(exemplar, copy, [pin]) == (FunctionPin(copy.instance, "Y", "output", "M1", (57, 4)),)
    result = list(TopologyEvidence(layers, via_layer="V1", cells=[exemplar, copy]).reference_differences())
    assert [(r.kind, r.patch.bounds) for r in result] == [("missing_via", (56, 3, 57, 4))]


def test_peer_discovery_finds_bridge_in_instance_without_detector_or_vias():
    exemplar = CellInstance("pair", "canonical", box(0, 0, 30, 20))
    copy = CellInstance("pair", "copy", box(40, 0, 70, 20))
    conductors = {
        1: box(2, 2, 26, 6),
        2: box(2, 9, 15, 13),
        3: box(42, 2, 66, 6),
        4: box(42, 9, 55, 13),
        5: box(48, 6, 52, 9),
    }
    detected = list(TopologyEvidence({"M1": conductors}, cells=[exemplar, copy]).reference_differences())
    assert [(r.kind, r.patch.bounds) for r in detected] == [("extra_metal", (48, 6, 52, 9))]


def test_cancel_matching_before_full_frame_comparison():
    from concurrent.futures import CancelledError

    from contour.topology_evidence import find_cell_instances

    c = CellInstance("a", "U1", box(0, 0, 5, 5))
    with pytest.raises(CancelledError):
        find_cell_instances({"M1": {}}, c, cancelled=lambda: True)
    e = TopologyEvidence({"M1": {}}, cells=[c])
    with pytest.raises(CancelledError):
        list(e.reference_differences(cancelled=lambda: True))


def test_duplicate_placements_of_one_physical_peer_cannot_multiply_votes():
    cells = [
        CellInstance("shape", "target", box(0, 0, 10, 10)),
        CellInstance("shape", "p1", box(20, 0, 30, 10)),
        CellInstance("shape", "p1-copy", box(20, 0, 30, 10)),
        CellInstance("shape", "p2", box(40, 0, 50, 10)),
    ]
    layers = {
        "M1": {i: box(x + 1, 1, x + 5, 3) for i, x in enumerate((0, 20, 40))},
        "V1": {1: box(21, 1, 22, 2), 2: box(41, 1, 42, 2)},
    }
    evidence = TopologyEvidence(layers, cells=cells).assess("missing_via", "V1", box(1, 1, 2, 2))
    assert evidence["support_count"] == 2
    assert [m["source"] for m in evidence["matches"]] == ["p1", "p2"]
