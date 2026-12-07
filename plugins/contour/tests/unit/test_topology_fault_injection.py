"""Reproducible fault injection on one clean layout; metrics export with pytest --junitxml."""

from __future__ import annotations

import math

import pytest
from shapely import Point, box, union_all
from shapely.affinity import rotate, translate

from contour.topology_detectors import detect_topology


@pytest.mark.parametrize("angle", [0, 27, 90])
@pytest.mark.parametrize("kind", ["collinear_gap", "narrow_bridge", "missing_via", "shifted_via", "extra_via"])
def test_injected_fault_quality(kind, angle, record_property):
    rails = {1: box(5, 5, 70, 10), 2: box(5, 18, 70, 23), 3: box(5, 40, 70, 55)}
    upper = {4: box(5, 40, 70, 55), 5: box(30, 0, 35, 25)}
    vias = {i: box(x - 1, 46, x + 1, 48) for i, x in enumerate(range(12, 63, 10))}

    def scan():
        def place(layer):
            return {key: rotate(value, angle, origin=(0, 0)) for key, value in layer.items()}

        return detect_topology({"M1": place(rails), "M2": place(upper)}, place(vias), via_layers=("M1", "M2"))

    false_positives = len(scan())
    if kind == "collinear_gap":
        del rails[1]
        rails[6], rails[7] = box(5, 5, 29, 10), box(31, 5, 70, 10)
        site = (30, 7.5)
    elif kind == "narrow_bridge":
        rails[1] = union_all((rails[1], rails.pop(2), box(29, 9, 31, 19)))
        site = (30, 14)
    elif kind in ("missing_via", "shifted_via"):
        via = vias.pop(2)
        if kind == "shifted_via":
            vias[2] = translate(via, 1, 1)
        site = (32, 47)
    else:
        vias[99] = box(79, 10, 81, 12)
        site = (80, 11)
    expected = rotate(Point(site), angle, origin=(0, 0))
    findings = scan()
    matches = [f.kind == kind and math.dist(f.xy, expected.coords[0]) < 1 for f in findings]
    record_property("clean_false_positives", false_positives)
    record_property("recall", int(any(matches)))
    record_property("precision_at_1", int(bool(matches) and matches[0]))
    assert false_positives == 0
    assert matches and matches[0]
