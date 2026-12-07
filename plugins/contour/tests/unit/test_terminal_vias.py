import pytest
from shapely import box
from shapely.affinity import rotate, scale, translate

from contour.topology_detectors import detect_topology


def test_missing_single_via_learned_from_equivalent_contact_landings():
    # Separate terminal pads at irregular spacings; these do not form a via array.
    ys = [10, 31, 69, 118]
    lower = {i: box(5, y, 35, y + 6) for i, y in enumerate(ys)}
    upper = {i: box(26, y - 3, 38, y + 9) for i, y in enumerate(ys)}
    vias = {i: box(31, y + 2, 33, y + 4) for i, y in enumerate(ys[:-1])}
    # A crossing halfway along a conductor does not resemble a terminal.
    upper[9] = box(10, 115, 16, 130)
    findings = detect_topology({"M1": lower, "M2": upper}, vias, via_layers=("M1", "M2"))
    missing = [f for f in findings if f.kind == "missing_via"]
    assert len(missing) == 1
    assert missing[0].xy == (32, 121)
    assert missing[0].evidence["matching_terminals"] == 3


def test_rotated_and_mirrored_landings_transfer_an_off_center_via():
    lower, upper, vias = {}, {}, {}
    centres = [(0, 0), (70, 8), (-25, 71), (68, 112)]
    for i, ((x, y), angle) in enumerate(zip(centres, (0, 40, -25, 115), strict=True)):

        def place(shape, i=i, angle=angle, x=x, y=y):
            mirrored = scale(shape, 1, -1 if i % 2 else 1, origin=(0, 0))
            return translate(rotate(mirrored, angle, origin=(0, 0)), xoff=x, yoff=y)

        lower[i] = place(box(-25, -3, 0, 3))
        upper[i] = place(box(-9, -5, 3, 7))
        via = place(box(-4, 0, -2, 2))
        if i < 3:
            vias[i] = via
    missing = [
        f for f in detect_topology({"A": lower, "B": upper}, vias, via_layers=("A", "B")) if f.kind == "missing_via"
    ]
    assert len(missing) == 1
    assert missing[0].patch.symmetric_difference(via).area < 1e-6


@pytest.mark.parametrize("reason", ["few_donors", "conflicting_offsets", "ambiguous_reflection", "different_landing"])
def test_without_consistent_comparable_donors_no_terminal_via_is_predicted(reason):
    rows = (3, 32, 77, 149)
    lower = {i: box(0, y, 35, y + 6) for i, y in enumerate(rows)}
    upper = {i: box(26, y - 3, 38, y + 9) for i, y in enumerate(rows)}
    vias = {i: box(31, y + 2, 33, y + 4) for i, y in enumerate(rows[:-1])}
    if reason == "few_donors":
        del vias[2]
    elif reason == "conflicting_offsets":
        vias[2] = translate(vias[2], xoff=-3)
    elif reason == "ambiguous_reflection":
        vias = {i: translate(shape, yoff=1.5) for i, shape in vias.items()}
    elif reason == "different_landing":
        upper[3] = box(24, rows[3] - 30, 45, rows[3] + 30)
    assert all(f.kind != "missing_via" for f in detect_topology({"A": lower, "B": upper}, vias, via_layers=("A", "B")))


def test_one_missing_contact_matching_both_array_and_terminal_is_reported_once():
    rows = (0, 20, 40, 60, 80, 100)
    lower = {i: box(0, y, 35, y + 6) for i, y in enumerate(rows)}
    upper = {i: box(26, y - 3, 38, y + 9) for i, y in enumerate(rows)}
    vias = {i: box(31, y + 2, 33, y + 4) for i, y in enumerate(rows) if y != 60}
    missing = [
        f for f in detect_topology({"A": lower, "B": upper}, vias, via_layers=("A", "B")) if f.kind == "missing_via"
    ]
    assert [f.xy for f in missing] == [(32, 63)]
