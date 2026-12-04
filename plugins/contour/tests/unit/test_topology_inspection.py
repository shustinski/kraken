from threading import Event

from PIL import Image, ImageDraw

from contour.application.topology_inspection import inspect_frame
from contour.domain import PolygonData


def _wire(i, x, y):
    return PolygonData(i, [(x, y), (x + 20, y), (x + 20, y + 4), (x, y + 4)])


def test_independent_mask_prioritizes_supported_gap(tmp_path):
    wires = [_wire(1, 5, 5), _wire(2, 27, 5), _wire(3, 5, 30), _wire(4, 27, 30)]
    mask = Image.new("L", (70, 50))
    ImageDraw.Draw(mask).rectangle((5, 30, 47, 34), fill=255)
    path = tmp_path / "metal.png"
    mask.save(path)
    report = inspect_frame(wires, "tile", (0, 0, 70, 50), None, None, 4, 3, Event(), mask=path)
    assert len(report.findings) == 2
    assert report.findings[0].polygon_ids == (3, 4)
    assert "metal.png" in report.reasons[0]


def test_frame_edge_and_repeated_intentional_gaps_are_explained():
    wires = [_wire(i * 2 + j + 1, 22 * j, 12 * i) for i in range(5) for j in range(2)]
    report = inspect_frame(wires, "tile", (0, 0, 64, 64), None, None, 4, 3, Event())
    assert any("границ" in r for r in report.reasons)
    assert any("повтор" in r.lower() for r in report.reasons)


def test_an_old_cif_votes_only_after_the_operator_verifies_it(tmp_path):
    from contour.serializers_parts.save_polygons_cif import save_polygons_cif

    continuous = PolygonData(7, [(5, 5), (47, 5), (47, 9), (5, 9)])
    sample = save_polygons_cif(tmp_path / "previous.cif", "frame.png", [continuous], (70, 50))
    args = ([_wire(1, 5, 5), _wire(2, 27, 5)], "frame", (0, 0, 70, 50), None, sample, 4, 3, Event())
    old = inspect_frame(*args)
    verified = inspect_frame(*args, reference_verified=True)
    assert "Версия для сравнения" in old.reasons[0] and "Подтверждают" not in old.reasons[0]
    assert "Подтверждают: 1 из 1" in verified.reasons[0]


def test_wire_edit_rescans_local_objects_and_matches_full_result(monkeypatch):
    from contour import topology_detectors

    wires = [_wire(i * 2 + j + 1, 200 * i + 22 * j, 30) for i in range(40) for j in range(2)]
    args = ("one", (0, 0, 8050, 80), None, None, 4, 3, Event())
    old = inspect_frame(wires, *args)
    wires[1] = _wire(2, 20, 30)
    full = inspect_frame(wires, *args)
    sizes = []
    detect = topology_detectors.detect_topology

    def observe(layers, vias, **kwargs):
        sizes.append(len(layers["M1"]))
        return detect(layers, vias, **kwargs)

    monkeypatch.setattr(topology_detectors, "detect_topology", observe)
    partial = inspect_frame(wires, *args, previous=old)
    assert partial.findings == full.findings
    assert partial.reasons == full.reasons
    assert sizes and max(sizes) < len(wires) / 2
