from pathlib import Path

import pytest

from contour.serializers import clear_cif_parse_cache, load_polygons_cif
from contour.serializers_parts.cif_box_polygon import _read_cif_text
from contour.serializers_parts.module_state import CIF_CUTOUT_DISPLAY_MARKER


@pytest.mark.parametrize("reader", ["klayout", "python"])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1251", "cp866"])
def test_cif_load_reads_bytes_once_and_keeps_metadata_and_edit_isolation(tmp_path, monkeypatch, reader, encoding):
    monkeypatch.setenv("CONTOUR_CIF_USE_KLAYOUT", "1" if reader == "klayout" else "0")
    monkeypatch.setenv("CONTOUR_CIF_USE_OPENCIF", "0")
    clear_cif_parse_cache()
    path = tmp_path / "legacy.cif"
    text = "\n".join(
        [
            "DS 1 1 1;",
            "L NM;",
            "( R схема.png );",
            "( S 40 30 );",
            CIF_CUTOUT_DISPLAY_MARKER,
            "B 4 6 10 10;",
            "DF;",
            "E",
        ]
    )
    path.write_bytes(text.replace("\n", "\r\n").encode(encoding))
    expected_name = next(line.split()[2] for line in _read_cif_text(path).splitlines() if line.startswith("( R "))
    reads = []
    original = Path.read_bytes

    def read_bytes(source):
        reads.append(source)
        return original(source)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    name, size, polygons = load_polygons_cif(path)
    assert reads == [path]
    assert name == expected_name and size == (40, 30) and len(polygons) == 1
    original_points = list(polygons[0].points)
    polygons[0].points[0] = (999, 999)
    polygons.append(polygons[0].clone())
    _, _, reopened = load_polygons_cif(path)
    assert len(reopened) == 1 and reopened[0].points == original_points
    assert reads == [path], "A cache hit must not read the CIF again"


@pytest.mark.parametrize("reader", ["klayout", "python"])
@pytest.mark.parametrize(
    "marker,expected", [(CIF_CUTOUT_DISPLAY_MARKER, True), (CIF_CUTOUT_DISPLAY_MARKER + " extra", False)]
)
def test_cutout_marker_retains_exact_line_matching(tmp_path, monkeypatch, reader, marker, expected):
    import importlib

    module = importlib.import_module("contour.serializers_parts.load_polygons_cif")
    monkeypatch.setenv("CONTOUR_CIF_USE_KLAYOUT", "1" if reader == "klayout" else "0")
    monkeypatch.setenv("CONTOUR_CIF_USE_OPENCIF", "0")
    clear_cif_parse_cache()
    path = tmp_path / "marker.cif"
    path.write_text("DS 1 1 1;\n( S 40 30 );\n" + marker + "\nB 4 6 10 10;\nDF;\nE\n", encoding="utf-8")
    seen = []
    original = module._recover_cut_hole_topology

    def recover(polygons, size, *, cutout_display):
        seen.append(cutout_display)
        return original(polygons, size, cutout_display=cutout_display)

    monkeypatch.setattr(module, "_recover_cut_hole_topology", recover)
    load_polygons_cif(path)
    assert seen == [expected]


def test_neighbor_batch_keeps_reader_owned_polygons_without_cloning(monkeypatch):
    from contour.domain import PolygonData
    from contour.widget_parts.processing_mixin_parts import apply_cached_neighbor_frames as module

    polygons = [PolygonData(1, [(0, 0), (10, 0), (10, 10), (0, 10)])]
    monkeypatch.setattr(module, "load_polygons_vector", lambda path: (None, (10, 10), polygons))
    worker = module._NeighborVectorBatch(object(), [("image.png", "image.cif", ([], None))])
    results = []
    worker.signals.completed.connect(lambda _request, values: results.extend(values))
    worker.run()
    assert results[0][2][0] is polygons
    assert polygons[0]._description_invalid is False
