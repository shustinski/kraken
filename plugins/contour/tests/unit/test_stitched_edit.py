from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from uuid import uuid4

import pytest
from kraken_manager.domain.multilayer import ArtifactAnchor, CoordinateCalibration
from kraken_manager.domain.stitch_plan import LayerStitchRevision, TilePlacement
from PIL import Image
from shapely import box

from contour.application.stitched_edit import StitchedRegion
from contour.graphics.brush_vector import shapely_to_polygon_data_list
from contour.serializers_parts.load_polygons_cif import load_polygons_cif
from contour.serializers_parts.save_polygons_cif import save_polygons_cif


def _session_files(folder):
    images, cifs, tiles = {}, {}, []
    layer = str(uuid4())
    for x, offset in ((1, 0), (2, 20), (3, 50000)):
        xy = (x, 1)
        path = images[xy] = folder / f"{x}_1.png"
        Image.new("RGB", (20, 12), (80 * x, 40, 0)).save(path)
        anchor = ArtifactAnchor(str(uuid4()), hashlib.sha256(path.read_bytes()).hexdigest())
        calibration = CoordinateCalibration(layer, 0, anchor, (1, 1), y_axis="up")
        tiles.append(
            TilePlacement(
                str(uuid4()),
                calibration,
                20,
                12,
                "reference" if x == 1 else "declared_transform",
                (1, 0, offset, 0, 1, 0),
                note="synthetic",
                catalog_xy=xy,
            )
        )
        cifs[xy] = save_polygons_cif(
            folder / f"{x}_1.cif", path.name, shapely_to_polygon_data_list(box(2, 2, 5, 5)), (20, 12), "M1"
        )
    revision = LayerStitchRevision(
        str(uuid4()), 2, 1, layer, replace(anchor, version_id=str(uuid4())), tiles[0].frame_id, tuple(tiles)
    )
    plan = folder / "plan.json"
    plan.write_text(json.dumps(asdict(revision)))
    return plan, images, cifs


def test_stitched_export_clips_one_edit_to_two_frames_and_preserves_sources(tmp_path):
    plan, images, cifs = _session_files(tmp_path)
    old = {key: path.read_bytes() for key, path in cifs.items()}
    region = StitchedRegion(plan, images, cifs, (1, 1))
    assert region.raster().shape[:2] == (12, 40)
    edit = shapely_to_polygon_data_list(box(14, 6, 26, 10))[0]
    edit.id = 99
    version = region.export([*region.initial, edit], tmp_path)
    manifest = json.loads((version / "manifest.json").read_text())
    assert manifest["stitch_revision"] == 2
    assert {row["source_sha256"] for row in manifest["frames"]} == {
        hashlib.sha256(old[k]).hexdigest() for k in ((1, 1), (2, 1))
    }
    for key, expected_range in [((1, 1), (14, 20)), ((2, 1), (0, 6))]:
        _, _, polygons = load_polygons_cif(version / cifs[key].name)
        assert len(polygons) == 2
        piece = next(p for p in polygons if min(y for _, y in p.points) >= 6)
        assert (min(x for x, _ in piece.points), max(x for x, _ in piece.points)) == expected_range
    assert not (version / "3_1.cif").exists()
    assert all(cifs[k].read_bytes() == data for k, data in old.items())


def test_changed_source_rejects_all_output_and_leaves_existing_versions(tmp_path):
    plan, images, cifs = _session_files(tmp_path)
    region = StitchedRegion(plan, images, cifs, (1, 1))
    cifs[(2, 1)].write_text("changed independently")
    with pytest.raises(ValueError):
        region.export(region.initial, tmp_path)
    assert {p for p in tmp_path.iterdir() if p.is_dir()} == set()


def test_mismatched_registered_image_rejected(tmp_path):
    plan, images, cifs = _session_files(tmp_path)
    Image.new("RGB", (20, 12), (10, 0, 0)).save(images[(1, 1)])
    with pytest.raises(ValueError):
        StitchedRegion(plan, images, cifs, (1, 1)).raster()


def test_stitched_via_spans_two_cif_boxes_and_keeps_metal_and_undo(tmp_path):
    from PyQt6.QtCore import QPointF

    from contour.graphics.tools import EditorTool
    from contour.ui.stitched_edit import StitchedEditDialog

    plan, images, cifs = _session_files(tmp_path)
    region = StitchedRegion(plan, images, cifs, (1, 1))
    dialog = StitchedEditDialog.from_region(region, region.raster())
    editor = dialog.editor
    editor.set_tool(EditorTool.ADD_VIA)
    assert EditorTool.ADD_VIA in editor.available_tools()
    assert editor.scene().add_via_at(QPointF(20, 6), 8, 4)
    editor.undo()
    assert all(item.category != "via" for item in editor.get_polygons())
    editor.redo()
    output = region.export(editor.get_polygons(), tmp_path)
    for x, bounds in ((1, (16, 4, 20, 8)), (2, (0, 4, 4, 8))):
        path = output / f"{x}_1.cif"
        assert "B 4 4 " in path.read_text()
        _, _, polygons = load_polygons_cif(path)
        via = next(p for p in polygons if p.category == "via")
        metal = next(p for p in polygons if p.category == "conductor")
        from shapely import Polygon

        assert Polygon(via.points).bounds == bounds
        assert Polygon(metal.points).bounds == (2, 2, 5, 5)
    # A conductor addition crossing an existing contact must leave both object types in the scene.
    assert editor.scene().add_rectangle_polygon(QPointF(15, 6), QPointF(27, 10))
    assert sum(item.category == "via" for item in editor.get_polygons()) == 1
    dialog.close()


def test_stitched_via_edit_preserves_other_contacts_and_rejects_rotated_export(tmp_path):
    from shapely import Polygon

    plan, images, cifs = _session_files(tmp_path)
    path = cifs[(1, 1)]
    path.write_text(path.read_text().replace("DF;", "B 4 4 8 6;\nB 4 4 14 6;\nDF;"))
    region = StitchedRegion(plan, images, cifs, (1, 1))
    original = [p for p in region.initial if p.category == "via"]
    assert len(original) == 2
    rest = [p for p in region.initial if p.id != original[0].id]
    output = region.export(rest, tmp_path)
    _, _, polygons = load_polygons_cif(output / "1_1.cif")
    assert sum(p.category == "conductor" for p in polygons) == 1
    assert Polygon(next(p for p in polygons if p.category == "via").points).equals(Polygon(original[1].points))
    rotated = original[0].clone()
    rotated.points = [(8, 2), (11, 5), (8, 8), (5, 5)]
    with pytest.raises(ValueError, match="CIF B"):
        region.export([*rest, rotated], tmp_path)
    assert list(tmp_path.glob("stitch-*")) == [output]


def test_stitched_dialog_undo_redo_and_managed_vector_provenance(tmp_path):
    from PyQt6.QtCore import QPointF

    from contour.ui.stitched_edit import StitchedEditDialog

    plan, images, cifs = _session_files(tmp_path)
    pins = {}
    for tile in json.loads(plan.read_text())["tiles"]:
        xy = tuple(tile["catalog_xy"])
        pins[f"images/{images[xy].name}"] = tile["calibration"]["artifact"]
        pins[f"vectors/{cifs[xy].name}"] = {
            "version_id": str(uuid4()),
            "sha256": hashlib.sha256(cifs[xy].read_bytes()).hexdigest(),
        }
    (tmp_path / "versions.json").write_text(json.dumps(pins))
    dialog = StitchedEditDialog(plan, images, cifs, (1, 1))
    editor = dialog.editor
    before = len(editor.get_polygons())
    assert editor.scene().add_rectangle_polygon(QPointF(14, 6), QPointF(26, 10))
    assert len(editor.get_polygons()) == before + 1
    editor.undo()
    assert len(editor.get_polygons()) == before
    editor.redo()
    output = dialog.region.export(editor.get_polygons(), tmp_path)
    manifest = json.loads((output / "manifest.json").read_text())
    assert len(manifest["frames"]) == 2
    assert all(f["source_version_id"] == pins["vectors/" + f["file"]]["version_id"] for f in manifest["frames"])
    dialog.close()
    cifs[(1, 1)].write_bytes(cifs[(1, 1)].read_bytes() + b"\n")
    with pytest.raises(ValueError, match="версии"):
        StitchedRegion(plan, images, cifs, (1, 1))
