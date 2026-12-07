import json

import pytest
from shapely import box

from contour.application.topology_catalog import decode_catalog, encode_catalog
from contour.domain import PolygonData
from contour.graphics_view import PolygonEditorView
from contour.topology_evidence import CellInstance, FunctionPin
from contour.ui.topology_elements import ElementsPanel


def test_search_button_places_mirrored_cell_and_binds_its_output(qtbot):
    editor = PolygonEditorView()
    qtbot.addWidget(editor)
    panel = ElementsPanel(editor, lambda: "frame")
    qtbot.addWidget(panel)
    shapes = [box(2, 3, 8, 5), box(3, 5, 5, 12), box(52, 3, 58, 5), box(55, 5, 57, 12)]
    editor.set_polygons([PolygonData(i, list(shape.exterior.coords)[:-1]) for i, shape in enumerate(shapes, 1)])
    key = panel.frame_key()
    panel.functions["layout-A"] = "Y = !A"
    panel.template.addItem("Y = !A", "layout-A")
    sample = CellInstance("layout-A", "U1", box(0, 0, 20, 20))
    panel.placements[key].append(sample)
    panel.ports[key].append(FunctionPin("U1", "Y", "output", "M1", (3, 4)))
    panel.search_button.click()
    qtbot.waitUntil(lambda: panel.job is None)
    assert len(panel.cells) == 2
    assert panel.cells[1].orientation == "mirror_r0"
    assert panel.pins[1] == FunctionPin("U2", "Y", "output", "M1", (57, 4))
    data = encode_catalog(panel.functions, panel.placements, panel.ports)
    functions, placed, ports = decode_catalog(data)
    assert functions == panel.functions and tuple(placed[key]) == panel.cells and tuple(ports[key]) == panel.pins
    damaged = json.loads(data)
    damaged["frames"][key]["pins"][0]["instance"] = "unknown"
    with pytest.raises(ValueError):
        decode_catalog(json.dumps(damaged))
