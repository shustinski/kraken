from PyQt6.QtCore import Qt

from contour.domain import PolygonData
from contour.graphics_view import PolygonEditorView
from contour.ui.topology_panel import TopologyPanel


def track(identifier, x1, x2):
    return PolygonData(identifier, [(x1, 10), (x2, 10), (x2, 14), (x1, 14)])


def test_inspect_gap_without_modifying_cif(qtbot):
    editor = PolygonEditorView()
    qtbot.addWidget(editor)
    panel = TopologyPanel(editor, lambda: "frame41")
    qtbot.addWidget(panel)
    original = [track(1, 0, 20), track(2, 22, 42)]
    editor.set_polygons(original)
    qtbot.mouseClick(panel.scan_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: panel.results.count() > 0)
    panel.results.setCurrentRow(0)
    panel.preview_button.click()
    qtbot.waitUntil(lambda: "→" in panel.status.text())
    assert panel.comparison.pixmap() is not None
    assert not panel.comparison.pixmap().isNull()
    assert editor.get_polygons() == original
    editor.set_polygons([track(3, 10, 30)], emit_signal=False)
    assert panel.results.count() == 0


def test_trace_selection_starts_without_running_detectors(qtbot, monkeypatch):
    from contour import topology_detectors

    def forbidden(*args, **kwargs):
        raise AssertionError("tracing should not scan for defects")

    monkeypatch.setattr(topology_detectors, "detect_topology", forbidden)
    editor = PolygonEditorView()
    qtbot.addWidget(editor)
    panel = TopologyPanel(editor, lambda: "frame41")
    qtbot.addWidget(panel)
    editor.set_polygons([track(1, 0, 20), track(2, 20, 42)])
    panel.trace_mode.setChecked(True)
    assert panel.future is None
    editor.scene().select_polygon(1)
    qtbot.waitUntil(lambda: "2 объектов" in panel.status.text())


def test_continue_grants_another_chunk_at_the_same_limit(qtbot):
    editor = PolygonEditorView()
    qtbot.addWidget(editor)
    panel = TopologyPanel(editor, lambda: "frame")
    qtbot.addWidget(panel)
    editor.set_polygons([track(i, i * 5, (i + 1) * 5) for i in (1, 2, 3)])
    panel.limit.setValue(2)
    panel.trace_mode.setChecked(True)
    editor.scene().select_polygon(1)
    qtbot.waitUntil(lambda: "Достигнут лимит" in panel.status.text())
    panel.resume.click()
    qtbot.waitUntil(lambda: "3 объектов" in panel.status.text())
    assert "завершён" in panel.status.text()
