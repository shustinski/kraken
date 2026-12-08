import pytest

from contour.application.bootstrap import assemble_application


@pytest.mark.parametrize("topology", [False, True], ids=["contour", "topology"])
def test_standalone_launch_and_context_switch_preserve_camera(qtbot, tmp_path, monkeypatch, topology):
    # Keep pytest-qt's slot exception handler during the full window bootstrap.
    monkeypatch.setattr("contour.application.bootstrap._install_global_excepthook", lambda _: None)
    args = ["--no-qss", "--log-file", str(tmp_path / "workspace.log")]
    if topology:
        args.append("--topology")
    app = assemble_application(args)
    window = app.view
    qtbot.addWidget(window)
    window.show()
    widget = window.widget
    original = widget.polygon_editor.transform()
    if not topology:
        assert window.inspection_tools.currentText() == "Contour"
        assert widget.editor_toolbar_scroll.isVisible()
        assert not widget.right_tabs.isVisible()
        window.inspection_tools.setCurrentText("Аномалии топологии")
    assert widget.topology_panel.isVisible()
    assert widget.right_tabs.currentWidget() is widget.topology_panel
    window.inspection_tools.setCurrentText("Локальная цепь")
    assert widget.topology_panel.trace_mode.isChecked()
    window.inspection_tools.setCurrentText("Элементы")
    assert widget.right_tabs.currentWidget() is widget.elements_panel
    assert not widget.topology_panel.trace_mode.isChecked()
    window.inspection_tools.setCurrentText("Contour")
    qtbot.waitUntil(widget.editor_toolbar_scroll.isVisible)
    assert not widget.right_tabs.isVisible()
    assert widget.polygon_editor.transform() == original
