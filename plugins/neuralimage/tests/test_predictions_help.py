from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialogButtonBox

from neuralimage.lib.ui_texts import set_ui_language
from neuralimage.view.main_window import MainView
from neuralimage.view.settings_panel import SettingsPanel
from neuralimage.view.predictions_help_content import HELP_TEXT, SECTION_TITLES


def test_actual_predictions_help_opens_scrolls_and_relocalizes(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv('NEURALIMAGE_SETTINGS_DIR', str(tmp_path))
    set_ui_language('ru')
    panel = SettingsPanel()
    view = MainView(panel)
    qtbot.addWidget(view)
    view.show_workflow_stage('training')
    panel.training_sections.setCurrentIndex(1)
    view.show()
    qtbot.waitUntil(panel.predictions_help_button.isVisible)
    assert panel.predictions_help_button.text() == '?'
    assert 'Справка' in panel.predictions_help_button.accessibleName()
    assert not panel.expert_mode_check_box.isChecked()
    qtbot.mouseClick(panel.predictions_help_button, Qt.MouseButton.LeftButton)
    dialog = panel._predictions_help_dialog
    qtbot.waitUntil(dialog.isVisible)
    assert 'Предсказания' in dialog.windowTitle()
    assert dialog.contents.count() == 7
    qtbot.waitUntil(lambda: dialog.browser.verticalScrollBar().maximum() > 0)
    for row, title in enumerate(SECTION_TITLES['ru']):
        dialog.contents.setCurrentRow(row)
        assert dialog.browser.textCursor().selectedText() == title
    assert dialog.browser.verticalScrollBar().value() > 0
    assert '0,75 и 0,25' in dialog.browser.toPlainText()
    panel.set_ui_language('en')
    assert 'Predictions' in dialog.windowTitle()
    assert 'Help:' in panel.predictions_help_button.accessibleName()
    assert 'all' in dialog.browser.toPlainText()
    assert '1 − |p − y|' in dialog.browser.toPlainText()
    assert 'Minimum junction degree' in dialog.browser.toPlainText()
    dialog.contents.setCurrentRow(0)
    dialog.browser.verticalScrollBar().setValue(dialog.browser.verticalScrollBar().maximum())
    assert dialog.browser.verticalScrollBar().value() == dialog.browser.verticalScrollBar().maximum()
    qtbot.mouseClick(dialog.buttons.button(QDialogButtonBox.StandardButton.Close), Qt.MouseButton.LeftButton)
    assert not dialog.isVisible()
    panel.predictions_help_button.setFocus()
    qtbot.keyClick(panel.predictions_help_button, Qt.Key.Key_Space)
    qtbot.waitUntil(dialog.isVisible)
    assert panel._predictions_help_dialog is dialog
    dialog.close()
    view.allow_close()
    set_ui_language('ru')


def test_help_documents_all_active_target_types_and_weight_edge_cases():
    # Review anchors for the uncommon semantics most easily misstated in help.
    for language in ('ru', 'en'):
        content = HELP_TEXT[language]
        assert all(title in content for title in SECTION_TITLES[language])
        assert 'SDF' in content and 'clDice' in content
        assert '1 − |p − y|' in content
        assert 'MC Dropout' in content and 'TTA' in content
    assert 'uniform' in HELP_TEXT['en']
    assert '180-degree' in HELP_TEXT['en']
    assert 'magnitude is ignored' in HELP_TEXT['en']
