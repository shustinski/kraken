"""Readable, keyboard-accessible guide opened directly from Predictions."""
from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QTextCursor
from PyQt6.QtWidgets import (
    QDialog, QDialogButtonBox, QListWidget, QSplitter, QTextBrowser, QVBoxLayout, QWidget,
)

from neuralimage.lib.ui_texts import get_ui_language
from neuralimage.view.predictions_help_content import HELP_TEXT, SECTION_TITLES


class PredictionsHelpDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName('predictionsHelpDialog')
        self.setModal(False)
        self.resize(1040, 760)
        self.setMinimumSize(640, 440)
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)
        self.contents = QListWidget()
        self.contents.setObjectName('predictionsHelpContents')
        self.contents.setWordWrap(True)
        self.contents.setSpacing(7)
        self.contents.setMaximumWidth(260)
        splitter.addWidget(self.contents)
        self.browser = QTextBrowser()
        self.browser.setObjectName('predictionsHelpText')
        self.browser.setOpenExternalLinks(False)
        self.browser.setReadOnly(True)
        font = self.browser.font()
        font.setPointSizeF(max(10.5, font.pointSizeF()))
        self.browser.setFont(font)
        self.browser.document().setDocumentMargin(18)
        splitter.addWidget(self.browser)
        splitter.setSizes([230, 790])
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.buttons.rejected.connect(self.close)
        layout.addWidget(self.buttons)
        self.contents.currentRowChanged.connect(self._navigate)
        self.apply_language(get_ui_language())

    def apply_language(self, language: str) -> None:
        self._language = 'en' if language == 'en' else 'ru'
        russian = self._language == 'ru'
        selected = max(0, self.contents.currentRow())
        self.setWindowTitle('Предсказания — справка по настройке' if russian else 'Predictions — configuration guide')
        self.contents.setAccessibleName('Разделы справки' if russian else 'Help sections')
        self.browser.setAccessibleName('Руководство по предсказаниям' if russian else 'Predictions guide')
        self.contents.blockSignals(True)
        self.contents.clear()
        self.contents.addItems(SECTION_TITLES[self._language])
        self.contents.setCurrentRow(selected)
        self.contents.blockSignals(False)
        self.browser.setMarkdown(HELP_TEXT[self._language])
        self.buttons.button(QDialogButtonBox.StandardButton.Close).setText('Закрыть' if russian else 'Close')
        self._navigate(selected)

    def _navigate(self, row: int) -> None:
        if row < 0:
            return
        cursor = self.browser.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.Start)
        self.browser.setTextCursor(cursor)
        self.browser.find(SECTION_TITLES[self._language][row])
        heading = self.browser.textCursor().block()
        layout = self.browser.document().documentLayout()
        self.browser.verticalScrollBar().setValue(round(layout.blockBoundingRect(heading).top()))


def show_predictions_help(panel: QWidget) -> None:
    dialog = getattr(panel, '_predictions_help_dialog', None)
    if dialog is None:
        dialog = PredictionsHelpDialog(panel.window())
        panel._predictions_help_dialog = dialog
    dialog.apply_language(get_ui_language())
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()


def translate_predictions_help(panel: QWidget) -> None:
    language = get_ui_language()
    button = getattr(panel, 'predictions_help_button', None)
    if button is not None:
        text = ('Справка: выбор предсказаний, веса и дополнительные параметры'
                if language == 'ru' else 'Help: prediction targets, weights and advanced parameters')
        button.setToolTip(text)
        button.setAccessibleName(text)
    dialog = getattr(panel, '_predictions_help_dialog', None)
    if dialog is not None:
        dialog.apply_language(language)
