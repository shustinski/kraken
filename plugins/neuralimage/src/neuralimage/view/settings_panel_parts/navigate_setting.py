"""settings_panel: navigate setting."""
from __future__ import annotations
from collections.abc import Mapping
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget,
    QGroupBox,
    QTabWidget,
)
from neuralimage.view.settings_panel_widgets import (
    SlidingPanel,  # noqa: F401 - compatibility re-export from neuralimage.view
    )


class NavigateSettingMixin:
    def _search_page_available(self, item: Mapping[str, Any]) -> bool:
        return self.settings_tabs.isTabVisible(self._page_indexes[item['page']])

    def _clear_search_reveal(self) -> None:
        if not self.expert_mode_check_box.isChecked():
            for widget in getattr(self, '_search_revealed_widgets', ()):
                widget.hide()
        self._search_revealed_widgets = []

    def _activate_first_search_result(self) -> None:
        query = self.settings_search.text().strip().casefold()
        if not query:
            return
        matches = [
            (key, item) for key, item in self._settings_registry.items()
            if self._search_page_available(item) and query in item['search']
        ]
        if matches:
            def rank(match):
                label = match[1]['label'].casefold()
                return (query != label, not label.startswith(query), query not in label, label)

            key, _ = min(matches, key=rank)
            self._navigate_to_setting(key)

    def _activate_search_result(self, display: str) -> None:
        key = self._search_display_to_key.get(str(display))
        if key is not None:
            self._navigate_to_setting(key)

    def _navigate_to_setting(self, key: str) -> None:
        item = self._settings_registry.get(key)
        if item is None or not self._search_page_available(item):
            return
        card = self._settings_cards[item['card']]
        widget = item['widget']
        self.show_settings_page(item['page'])
        self._clear_search_reveal()
        card.set_expanded(True)
        focus = widget
        ancestor: QWidget | None = widget
        while ancestor is not None and ancestor is not self.settings_tabs:
            if ancestor.property('expertOnly') and ancestor.isHidden():
                ancestor.show()
                self._search_revealed_widgets.append(ancestor)
            if isinstance(ancestor, QGroupBox) and ancestor.isCheckable() and not ancestor.isChecked():
                focus = ancestor
            parent = ancestor.parentWidget()
            # QTabWidget owns its pages through an internal QStackedWidget.
            tabs = parent.parentWidget() if parent else None
            if isinstance(tabs, QTabWidget) and tabs.indexOf(ancestor) >= 0:
                tabs.setCurrentWidget(ancestor)
            ancestor = parent
        while focus is not card and not focus.isVisibleTo(card):
            focus = focus.parentWidget()
        self._scroll_area.ensureWidgetVisible(focus, 24, 48)
        focus.setFocus(Qt.FocusReason.ShortcutFocusReason)

    @staticmethod
    def _configuration_error_field(message: str) -> str | None:
        lowered = message.casefold()
        mappings = (
            ('attention_dim', 'context_dim'),
            ('attention dimensions', 'context_dim'),
            ('hard-mining', 'hard_geometry_weight'),
            ('sdf target', 'target_sdf'),
            ('heads and targets', 'target_boundary'),
            ('confidence loss', 'confidence_training_loss_weight'),
            ('mc dropout', 'uncertainty_samples'),
            ('boundary kernel', 'target_boundary_kernel'),
            ('experiment seed', 'experiment_seed_1'),
        )
        for fragment, key in mappings:
            if fragment in lowered:
                return key
        return None
