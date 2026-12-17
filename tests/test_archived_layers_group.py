"""Group «Архивированные» in the layer manager: visibility, header count, restore route."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QPoint
from PyQt6.QtWidgets import QMenu

from kraken_manager.presentation.qt.layer_management_parts.layer_manager_dialog import (
    LayerManagerDialog,
)
from kraken_manager.presentation.qt.models import LayerListItem

pytest.importorskip("PyQt6")


def _archived(reason: str = "переработка") -> LayerListItem:
    return LayerListItem("layer-arch", "Metal 9", "metal", "#60A5FA", active=False, archive_reason=reason)


def test_archived_group_is_collapsed_and_shows_count(qapp) -> None:
    dialog = LayerManagerDialog("project-1")
    dialog.set_layers([LayerListItem("layer-a", "Metal 1", "metal")])
    dialog.set_archived_layers([_archived(), _archived("ошибка")])
    dialog.show()
    qapp.processEvents()

    assert dialog.archived_layers.header.text() == "Архивированные (2)"
    assert not dialog.archived_layers.list.isVisible()

    dialog.archived_layers.header.click()
    assert dialog.archived_layers.list.isVisible()


def test_archived_group_hidden_when_empty(qapp) -> None:
    dialog = LayerManagerDialog("project-1")
    dialog.set_layers([LayerListItem("layer-a", "Metal 1", "metal")])
    dialog.set_archived_layers([])
    dialog.show()
    qapp.processEvents()

    assert not dialog.archived_layers.isVisible()


def test_archived_layer_menu_restores_and_shows_properties(qapp, monkeypatch) -> None:
    dialog = LayerManagerDialog("project-1")
    dialog.set_layers([LayerListItem("layer-a", "Metal 1", "metal")])
    dialog.set_archived_layers([_archived()])
    dialog.archived_layers.header.click()
    dialog.show()
    qapp.processEvents()

    restore_requested: list[str] = []
    properties_requested: list[str] = []
    dialog.restoreLayerRequested.connect(restore_requested.append)
    dialog.layerPropertiesRequested.connect(properties_requested.append)

    item = dialog.archived_layers.list.item(0)

    def choose_restore(menu, _pos):
        return next(action for action in menu.actions() if action.text() == "Восстановить…")

    monkeypatch.setattr(QMenu, "exec", choose_restore)
    dialog.archived_layers.list._context_menu(
        dialog.archived_layers.list.visualItemRect(item).center()
    )
    assert restore_requested == ["layer-arch"]

    def choose_properties(menu, _pos):
        return next(action for action in menu.actions() if action.text() == "Свойства")

    monkeypatch.setattr(QMenu, "exec", choose_properties)
    dialog.archived_layers.list._context_menu(
        dialog.archived_layers.list.visualItemRect(item).center()
    )
    assert properties_requested == ["layer-arch"]


def test_archived_layer_tooltip_shows_reason(qapp) -> None:
    dialog = LayerManagerDialog("project-1")
    dialog.set_layers([])
    dialog.set_archived_layers([_archived("версия неактуальна")])
    dialog.show()
    qapp.processEvents()

    assert "версия неактуальна" in dialog.archived_layers.list.item(0).toolTip()


def test_archived_restore_item_respects_gate(qapp, monkeypatch) -> None:
    def gate(action: str) -> tuple[bool, str]:
        if action == "restore_layer":
            return False, "Недостаточно прав для изменения структуры проекта"
        return True, ""

    dialog = LayerManagerDialog("project-1", action_availability=gate)
    dialog.set_layers([])
    dialog.set_archived_layers([_archived()])
    dialog.archived_layers.header.click()
    dialog.show()
    qapp.processEvents()

    restore_requested: list[str] = []
    dialog.restoreLayerRequested.connect(restore_requested.append)
    item = dialog.archived_layers.list.item(0)
    captured: dict[str, bool] = {}

    def choose(menu, _pos):
        restore = next(a for a in menu.actions() if a.text() == "Восстановить…")
        captured["visible"] = restore.isVisible()
        captured["enabled"] = restore.isEnabled()
        return None

    monkeypatch.setattr(QMenu, "exec", choose)
    dialog.archived_layers.list._context_menu(
        dialog.archived_layers.list.visualItemRect(item).center()
    )
    assert captured["visible"] is False
    assert restore_requested == []
