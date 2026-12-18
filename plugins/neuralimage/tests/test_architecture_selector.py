"""Фильтр каталога архитектур и метка дополнительных выходов у выбранной модели."""

from __future__ import annotations

import pytest
from PyQt6.QtWidgets import QApplication

from neuralimage.view.architecture_selector import ArchitectureSelector


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


GROUPS = {
    "stable": ["EfficientUNet"],
    "experimental": ["EfficientUNetMax", "FrameUnet", "quasi_dual_scale_unet", "UNetWithContextBranch"],
    "deprecated": ["M 720k"],
}
AUXILIARY = ["FrameUnet", "quasi_dual_scale_unet", "UNetWithContextBranch"]


def _items(combo) -> list[str]:
    return [combo.itemData(index) for index in range(combo.count())]


def test_auxiliary_filter_lists_only_capable_models(qapp):
    selector = ArchitectureSelector()
    selector.set_language(True)
    selector.set_catalog(GROUPS, "EfficientUNet", auxiliary_names=AUXILIARY)
    selector.category.setCurrentIndex(selector.category.findData("auxiliary"))
    assert _items(selector.model) == ["EfficientUNet", *AUXILIARY]
    assert selector.model.currentData() == "EfficientUNet"


def test_auxiliary_marker_is_visible_in_both_languages(qapp):
    selector = ArchitectureSelector()
    for russian, marker in ((True, "доп. выходы"), (False, "auxiliary outputs")):
        selector.set_language(russian)
        selector.set_catalog(GROUPS, "FrameUnet", auxiliary_names=AUXILIARY)
        assert marker in selector.description.text()
        selector.set_catalog(GROUPS, "EfficientUNet", auxiliary_names=AUXILIARY)
        assert marker not in selector.description.text()


def test_language_switch_keeps_auxiliary_filter_and_translates_it(qapp):
    selector = ArchitectureSelector()
    selector.set_language(True)
    selector.set_catalog(GROUPS, "FrameUnet", auxiliary_names=AUXILIARY)
    selector.category.setCurrentIndex(selector.category.findData("auxiliary"))
    selector.set_language(False)
    assert selector.category.currentData() == "auxiliary"
    assert selector.description.text().endswith("Experimental · auxiliary outputs")


def test_model_outside_catalog_gets_no_auxiliary_marker(qapp):
    selector = ArchitectureSelector()
    selector.set_language(True)
    selector.set_catalog(GROUPS, "checkpoint_best", auxiliary_names=AUXILIARY)
    selector.category.setCurrentIndex(selector.category.findData("auxiliary"))
    assert "доп. выходы" not in selector.description.text()
    assert "Сохранённая модель" in selector.description.text()


def test_auxiliary_filter_never_shows_a_model_twice(qapp):
    selector = ArchitectureSelector()
    selector.set_language(True)
    selector.set_catalog(
        {"stable": ["FrameUnet", "EfficientUNet"], "experimental": ["FrameUnet"]},
        "FrameUnet",
        auxiliary_names=["FrameUnet"],
    )
    selector.category.setCurrentIndex(selector.category.findData("auxiliary"))
    assert _items(selector.model) == ["FrameUnet"]
