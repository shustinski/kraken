"""User-visible names for work types shared by both work views."""

from PyQt6.QtWidgets import QComboBox

from kraken_manager.domain.planning import WorkItemKind

_LABELS = {
    WorkItemKind.TASK: ("Задача", "Task"),
    WorkItemKind.DEFECT: ("Дефект", "Defect"),
    WorkItemKind.REVIEW: ("Проверка", "Review"),
    WorkItemKind.RESEARCH: ("Исследование", "Research"),
}


def work_kind_label(kind, translate):
    return translate(*_LABELS.get(kind, _LABELS[WorkItemKind.TASK]))


def work_kind_selector(translate) -> QComboBox:
    selector = QComboBox()
    for kind in WorkItemKind:
        selector.addItem(work_kind_label(kind, translate), kind.value)
    return selector
