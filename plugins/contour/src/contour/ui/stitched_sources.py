from __future__ import annotations

import json
import re
from pathlib import Path

from PyQt6.QtCore import QIODevice, QSaveFile
from PyQt6.QtWidgets import QFileDialog, QInputDialog


def _choose_revision(widget, choices_path, active):
    plans = json.loads(choices_path.read_text(encoding="utf-8"))
    if not plans:
        raise ValueError("Для выбранных версий кадров нет подходящей сшивки. Доступна проверка отдельного кадра.")
    labels = [f"{p['id']} · ревизия {p['revision']}" for p in plans]
    current = 0
    if active.is_file():
        existing = json.loads(active.read_text(encoding="utf-8"))
        current = next(
            (i for i, p in enumerate(plans) if (p["id"], p["revision"]) == (existing["id"], existing["revision"])), 0
        )
    label, accepted = QInputDialog.getItem(widget, "Редактирование на стыке", "План сшивки", labels, current, False)
    if not accepted:
        return None
    data = json.dumps(plans[labels.index(label)]).encode("utf-8")
    output = QSaveFile(str(active))
    if not output.open(QIODevice.OpenModeFlag.WriteOnly) or output.write(data) != len(data) or not output.commit():
        raise OSError(output.errorString())
    return active


def stitched_sources(widget):
    frame = widget._workspace.current_image_path
    if not frame:
        raise ValueError("Откройте исходный кадр")
    current = Path(frame)
    if not re.fullmatch(r"[1-9]\d*_[1-9]\d*", current.stem):
        raise ValueError("Откройте кадры через матрицу Kraken или используйте имена x_y")
    plan = current.parent.parent / "stitch.json"
    images, cifs = {}, {}
    for path in widget._ordered_workspace_image_paths():
        image = Path(path)
        if not re.fullmatch(r"[1-9]\d*_[1-9]\d*", image.stem):
            continue
        if widget._workspace.image_has_changes(str(image)):
            raise ValueError(f"Сохраните изменения кадра {image.name} перед редактированием на стыке")
        xy = tuple(map(int, image.stem.split("_")))
        if xy in images:
            raise ValueError(f"Два изображения соответствуют позиции {xy}")
        images[xy] = image
        cif = widget._find_matching_cif_path(str(image))
        if cif:
            cifs[xy] = Path(cif)
    choices = plan.with_name("stitch-plans.json")
    if current.parent.name == "images" and (plan.parent / "versions.json").is_file() and choices.is_file():
        plan = _choose_revision(widget, choices, plan)
        if plan is None:
            return None
    elif not plan.is_file():
        name, _ = QFileDialog.getOpenFileName(widget, "Выберите ревизию сшивки", "", "JSON (*.json)")
        if not name:
            return None
        plan = Path(name)
    return plan, images, cifs, tuple(map(int, current.stem.split("_")))
