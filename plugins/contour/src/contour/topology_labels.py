"""Finding names shared by the Contour and stitched-layer review panels."""

FINDING_LABELS = {
    "collinear_gap": "Соосный разрыв",
    "t_gap": "Разрыв Т-соединения",
    "narrow_bridge": "Возможная перемычка",
    "point_touch": "Точечный контакт",
    "missing_via": "Возможный пропуск перехода",
    "shifted_via": "Смещённый переход",
    "extra_via": "Возможный лишний переход",
    "missing_metal": "Пропуск металла",
    "extra_metal": "Лишний металл",
    "seam_shift": "Систематическое смещение на стыке кадров",
}

_MEASURES = {
    "gap": ("Зазор", "px"),
    "end_width": ("Ширина конца", "px"),
    "neck_width": ("Ширина шейки", "px"),
    "pitch": ("Шаг", "px"),
    "supporting_intervals": ("Интервалов с таким шагом", ""),
    "known_adjacent_layers": ("Известных слоёв металла", ""),
    "pad_coverage": ("Покрытие площадки", "%"),
    "overlap_fraction": ("Совпадение ширины", "%"),
    "contact_area": ("Площадь контакта", "px²"),
    "matching_terminals": ("Аналогичных окончаний с переходом", ""),
    "context_iou": ("Совпадение геометрии вокруг находки", "%"),
    "support": ("Проверенных образцов", ""),
}


def describe_measurements(evidence):
    details = []
    for key, value in evidence.items():
        if key in _MEASURES:
            label, unit = _MEASURES[key]
            details.append(f"{label}: {value * (100 if unit == '%' else 1):.3g} {unit}".rstrip())
    return " · ".join(details)
