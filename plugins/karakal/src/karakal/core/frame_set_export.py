"""Export one frame set: chosen files per frame plus a summary for the whole set.

Layout of one export::

    <export folder>/                default Karakal_export_<date>, the user may rename it
      <set name>/
        Исходные снимки/            source image of every frame (copied as is)
        Маски/<model>/              mask of the layer (copied as is)
        Confidence/<model>/         confidence map of the layer (copied as is)
        Ошибки/<layer>/<model>/     defects as coloured cells on black, one picture
                                    per layer of errors: Геометрия (debris, broken
                                    geometry, merge) and Окружение (sparse, 1∩0
                                    conflict, one network only); a layer is written
                                    when one of its types is chosen. With
                                    ``fill_frames`` the rest of the run is here
                                    too, as black frames (no errors to take)
        Ошибки на маске/<model>/    defects outlined over the mask
        Карты ошибок/<model>/       machine maps per frame (lossless PNG): <frame>_class.png
                                    (uint8, 255 = IGNORE), <frame>_score.png (uint16),
                                    <frame>_instance.png (uint16), <frame>_preview.png and
                                    <frame>_manifest.json; whole objects, not boxes
        Грязь/<model>/              dirty regions per frame: <frame>.dirt.json (boxes and outlines
                                    in frame pixels), <frame>.dirt.png (region id per pixel),
                                    <frame>.dirt_view.jpg (a picture for people, frames with
                                    dirt only)
        Грязь/dirt_regions.csv      every dirty region of the set, one row each
        холст.png                   the whole set as one picture
        результаты.csv              one row per frame

The model folder level is left out when only one model is exported.
"""

from __future__ import annotations

import csv
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .grid_error_export import _write_image, render_grid_error_image, safe_export_folder_name, unique_run_dir

ITEM_SOURCE = "source"
ITEM_MASK = "mask"
ITEM_CONFIDENCE = "confidence"
ITEM_ERRORS = "errors"
ITEM_ERRORS_OVER_MASK = "errors_over_mask"
ITEM_ERROR_MAPS = "error_maps"
ITEM_DIRT = "dirt"
FRAME_ITEMS = (ITEM_SOURCE, ITEM_MASK, ITEM_CONFIDENCE, ITEM_ERRORS, ITEM_ERRORS_OVER_MASK, ITEM_ERROR_MAPS, ITEM_DIRT)

ITEM_FOLDERS = {
    ITEM_SOURCE: "Исходные снимки",
    ITEM_MASK: "Маски",
    ITEM_CONFIDENCE: "Confidence",
    ITEM_ERRORS: "Ошибки",
    ITEM_ERRORS_OVER_MASK: "Ошибки на маске",
    ITEM_ERROR_MAPS: "Карты ошибок",
    ITEM_DIRT: "Грязь",
}
# Files written per frame and model for the machine maps.
_MAP_FILES_PER_FRAME = 5
_MAPS_BYTES_PER_PIXEL = 0.05
_DIRT_FILES_PER_FRAME = 3
_DIRT_BYTES_PER_PIXEL = 0.08
CANVAS_FILE = "холст.png"
DIRT_CSV_FILE = "dirt_regions.csv"
CSV_FILE = "результаты.csv"
CANVAS_TILE_PX = 12
CANVAS_MAX_SIDE_PX = 8000

# Size guesses for files that do not exist yet (bytes per image pixel).
_ERRORS_BYTES_PER_PIXEL = 0.03
_BLACK_BYTES_PER_PIXEL = 0.002
_OVERLAY_BYTES_PER_PIXEL = 0.25


@dataclass(slots=True)
class FrameSetExportModel:
    model_id: str
    title: str


@dataclass(slots=True)
class FrameSetExportFrame:
    key: str
    name: str
    original_path: str = ""
    mask_paths: dict[str, str] = field(default_factory=dict)
    confidence_paths: dict[str, str] = field(default_factory=dict)
    results: dict[str, object] = field(default_factory=dict)
    quality: float | None = None
    row: int = -1
    column: int = -1
    participating: bool = True
    defect_counts: dict[str, int] = field(default_factory=dict)


@dataclass(slots=True)
class FrameSetExportPlan:
    set_name: str
    layer_title: str
    frames: tuple[FrameSetExportFrame, ...]
    models: tuple[FrameSetExportModel, ...]
    items: frozenset[str]
    canvas: bool = False
    table: bool = False
    error_types: tuple[str, ...] = ()
    defect_labels: dict[str, str] = field(default_factory=dict)
    canvas_colors: dict[str, tuple[int, int, int]] = field(default_factory=dict)
    matrix_size: tuple[int, int] = (0, 0)
    rules_text: tuple[str, ...] = ()
    # Run frames outside the set, written to the errors folder as black frames.
    fill_frames: tuple[FrameSetExportFrame, ...] = ()
    # Machine maps: the run's normal-cell profile per model and the analysis settings of the run.
    normal_profiles: dict[str, object] = field(default_factory=dict)
    analysis_config: object | None = None
    calibration_fingerprint: str = ""
    # Dirty regions per model and frame key (FrameDirtResult), with the settings they were found with.
    dirt_results: dict[str, dict[str, object]] = field(default_factory=dict)
    dirt_config: object | None = None
    # For the dirt report: errors of the list (its filters applied) per model and frame key, as
    # dirt_error_tree.ErrorEntry; a frame missing here has no cell check result.
    dirt_errors: dict[str, dict[str, tuple]] = field(default_factory=dict)
    # Layers whose zones a model's errors may lie in (a pair: both its layers); the first is the
    # layer of ``dirt_results[model]``, the others are read from ``dirt_partner_results``.
    dirt_zone_layers: dict[str, tuple[str, ...]] = field(default_factory=dict)
    dirt_partner_results: dict[str, dict[str, object]] = field(default_factory=dict)
    # Per model: error source -> layers whose zones its errors may lie in (dirt_error_tree.assign_errors).
    dirt_source_layers: dict[str, dict[int, tuple[str, ...]]] = field(default_factory=dict)
    # Per model: which filters chose its errors (written to the dirt JSON and the export summary).
    dirt_filters: dict[str, dict] = field(default_factory=dict)
    # Per model: frames the frame filters of the error list leave out («listed»: false in the JSON).
    dirt_unlisted: dict[str, frozenset[str]] = field(default_factory=dict)
    # File format of the error pictures (png, jpg, bmp, tif); the other pictures stay PNG.
    errors_format: str = "png"


@dataclass(slots=True)
class FrameSetExportPreview:
    lines: tuple[str, ...]
    file_count: int
    approx_bytes: int


@dataclass(slots=True)
class FrameSetExportReport:
    run_dir: Path
    set_dir: Path
    written: int = 0
    missing: tuple[str, ...] = ()
    cancelled: bool = False


def error_layers(plan: FrameSetExportPlan) -> list[tuple[str, tuple[str, ...]]]:
    """(folder, types) of every error picture of a frame: one per layer with a chosen type; with no
    type chosen, one black picture right in the errors folder."""

    from ..ui.ui_constants import grid_error_layers_of

    return [(folder, types) for _key, folder, types in grid_error_layers_of(plan.error_types)] or [("", ())]


def _model_folders(plan: FrameSetExportPlan) -> dict[str, str]:
    if len(plan.models) <= 1:
        return {model.model_id: "" for model in plan.models}
    used: set[str] = set()
    folders: dict[str, str] = {}
    for model in plan.models:
        name = safe_export_folder_name(model.title, fallback=model.model_id or "model")
        candidate, index = name, 2
        while candidate.lower() in used:
            candidate = f"{name}_{index}"
            index += 1
        used.add(candidate.lower())
        folders[model.model_id] = candidate
    return folders


def _file_size(path: str) -> int:
    try:
        return Path(path).stat().st_size if path else 0
    except OSError:
        return 0


def _sample_size(paths: list[str]) -> int:
    """Average size of a few existing files, so the preview stays fast on big runs."""

    sizes = [size for size in (_file_size(path) for path in paths[:8]) if size > 0]
    return int(sum(sizes) / len(sizes)) if sizes else 0


def _frame_size(frame: FrameSetExportFrame) -> tuple[int, int] | None:
    """Image height and width from the frame's grid result."""

    for result in frame.results.values():
        height = int(getattr(result, "image_height", 0) or 0)
        width = int(getattr(result, "image_width", 0) or 0)
        if height > 0 and width > 0:
            return height, width
    return None


def _image_pixels(frame: FrameSetExportFrame) -> int:
    size = _frame_size(frame)
    return size[0] * size[1] if size is not None else 0


def _run_frame_size(plan: FrameSetExportPlan) -> tuple[int, int]:
    """Size for black frames that have no result of their own."""

    for frame in plan.frames + plan.fill_frames:
        size = _frame_size(frame)
        if size is not None:
            return size
    return 1, 1


def _count_and_size(plan: FrameSetExportPlan, item: str, model_id: str | None) -> tuple[int, int]:
    frames = plan.frames
    if item == ITEM_SOURCE:
        paths = [frame.original_path for frame in frames if frame.original_path]
        return len(paths), _sample_size(paths) * len(paths)
    if item in {ITEM_MASK, ITEM_CONFIDENCE}:
        source = "mask_paths" if item == ITEM_MASK else "confidence_paths"
        paths = [getattr(frame, source).get(str(model_id), "") for frame in frames]
        paths = [path for path in paths if path]
        return len(paths), _sample_size(paths) * len(paths)
    if item == ITEM_DIRT:
        # Frames the app has dirt for, and frames with a mask (their dirt is found while exporting).
        found = plan.dirt_results.get(str(model_id), {})
        frames_with = [frame for frame in frames if frame.key in found or frame.mask_paths.get(str(model_id))]
        sized = next((found[frame.key] for frame in frames_with if frame.key in found), None)
        pixels = int(getattr(sized, "width", 0)) * int(getattr(sized, "height", 0)) if sized is not None else 0
        if not pixels and frames_with:
            pixels = _image_pixels(frames_with[0])
        # JSON and label image for every frame, the picture for frames with dirt (known ones).
        pictures = sum(1 for frame in frames_with if getattr(found.get(frame.key), "regions", ()))
        count = 2 * len(frames_with) + pictures
        return count, int(pixels * _DIRT_BYTES_PER_PIXEL) * count // _DIRT_FILES_PER_FRAME
    if item == ITEM_ERROR_MAPS:
        with_mask = [frame for frame in frames if frame.mask_paths.get(str(model_id))]
        pixels = _image_pixels(with_mask[0]) if with_mask else 0
        return len(with_mask) * _MAP_FILES_PER_FRAME, int(pixels * _MAPS_BYTES_PER_PIXEL) * len(with_mask)
    with_result = [frame for frame in frames if frame.results.get(str(model_id)) is not None]
    if item == ITEM_ERRORS_OVER_MASK:
        with_result = [frame for frame in with_result if frame.mask_paths.get(str(model_id))]
    per_pixel = _ERRORS_BYTES_PER_PIXEL if item == ITEM_ERRORS else _OVERLAY_BYTES_PER_PIXEL
    pixels = _image_pixels(with_result[0]) if with_result else 0
    count, size = len(with_result), int(pixels * per_pixel) * len(with_result)
    if item == ITEM_ERRORS and plan.fill_frames:
        height, width = _run_frame_size(plan)
        count += len(plan.fill_frames)
        size += int(height * width * _BLACK_BYTES_PER_PIXEL) * len(plan.fill_frames)
    return count, size


def format_size(size_bytes: int) -> str:
    megabytes = float(size_bytes) / (1024.0 * 1024.0)
    if megabytes >= 1024.0:
        return f"~{megabytes / 1024.0:.1f} ГБ"
    if megabytes >= 10.0:
        return f"~{megabytes:.0f} МБ"
    return f"~{max(0.1, megabytes):.1f} МБ"


def _run_dir(output_dir: Path, run_name: str | None) -> Path:
    """New export folder: the user's name, or the dated default; never an existing one."""

    name = safe_export_folder_name(run_name or "", fallback="")
    if not name:
        return unique_run_dir(output_dir)
    candidate, index = output_dir / name, 2
    while candidate.exists():
        candidate = output_dir / f"{name}_{index}"
        index += 1
    return candidate


def preview_frame_set_export(
    plan: FrameSetExportPlan, output_dir: Path | str, run_name: str | None = None
) -> FrameSetExportPreview:
    """Folder tree with file counts and sizes, before anything is written."""

    set_folder = safe_export_folder_name(plan.set_name, fallback="выборка")
    run_folder = safe_export_folder_name(run_name or "", fallback="Karakal_export_<дата>")
    rows: list[tuple[str, str]] = [
        (f"{Path(output_dir)}\\", ""),
        (f"  {run_folder}\\", ""),
        (f"    {set_folder}\\", f"{len(plan.frames)} кадров"),
    ]
    model_folders = _model_folders(plan)
    total_files = 0
    total_bytes = 0

    def files_text(item: str, count: int, size: int) -> str:
        text = f"{count} файлов, {format_size(size)}"
        if item == ITEM_ERRORS and plan.fill_frames:
            text += f" (из них чёрных: {len(plan.fill_frames)})"
        return text

    layers = error_layers(plan)
    for item in FRAME_ITEMS:
        if item not in plan.items:
            continue
        folder = ITEM_FOLDERS[item]
        if item == ITEM_ERRORS and any(layer for layer, _types in layers):
            rows.append((f"      {folder}\\", ""))
            for layer, _types in layers:
                if len(plan.models) <= 1:
                    count, size = _count_and_size(plan, item, plan.models[0].model_id if plan.models else "")
                    rows.append((f"        {layer}\\", files_text(item, count, size)))
                    total_files += count
                    total_bytes += size
                    continue
                rows.append((f"        {layer}\\", ""))
                for model in plan.models:
                    count, size = _count_and_size(plan, item, model.model_id)
                    rows.append((f"          {model_folders[model.model_id]}\\", files_text(item, count, size)))
                    total_files += count
                    total_bytes += size
            continue
        if item == ITEM_SOURCE or len(plan.models) <= 1:
            model_id = None if item == ITEM_SOURCE else (plan.models[0].model_id if plan.models else "")
            count, size = _count_and_size(plan, item, model_id)
            rows.append((f"      {folder}\\", files_text(item, count, size)))
            total_files += count
            total_bytes += size
            continue
        rows.append((f"      {folder}\\", ""))
        for model in plan.models:
            count, size = _count_and_size(plan, item, model.model_id)
            rows.append((f"        {model_folders[model.model_id]}\\", files_text(item, count, size)))
            total_files += count
            total_bytes += size
    if ITEM_DIRT in plan.items:
        rows.append((f"      {ITEM_FOLDERS[ITEM_DIRT]}\\{DIRT_CSV_FILE}", "1 файл"))
        total_files += 1
    if plan.canvas:
        rows.append((f"      {CANVAS_FILE}", "1 файл"))
        total_files += 1
        total_bytes += 200_000
    if plan.table:
        rows.append((f"      {CSV_FILE}", f"{len(plan.frames)} строк"))
        total_files += 1
        total_bytes += 120 * len(plan.frames)
    width = max(len(name) for name, info in rows if info) if any(info for _name, info in rows) else 0
    lines = tuple(f"{name.ljust(width)}  {info}" if info else name for name, info in rows)
    return FrameSetExportPreview(lines, total_files, total_bytes)


def _copy(source: str, target_dir: Path) -> bool:
    if not source:
        return False
    path = Path(source)
    if not path.is_file():
        return False
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target_dir / path.name)
    return True


def _read_gray(path: str) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def render_errors_over_mask(mask: np.ndarray, errors_bgr: np.ndarray) -> np.ndarray:
    """Dim mask with defect cells tinted and outlined in their type colour."""

    if mask.shape[:2] != errors_bgr.shape[:2]:
        errors_bgr = cv2.resize(errors_bgr, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
    base = cv2.cvtColor((mask.astype(np.float32) * 0.55).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    painted = np.any(errors_bgr > 0, axis=2)
    blended = base.copy()
    blended[painted] = (base[painted].astype(np.float32) * 0.45 + errors_bgr[painted].astype(np.float32) * 0.55).astype(
        np.uint8
    )
    edges = cv2.morphologyEx(painted.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    blended[edges] = errors_bgr[edges]
    return blended


def render_canvas(plan: FrameSetExportPlan) -> np.ndarray:
    """The matrix with only this set's frames coloured, the rest left dark."""

    rows, columns = plan.matrix_size
    rows = max(1, int(rows))
    columns = max(1, int(columns))
    tile = max(1, min(CANVAS_TILE_PX, CANVAS_MAX_SIDE_PX // max(rows, columns)))
    gap = 1 if tile >= 4 else 0
    canvas = np.full((rows * tile, columns * tile, 3), 24, dtype=np.uint8)
    for frame in plan.frames:
        if frame.row < 0 or frame.column < 0 or frame.row >= rows or frame.column >= columns:
            continue
        red, green, blue = plan.canvas_colors.get(frame.key, (200, 200, 200))
        top = frame.row * tile
        left = frame.column * tile
        canvas[top : top + tile - gap, left : left + tile - gap] = (blue, green, red)
    return canvas


def _write_table(plan: FrameSetExportPlan, path: Path) -> None:
    types = list(plan.error_types)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(
            ["кадр", "ключ", "строка", "столбец", "качество_%", "участвует"]
            + [plan.defect_labels.get(item, item) for item in types]
        )
        for frame in plan.frames:
            quality = "" if frame.quality is None else f"{frame.quality * 100.0:.1f}"
            writer.writerow(
                [frame.name, frame.key, frame.row + 1, frame.column + 1, quality, "да" if frame.participating else "нет"]
                + [int(frame.defect_counts.get(item, 0)) for item in types]
            )


def _write_error_maps(plan: FrameSetExportPlan, frame: FrameSetExportFrame, model_id: str, target: Path) -> int:
    """Analyze the frame again with the run's bank and write its machine maps; 0 when it cannot."""

    from .cell_error_analysis import analyze_cell_errors
    from .error_maps import export_maps
    from .grid_anomaly import GridDamageAnalysisConfig, _cell_error_config

    profile = plan.normal_profiles.get(model_id)
    bank = getattr(profile, "normal_bank", None)
    mask_path = frame.mask_paths.get(model_id, "")
    mask = _read_gray(mask_path) if mask_path and bank is not None else None
    if mask is None:
        return 0
    confidence_path = frame.confidence_paths.get(model_id, "")
    confidence = _read_gray(confidence_path) if confidence_path else None
    config = plan.analysis_config if isinstance(plan.analysis_config, GridDamageAnalysisConfig) else GridDamageAnalysisConfig()
    cell_config = _cell_error_config(config.normalized())
    analysis = analyze_cell_errors(
        mask, bank, confidence=confidence, config=cell_config, frame_id=frame.key, frame_path=mask_path
    )
    written = export_maps(
        analysis,
        target,
        Path(frame.name).stem or frame.key,
        mask=mask,
        analysis_parameters={
            "geometry_sensitivity": cell_config.geometry_sensitivity,
            "merge_sensitivity": cell_config.merge_sensitivity,
            "debris_min_area_px": cell_config.debris_min_area_px,
        },
        calibration_fingerprint=plan.calibration_fingerprint,
    )
    return len(written)


def _complete_dirt(plan: FrameSetExportPlan, progress=None, cancelled=None) -> dict[str, dict[str, object]]:
    """Dirt of every exported frame: what the app found, and for frames it has not looked at yet
    (the search was not run, or had not finished) found now from the frame's mask and confidence map
    (from the dirt cache when it was found before)."""

    from .dirt_batch import DirtCancelled, DirtFrame, analyze_dirt_frames
    from .dirt_regions import DirtConfig

    config = plan.dirt_config if isinstance(plan.dirt_config, DirtConfig) else DirtConfig()
    complete: dict[str, dict[str, object]] = {}
    for model in plan.models:
        found = dict(plan.dirt_results.get(model.model_id, {}) or {})
        todo = [
            DirtFrame(frame.key, frame.mask_paths.get(model.model_id, ""), frame.confidence_paths.get(model.model_id, ""))
            for frame in plan.frames
            if frame.key not in found and frame.mask_paths.get(model.model_id, "")
        ]
        if todo:
            def report(done: int, total: int, title=model.title) -> None:
                if progress is not None:
                    progress(0, max(1, len(plan.frames)), f"{ITEM_FOLDERS[ITEM_DIRT]} · {title}: {done}/{total}")

            try:
                found.update(analyze_dirt_frames(todo, config, progress=report, cancelled=cancelled))
            except DirtCancelled:
                pass
        complete[model.model_id] = found
    return complete


def _dirt_report(plan: FrameSetExportPlan, model_id: str, frame_key: str, dirt) -> tuple[dict, str]:
    """The zones of one exported frame with their errors (dirt_error_tree.frame_report) and the
    layer id of ``dirt`` in it."""

    from .dirt_error_tree import frame_report

    layers = tuple(plan.dirt_zone_layers.get(model_id) or (model_id,))
    dirt_by_layer = {layers[0]: dirt}
    for layer in layers[1:]:
        dirt_by_layer[layer] = (plan.dirt_partner_results.get(layer) or {}).get(frame_key)
    errors = (plan.dirt_errors.get(model_id) or {}).get(frame_key)
    source_layers = plan.dirt_source_layers.get(model_id) or None
    filters = plan.dirt_filters.get(model_id) if errors is not None else None
    listed = frame_key not in (plan.dirt_unlisted.get(model_id) or ()) if errors is not None else None
    return frame_report(frame_key, dirt_by_layer, errors, source_layers, filters, listed), layers[0]


def export_frame_set(
    plan: FrameSetExportPlan,
    output_dir: Path | str,
    *,
    run_name: str | None = None,
    progress=None,
    cancelled=None,
) -> FrameSetExportReport:
    """Write the export described by ``plan`` into a new folder (``run_name`` or a dated one)."""

    run_dir = _run_dir(Path(output_dir), run_name)
    set_dir = run_dir / safe_export_folder_name(plan.set_name, fallback="выборка")
    set_dir.mkdir(parents=True, exist_ok=True)
    report = FrameSetExportReport(run_dir=run_dir, set_dir=set_dir)
    model_folders = _model_folders(plan)
    missing: list[str] = []
    written = 0
    fill_frames = plan.fill_frames if ITEM_ERRORS in plan.items else ()
    total = len(plan.frames) + len(fill_frames)
    dirt_rows: list[dict] = []
    dirt_results = _complete_dirt(plan, progress, cancelled) if ITEM_DIRT in plan.items else {}
    dirt_jobs: list = []
    dirt_pool = ThreadPoolExecutor(max_workers=max(2, min(8, os.cpu_count() or 4)))
    for index, frame in enumerate(plan.frames):
        if cancelled is not None and cancelled():
            report.cancelled = True
            break
        frame_missing = False
        if ITEM_SOURCE in plan.items:
            if _copy(frame.original_path, set_dir / ITEM_FOLDERS[ITEM_SOURCE]):
                written += 1
            else:
                frame_missing = True
        for model in plan.models:
            model_dir = model_folders.get(model.model_id, "")
            mask_path = frame.mask_paths.get(model.model_id, "")
            result = frame.results.get(model.model_id)
            if ITEM_MASK in plan.items:
                target = set_dir / ITEM_FOLDERS[ITEM_MASK] / model_dir
                if _copy(mask_path, target):
                    written += 1
                else:
                    frame_missing = True
            if ITEM_CONFIDENCE in plan.items:
                target = set_dir / ITEM_FOLDERS[ITEM_CONFIDENCE] / model_dir
                if _copy(frame.confidence_paths.get(model.model_id, ""), target):
                    written += 1
                else:
                    frame_missing = True
            stem = Path(frame.name).stem or frame.key
            if ITEM_ERRORS in plan.items:
                if result is None:
                    frame_missing = True
                else:
                    # One picture per layer: errors of the cell's shape and of its surroundings apart.
                    for layer, types in error_layers(plan):
                        errors_bgr = render_grid_error_image(result, types, color_mode="color")
                        _write_image(
                            set_dir / ITEM_FOLDERS[ITEM_ERRORS] / layer / model_dir / f"{stem}.png",
                            errors_bgr,
                            plan.errors_format,
                        )
                        written += 1
            if ITEM_ERRORS_OVER_MASK in plan.items:
                mask = _read_gray(mask_path) if mask_path else None
                if result is None or mask is None:
                    frame_missing = True
                else:
                    # For a person: the mask in grey, every error marked by its shape (ui.defect_marks).
                    from ..ui.defect_marks import render_marked_errors

                    overlay = render_marked_errors(mask, result, plan.error_types)
                    _write_image(set_dir / ITEM_FOLDERS[ITEM_ERRORS_OVER_MASK] / model_dir / f"{stem}.png", overlay, "png")
                    written += 1
            if ITEM_ERROR_MAPS in plan.items:
                count = _write_error_maps(plan, frame, model.model_id, set_dir / ITEM_FOLDERS[ITEM_ERROR_MAPS] / model_dir)
                if count:
                    written += count
                else:
                    frame_missing = True
            if ITEM_DIRT in plan.items:
                dirt = dirt_results.get(model.model_id, {}).get(frame.key)
                if dirt is None or getattr(dirt, "error", ""):
                    frame_missing = True
                else:
                    from .dirt_export import csv_rows, write_frame_dirt_files

                    zones_report, report_layer = _dirt_report(plan, model.model_id, frame.key, dirt)
                    # Files are written by a few threads; the picture only for frames with dirt.
                    dirt_jobs.append(
                        dirt_pool.submit(
                            write_frame_dirt_files,
                            dirt,
                            set_dir / ITEM_FOLDERS[ITEM_DIRT] / model_dir,
                            stem,
                            layer=model.title,
                            config=plan.dirt_config,
                            write_view=bool(getattr(dirt, "regions", ())),
                            report=zones_report,
                            report_layer=report_layer,
                        )
                    )
                    while len(dirt_jobs) > 32:
                        written += len(dirt_jobs.pop(0).result())
                    dirt_rows.extend(
                        csv_rows(dirt, frame=stem, layer=model.title, report=zones_report, report_layer=report_layer)
                    )
        if frame_missing:
            missing.append(frame.name)
        if progress is not None:
            progress(index + 1, total, frame.name)
    if fill_frames and not report.cancelled:
        default_size = _run_frame_size(plan)
        for index, frame in enumerate(fill_frames, start=len(plan.frames)):
            if cancelled is not None and cancelled():
                report.cancelled = True
                break
            height, width = _frame_size(frame) or default_size
            black = np.zeros((height, width, 3), dtype=np.uint8)
            stem = Path(frame.name).stem or frame.key
            for model in plan.models:
                model_dir = model_folders.get(model.model_id, "")
                for layer, _types in error_layers(plan):
                    _write_image(
                        set_dir / ITEM_FOLDERS[ITEM_ERRORS] / layer / model_dir / f"{stem}.png", black, plan.errors_format
                    )
                    written += 1
            if progress is not None:
                progress(index + 1, total, frame.name)
    for job in dirt_jobs:
        written += len(job.result())
    dirt_pool.shutdown(wait=True)
    if ITEM_DIRT in plan.items and not report.cancelled:
        from .dirt_export import CSV_FIELDS

        dirt_dir = set_dir / ITEM_FOLDERS[ITEM_DIRT]
        dirt_dir.mkdir(parents=True, exist_ok=True)
        with (dirt_dir / DIRT_CSV_FILE).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(CSV_FIELDS))
            writer.writeheader()
            writer.writerows(dirt_rows)
        written += 1
    if plan.canvas and not report.cancelled:
        _write_image(set_dir / CANVAS_FILE, render_canvas(plan), "png")
        written += 1
    if plan.table and not report.cancelled:
        _write_table(plan, set_dir / CSV_FILE)
        written += 1
    report.written = written
    report.missing = tuple(missing)
    return report
