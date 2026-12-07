"""Files of the dirty regions of a run. Qt-free.

For every frame, in ``dirt/<layer>/``:

- ``<frame>.dirt.json``: the regions (box and outline in frame pixels, dirtiness, level, parts,
  edge flag, what made the dirt);
- ``<frame>.dirt.png``: a frame-sized image holding each pixel's region id (0 outside);
- ``<frame>.dirt_view.jpg``: a picture for people, the mask with the regions drawn on it.

``dirt/dirt_regions.csv`` lists every region of the run, one row each; its outline is one cell
of ``x:y`` points joined by ``;``.

The JSON follows ``karakal.dirt_report.v1`` (``report_format``): every region also has its layer,
weight and the errors of the cell check that lie in it (only those passing the list's filters);
``outside`` holds the frame's other errors; ``partner_regions`` the zones of the other layer of a
pair. ``errors_known`` is false when the export had no errors for the frame (the lists are empty);
``filters`` says which filters chose the errors of the layer (null without errors); ``listed`` is
false for a frame the frame filters of the list leave out (its error lists are then empty), true
otherwise, null without errors. The CSV keeps one row per region with the count of its errors only; the errors are in the JSON.
"""

from __future__ import annotations

import csv
import json
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover - OpenCV is a hard dependency of the app
    cv2 = None

from .dirt_error_tree import frame_report, region_weight, result_pitch
from .dirt_geometry import region_contours, region_holes
from .dirt_regions import (
    DirtConfig,
    FrameDirtResult,
    dirt_layers,
    read_gray,
    region_label_image,
    render_dirt_view,
)

DIRT_FOLDER = "dirt"
CSV_NAME = "dirt_regions.csv"
CSV_FIELDS = (
    "frame",
    "layer",
    "id",
    "level",
    "dirtiness",
    "x",
    "y",
    "w",
    "h",
    "parts",
    "area_px",
    "dirty_area_px",
    "edge",
    "contour",
    "peak",
    "weight",
    "error_count",
)


@dataclass(slots=True)
class DirtExportFrame:
    file_name: str
    layer_folder: str
    result: FrameDirtResult | None


@dataclass(slots=True)
class DirtExportReport:
    output_dir: Path
    written: tuple[Path, ...] = ()
    skipped_empty: tuple[str, ...] = ()
    missing_results: tuple[str, ...] = ()
    regions: int = 0
    cancelled: bool = False


def region_payload(region) -> dict:
    x, y, w, h = region.bbox
    payload = {
        "id": int(region.id),
        "level": str(region.level),
        "dirtiness": round(float(region.dirtiness), 3),
        "peak": round(float(region.peak), 3),
        "bbox": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
        "contour": [[int(px), int(py)] for px, py in region.contour],
        "parts": int(region.parts),
        "area_px": int(region.area_px),
        "dirty_area_px": int(region.dirty_area_px),
        "edge": bool(region.edge),
        "signals": {
            "blur_px": int(region.blur_px),
            "unsure_px": int(region.unsure_px),
            "nick_px": int(region.nick_px),
            "crumb_px": int(region.crumb_px),
        },
    }
    outers = region_contours(region)
    if len(outers) > 1:
        payload["contours"] = [[[int(px), int(py)] for px, py in ring] for ring in outers]
    holes = region_holes(region)
    if holes:
        payload["holes"] = [[[int(px), int(py)] for px, py in hole] for hole in holes]
    return payload


def _own_report(result: FrameDirtResult, report: dict | None, report_layer: str) -> dict:
    return report if report is not None else frame_report(str(result.frame_id), {report_layer: result}, None)


def frame_payload(
    result: FrameDirtResult,
    *,
    frame: str = "",
    layer: str = "",
    report: dict | None = None,
    report_layer: str = "",
) -> dict:
    """``report`` (dirt_error_tree.frame_report) gives the errors of the zones; ``report_layer``
    is the layer id ``result`` belongs to in it (the other layers' zones go to ``partner_regions``)."""

    report_layer = str(report_layer or layer)
    report = _own_report(result, report, report_layer)
    zones = {(str(zone["layer"]), int(zone["id"])): zone for zone in report.get("zones", ())}
    regions = []
    for region in result.regions:
        payload = region_payload(region)
        zone = zones.pop((report_layer, int(region.id)), None)
        payload["layer"] = report_layer
        payload["weight"] = zone["weight"] if zone else region_weight(region, result_pitch(result))
        payload["error_count"] = zone["error_count"] if zone else 0
        payload["errors"] = list(zone["errors"]) if zone else []
        regions.append(payload)
    return {
        "report_format": report.get("format"),
        "frame": str(frame or result.frame_id),
        "layer": str(layer),
        "width": int(result.width),
        "height": int(result.height),
        "source": {
            "mask": str(result.mask_path),
            "confidence": str(result.confidence_path) if result.used_confidence else None,
        },
        "settings": dict(result.settings or {}),
        "errors_known": bool(report.get("errors_known")),
        "filters": report.get("filters"),
        "listed": report.get("listed"),
        "regions": regions,
        "partner_regions": list(zones.values()),
        "outside": list(report.get("outside", ())),
    }


def csv_rows(
    result: FrameDirtResult,
    *,
    frame: str = "",
    layer: str = "",
    report: dict | None = None,
    report_layer: str = "",
) -> list[dict]:
    report_layer = str(report_layer or layer)
    counts = {
        int(zone["id"]): int(zone["error_count"])
        for zone in (report or {}).get("zones", ())
        if str(zone["layer"]) == report_layer
    }
    known = bool((report or {}).get("errors_known"))
    pitch = result_pitch(result)
    rows = []
    for region in result.regions:
        x, y, w, h = region.bbox
        rows.append(
            {
                "frame": str(frame or result.frame_id),
                "layer": str(layer),
                "id": int(region.id),
                "level": str(region.level),
                "dirtiness": round(float(region.dirtiness), 3),
                "x": int(x),
                "y": int(y),
                "w": int(w),
                "h": int(h),
                "parts": int(region.parts),
                "area_px": int(region.area_px),
                "dirty_area_px": int(region.dirty_area_px),
                "edge": int(bool(region.edge)),
                "contour": ";".join(f"{int(px)}:{int(py)}" for px, py in region.contour),
                "peak": round(float(region.peak), 3),
                "weight": region_weight(region, pitch),
                "error_count": counts.get(int(region.id), 0) if known else "",
            }
        )
    return rows


def _write_bytes(path: Path, extension: str, image: np.ndarray, params: list[int] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(extension, image, params or [])
    if not ok:
        raise OSError(f"cannot encode {path}")
    encoded.tofile(str(path))


def write_frame_dirt_files(
    result: FrameDirtResult,
    folder: Path,
    file_stem: str,
    *,
    layer: str = "",
    config: DirtConfig | None = None,
    write_view: bool = True,
    report: dict | None = None,
    report_layer: str = "",
) -> tuple[Path, ...]:
    """The JSON, the label image and (when the mask can be read) the picture of one frame."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    json_path = folder / f"{file_stem}.dirt.json"
    payload = frame_payload(result, frame=file_stem, layer=layer, report=report, report_layer=report_layer)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    written = [json_path]
    if result.width > 0 and result.height > 0:
        label_path = folder / f"{file_stem}.dirt.png"
        _write_bytes(label_path, ".png", region_label_image(result))
        written.append(label_path)
    if write_view:
        mask = read_gray(result.mask_path)
        if mask is not None:
            confidence = read_gray(result.confidence_path) if result.used_confidence else None
            if confidence is not None and confidence.shape != mask.shape:
                confidence = None
            view = render_dirt_view(mask, result, dirt_layers(mask, confidence, config))
            view_path = folder / f"{file_stem}.dirt_view.jpg"
            _write_bytes(view_path, ".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            written.append(view_path)
    return tuple(written)


def export_dirt_frames(
    frames: tuple[DirtExportFrame, ...] | list[DirtExportFrame],
    output_dir: Path,
    *,
    skip_empty: bool = False,
    write_view: bool = True,
    config: DirtConfig | None = None,
    progress=None,
    cancelled=None,
    workers: int = 4,
) -> DirtExportReport:
    """Write ``dirt/`` under ``output_dir``. ``cancelled`` is a zero-arg callable."""

    root = Path(output_dir) / DIRT_FOLDER
    root.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    skipped: list[str] = []
    missing: list[str] = []
    rows: list[dict] = []
    total = max(1, len(frames))
    in_flight: deque[Future] = deque()
    stopped = False
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for index, frame in enumerate(frames):
            if cancelled is not None and cancelled():
                stopped = True
                break
            label = f"{frame.layer_folder}/{frame.file_name}"
            if progress is not None:
                progress(index, total, label)
            result = frame.result
            if result is None or result.error:
                missing.append(label)
                continue
            if skip_empty and not result.regions:
                skipped.append(label)
                continue
            stem = Path(frame.file_name).stem
            rows.extend(csv_rows(result, frame=stem, layer=frame.layer_folder))
            in_flight.append(
                pool.submit(
                    write_frame_dirt_files,
                    result,
                    root / frame.layer_folder,
                    stem,
                    layer=frame.layer_folder,
                    config=config,
                    write_view=write_view,
                )
            )
            while len(in_flight) > 4 * max(1, int(workers)):
                written.extend(in_flight.popleft().result())
        while in_flight:
            written.extend(in_flight.popleft().result())
    with (root / CSV_NAME).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    written.append(root / CSV_NAME)
    if progress is not None and not stopped:
        progress(total, total, "")
    return DirtExportReport(
        output_dir=root,
        written=tuple(written),
        skipped_empty=tuple(skipped),
        missing_results=tuple(missing),
        regions=len(rows),
        cancelled=stopped,
    )


def read_contour(cell: str) -> list[tuple[int, int]]:
    """The outline of a ``dirt_regions.csv`` row back as points."""

    points = []
    for item in str(cell or "").split(";"):
        if ":" in item:
            x, y = item.split(":", 1)
            points.append((int(x), int(y)))
    return points
