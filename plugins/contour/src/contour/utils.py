from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from threading import Lock
from typing import BinaryIO

import cv2
import numpy as np

from ._native import backend
from ._native.backend import binary_mask, normalize_u8
from .application.processing import DisplaySettings
from .domain import PolygonData
from .i18n import tr

SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_CV2_DECODE_LOCK = Lock()


def is_image_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_IMAGE_SUFFIXES


def is_visible_image_path(path: str | Path) -> bool:
    normalized = Path(path)
    return is_image_path(normalized) and not normalized.name.startswith("_")


def scan_image_files(directory: str | Path) -> list[str]:
    root = Path(directory)
    if not root.exists() or not root.is_dir():
        return []
    return [
        str(path)
        for path in sorted(root.iterdir(), key=lambda item: item.name.lower())
        if path.is_file() and is_visible_image_path(path)
    ]


def ensure_directory(path: str | Path) -> Path:
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    return root


def ensure_uint8(image: np.ndarray) -> np.ndarray:
    return normalize_u8(image)


def _imread_unicode_safe(path: str | Path | BinaryIO, flags: int) -> np.ndarray | None:
    if not isinstance(path, (str, Path)):
        raw_bytes = np.frombuffer(path.read(), dtype=np.uint8)
        with _CV2_DECODE_LOCK:
            return cv2.imdecode(raw_bytes, flags) if raw_bytes.size else None
    if isinstance(path, str):
        normalized_text = path
        if not os.path.isfile(path):
            raise FileNotFoundError(tr("unable_to_load_image", path=path))
    else:
        normalized_path = Path(path)
        if not normalized_path.exists():
            raise FileNotFoundError(tr("unable_to_load_image", path=normalized_path))
        normalized_text = str(normalized_path)
    try:
        raw_bytes = np.fromfile(normalized_text, dtype=np.uint8)
    except OSError as exc:
        raise FileNotFoundError(tr("unable_to_read_image_bytes", path=normalized_text)) from exc
    if raw_bytes.size == 0:
        raise FileNotFoundError(tr("unable_to_read_image_bytes", path=normalized_text))
    with _CV2_DECODE_LOCK:
        return cv2.imdecode(raw_bytes, flags)


def imwrite_unicode_safe(path: str | Path, image: np.ndarray) -> None:
    normalized_path = Path(path)
    suffix = normalized_path.suffix or ".png"
    success, encoded = cv2.imencode(suffix, image)
    if not success:
        raise ValueError(tr("unable_to_encode_image", path=normalized_path))
    encoded.tofile(str(normalized_path))


def load_image_grayscale(path: str | Path) -> np.ndarray:
    image = _imread_unicode_safe(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(tr("unable_to_load_image", path=path))
    return ensure_uint8(backend.display_gray(image))


def load_image_color_thumbnail(path: str | Path, max_width: int, max_height: int, *, cover: bool = False) -> np.ndarray:
    """Load a color image scaled down for thumbnail grids (avoids full-resolution decode)."""

    target_w = max(1, int(max_width))
    target_h = max(1, int(max_height))
    target_max = max(target_w, target_h)
    if target_max <= 128:
        flags = cv2.IMREAD_REDUCED_COLOR_8
    elif target_max <= 512:
        flags = cv2.IMREAD_REDUCED_COLOR_4
    else:
        flags = cv2.IMREAD_REDUCED_COLOR_2
    image = _imread_unicode_safe(path, flags)
    if image is None:
        raise FileNotFoundError(tr("unable_to_load_image", path=path))
    return backend.thumbnail(backend.decoded_color(image), (target_w, target_h), cover)


def load_image_color(path: str | Path | BinaryIO) -> np.ndarray:
    image = _imread_unicode_safe(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(tr("unable_to_load_image", path=path))
    return backend.decoded_color(image)


def ensure_binary_mask(image: np.ndarray) -> np.ndarray:
    return binary_mask(ensure_uint8(image))


def cv_to_qimage(image: np.ndarray | None):
    from .adapters.qt.image_conversion import cv_to_qimage as _cv_to_qimage

    return _cv_to_qimage(image)


def draw_polygon_overlay(
    image: np.ndarray,
    polygons: Iterable[PolygonData],
    display_settings: DisplaySettings,
) -> np.ndarray:
    return backend.export_overlay(image, polygons, display_settings, hex_to_bgr)


def _is_ellipse_display_polygon(polygon: PolygonData) -> bool:
    return polygon.shape_hint == "box" or polygon.category == "via"


def _ellipse_geometry_from_points(points: np.ndarray) -> tuple[tuple[int, int], tuple[int, int]]:
    return backend.ellipse_geometry(points)


def hex_to_bgr(value: str) -> tuple[int, int, int]:
    text = value.lstrip("#")
    if len(text) != 6:
        return 0, 255, 0
    red = int(text[0:2], 16)
    green = int(text[2:4], 16)
    blue = int(text[4:6], 16)
    return blue, green, red
