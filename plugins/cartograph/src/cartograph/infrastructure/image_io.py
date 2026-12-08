"""Decode tiles into domain ImageBuffer objects. OpenCV stays here."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from cartograph.domain.errors import GridLoadError
from cartograph.domain.tiles import ImageBuffer, Tile


class OpenCvTileImageLoader:
    def load(self, tile: Tile) -> ImageBuffer:
        if tile.path is None:
            raise GridLoadError(f"tile {tile.source_id} has no filesystem path")
        return load_grayscale(tile.path)


class MemoryTileImageLoader:
    def __init__(self, images: dict[str, ImageBuffer]) -> None:
        self._images = images

    def load(self, tile: Tile) -> ImageBuffer:
        image = self._images.get(tile.source_id)
        if image is None:
            raise GridLoadError(f"no in-memory image for {tile.source_id}")
        return image


def decode_image(path: Path, flags: int) -> np.ndarray:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise GridLoadError(f"Не удалось прочитать {path}: {exc}") from exc
    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags) if data else None
    except cv2.error as exc:
        raise GridLoadError(f"Не удалось декодировать изображение: {path}") from exc
    if image is None:
        raise GridLoadError(f"Не удалось декодировать изображение: {path}")
    return image


def load_grayscale(path: Path) -> ImageBuffer:
    image = decode_image(path, cv2.IMREAD_GRAYSCALE)
    return ImageBuffer(np.ascontiguousarray(image, dtype=np.float32))
