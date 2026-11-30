"""Read-only, bounded ROI access to CZI documents on Python 3.14."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Mapping
from xml.etree import ElementTree

if TYPE_CHECKING:
    import numpy as np

    from kraken_core.frame_matrix.ports import CancellationToken


@dataclass(frozen=True, slots=True)
class RasterScene:
    index: int
    bounds: tuple[int, int, int, int]
    dtype: str
    dimensions: Mapping[str, tuple[int, int]]
    channels: tuple[str, ...]
    levels: int
    pixel_size_um: tuple[float | None, float | None]


def _pixel_size_um(xml: str) -> tuple[float | None, float | None]:
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError:
        return (None, None)
    values: dict[str, float] = {}
    for scaling in root.iter("Scaling"):
        for distance in scaling.iter("Distance"):
            axis = distance.get("Id", "")
            value = distance.findtext("Value")
            if axis not in ("X", "Y") or value is None:
                continue
            try:
                meters = abs(float(value))
            except ValueError:
                continue
            if math.isfinite(meters) and meters > 0:
                values[axis] = meters * 1_000_000
    return (values.get("X"), values.get("Y"))


class CziRasterSource:
    """Own one CZI file; reads allocate only a selected scene/plane/ROI."""

    def __init__(self, path: str | Path, *, max_roi_bytes: int = 64 * 1024 * 1024) -> None:
        from czifile import CziFile

        self.path = Path(path).resolve(strict=True)
        if self.path.suffix.lower() != ".czi":
            raise ValueError("expected a .czi file")
        self.max_roi_bytes = max(1, int(max_roi_bytes))
        self._lock = threading.RLock()
        self._document = CziFile(self.path, mode="rb", memmap=True)
        try:
            stamp = self.path.stat()
            self.identity = f"{self.path}:{stamp.st_size}:{stamp.st_mtime_ns}"
            calibration = _pixel_size_um(self._document.metadata())
            self.scenes = tuple(
                RasterScene(
                    index=index,
                    bounds=tuple(int(value) for value in image.bbox),
                    dtype=str(image.dtype),
                    dimensions={
                        dim: (int(image.start[position]), int(image.shape[position]))
                        for position, dim in enumerate(image.dims)
                        if dim not in ("X", "Y")
                    },
                    channels=tuple(str(channel) for channel in image.channels),
                    levels=len(image.levels),
                    pixel_size_um=calibration,
                )
                for index, image in self._document.scenes.items()
            )
        except BaseException:
            self._document.close()
            raise

    def read_roi(
        self,
        scene: int,
        roi: tuple[int, int, int, int],
        *,
        plane: Mapping[str, int] | None = None,
        level: int = 0,
        cancellation: CancellationToken | None = None,
    ) -> np.ndarray:
        with self._lock:
            document = self._document
            if document is None:
                raise RuntimeError("CZI source is closed")
            if cancellation is not None and cancellation.cancelled:
                raise InterruptedError("CZI ROI request cancelled")
            try:
                image = document.scenes[int(scene)]
                scene_info = next(info for info in self.scenes if info.index == int(scene))
            except KeyError as exc:
                raise ValueError(f"unknown CZI scene: {scene}") from exc
            except StopIteration as exc:
                raise ValueError(f"unknown CZI scene: {scene}") from exc
            x, y, width, height = (int(value) for value in roi)
            x0, y0, scene_width, scene_height = image.bbox
            if (
                width <= 0
                or height <= 0
                or x < x0
                or y < y0
                or x + width > x0 + scene_width
                or y + height > y0 + scene_height
            ):
                raise ValueError("ROI is outside the selected CZI scene")
            if level < 0 or level >= len(image.levels):
                raise ValueError(f"unsupported CZI pyramid level: {level}")
            selected = {
                dim: int(image.start[position]) for position, dim in enumerate(image.dims) if dim not in ("X", "Y")
            }
            for dim, coordinate in (plane or {}).items():
                if dim not in selected:
                    raise ValueError(f"unsupported CZI plane dimension: {dim}")
                start, count = scene_info.dimensions[dim]
                if not start <= int(coordinate) < start + count:
                    raise ValueError(f"CZI plane coordinate outside range: {dim}={coordinate}")
                selected[dim] = int(coordinate)
            view = image.levels[level](roi=(x, y, width, height), **selected)
            estimated_bytes = math.prod(view.shape) * view.dtype.itemsize
            if estimated_bytes > self.max_roi_bytes:
                raise ValueError(f"CZI ROI exceeds {self.max_roi_bytes} byte allocation limit")
            result = view.asarray(maxworkers=1)
            if cancellation is not None and cancellation.cancelled:
                raise InterruptedError("CZI ROI request cancelled")
            return result

    def metadata_xml(self) -> str:
        with self._lock:
            if self._document is None:
                raise RuntimeError("CZI source is closed")
            return self._document.metadata()

    def close(self) -> None:
        with self._lock:
            if self._document is not None:
                self._document.close()
                self._document = None

    def __enter__(self) -> CziRasterSource:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
