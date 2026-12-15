"""Adapt an authenticated asset stream to Contour's CIF overlay loader port.

Used by managed (server-streamed) jobs: CIF labels are fetched over HTTP for the
frames the user actually opens, parsed straight into polygons, and kept only in
memory. Nothing is written to disk, and the parsed polygons are not re-decoded on
repeat visits to the same frame. Editing happens in the editor scene and is
written to the output dataset, never back into this read-only source cache.
"""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock

from kraken_core.asset_source import AssetSource

from contour.domain import PolygonData
from contour.serializers_parts.load_polygons_cif import load_polygons_cif_text

_CIF_ENCODINGS = ("utf-8", "utf-8-sig", "cp1251", "cp866")

# A CIF label is a few kilobytes; the bound covers the whole protocol limit
# (10000 frames) with a wide margin while capping worst-case thick labels.
_DEFAULT_MAX_BYTES = 256 * 1024 * 1024

LoadedCif = tuple[str | None, tuple[int, int] | None, list[PolygonData]]


def _decode_cif_text(payload: bytes) -> str:
    for encoding in _CIF_ENCODINGS:
        try:
            return payload.decode(encoding)
        except UnicodeDecodeError:
            continue
    return payload.decode("cp1251", errors="replace")


@dataclass
class AssetCifLoader:
    """Stream and parse CIF labels on demand with a RAM cache of parsed polygons."""

    source: AssetSource
    logical_root: Path
    max_bytes: int = _DEFAULT_MAX_BYTES
    profile_callback: Callable[[str], None] | None = field(default=None, repr=False, compare=False)
    _cache: "OrderedDict[str, tuple[LoadedCif, int]]" = field(default_factory=OrderedDict, repr=False, compare=False)
    _cache_bytes: int = field(default=0, repr=False, compare=False)
    _lock: RLock = field(default_factory=RLock, repr=False, compare=False)

    def _relative(self, path: str) -> str:
        return Path(path).relative_to(self.logical_root).as_posix()

    def __call__(self, path: str) -> LoadedCif:
        relative = self._relative(path)
        with self._lock:
            entry = self._cache.get(relative)
            if entry is not None:
                self._cache.move_to_end(relative)
                image_name, image_size, polygons = entry[0]
                return image_name, image_size, [polygon.clone() for polygon in polygons]
        if self.profile_callback is not None:
            self.profile_callback(relative)
        with self.source.open(relative) as stream:
            payload = stream.read()
        image_name, image_size, polygons = load_polygons_cif_text(_decode_cif_text(payload), name=relative)
        with self._lock:
            self._cache[relative] = ((image_name, image_size, polygons), len(payload))
            self._cache.move_to_end(relative)
            self._cache_bytes += max(1, len(payload))
            while self._cache_bytes > self.max_bytes and len(self._cache) > 1:
                evicted_relative, (evicted_entry, evicted_size) = self._cache.popitem(last=False)
                del evicted_relative, evicted_entry
                self._cache_bytes -= max(1, evicted_size)
        return image_name, image_size, [polygon.clone() for polygon in polygons]

    def invalidate(self, path: str) -> None:
        """Drop a cached label (e.g. after the source is known to change)."""

        relative = self._relative(path)
        with self._lock:
            entry = self._cache.pop(relative, None)
            if entry is not None:
                self._cache_bytes -= max(1, entry[1])

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._cache_bytes = 0


__all__ = ["AssetCifLoader"]
