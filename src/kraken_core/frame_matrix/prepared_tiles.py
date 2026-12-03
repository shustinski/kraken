"""Tile pyramid prepared ahead of a viewport request.

The finest prepared level covers 16 matrix cells. Each coarser level doubles
that span, the same steps the view uses when it zooms out. Close zoom asks for
smaller tiles (8, 4, 2 or 1 cell) so a frame gets more pixels; those are built
only when requested. A request only reads a PNG that was written earlier.
Missing tiles are queued and the caller is told to try again.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import queue
import re
import shutil
import tempfile
import threading
import zlib
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Executor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageChops, UnidentifiedImageError

from kraken_core.frame_matrix import profiling
from kraken_core.frame_matrix.transport import (
    COMPACT_MAGIC, RASTER_PAGE_CELLS, compact_raster_page, detail_header, pack_details, zstd,
)
from kraken_core.frame_matrix.mosaic import MOSAIC_EDGE, MosaicCache, compose_mosaic, mosaic_slot

_LOGGER = logging.getLogger(__name__)
FINEST_CELLS = 16
# A one-cell tile gives a frame the whole mosaic edge, so previews must be that large.
_PREVIEW_EDGE = MOSAIC_EDGE
# Bump when tile pixels change so tiles written by older code are not served.
TILE_FORMAT = 3
_BUILDING = threading.local()
_PYRAMID_REGISTRY_LOCK = threading.Lock()
_DETAIL_CACHE = MosaicCache(limit=4096, max_bytes=64 * 1024 * 1024)
_WINDOW_CACHE = MosaicCache(limit=128, max_bytes=64 * 1024**2)
_WINDOW_LOCKS = tuple(threading.Lock() for _ in range(128))
_TIMING = "matrix_tile_timing"


class MatrixTileNotReady(LookupError):
    """The tile file does not exist yet."""


def building_tiles() -> bool:
    return bool(getattr(_BUILDING, "active", False))


@contextmanager
def tile_build_scope():
    previous = building_tiles()
    _BUILDING.active = True
    try:
        yield
    finally:
        _BUILDING.active = previous


def tile_root_for(owner: object) -> Path:
    configured = getattr(owner, "matrix_tile_root", None)
    if configured:
        return Path(configured)
    factory = getattr(owner, "uow_factory", None)
    blobs = getattr(factory, "blobs", None)
    root = getattr(blobs, "root", None)
    if root is not None:
        return Path(root).parent / "matrix-tiles"
    return Path(tempfile.gettempdir()) / "kraken-matrix-tiles"


def grid_size(project: object) -> tuple[int, int]:
    if isinstance(project, Mapping):
        return int(project["width"]), int(project["height"])
    return int(getattr(project, "width")), int(getattr(project, "height"))


def content_stamp(project: object, fallback: str) -> str:
    if isinstance(project, Mapping):
        revision = project.get("revision", fallback)
    else:
        revision = getattr(project, "revision", fallback)
    return str(revision if revision not in (None, "") else fallback)


def pyramid_cell_sizes(width: int, height: int) -> tuple[int, ...]:
    """Powers of two from 16 up to a tile that covers the whole matrix."""

    span = max(int(width), int(height), 1)
    size = FINEST_CELLS
    sizes = []
    while True:
        sizes.append(size)
        if size >= span:
            return tuple(sizes)
        size *= 2


def tile_rect(
    width: int,
    height: int,
    cells: int,
    tile_x: int,
    tile_y: int,
    orientation: str,
) -> tuple[int, int, int, int]:
    """Bounds of one graphics tile. Y-up rows start at the top of the matrix."""

    x1 = int(tile_x) * int(cells) + 1
    x2 = min(int(width), x1 + int(cells) - 1)
    row1 = int(tile_y) * int(cells)
    row2 = min(int(height) - 1, row1 + int(cells) - 1)
    if orientation == "y_up":
        y_top = int(height) - row1
        y_bottom = int(height) - row2
    else:
        y_top = row1 + 1
        y_bottom = row2 + 1
    return x1, min(y_top, y_bottom), x2, max(y_top, y_bottom)


def iter_tile_rects(width: int, height: int, cells: int, orientation: str):
    columns = max(1, -(-int(width) // int(cells)))
    rows = max(1, -(-int(height) // int(cells)))
    for tile_y in range(rows):
        for tile_x in range(columns):
            yield tile_rect(width, height, cells, tile_x, tile_y, orientation)


def preview_png(payload: bytes, edge: int = _PREVIEW_EDGE) -> bytes | None:
    """Shrink one source before it is pasted into a tile."""

    import io

    try:
        output = io.BytesIO()
        with Image.open(io.BytesIO(payload)) as source:
            if source.format == "JPEG":
                source.draft("RGB", (int(edge), int(edge)))
            frame = source if source.mode in {"RGB", "L"} else source.convert("RGBA")
            frame.thumbnail((int(edge), int(edge)), Image.Resampling.LANCZOS)
            if frame.mode == "RGB" and "transparency" not in frame.info and "icc_profile" not in frame.info:
                # Some microscopes store monochrome frames as three identical
                # channels. Only collapse them if every output pixel agrees.
                red, green, blue = frame.split()
                if red.tobytes() == green.tobytes() == blue.tobytes():
                    frame = red
            frame.save(output, "PNG", compress_level=1)
    except (UnidentifiedImageError, OSError, ValueError):
        return None
    return output.getvalue()


def _directory_name(key: tuple[object, ...]) -> str:
    raw = "\0".join(str(part) for part in key)
    return hashlib.sha256(raw.encode()).hexdigest()


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(dir=path.parent, suffix=".part")
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _urgent_area(request: tuple[str, int, int, int, int]) -> int:
    _orientation, x1, y1, x2, y2 = request
    return (int(x2) - int(x1) + 1) * (int(y2) - int(y1) + 1)


def _newer_stamp(stored: str, observed: str) -> bool:
    if not stored or not observed or stored == observed:
        return False
    if "T" in stored or "T" in observed:
        return observed > stored
    return True


def _encode_raster_pixels(png: bytes) -> tuple[bytes, bytes]:
    """Preserve RGBA samples, compacting opaque monochrome to one channel."""
    with Image.open(io.BytesIO(png)) as frame:
        if frame.info.get("icc_profile") or frame.size != (MOSAIC_EDGE, MOSAIC_EDGE):
            return b"P", png
        rgba = frame.convert("RGBA")
        red, green, blue, alpha = rgba.split()
        monochrome = (alpha.getextrema() == (255, 255)
                      and not ImageChops.difference(red, green).getbbox()
                      and not ImageChops.difference(red, blue).getbbox())
        pixels = red if monochrome else rgba
        return (b"L" if monochrome else b"R"), zlib.compress(pixels.tobytes(), level=1)


@dataclass(frozen=True, slots=True)
class _RasterIndex:
    snapshot: object
    width: int
    height: int
    pages: dict[tuple[int, int], list[tuple[int, int, str]]] | None
    revisions: dict[tuple[int, int], str]


class PreparedTilePyramid:
    """One layer revision. Files stay on disk; the request path never composes."""

    def __init__(
        self,
        directory: Path,
        load_index: Callable[[], tuple[str, int, int, tuple[Mapping[str, object], ...]]],
        read_image: Callable[[Mapping[str, object]], bytes | None],
        on_ready: Callable[[], None] | None = None,
        shared_previews: PreparedTilePyramid | None = None,
    ) -> None:
        self.directory = Path(directory)
        self._load_index = load_index
        self._read_image = read_image
        self._on_ready = on_ready
        self._shared_previews = shared_previews
        self._lock = threading.Lock()
        self._run_lock = threading.Lock()
        self._publication_lock = threading.Lock()
        self._raster_locks = tuple(threading.Lock() for _ in range(16))
        self._detail_namespace = object()
        self._preview_locks = tuple(threading.Lock() for _ in range(32))
        self._urgent: queue.SimpleQueue[tuple[str, int, int, int, int]] = queue.SimpleQueue()
        self._urgent_pending: dict[tuple[str, int, int, int, int], None] = {}
        self._urgent_since: dict[tuple[str, int, int, int, int], float] = {}
        self._thread: threading.Thread | None = None
        self._generation = 0
        self._stamp = ""
        self._width = 0
        self._height = 0
        self._cell_blocks: dict[tuple[int, int], list[Mapping[str, object]]] = {}
        self._cell_count = 0
        self._indexed = False
        self._raster_index = None
        self._raster_index_lock = threading.Lock()

    def note_content_stamp(self, stamp: str) -> None:
        """Start or restart preparation when the layer content changes."""

        observed = str(stamp or "")
        restart = False
        with self._lock:
            if _newer_stamp(self._stamp, observed):
                self._generation += 1
                self._indexed = False
                self._marker().unlink(missing_ok=True)
                restart = True
        self.ensure_started(force=restart)

    def read(self, *, x1: int, y1: int, x2: int, y2: int, orientation: str) -> bytes:
        token = self._published_token()
        path = None if token is None else self._tile_path(token, orientation, x1, y1, x2, y2)
        if path is not None and path.is_file():
            try:
                return path.read_bytes()
            except FileNotFoundError:
                pass
        request = (str(orientation), int(x1), int(y1), int(x2), int(y2))
        if profiling.enabled(_TIMING):
            self._urgent_since.setdefault(request, perf_counter())
        self._urgent.put(request)
        self.ensure_started(force=True)
        raise MatrixTileNotReady("matrix tile is not prepared")

    def raster_page(self, column: int, row: int, read_frame: Callable[[Mapping[str, object]], bytes | None],
                    *, read_pixels=None, cache_directory: Path | None = None) -> bytes:
        """Serve one immutable page of the active representation selection."""
        if min(column, row) < 0:
            raise ValueError("Negative raster page coordinate")
        index = self._raster_index_for(None)
        x1, y1 = column * RASTER_PAGE_CELLS + 1, row * RASTER_PAGE_CELLS + 1
        if x1 > index.width or y1 > index.height:
            raise ValueError("Raster page is outside the matrix")
        revision = index.revisions.get((column, row))
        if revision is None:
            return pack_details({"cells": []})
        path = self._raster_path(cache_directory or self.directory, revision, packed=read_pixels is not None)
        try:
            return path.read_bytes()
        except FileNotFoundError:
            pass
        with self._raster_locks[hash((column, row)) % len(self._raster_locks)]:
            if path.is_file():
                return path.read_bytes()
            if index.pages is None:
                index = self._raster_index_for(index.snapshot, require_cells=True)
                if index.revisions.get((column, row)) != revision:
                    raise MatrixTileNotReady("Raster selection changed during page preparation")
            cells = []
            complete = True
            for x, y, digest in index.pages[column, row]:
                cell = {"x": x, "y": y, "asset_sha256": digest}
                if read_pixels is not None:
                    pixels = read_pixels(cell)
                else:
                    image = read_frame(cell)
                    pixels = {"preview_bytes": image} if image else None
                if pixels:
                    cells.append({**cell, **pixels})
                else:
                    complete = False
            packet = pack_details({"cells": cells, "raster_revision": revision if complete else ""})
            if complete:
                _atomic_write(path, packet)
            return packet

    @staticmethod
    def _raster_path(directory: Path, revision: str, *, packed: bool) -> Path:
        return directory / ("raster-pixels" if packed else "raster-pages") / revision[:2] / revision

    def prepare_raster_pages(self, snapshot, frames: PreparedTilePyramid, executor: Executor) -> None:
        def prepare(entry):
            page, revision = entry
            path = self._raster_path(frames.directory, revision, packed=True)
            if not path.is_file() or (zstd and not path.with_suffix(".zst").is_file()):
                self._batch_page(page, revision, frames, compact=zstd is not None)

        for _ in executor.map(prepare, self.raster_revisions(snapshot).items(), buffersize=16):
            pass

    def _batch_page(self, page, revision, frames, *, compact):
        if revision is None:
            return pack_details({"cells": []})
        path = self._raster_path(frames.directory, revision, packed=True)
        compressed = path.with_suffix(".zst")
        if compact:
            try:
                cached = compressed.read_bytes()
            except FileNotFoundError:
                pass
            else:
                if cached:
                    return cached
                compact = False
        try:
            packet = path.read_bytes()
        except FileNotFoundError:
            packet = self.raster_page(*page, frames.frame_tile, read_pixels=frames.frame_pixels,
                                      cache_directory=frames.directory)
        if not compact or detail_header(packet)[0].get("raster_revision") != revision:
            return packet
        # Filtered views share this immutable file. One producer per revision
        # avoids recompressing the same page for every connecting workstation.
        with frames._raster_locks[hash(revision) % len(frames._raster_locks)]:
            try:
                return compressed.read_bytes() or packet
            except FileNotFoundError:
                pass
            packed = compact_raster_page(packet)
            try:
                _atomic_write(compressed, packed if packed.startswith(COMPACT_MAGIC) else b"")
            except PermissionError:
                # On Windows another process may already be streaming the
                # identical revision it finished publishing during compression.
                if not compressed.is_file():
                    raise
            return packed

    def read_raster_batch(self, pages, snapshot, frames: PreparedTilePyramid, *, compact=False):
        from kraken_core.frame_matrix.transport import raster_packet

        index = self._raster_index_for(snapshot)
        if any(x * RASTER_PAGE_CELLS >= index.width or y * RASTER_PAGE_CELLS >= index.height for x, y in pages):
            raise ValueError("Raster page is outside the matrix")
        def chunks():
            pending = []
            size = 0
            for i, page in enumerate(pages):
                data = self._batch_page(page, index.revisions.get(page), frames, compact=compact)
                pending.append(raster_packet(page, data))
                size += len(pending[-1])
                # Yield the first page immediately. Amortize the ASGI worker
                # hand-off for subsequent pages without buffering a full batch.
                if i == 0 or size >= 2 * 1024**2:
                    yield b"".join(pending)
                    pending.clear()
                    size = 0
            if pending:
                yield b"".join(pending)

        return chunks()

    def read_raster_window(self, masks, snapshot, frames: PreparedTilePyramid, *, compact=False, neighbors=False,
                           executor: Executor | None = None) -> bytes:
        index = self._raster_index_for(snapshot)
        for x, y in masks:
            if min(x, y) < 0 or x * RASTER_PAGE_CELLS >= index.width or y * RASTER_PAGE_CELLS >= index.height:
                raise ValueError("Raster window is outside the matrix")
        key = (self.directory, compact, neighbors, tuple(sorted((page, index.revisions.get(page), bits) for page, bits in masks.items())))
        with _WINDOW_LOCKS[hash(key) % len(_WINDOW_LOCKS)]:
            cached = _WINDOW_CACHE.get(key)
            if cached is not None:
                return cached
            if neighbors and compact:
                packet, complete = self._window_pages(index, frames, masks, executor)
            else:
                packet, complete = self._window_pixels(index, frames, masks, executor)
                if compact:
                    packet = compact_raster_page(packet)
            if complete:
                _WINDOW_CACHE.put(key, packet)
            return packet

    def _window_pages(self, index, frames, masks, executor):
        from kraken_core.frame_matrix.transport import WINDOW_CELL_LIMIT, WINDOW_PAGES_MAGIC, raster_packet

        chunks = [WINDOW_PAGES_MAGIC]
        extra_cells = WINDOW_CELL_LIMIT
        complete = True
        for page, mask in masks.items():
            requested = mask.bit_count()
            extra = RASTER_PAGE_CELLS**2 - requested
            data = None
            revision = index.revisions.get(page)
            if revision and extra <= extra_cells:
                path = self._raster_path(frames.directory, revision, packed=True).with_suffix(".zst")
                try:
                    # A ready, compressed page also covers nearby scroll positions.
                    # Do not send a multi-megabyte page for a single entering cell.
                    if 0 < path.stat().st_size <= requested * 32 * 1024:
                        data = path.read_bytes()
                        extra_cells -= extra
                except FileNotFoundError:
                    pass
            if data is None:
                data, ready = self._window_pixels(index, frames, {page: mask}, executor)
                complete &= ready
            chunks.append(raster_packet(page, data))
        return b"".join(chunks), complete

    def _window_pixels(self, index, frames, masks, executor):
        from kraken_core.frame_matrix.transport import selected_raster_cells

        cells = []
        missing = []
        for (x, y), mask in masks.items():
            revision = index.revisions.get((x, y))
            if revision is None:
                continue
            path = self._raster_path(frames.directory, revision, packed=True)
            try:
                stream = path.open("rb")
            except FileNotFoundError:
                if index.pages is None:
                    index = self._raster_index_for(index.snapshot, require_cells=True)
                if index.revisions.get((x, y)) != revision:
                    raise MatrixTileNotReady("Raster selection changed during frame preparation")
                for col, row, digest in index.pages[x, y]:
                    bit = ((row - 1) % RASTER_PAGE_CELLS) * RASTER_PAGE_CELLS + (col - 1) % RASTER_PAGE_CELLS
                    if mask & (1 << bit):
                        missing.append({"x": col, "y": row, "asset_sha256": digest})
                continue
            with stream:
                cells.extend(selected_raster_cells(stream, mask))
        complete = True
        if missing:
            samples = (executor.map(frames.frame_pixels, missing, buffersize=8) if executor is not None
                       else map(frames.frame_pixels, missing))
            for cell, pixels in zip(missing, samples, strict=True):
                if pixels:
                    cells.append(cell | pixels)
                else:
                    complete = False
        return pack_details({"cells": cells}), complete

    def raster_revisions(self, snapshot: object) -> dict[tuple[int, int], str]:
        return self._raster_index_for(snapshot).revisions

    def _raster_index_for(self, snapshot: object, *, require_cells: bool = False) -> _RasterIndex:
        # Refresh once on opening a layer, including deletion of an older frame
        # that does not advance the maximum image timestamp in its viewport.
        current = self._raster_index
        if snapshot is None and current is not None and (not require_cells or current.pages is not None):
            return current
        with self._raster_index_lock:
            if callable(snapshot):
                snapshot = snapshot()
            current = self._raster_index
            if current is not None and (snapshot is None or current.snapshot == snapshot) and (not require_cells or current.pages is not None):
                return current
            durable = isinstance(snapshot, tuple) and snapshot[:1] == ("raster-db-v1",)
            manifest = self.directory / f"raster-index-{TILE_FORMAT}.json"
            if durable and not require_cells:
                try:
                    data = manifest.read_bytes()
                    checksum, body = data.split(b"\n", 1)
                    if hashlib.sha256(body).hexdigest().encode() != checksum:
                        raise ValueError("Raster manifest checksum mismatch")
                    stamp, width, height, records = json.loads(body)
                    if stamp == repr(snapshot):
                        if type(width) is not int or type(height) is not int or min(width, height) < 1:
                            raise ValueError("Invalid raster manifest dimensions")
                        for x, y, digest in records:
                            if (type(x) is not int or type(y) is not int or min(x, y) < 0
                                    or x * RASTER_PAGE_CELLS >= width or y * RASTER_PAGE_CELLS >= height
                                    or re.fullmatch(r"[0-9a-f]{64}", digest) is None):
                                raise ValueError("Invalid raster manifest page")
                        revisions = {(x, y): digest for x, y, digest in records}
                        self._raster_index = _RasterIndex(snapshot, width, height, None, revisions)
                        return self._raster_index
                except FileNotFoundError:
                    pass
                except (ValueError, TypeError, OSError):
                    _LOGGER.warning("Rebuilding unreadable raster manifest %s", manifest, exc_info=True)
            _, width, height, cells = self._load_index()
            pages = {}
            for cell in cells:
                if digest := cell.get("asset_sha256"):
                    x, y = int(cell["x"]), int(cell["y"])
                    page = ((x - 1) // RASTER_PAGE_CELLS, (y - 1) // RASTER_PAGE_CELLS)
                    pages.setdefault(page, []).append((x, y, digest))
            revisions = {
                page: hashlib.sha256(repr((TILE_FORMAT, sorted(entries))).encode("utf-8")).hexdigest()
                for page, entries in pages.items()
            }
            self._raster_index = _RasterIndex(snapshot, width, height, pages, revisions)
            if durable:
                body = json.dumps([repr(snapshot), width, height, [(x, y, rev) for (x, y), rev in revisions.items()]],
                                  separators=(",", ":")).encode()
                try:
                    _atomic_write(manifest, hashlib.sha256(body).hexdigest().encode() + b"\n" + body)
                except OSError:
                    _LOGGER.warning("Could not persist raster manifest %s", manifest, exc_info=True)
            return self._raster_index

    def build_now(self) -> None:
        with self._run_lock:
            while True:
                generation = self._generation
                self._build(generation)
                if generation == self._generation:
                    return

    def regenerate_now(self) -> None:
        """Discard this layer's prepared tiles and previews, then rebuild."""
        with self._run_lock:
            with self._lock:
                self._generation += 1
                self._indexed = False
                self._stamp = ""
                self._raster_index = None
                self._urgent_pending.clear()
                while not self._urgent.empty():
                    self._urgent.get_nowait()
            with ExitStack() as readers:
                for lock in self._preview_locks:
                    readers.enter_context(lock)
                if self.directory.exists():
                    shutil.rmtree(self.directory)
                self._detail_namespace = object()
            while True:
                generation = self._generation
                self._build(generation)
                if generation == self._generation:
                    return

    def regenerate(self) -> None:
        def run() -> None:
            try:
                self.regenerate_now()
            except Exception:
                _LOGGER.exception("Matrix tile regeneration failed in %s", self.directory)

        threading.Thread(target=run, name="matrix-tiles-regenerate", daemon=True).start()

    def ensure_started(self, *, force: bool = False) -> None:
        with self._lock:
            if not force and self._marker().is_file() and self._urgent.empty():
                return
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._execute, name="matrix-tiles", daemon=True)
            self._thread.start()

    def _execute(self) -> None:
        if not self._run_lock.acquire(blocking=False):
            return
        try:
            while True:
                generation = self._generation
                self._build(generation)
                if generation == self._generation:
                    return
        except Exception:
            _LOGGER.exception("Matrix tile preparation failed in %s", self.directory)
        finally:
            self._run_lock.release()

    def _build(self, generation: int) -> None:
        if not self._indexed:
            stamp, width, height, cells = self._load_index()
            if generation != self._generation:
                return
            self._stamp = str(stamp)
            self._width = int(width)
            self._height = int(height)
            blocks: dict[tuple[int, int], list[Mapping[str, object]]] = {}
            for cell in cells:
                x, y = int(cell["x"]), int(cell["y"])
                key = ((x - 1) // FINEST_CELLS, (y - 1) // FINEST_CELLS)
                blocks.setdefault(key, []).append(cell)
            self._cell_blocks = blocks
            self._cell_count = len(cells)
            if self._published_token() != self._token():
                self._publish(self._token())
            self._indexed = True
        if generation != self._generation:
            return
        width, height = self._width, self._height
        self._drain_urgent()
        if self._marker().is_file() and self._urgent.empty():
            return
        build_started = perf_counter()
        for tile_cells in pyramid_cell_sizes(width, height):
            level_started = perf_counter()
            written = 0
            for orientation in ("y_down", "y_up"):
                for rect in iter_tile_rects(width, height, tile_cells, orientation):
                    if generation != self._generation:
                        return
                    self._drain_urgent()
                    if self._write_tile(orientation, *rect) is not None:
                        written += 1
            profiling.timing(
                _TIMING, "level_built", side="server", cells=tile_cells, tiles_written=written,
                ms=(perf_counter() - level_started) * 1000,
            )
        self._drain_urgent()
        profiling.timing(
            _TIMING, "build_done", side="server", frames=self._cell_count, ms=(perf_counter() - build_started) * 1000,
        )
        if generation != self._generation:
            return
        _atomic_write(self._marker(), b"ok")
        _LOGGER.info("Matrix tiles ready at %s (%sx%s, %s cells)", self.directory, width, height, self._cell_count)
        self._notify_ready()

    def _drain_urgent(self, *, max_area: int | None = None) -> None:
        """Write requested tiles, smallest first.

        A whole-matrix overview needs every preview and can take minutes on a
        fresh cache; the close-zoom tiles the user is looking at must not wait
        behind it. New requests are picked up after every tile.
        """

        pending = self._urgent_pending
        while True:
            while True:
                try:
                    pending.setdefault(self._urgent.get_nowait(), None)
                except queue.Empty:
                    break
            if not pending:
                return
            # Within a zoom level prefer new locations after a pan. Repeated
            # polls leave an existing request in its original position.
            request = min(reversed(pending), key=_urgent_area)
            if max_area is not None and _urgent_area(request) > max_area:
                return
            del pending[request]
            orientation, x1, y1, x2, y2 = request
            started = perf_counter()
            stats = self._write_tile(orientation, x1, y1, x2, y2)
            built = perf_counter()
            if stats is not None:
                self._notify_ready()
            if profiling.enabled(_TIMING):
                queued = self._urgent_since.pop(request, None)
                profiling.timing(
                    _TIMING, "urgent_tile", side="server", rect=f"{x1}:{y1}:{x2}:{y2}", orientation=orientation,
                    queue_wait_ms=0.0 if queued is None else (started - queued) * 1000,
                    build_ms=(built - started) * 1000, notify_ms=(perf_counter() - built) * 1000,
                    already_on_disk=stats is None, pending=len(pending),
                    **({} if stats is None else stats),
                )

    def _notify_ready(self) -> None:
        if self._on_ready is not None:
            try:
                self._on_ready()
            except Exception:
                _LOGGER.exception("Could not notify that matrix tiles are ready in %s", self.directory)

    def _cells_in_rect(self, x1: int, y1: int, x2: int, y2: int):
        left, right = (x1 - 1) // FINEST_CELLS, (x2 - 1) // FINEST_CELLS
        top, bottom = (y1 - 1) // FINEST_CELLS, (y2 - 1) // FINEST_CELLS
        if (right - left + 1) * (bottom - top + 1) > len(self._cell_blocks):
            blocks = (block for (x, y), block in self._cell_blocks.items() if left <= x <= right and top <= y <= bottom)
        else:
            blocks = (self._cell_blocks.get((x, y), ()) for y in range(top, bottom + 1) for x in range(left, right + 1))
        for block in blocks:
            for cell in block:
                x, y = int(cell["x"]), int(cell["y"])
                if x1 <= x <= x2 and y1 <= y <= y2:
                    yield x, y, cell

    def _write_tile(
        self,
        orientation: str,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> dict[str, object] | None:
        """Write one tile; return what it took, or ``None`` if it was already on disk."""

        token = self._published_token() or self._token()
        path = self._tile_path(token, orientation, x1, y1, x2, y2)
        if path.is_file():
            return None
        stats: dict[str, object] = {
            "frames": 0, "previews_cached": 0, "previews_read": 0, "read_ms": 0.0, "source_ms": 0.0, "shrink_ms": 0.0,
        }
        area = (x2 - x1 + 1) * (y2 - y1 + 1)

        def previews():
            for x, y, cell in self._cells_in_rect(x1, y1, x2, y2):
                # Yield between expensive source reads. Each nested request is
                # at least four times smaller, bounding the depth of preemption.
                if area >= 4 and not self._urgent.empty():
                    self._drain_urgent(max_area=area // 4)
                stats["frames"] = int(stats["frames"]) + 1
                started = perf_counter()
                preview, cached = self._preview_with_source(cell, stats)
                stats["read_ms"] = float(stats["read_ms"]) + (perf_counter() - started) * 1000
                key = "previews_cached" if cached else "previews_read"
                stats[key] = int(stats[key]) + 1
                if preview:
                    yield mosaic_slot(x, y, x1=x1, y1=y1, x2=x2, y2=y2, orientation=orientation), preview

        compose_started = perf_counter()
        _atomic_write(
            path,
            compose_mosaic(
                width_cells=int(x2) - int(x1) + 1,
                height_cells=int(y2) - int(y1) + 1,
                images=previews(),
            ),
        )
        stats["compose_ms"] = (perf_counter() - compose_started) * 1000 - float(stats["read_ms"])
        return stats

    def _preview(self, cell: Mapping[str, object]) -> bytes | None:
        return self._preview_with_source(cell)[0]

    def prepare_frame_preview(self, digest: str) -> None:
        """Prepare both legacy PNGs and native raster samples before acknowledging import."""
        preview = self._preview_path(digest)
        with self._preview_locks[hash(digest) % len(self._preview_locks)]:
            detail = self._detail_path(preview)
            pixels = self._pixels_path(preview)
            if not preview.is_file() or not detail.is_file():
                tile = self._build_frame_tile({"asset_sha256": digest}, digest, preview, detail)
            elif pixels.is_file():
                return
            else:
                tile = detail.read_bytes()
            if tile and not pixels.is_file():
                _atomic_write(pixels, b"".join(_encode_raster_pixels(tile)))

    @staticmethod
    def _pixels_path(preview: Path) -> Path:
        return preview.with_suffix(f".pixels-{TILE_FORMAT}-v1")

    def frame_pixels(self, cell: Mapping[str, object]) -> dict[str, object] | None:
        digest = str(cell["asset_sha256"])
        path = self._pixels_path(self._preview_path(digest))
        lock = self._preview_locks[hash(digest) % len(self._preview_locks)]
        with lock:
            try:
                stored = path.read_bytes()
            except FileNotFoundError:
                stored = None
        if stored is None:
            png = self.frame_tile(cell)
            if not png:
                return None
            with lock:
                if path.is_file():
                    stored = path.read_bytes()
                else:
                    mode, samples = _encode_raster_pixels(png)
                    stored = mode + samples
                    _atomic_write(path, stored)
        if stored[:1] == b"P":
            return {"preview_bytes": stored[1:]}
        mode = {b"L": "L", b"R": "RGBA"}[stored[:1]]
        return {"preview_bytes": stored[1:], "pixel_mode": mode}

    def frame_tile(self, cell: Mapping[str, object]) -> bytes | None:
        """Serve the visible frame from its immutable preview, independent of layer indexing."""
        digest = str(cell.get("asset_sha256") or cell.get("sha256") or "")
        if not digest:
            return self._compose_frame_tile(cell, self._preview(cell))
        key = (self._detail_namespace, digest)
        cached = _DETAIL_CACHE.get(key)
        if cached is not None:
            return cached
        preview_path = self._preview_path(digest)
        detail_path = self._detail_path(preview_path)
        with self._preview_locks[hash(digest) % len(self._preview_locks)]:
            try:
                tile = detail_path.read_bytes()
            except FileNotFoundError:
                tile = self._build_frame_tile(cell, digest, preview_path, detail_path)
            if tile:
                _DETAIL_CACHE.put(key, tile)
            return tile

    @staticmethod
    def _detail_path(preview_path: Path) -> Path:
        return preview_path.with_suffix(f".tile-{TILE_FORMAT}.png")

    def _build_frame_tile(
        self, cell: Mapping[str, object], digest: str, preview_path: Path, detail_path: Path,
    ) -> bytes | None:
        preview, _ = self._read_or_create_preview(cell, digest, preview_path, None)
        tile = self._compose_frame_tile(cell, preview)
        if tile is None:
            return None
        if tile is preview:
            # The opaque preview is already the final PNG. Share its disk blocks.
            try:
                os.link(preview_path, detail_path)
                return tile
            except FileExistsError:
                return tile
            except OSError:
                # Some cache filesystems do not support hard links.
                pass
        _atomic_write(detail_path, tile)
        return tile

    @staticmethod
    def _compose_frame_tile(cell: Mapping[str, object], preview: bytes | None) -> bytes | None:
        if not preview:
            return None
        # An opaque square PNG already has exactly the pixels of a one-cell tile.
        try:
            with Image.open(io.BytesIO(preview)) as image:
                if image.size == (MOSAIC_EDGE, MOSAIC_EDGE) and image.mode in {"RGB", "L"} and "transparency" not in image.info:
                    return preview
        except (OSError, ValueError):
            _LOGGER.warning("Unreadable frame preview at (%s, %s)", cell.get("x"), cell.get("y"), exc_info=True)
            return None
        return compose_mosaic(width_cells=1, height_cells=1, images={(0, 0): preview})

    def _preview_with_source(
        self, cell: Mapping[str, object], stats: dict[str, object] | None = None
    ) -> tuple[bytes | None, bool]:
        """The frame preview, and whether it came from the preview cache."""

        digest = str(cell.get("asset_sha256") or cell.get("sha256") or "")
        path = self._preview_path(digest) if digest else None
        if self._shared_previews is not None and cell.get("asset_sha256") and path is not None and not path.is_file():
            return self._shared_previews._preview_with_source(cell, stats)
        # A pan and the background pyramid can request the same immutable
        # image at once. Serialize that miss without locking the layer.
        with self._preview_locks[hash(digest) % len(self._preview_locks)]:
            return self._read_or_create_preview(cell, digest, path, stats)

    def _read_or_create_preview(
        self, cell: Mapping[str, object], digest: str, path: Path | None, stats: dict[str, object] | None,
    ) -> tuple[bytes | None, bool]:
        if path is not None:
            if path.is_file():
                return path.read_bytes(), True
            legacy = self._preview_path(digest, edge=256)
            if legacy.is_file():
                small = preview_png(legacy.read_bytes())
                if small:
                    _atomic_write(path, small)
                    return small, True
                _LOGGER.warning("Rebuilding unreadable cached preview %s from the original", legacy)
        started = perf_counter()
        raw = self._read_image(cell)
        read = perf_counter()
        if not raw:
            return None, False
        small = preview_png(raw)
        if stats is not None:
            stats["source_ms"] = float(stats["source_ms"]) + (read - started) * 1000
            stats["shrink_ms"] = float(stats["shrink_ms"]) + (perf_counter() - read) * 1000
        if small and path is not None:
            _atomic_write(path, small)
        return small, False

    def _preview_path(self, digest: str, *, edge: int = _PREVIEW_EDGE) -> Path:
        safe = "".join(character for character in digest.lower() if character in "0123456789abcdef")
        if len(safe) < 4:
            safe = hashlib.sha256(digest.encode()).hexdigest()
        return self.directory / f"previews-{edge}" / safe[:2] / safe

    def _token(self) -> str:
        return hashlib.sha256(f"{TILE_FORMAT}:{self._stamp}".encode()).hexdigest()

    def _current_path(self) -> Path:
        return self.directory / f"current-{TILE_FORMAT}"

    def _marker(self) -> Path:
        return self.directory / f"complete-{TILE_FORMAT}"

    def _published_token(self) -> str | None:
        path = self._current_path()
        if not path.is_file():
            return None
        try:
            with self._publication_lock:
                token = path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return None
        return token or None

    def _publish(self, token: str) -> None:
        with self._publication_lock:
            _atomic_write(self._current_path(), token.encode("utf-8"))

    def _tile_path(self, token: str, orientation: str, x1: int, y1: int, x2: int, y2: int) -> Path:
        name = f"{int(x1)}_{int(y1)}_{int(x2)}_{int(y2)}.png"
        return self.directory / token / str(orientation) / name


def pyramid_for(
    owner: object,
    key: tuple[object, ...],
    load_index: Callable[[], tuple[str, int, int, tuple[Mapping[str, object], ...]]],
    read_image: Callable[[Mapping[str, object]], bytes | None],
    on_ready: Callable[[], None] | None = None,
    shared_previews: PreparedTilePyramid | None = None,
) -> PreparedTilePyramid:
    with _PYRAMID_REGISTRY_LOCK:
        store = getattr(owner, "_prepared_pyramids", None)
        if not isinstance(store, dict):
            store = {}
            setattr(owner, "_prepared_pyramids", store)
        found = store.get(key)
        if isinstance(found, PreparedTilePyramid):
            return found
        root = tile_root_for(owner)
        directory = root / _directory_name(key[:2]) / _directory_name(key)
        legacy = root / _directory_name(key)
        if legacy.is_dir() and not legacy.is_symlink() and not directory.exists():
            directory.parent.mkdir(parents=True, exist_ok=True)
            try:
                legacy.rename(directory)
            except (FileExistsError, FileNotFoundError):
                # Another process may have moved this cache while opening the same layer.
                pass
        found = PreparedTilePyramid(directory, load_index, read_image, on_ready=on_ready, shared_previews=shared_previews)
        store[key] = found
        return found


def regenerate_layer_pyramids(
    owner: object,
    project_id: object,
    layer_id: object,
    create_default: Callable[[], PreparedTilePyramid],
) -> None:
    """Remove persisted views of one layer, including views not opened this session."""
    project, layer = str(project_id), str(layer_id)
    store = getattr(owner, "_prepared_pyramids", {})
    active = [pyramid for key, pyramid in tuple(store.items())
              if key[0] == project and key[1] == layer]
    if not active:
        active = [create_default()]
    scope = tile_root_for(owner) / _directory_name((project, layer))
    active_paths = {pyramid.directory for pyramid in active}
    if scope.is_dir():
        for child in scope.iterdir():
            if child not in active_paths and child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
    if any(getattr(pyramid, "_shared_previews", None) is not None for pyramid in active):
        # Regeneration discards old pixels. Finish the shared source before
        # rebuilding dependent views so they cannot republish a damaged preview.
        def rebuild_all():
            for pyramid in sorted(active, key=lambda p: p._shared_previews is not None):
                try:
                    pyramid.regenerate_now()
                except Exception:
                    _LOGGER.exception("Matrix tile regeneration failed in %s", pyramid.directory)

        threading.Thread(target=rebuild_all, name="matrix-layer-regenerate", daemon=True).start()
    else:
        for pyramid in active:
            pyramid.regenerate()


def schedule_key(project_id: object, layer_id: object, representation_ids: Iterable[object]) -> tuple[object, ...]:
    # The final image at a coordinate depends on representation priority.
    return (str(project_id), str(layer_id), tuple(dict.fromkeys(str(value) for value in representation_ids)))
