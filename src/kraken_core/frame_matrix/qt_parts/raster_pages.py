"""Prefetch lossless raster pages. Ready pixels can be painted at any zoom."""

from __future__ import annotations

import logging
import mmap
import shutil
from collections import OrderedDict
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain
from queue import Empty, SimpleQueue
from tempfile import TemporaryFile, gettempdir
from threading import Event
from time import monotonic

from PyQt6.QtGui import QImage

from kraken_core.frame_matrix.mosaic import MOSAIC_EDGE
from kraken_core.frame_matrix.storage import ThumbnailKey, ThumbnailRecord, ThumbnailStoreError
from kraken_core.frame_matrix.transport import (
    RASTER_PAGE_CELLS,
    RASTER_STREAM_LIMIT,
    WINDOW_CELL_LIMIT,
    COMPACT_MAGIC,
    WINDOW_PAGES_MAGIC,
    iter_raster_packets,
    native_raster_samples,
    expand_raster_page,
    detail_header,
    raster_masks,
    unpack_details,
    zstd,
)


def _mapped_images(images):
    # QImage retains its read-only buffer. The last image releases the mapping
    # and the OS removes the temporary file, also when a client process exits.
    if shutil.disk_usage(gettempdir()).free < 512 * 1024**2:
        raise OSError("Insufficient space for a matrix raster page")
    with TemporaryFile() as stream:
        offsets = {}
        for point, (_, image) in images.items():
            offsets[point] = stream.tell()
            stream.write(image.constBits().asarray(image.sizeInBytes()))
        stream.flush()
        mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
    buffer = memoryview(mapping)
    mapped = {}
    for point, (digest, image) in images.items():
        start = offsets[point]
        pixels = buffer[start : start + image.sizeInBytes()]
        view = QImage(pixels, image.width(), image.height(), image.bytesPerLine(), image.format())
        if image.colorSpace().isValid():
            view.setColorSpace(image.colorSpace())
        mapped[point] = (digest, view)
    return mapped


_NOT_ON_DISK = object()


@dataclass
class _PackedPage:
    """Keep the lossless wire representation mapped until the camera visits it."""

    mapping: mmap.mmap
    positions: dict
    byte_count: int

    def __len__(self):
        return len(self.positions)

    def decode(self):
        pixels = memoryview(expand_raster_page(self.mapping[:]))
        result = {}
        for point, (digest, start, size, stride, fmt) in self.positions.items():
            result[point] = digest, QImage(pixels[start : start + size], MOSAIC_EDGE, MOSAIC_EDGE, stride, fmt)
        return result


def _stage_native_page(page, packet, raw):
    header, end = detail_header(raw)
    positions = {}
    if len(header["cells"]) > RASTER_PAGE_CELLS**2:
        raise ValueError("Too many frames in raster page")
    for cell in header["cells"]:
        if not cell.get("raw_pixels"):
            return None
        x, y = point = cell["x"], cell["y"]
        if ((x - 1) // RASTER_PAGE_CELLS, (y - 1) // RASTER_PAGE_CELLS) != page or point in positions:
            raise ValueError("Invalid raster frame location")
        stride, fmt = {
            "L": (MOSAIC_EDGE, QImage.Format.Format_Grayscale8),
            "RGBA": (4 * MOSAIC_EDGE, QImage.Format.Format_RGBA8888),
        }[cell["pixel_mode"]]
        size = stride * MOSAIC_EDGE
        if cell["preview_size"] != size or end + size > len(raw):
            raise ValueError("Invalid raster pixel length")
        positions[point] = cell["asset_sha256"], end, size, stride, fmt
        end += size
    if end != len(raw):
        raise ValueError("Invalid raster page length")
    if shutil.disk_usage(gettempdir()).free < 512 * 1024**2:
        raise OSError("Insufficient space for a matrix raster page")
    with TemporaryFile() as stream:
        stream.write(packet)
        stream.flush()
        mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
    return _PackedPage(mapping, positions, len(packet))


def _decode_frame(cell):
    mode = cell.get("pixel_mode")
    if mode is not None:
        stride, fmt = {
            "L": (MOSAIC_EDGE, QImage.Format.Format_Grayscale8),
            "RGBA": (MOSAIC_EDGE * 4, QImage.Format.Format_RGBA8888),
        }[mode]
        return QImage(native_raster_samples(cell), MOSAIC_EDGE, MOSAIC_EDGE, stride, fmt)
    image = QImage.fromData(cell["preview_bytes"])
    if image.width() != MOSAIC_EDGE or image.height() != MOSAIC_EDGE:
        raise ValueError("Invalid raster page image dimensions")
    if image.allGray():
        gray = image.convertToFormat(QImage.Format.Format_Grayscale8)
        if not image.hasAlphaChannel() or gray.convertToFormat(image.format()) == image:
            image = gray
    if image.format() != QImage.Format.Format_Grayscale8:
        fmt = QImage.Format.Format_RGBA8888 if image.hasAlphaChannel() else QImage.Format.Format_RGB32
        image = image.convertToFormat(fmt)
    return image


def _raster_keys(revision):
    if zstd is not None:
        yield ThumbnailKey("raster-page-zstd-v1", revision, 0, MOSAIC_EDGE, MOSAIC_EDGE, "raster-zstd")
    yield ThumbnailKey("raster-page-v1", revision, 0, MOSAIC_EDGE, MOSAIC_EDGE, "raster")


def _load_page(
    page,
    reader,
    use_disk,
    cache=None,
    revision=None,
    generation=None,
    *,
    local_only=False,
    background=False,
    downloaded=None,
):
    record = None
    if cache is not None and revision:
        for key in _raster_keys(revision):
            record = cache.get(key)
            if record is not None:
                break
    if local_only and record is None:
        return _NOT_ON_DISK
    packet = record.payload if record is not None else reader(*page)
    if packet is None:
        return None
    images = {}
    raw = expand_raster_page(packet)
    staged = None
    if background and use_disk and packet.startswith(COMPACT_MAGIC):
        try:
            staged = _stage_native_page(page, packet, raw)
        except OSError:
            logging.getLogger("kraken.matrix").warning("Could not stage native raster page", exc_info=True)
    if staged is not None:
        payload, _ = detail_header(raw)
    else:
        payload = unpack_details(raw)
        if len(payload["cells"]) > RASTER_PAGE_CELLS**2:
            raise ValueError("Too many frames in raster page")
        for cell in payload["cells"]:
            x, y = cell["x"], cell["y"]
            if ((x - 1) // RASTER_PAGE_CELLS, (y - 1) // RASTER_PAGE_CELLS) != page:
                raise ValueError("Frame outside raster page")
            images[x, y] = cell["asset_sha256"], _decode_frame(cell)
    if cache is not None and use_disk and record is None and (actual_revision := payload.get("raster_revision")):
        if packet.startswith(COMPACT_MAGIC):
            key = next(_raster_keys(actual_revision))
        else:
            key = ThumbnailKey("raster-page-v1", actual_revision, 0, MOSAIC_EDGE, MOSAIC_EDGE, "raster")
        if downloaded is None:
            cache.request(key, lambda: packet, generation=generation)
        else:
            downloaded.append(ThumbnailRecord(key, packet))
    if staged is not None:
        return staged, True
    if images and use_disk:
        try:
            return _mapped_images(images), True
        except OSError:
            logging.getLogger("kraken.matrix").warning("Raster page disk cache unavailable", exc_info=True)
            return images, False
    return images, use_disk


def _read_index(reader, cache):
    revisions = reader()
    exists = getattr(getattr(cache, "store", None), "existing_revisions", None)
    available = None
    if revisions and exists is not None:
        try:
            available = exists(key for revision in revisions.values() for key in _raster_keys(revision))
        except ThumbnailStoreError, OSError:
            logging.getLogger("kraken.matrix").warning("Could not check stored raster revisions", exc_info=True)
    return revisions, available


def _load_batch(pages, batch_reader, revisions, cache, generation, stop, results, decoders, available):
    missing = []
    for page in pages:
        if stop.is_set():
            return
        if available is not None and revisions[page] not in available:
            missing.append(page)
            continue
        result = _load_page(page, None, True, cache, revisions[page], generation, local_only=True, background=True)
        if result is _NOT_ON_DISK:
            missing.append(page)
        else:
            results.put((page, result))

    def decode(item):
        page, packet = item
        downloaded = []
        if not stop.is_set():
            result = _load_page(
                page, lambda *_args: packet, True, cache, generation=generation, background=True, downloaded=downloaded
            )
            results.put((page, result))
        return downloaded

    if missing and not stop.is_set():
        records = []
        size = 0
        for downloaded in decoders.map(decode, batch_reader(missing), buffersize=3):
            if stop.is_set():
                break
            records.extend(downloaded)
            size += sum(len(record.payload) for record in downloaded)
            if size >= 8 * 1024**2:
                cache.store_downloaded(records, generation)
                records = []
                size = 0
        if records and not stop.is_set():
            cache.store_downloaded(records, generation)


def _read_window(reader, coordinates):
    masks = raster_masks(coordinates)
    packet = reader(masks)
    if packet is None:
        return {}
    images = {}
    groups = (
        iter_raster_packets((packet[len(WINDOW_PAGES_MAGIC) :],), masks)
        if packet.startswith(WINDOW_PAGES_MAGIC)
        else ((None, packet),)
    )
    for page, group in groups:
        payload = unpack_details(expand_raster_page(group))
        for cell in payload["cells"]:
            point = cell["x"], cell["y"]
            actual = (point[0] - 1) // RASTER_PAGE_CELLS, (point[1] - 1) // RASTER_PAGE_CELLS
            if (
                (page is not None and page != actual)
                or point in images
                or (point not in coordinates and (page is None or not payload.get("raster_revision")))
                or len(images) >= len(coordinates) + WINDOW_CELL_LIMIT
            ):
                raise ValueError("Unexpected frame in raster window")
            images[point] = cell["asset_sha256"], _decode_frame(cell)
    return images


class RasterPages:
    """GUI-owned page index with a bounded, independently scheduled transfer queue."""

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="matrix-raster")
        self.local_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="matrix-raster-disk")
        self.window_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="matrix-raster-visible")
        self.decoders = ThreadPoolExecutor(max_workers=2, thread_name_prefix="matrix-raster-decode")
        self.windows = {}
        self.pending = {}
        self.reset()

    def reset(self):
        for future in self.windows:
            future.cancel()
        self.windows.clear()
        self.window_reader = None
        self.window_supported = True
        self.window_cells = OrderedDict()
        self.window_targets = ()
        self.window_visible = frozenset()
        self.last_motion = 0.0
        self.window_retry_at = 0.0
        for future in self.pending.values():
            future.cancel()
        if old_index := getattr(self, "index_future", None):
            old_index.cancel()
        self.index_future = self.index_reader = self.cache = self.revisions = None
        self.disk_revisions = None
        if stop := getattr(self, "batch_stop", None):
            stop.set()
        self.batch_stop = Event()
        self.batch_results = SimpleQueue()
        self.batch_future = self.batch_reader = None
        self.batch_supported = True
        self.index_supported = True
        self.index_retry_at = 0.0
        self.pages = OrderedDict()
        self.changed_pages = set()
        self.recent_pixels = OrderedDict()
        self._display_images = OrderedDict()
        self._display_bytes = 0
        self.recent_bytes = 0
        self.page_bytes = {}
        self.decoded_bytes = 0
        self.pending.clear()
        self.local_pending = set()
        self.local_misses = set()
        self.wanted = ()
        self.visible = set()
        self.scan_origin = None
        self.scan_order = ()
        self.reader = None
        self.retry_at = 0.0
        self.columns = self.rows = self.cursor = self.scan_length = 0
        self.disabled = False
        self.disk_available = True
        self.scan_allowed = True
        self.verified_bounds = None

    def close(self):
        self.reset()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.local_executor.shutdown(wait=False, cancel_futures=True)
        self.window_executor.shutdown(wait=False, cancel_futures=True)
        self.decoders.shutdown(wait=False, cancel_futures=True)

    def target(self, reader, bounds, width, height, direction):
        self.reader = reader
        if self.disabled or reader is None:
            self.wanted = ()
            return
        size = RASTER_PAGE_CELLS
        self.columns, self.rows = (width + size - 1) // size, (height + size - 1) // size
        left, right = (bounds.x1 - 1) // size, (bounds.x2 - 1) // size
        top, bottom = (bounds.y1 - 1) // size, (bounds.y2 - 1) // size
        center = ((left + right) // 2, (top + bottom) // 2)
        self.window_targets = ()
        visible = frozenset(bounds.coordinates()) if bounds.frame_count <= 1024 else frozenset()
        if visible != self.window_visible:
            self.last_motion = monotonic()
        self.window_visible = visible
        if self.window_reader is not None and self.window_supported and visible:
            points = list(bounds.coordinates())
            dx, dy = direction
            # Request the entering edge before the next camera step. For a jump
            # the destination alone goes on the wire, even across page boundaries.
            if dx or dy:
                for step in range(1, 4 * size + 1):
                    if dx:
                        x = (bounds.x2 if dx > 0 else bounds.x1) + dx * step
                        if 1 <= x <= width:
                            points.extend((x, y) for y in range(bounds.y1, bounds.y2 + 1))
                    if dy:
                        y = (bounds.y2 if dy > 0 else bounds.y1) + dy * step
                        if 1 <= y <= height:
                            points.extend((x, y) for x in range(bounds.x1, bounds.x2 + 1))
            elif self.scan_origin is None:
                # The first pan has no previous direction. Fill both entering
                # horizontal edges, including only valid cells at a layer edge.
                for step in range(1, min(2 * bounds.width, 2 * size) + 1):
                    for x in (bounds.x1 - step, bounds.x2 + step):
                        if 1 <= x <= width:
                            points.extend((x, y) for y in range(bounds.y1, bounds.y2 + 1))
            elif bounds.frame_count < WINDOW_CELL_LIMIT:
                # At a new destination the next zoom-out exposes all four edges.
                for margin in range(1, 1 + min(8, max(bounds.width, bounds.height))):
                    left, right = max(1, bounds.x1 - margin), min(width, bounds.x2 + margin)
                    top, bottom = max(1, bounds.y1 - margin), min(height, bounds.y2 + margin)
                    points.extend((x, y) for y in (top, bottom) for x in range(left, right + 1))
                    points.extend((x, y) for x in (left, right) for y in range(top + 1, bottom))
                    if len(points) >= WINDOW_CELL_LIMIT:
                        break
            self.window_targets = tuple(dict.fromkeys(points))[: max(bounds.frame_count, WINDOW_CELL_LIMIT)]
        self._order_background_pages(center)
        if bounds.frame_count > 1024:
            self.wanted = ()
            self.visible = set()
            self._start()
            return
        dx, dy = direction
        candidates = [
            (x, y)
            for y in range(max(0, top - 1), min(self.rows, bottom + 2))
            for x in range(max(0, left - 1), min(self.columns, right + 2))
        ]

        def priority(page):
            x, y = page
            outside = not (left <= x <= right and top <= y <= bottom)
            return outside, abs(2 * x - left - right - dx) + abs(2 * y - top - bottom - dy)

        self.visible = {(x, y) for y in range(top, bottom + 1) for x in range(left, right + 1)}
        if self.revisions is not None:
            candidates = [page for page in candidates if page in self.revisions]
        wanted = tuple(sorted(candidates, key=priority)[: max(16, len(self.visible))])
        self.wanted = wanted if self.disk_available else wanted[:8]
        for page in reversed(self.wanted):
            if page in self.pages:
                self.pages.move_to_end(page)
        self._start()

    def _order_background_pages(self, center, *, force=False):
        count = self.columns * self.rows if self.revisions is None else len(self.revisions)
        # A verified index lists only occupied pages, including long, thin layers.
        # Without an index, avoid probing a huge rectangle full of empty space.
        limit = 4096 if self.revisions is None else 100_000
        self.scan_length = count if count <= limit and self.disk_available and self.scan_allowed else 0
        if not self.scan_length:
            return
        if count > 4096 and self.revisions is not None:
            if force or self.scan_origin is None:
                self.scan_origin = center
                self.scan_order = tuple(self.revisions)
                self.cursor = 0
            return
        if (
            not force
            and self.scan_origin is not None
            and max(abs(a - b) for a, b in zip(self.scan_origin, center, strict=True)) < 2
        ):
            return
        self.scan_origin = center
        pages = (
            self.revisions
            if self.revisions is not None
            else ((x, y) for y in range(self.rows) for x in range(self.columns))
        )
        self.scan_order = sorted(pages, key=lambda p: (p[0] - center[0]) ** 2 + (p[1] - center[1]) ** 2)
        self.cursor = 0

    def _start_window(self):
        if (
            not self.window_targets
            or not self.window_supported
            or monotonic() < self.window_retry_at
            or len(self.windows) >= 2
        ):
            return
        inflight = set().union(*self.windows.values())
        missing = frozenset(
            (x, y)
            for x, y in self.window_targets
            if (x, y) not in self.window_cells
            and (x, y) not in inflight
            and ((x - 1) // RASTER_PAGE_CELLS, (y - 1) // RASTER_PAGE_CELLS) not in self.pages
        )
        if not missing:
            return
        visible_in_flight = len(self.window_visible) <= WINDOW_CELL_LIMIT and not self.window_visible.isdisjoint(
            inflight
        )
        if self.windows and (visible_in_flight or missing.isdisjoint(self.window_visible)):
            return
        if missing.isdisjoint(self.window_visible) and len(missing) < min(32, len(self.window_visible)):
            return
        selected_pages = set()
        coordinates = set()
        for x, y in self.window_targets:
            if (x, y) not in missing:
                continue
            page = (x - 1) // RASTER_PAGE_CELLS, (y - 1) // RASTER_PAGE_CELLS
            if page not in selected_pages and len(selected_pages) >= 32:
                continue
            selected_pages.add(page)
            coordinates.add((x, y))
            if len(coordinates) == WINDOW_CELL_LIMIT:
                break
        coordinates = frozenset(coordinates)
        future = self.window_executor.submit(_read_window, self.window_reader, coordinates)
        self.windows[future] = coordinates

    def _poll_windows(self, report_error):
        changed = False
        for future, requested in tuple(self.windows.items()):
            if not future.done():
                continue
            del self.windows[future]
            try:
                result = future.result()
            except NotImplementedError:
                self.window_supported = False
            except (OSError, RuntimeError, KeyError, TypeError, ValueError) as exc:
                if _temporary_failure(exc):
                    self.window_retry_at = monotonic() + 0.2
                else:
                    self.window_supported = False
                    report_error(exc)
            else:
                for point in chain(result.keys() - requested, requested):
                    self.window_cells[point] = result.get(point)
                    self.window_cells.move_to_end(point)
                    self.changed_pages.add(((point[0] - 1) // RASTER_PAGE_CELLS, (point[1] - 1) // RASTER_PAGE_CELLS))
                while len(self.window_cells) > max(512, len(self.window_visible) + 2 * WINDOW_CELL_LIMIT):
                    point, _ = self.window_cells.popitem(last=False)
                    self.changed_pages.add(((point[0] - 1) // RASTER_PAGE_CELLS, (point[1] - 1) // RASTER_PAGE_CELLS))
                changed |= bool(result)
        return changed

    def _start(self):
        if self.disabled or self.reader is None or monotonic() < self.retry_at:
            return
        self._start_window()
        if (
            self.windows
            and not self.window_cells
            and self.index_future is None
            and self.revisions is None
            and getattr(getattr(self.cache, "store", None), "empty_on_open", False)
        ):
            return
        if self.index_reader is not None and self.index_supported and self.revisions is None:
            if self.index_future is None and monotonic() >= self.index_retry_at:
                self.index_started = monotonic()
                self.index_future = self.executor.submit(_read_index, self.index_reader, self.cache)
            if self.index_future is not None and monotonic() - self.index_started < 0.1:
                return
        use_batch = (
            self.batch_supported
            and self.batch_reader is not None
            and self.revisions is not None
            and self.disk_available
        )
        for page in self.wanted:
            if use_batch and page not in self.visible:
                continue
            if page not in self.pages and page not in self.pending:
                self._submit(page)
        if self.index_supported and self.index_reader is not None and self.revisions is None:
            return
        while self.cursor < self.scan_length and self.scan_order[self.cursor] in self.pages:
            self.cursor += 1
        if use_batch:
            interactive = self.window_supported and self.window_reader is not None and self.window_visible
            if self.batch_future is None and (
                not interactive or (not self.windows and monotonic() - self.last_motion >= 0.4)
            ):
                candidates = chain(self.wanted, (self.scan_order[i] for i in range(self.cursor, self.scan_length)))
                pages = {}
                for page in candidates:
                    if (
                        page not in self.pages
                        and page not in self.pending
                        and (page not in self.visible or (self.window_supported and self.window_targets))
                    ):
                        pages[page] = None
                        if len(pages) == RASTER_STREAM_LIMIT:
                            break
                if pages:
                    self.batch_future = self.executor.submit(
                        _load_batch,
                        tuple(pages),
                        self.batch_reader,
                        self.revisions,
                        self.cache,
                        self.cache.generation if self.cache is not None else None,
                        self.batch_stop,
                        self.batch_results,
                        self.decoders,
                        self.disk_revisions,
                    )
            return
        for page in self.scan_order[self.cursor : min(self.cursor + 2, self.scan_length)]:
            if page not in self.pages and page not in self.pending:
                self._submit(page)

    def _submit(self, page):
        revision = None if self.revisions is None else self.revisions.get(page)
        if self.revisions is not None and revision is None:
            self.pages[page] = {}
            self.page_bytes[page] = 0
            return
        local = (
            self.cache is not None
            and revision is not None
            and page not in self.local_misses
            and (self.disk_revisions is None or revision in self.disk_revisions)
        )
        if local:
            if len(self.local_pending) >= (2 if page in self.visible else 1):
                return
            self.local_pending.add(page)
        elif self.window_targets and self.window_supported and self.batch_supported and self.batch_reader is not None:
            return
        elif len(self.pending) - len(self.local_pending) >= (3 if page in self.visible else 2):
            return
        executor = self.local_executor if local else self.executor
        self.pending[page] = executor.submit(
            _load_page,
            page,
            self.reader,
            self.disk_available,
            self.cache,
            revision if local else None,
            self.cache.generation if self.cache is not None else None,
            local_only=local,
        )

    @property
    def active(self):
        return (
            bool(self.windows)
            or self.index_future is not None
            or self.batch_future is not None
            or bool(self.pending)
            or (
                not self.disabled
                and self.reader is not None
                and (any(page not in self.pages for page in self.wanted) or self.cursor < self.scan_length)
            )
        )

    def poll(self, report_error):
        self.changed_pages.clear()
        changed = self._poll_windows(report_error)
        if self.index_future is not None and self.index_future.done():
            try:
                self.revisions, self.disk_revisions = self.index_future.result()
                if self.revisions is not None:
                    self.wanted = tuple(page for page in self.wanted if page in self.revisions)
                    self._order_background_pages(self.scan_origin or (0, 0), force=True)
                else:
                    self.index_retry_at = monotonic() + 0.5
            except NotImplementedError:
                self.index_supported = False
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                if _temporary_failure(exc):
                    self.index_retry_at = monotonic() + 1.0
                else:
                    self.disabled = True
                    report_error(exc)
            self.index_future = None
        while True:
            try:
                page, result = self.batch_results.get_nowait()
            except Empty:
                break
            if not self.disabled and page not in self.pages:
                changed |= self._remember_page(page, result)
        if self.batch_future is not None and self.batch_future.done():
            try:
                self.batch_future.result()
            except NotImplementedError:
                self.batch_supported = False
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                # Individual pages remain available on an interrupted stream.
                logging.getLogger("kraken.matrix").warning("Switching to individual raster pages: %s", exc)
                self.batch_supported = False
            self.batch_future = None
        for page, future in tuple(self.pending.items()):
            if not future.done():
                continue
            del self.pending[page]
            self.local_pending.discard(page)
            try:
                result = future.result()
            except CancelledError:
                continue
            except NotImplementedError:
                self.disabled = True
                continue
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                if _temporary_failure(exc):
                    self.retry_at = monotonic() + 1.0
                    continue
                self.disabled = True
                self.changed_pages.update(self.pages)
                self.pages.clear()
                report_error(exc)
                continue
            if result is _NOT_ON_DISK:
                self.local_misses.add(page)
            elif result is None:
                self.retry_at = monotonic() + 0.5
            elif not self.disabled and page not in self.pages:
                changed |= self._remember_page(page, result)
        self._start()
        return changed

    def _remember_page(self, page, result):
        images, mapped = result
        if not mapped:
            self.disk_available = False
            self.scan_length = 0
            self.wanted = self.wanted[:8]
        size = (
            images.byte_count
            if isinstance(images, _PackedPage)
            else sum(image.sizeInBytes() for _, image in images.values())
        )
        self.pages[page] = images
        self.changed_pages.add(page)
        self.page_bytes[page] = size
        self.decoded_bytes += size
        budget = 16 * 1024**3 if self.disk_available else 96 * 1024**2
        index_limit = 4096 if self.revisions is None else 100_000
        while self.decoded_bytes > budget or len(self.pages) > index_limit:
            evicted, _ = self.pages.popitem(last=False)
            self.changed_pages.add(evicted)
            self.decoded_bytes -= self.page_bytes.pop(evicted)
            if recent := self.recent_pixels.pop(evicted, None):
                self.recent_bytes -= recent[0]
            self.scan_allowed = False
            self.scan_length = 0
        return page in self.wanted

    def display_image(self, image):
        # The raster paint engine otherwise converts Grayscale8 every time a
        # thumbnail is scaled. Keep a bounded display-format copy for reuse.
        if image.format() != QImage.Format.Format_Grayscale8:
            return image
        key = image.cacheKey()
        display = self._display_images.get(key)
        if display is None:
            display = image.convertToFormat(QImage.Format.Format_RGB32)
            self._display_images[key] = display
            self._display_bytes += display.sizeInBytes()
            while self._display_bytes > 96 * 1024**2:
                self._display_bytes -= self._display_images.popitem(last=False)[1].sizeInBytes()
        else:
            self._display_images.move_to_end(key)
        return display

    def digest(self, x, y):
        """Check resident content without expanding a packed page on the GUI thread."""
        page = self.pages.get(((x - 1) // RASTER_PAGE_CELLS, (y - 1) // RASTER_PAGE_CELLS))
        values = page.positions if isinstance(page, _PackedPage) else page
        entry = (values if values is not None else self.window_cells).get((x, y))
        return entry[0] if entry else None

    def image(self, x, y, *, expand=True):
        key = (x - 1) // RASTER_PAGE_CELLS, (y - 1) // RASTER_PAGE_CELLS
        page = self.pages.get(key)
        if isinstance(page, _PackedPage):
            if (x, y) not in page.positions:
                return None
            cached = self.recent_pixels.get(key)
            if cached is None:
                if not expand:
                    return self.window_cells.get((x, y))
                pixels = page.decode()
                size = sum(image.sizeInBytes() for _, image in pixels.values())
                cached = size, pixels
                self.recent_pixels[key] = cached
                self.recent_bytes += size
                while self.recent_bytes > 64 * 1024**2:
                    self.recent_bytes -= self.recent_pixels.popitem(last=False)[1][0]
            self.recent_pixels.move_to_end(key)
            return cached[1].get((x, y))
        return page.get((x, y)) if page is not None else self.window_cells.get((x, y))


def _temporary_failure(error):
    from kraken_core.frame_matrix.qt_parts.poll_background_results import _transient_mosaic_error

    return _transient_mosaic_error(error) or getattr(error, "status", None) in {429, 502, 503, 504}
