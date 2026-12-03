"""Native detail response: length-prefixed JSON metadata followed by unmodified PNGs."""

import json
import struct
import zlib
from types import ModuleType

zstd: ModuleType | None
try:
    from compression import zstd as _zstd
except ImportError:  # An optional component of CPython.
    zstd = None
else:
    zstd = _zstd

DETAIL_MEDIA_TYPE = "application/vnd.kraken.matrix-detail-v1"
RASTER_PAGE_CELLS = 8
RASTER_MEDIA_TYPE = "application/vnd.kraken.matrix-raster-page-v1"
RASTER_BATCH_LIMIT = 8
RASTER_STREAM_LIMIT = 64
_PAGE_HEADER = struct.Struct(">III")
_MAX_PAGE_BYTES = 9 * 1024**2
WINDOW_CELL_LIMIT = 256
COMPACT_MAGIC = b"KRZ1"
WINDOW_PAGES_MAGIC = b"KRW1"


def native_raster_samples(cell: dict) -> bytes:
    from kraken_core.frame_matrix.mosaic import MOSAIC_EDGE

    size = MOSAIC_EDGE**2 * {"L": 1, "RGBA": 4}[cell["pixel_mode"]]
    if cell.get("raw_pixels"):
        samples = cell["preview_bytes"]
    else:
        inflate = zlib.decompressobj()
        try:
            samples = inflate.decompress(cell["preview_bytes"], size + 1)
        except zlib.error as exc:
            raise ValueError("Invalid compressed raster pixels") from exc
        if not inflate.eof or inflate.unused_data:
            raise ValueError("Invalid compressed raster pixels")
    if len(samples) != size:
        raise ValueError("Invalid raster pixel length")
    return samples


def compact_raster_page(packet: bytes) -> bytes:
    """Compress native samples together, preserving PNGs with embedded color profiles."""
    if zstd is None:
        return packet
    payload = unpack_details(packet)
    for cell in payload["cells"]:
        if cell.get("pixel_mode") in ("L", "RGBA"):
            cell["preview_bytes"] = native_raster_samples(cell)
            cell["raw_pixels"] = True
    raw = pack_details(payload)
    if len(raw) > _MAX_PAGE_BYTES:
        return packet
    compressed = COMPACT_MAGIC + zstd.compress(raw, level=3)
    return compressed if len(compressed) < len(packet) else packet


def expand_raster_page(packet: bytes) -> bytes:
    if not packet.startswith(COMPACT_MAGIC):
        return packet
    if zstd is None:
        raise ValueError("Zstandard raster codec unavailable")
    decoder = zstd.ZstdDecompressor(options={zstd.DecompressionParameter.window_log_max: 24})
    try:
        raw = decoder.decompress(packet[len(COMPACT_MAGIC) :], _MAX_PAGE_BYTES + 1)
    except zstd.ZstdError as exc:
        raise ValueError("Invalid compressed raster page") from exc
    if len(raw) > _MAX_PAGE_BYTES or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid compressed raster page length")
    return raw


def raster_masks(coordinates):
    masks = {}
    for x, y in coordinates:
        column, dx = divmod(x - 1, RASTER_PAGE_CELLS)
        row, dy = divmod(y - 1, RASTER_PAGE_CELLS)
        page = column, row
        masks[page] = masks.get(page, 0) | (1 << (dy * RASTER_PAGE_CELLS + dx))
    return masks


def selected_raster_cells(stream, mask):
    """Seek past other frames in a prepared page without reading their pixels."""
    size = int.from_bytes(stream.read(4), "big")
    if not 0 < size <= _MAX_PAGE_BYTES:
        raise ValueError("Invalid raster metadata length")
    cells = json.loads(stream.read(size))["cells"]
    offset = stream.tell()
    for cell in cells:
        length = cell.pop("preview_size")
        if not 0 < length <= _MAX_PAGE_BYTES:
            raise ValueError("Invalid raster frame length")
        bit = ((cell["y"] - 1) % RASTER_PAGE_CELLS) * RASTER_PAGE_CELLS + (cell["x"] - 1) % RASTER_PAGE_CELLS
        if mask & (1 << bit):
            stream.seek(offset)
            pixels = stream.read(length)
            if len(pixels) != length:
                raise ValueError("Incomplete raster frame")
            yield {**cell, "preview_bytes": pixels}
        offset += length


def raster_packet(page: tuple[int, int], data: bytes) -> bytes:
    return _PAGE_HEADER.pack(*page, len(data)) + data


def iter_raster_packets(chunks, pages):
    remaining = set(pages)
    buffer = bytearray()
    for chunk in chunks:
        buffer.extend(chunk)
        while len(buffer) >= _PAGE_HEADER.size:
            x, y, size = _PAGE_HEADER.unpack_from(buffer)
            if (x, y) not in remaining or not 0 < size <= _MAX_PAGE_BYTES:
                raise ValueError("Invalid matrix raster batch header")
            end = _PAGE_HEADER.size + size
            if len(buffer) < end:
                break
            remaining.remove((x, y))
            packet = bytes(memoryview(buffer)[_PAGE_HEADER.size : end])
            del buffer[:end]
            yield (x, y), packet
    if buffer or remaining:
        raise ValueError("Truncated matrix raster batch")


def pack_details(payload: dict) -> bytes:
    cells = []
    images = []
    for source in payload["cells"]:
        cell = source.copy()
        image = cell.pop("preview_bytes", None)
        if image:
            cell["preview_size"] = len(image)
            images.append(image)
        cells.append(cell)
    header = json.dumps(payload | {"cells": cells}, ensure_ascii=False, separators=(",", ":")).encode()
    return b"".join((len(header).to_bytes(4, "big"), header, *images))


def detail_header(data: bytes) -> tuple[dict, int]:
    end = 4 + int.from_bytes(data[:4], "big")
    if len(data) < 4 or end > len(data):
        raise ValueError("Truncated matrix detail header")
    return json.loads(data[4:end]), end


def unpack_details(data: bytes) -> dict:
    payload, end = detail_header(data)
    for cell in payload["cells"]:
        length = cell.pop("preview_size", 0)
        if type(length) is not int or length < 0 or length > len(data) - end:
            raise ValueError("Invalid matrix preview length")
        if length:
            cell["preview_bytes"] = data[end : end + length]
            end += length
    if end != len(data):
        raise ValueError("Unexpected trailing matrix detail bytes")
    return payload
