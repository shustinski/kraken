"""Kraken adapters for the shared frame-matrix data and asset ports."""

from __future__ import annotations

import base64
import threading
from collections import OrderedDict
from functools import partial
from pathlib import Path
from time import perf_counter

from PyQt6.QtCore import QBuffer, QIODevice, Qt
from PyQt6.QtGui import QImage

from kraken_core.frame_matrix import (
    MatrixAggregate,
    MatrixAssetRef,
    MatrixBounds,
    MatrixItem,
    MatrixViewportResult,
)
from kraken_core.frame_matrix.ports import CancellationToken
from kraken_core.frame_matrix import profiling
from kraken_core.safe_files import open_regular_read


def matrix_session_scope(layer_id: object, representation_ids: object) -> str:
    """Display scope of a matrix session: the selected layer plus active representations.

    ``FrameMatrixWidget.set_session`` resets every thumbnail whenever this value
    changes for the same project, so it must stay limited to what the employee is
    actually looking at. Content freshness within a scope is guaranteed elsewhere:
    per-cell thumbnails are keyed by server-provided content-addressed asset ids,
    and mosaics are keyed by the viewport payload revision. The global project
    revision is deliberately excluded so that unrelated edits (CIF upload,
    pipeline-step delete) do not blank the displayed thumbnails.
    """

    selected = ",".join(str(value) for value in (representation_ids or ()) if str(value))
    return f"{layer_id or 'none'}:{selected}"


def _content_revision(layer_id: str, representation_ids: tuple[str, ...], server_revision: object) -> str:
    """Revision of the displayed content; mosaic cache keys are shared by every layer of a project.

    The server falls back to the project revision for an empty viewport, so its value alone
    does not tell layers apart.
    """

    return f"{layer_id}:{','.join(representation_ids)}:{server_revision or ''}"


class KrakenMatrixDataSource:
    def __init__(
        self,
        service,
        *,
        project_id: str,
        layer_id: str = "",
        representation_ids: tuple[str, ...] = (),
        matrix_width: int = 1,
    ) -> None:
        self.service = service
        self.project_id = str(project_id)
        self._layer_id = str(layer_id)
        self._representation_ids = tuple(str(value) for value in representation_ids if str(value))
        self._matrix_width = max(1, int(matrix_width))
        self._lock = threading.RLock()
        self._recent_details: OrderedDict[tuple[int, int], tuple[str, bytes]] = OrderedDict()
        self._detail_bytes = 0

    def set_context(
        self,
        *,
        layer_id: str,
        representation_ids: tuple[str, ...],
        matrix_width: int | None = None,
    ) -> None:
        with self._lock:
            selected = tuple(str(value) for value in representation_ids if str(value))
            if self._layer_id != str(layer_id) or self._representation_ids != selected:
                self._recent_details.clear()
                self._detail_bytes = 0
            self._layer_id = str(layer_id)
            self._representation_ids = selected
            if matrix_width is not None:
                self._matrix_width = max(1, int(matrix_width))

    def load_viewport(self, request, cancellation: CancellationToken | None = None) -> MatrixViewportResult:
        if profiling.enabled("matrix_viewport"):
            with profiling.region("matrix_viewport"):
                return self._load_viewport(request, cancellation)
        return self._load_viewport(request, cancellation)

    def _load_viewport(self, request, cancellation: CancellationToken | None) -> MatrixViewportResult:
        if cancellation is not None and cancellation.cancelled:
            return MatrixViewportResult(request)
        with self._lock:
            layer_id = self._layer_id
            representation_ids = self._representation_ids
            matrix_width = self._matrix_width
            cached = {}
            if request.single_frame_tiles and request.bounds.frame_count <= 256:
                for coordinate in request.bounds.coordinates():
                    entry = self._recent_details.get(coordinate)
                    if entry is not None:
                        cached[entry[0]] = entry[1]
        if not layer_id:
            return MatrixViewportResult(request)
        bounds = request.bounds
        viewport = self.service.matrix_viewport
        options = {}
        if request.single_frame_tiles:
            viewport = getattr(self.service, "matrix_detail_viewport", viewport)
            if request.raster_window_pending and getattr(self.service, "supports_separate_raster", False):
                options["include_previews"] = False
            if (cached or request.resident_preview_digests) and getattr(self.service, "supports_known_previews", False):
                digests = list(dict.fromkeys((*request.resident_preview_digests, *cached)))
                options["known_previews"] = ",".join(digests[:48])
                if len(digests) > 48 and getattr(self.service, "supports_preview_prefixes", False):
                    options["known_prefixes"] = ",".join(digest[:24] for digest in digests[48:128])
        payload = viewport(
            self.project_id,
            layer_id=layer_id,
            representation_ids=representation_ids,
            x1=bounds.x1,
            y1=bounds.y1,
            x2=bounds.x2,
            y2=bounds.y2,
            lod=request.lod,
            **options,
        )
        if cancellation is not None and cancellation.cancelled:
            return MatrixViewportResult(request)
        items: list[MatrixItem] = []
        detail_window = {}
        reused = set()
        for cell in payload.get("cells", ()):
            x, y = int(cell["x"]), int(cell["y"])
            digest = str(cell.get("asset_sha256") or "")
            preview = cell.get("preview_png")
            tile = cell.get("preview_bytes") or (base64.b64decode(preview, validate=True) if preview else cached.get(digest))
            if tile:
                detail_window[x, y] = (digest, tile)
                if not preview and not cell.get("preview_bytes"):
                    reused.add((x, y))
            number = (y - 1) * matrix_width + x
            artifact_sha256 = str(cell.get("sha256") or "")
            asset_source_key = str(cell.get("asset_source_key") or cell.get("asset_sha256") or "")
            version = str(cell.get("artifact_version_id") or payload.get("revision") or "")
            asset_revision = str(cell.get("asset_revision") or version)
            datasets = tuple(dict(entry) for entry in (cell.get("datasets") or ()))
            tooltip = (
                "Отсутствует требуемый файл"
                if cell.get("missing")
                else (
                    f"Кадр ({x}, {y})\nСтатус: {cell.get('status', 'empty')}\n"
                    f"SHA-256: {artifact_sha256}\nВерсия: {version}"
                )
            )
            labels = "; ".join(
                str(entry.get("label") or "").strip() for entry in datasets if str(entry.get("label") or "").strip()
            )
            if labels:
                tooltip = f"{tooltip}\nВыборки: {labels}"
            items.append(
                MatrixItem(
                    key=str(cell.get("frame_id") or f"{x}:{y}"),
                    x=x,
                    y=y,
                    status=str(cell.get("status") or "empty"),
                    label=f"{number:04d}",
                    tooltip=tooltip,
                    asset=(
                        MatrixAssetRef(
                            source_key=asset_source_key,
                            source_revision=asset_revision,
                            media_type=str(cell.get("asset_media_type") or "image/*"),
                            metadata={
                                "external_path": str(cell.get("asset_path") or ""),
                            },
                        )
                        if asset_source_key
                        else None
                    ),
                    metadata={
                        "artifact_version_id": version,
                        "asset_sha256": str(cell.get("asset_sha256") or ""),
                        "asset_revision": asset_revision,
                        "frame_id": str(cell.get("frame_id") or ""),
                        "missing": bool(cell.get("missing")),
                        "missing_representation_ids": tuple(
                            str(value) for value in cell.get("missing_representation_ids", ())
                        ),
                        "modified_at": str(cell.get("modified_at") or ""),
                        "performer_color": str(cell.get("performer_color") or ""),
                        "performer_initials": str(cell.get("performer_initials") or ""),
                        "datasets": datasets,
                        "review_status": str(cell.get("review_status") or "not_checked"),
                        "quality": cell.get("quality"),
                    },
                )
            )
        aggregates = tuple(
            MatrixAggregate(
                bounds=MatrixBounds(**dict(value["bounds"])),
                materialized_count=int(value.get("materialized_count", 0)),
                status_counts={
                    str(status): int(count) for status, count in dict(value.get("status_counts", {})).items()
                },
            )
            for value in payload.get("aggregates", ())
        )
        with self._lock:
            if layer_id == self._layer_id and representation_ids == self._representation_ids:
                for coordinate, entry in detail_window.items():
                    if entry[0]:
                        previous = self._recent_details.pop(coordinate, None)
                        if previous is not None:
                            self._detail_bytes -= len(previous[1])
                        self._recent_details[coordinate] = entry
                        self._detail_bytes += len(entry[1])
                while len(self._recent_details) > 384 or self._detail_bytes > 32 * 1024 * 1024:
                    _, (_, removed) = self._recent_details.popitem(last=False)
                    self._detail_bytes -= len(removed)
        return MatrixViewportResult(
            request=request,
            items=tuple(items),
            aggregates=aggregates,
            source_revision=_content_revision(layer_id, representation_ids, payload.get("revision")),
            detail_tiles={coordinate: tile for coordinate, (_, tile) in detail_window.items()},
            reused_detail_tiles=frozenset(reused),
        )

    @property
    def load_mosaic(self):
        """Only offer a loader for a selected layer. Bind its context before queuing work."""
        with self._lock:
            if not self._layer_id:
                return None
            return partial(self._load_mosaic, self._layer_id, self._representation_ids)

    def _load_mosaic(
        self, layer_id: str, representation_ids: tuple[str, ...], *, x1: int, y1: int, x2: int, y2: int, orientation: str
    ) -> bytes:
        started = perf_counter()
        outcome = "error"
        size = 0
        try:
            payload = self.service.matrix_mosaic(
                self.project_id,
                layer_id=layer_id,
                representation_ids=representation_ids,
                x1=int(x1),
                y1=int(y1),
                x2=int(x2),
                y2=int(y2),
                orientation=str(orientation),
            )
            outcome, size = "ready", len(payload)
            return payload
        except Exception as exc:
            if "not prepared" in str(exc).lower():
                outcome = "not_ready"
            raise
        finally:
            profiling.timing(
                "matrix_tile_timing", "tile_call", side="client", rect=f"{x1}:{y1}:{x2}:{y2}",
                orientation=orientation, result=outcome, bytes=size, ms=(perf_counter() - started) * 1000,
            )

    def load_raster_page(self, column: int, row: int):
        read = getattr(self.service, "matrix_raster_page", None)
        if read is None:
            raise NotImplementedError("Raster pages unavailable")
        with self._lock:
            layer, representations = self._layer_id, self._representation_ids
        if not layer:
            raise NotImplementedError("No layer selected for raster pages")
        return read(self.project_id, layer_id=layer, representation_ids=representations, column=column, row=row)

    def load_raster_window(self, masks):
        read = getattr(self.service, "matrix_raster_window", None)
        with self._lock:
            layer, representations = self._layer_id, self._representation_ids
        if not layer or read is None:
            raise NotImplementedError("Raster window unavailable")
        return read(self.project_id, layer_id=layer, representation_ids=representations, masks=masks)

    def load_raster_index(self):
        read = getattr(self.service, "matrix_raster_index", None)
        if read is None:
            raise NotImplementedError("Raster index unavailable")
        with self._lock:
            layer, representations = self._layer_id, self._representation_ids
        if not layer:
            raise NotImplementedError("No layer selected for raster index")
        payload = read(self.project_id, layer_id=layer, representation_ids=representations)
        if payload is None:
            return None
        from kraken_core.frame_matrix.transport import RASTER_BATCH_LIMIT, RASTER_STREAM_LIMIT
        with self._lock:
            self._raster_batch_limit = max(1, min(RASTER_STREAM_LIMIT, int(payload.get("max_batch_pages", RASTER_BATCH_LIMIT))))
        return {(x, y): digest for x, y, digest in payload["pages"]}

    def iter_raster_pages(self, pages):
        from itertools import batched
        from kraken_core.frame_matrix.transport import RASTER_BATCH_LIMIT
        read = getattr(self.service, "iter_matrix_raster_pages", None)
        if read is None:
            raise NotImplementedError("Raster batches unavailable")
        with self._lock:
            layer, representations = self._layer_id, self._representation_ids
            limit = getattr(self, "_raster_batch_limit", RASTER_BATCH_LIMIT)
        for group in batched(pages, limit):
            yield from read(self.project_id, layer_id=layer, representation_ids=representations, pages=group)


class KrakenMatrixAssetSource:
    def __init__(self, service, *, project_id: str) -> None:
        self.service = service
        self.project_id = str(project_id)

    def load_asset(
        self,
        reference: MatrixAssetRef,
        *,
        width: int,
        height: int,
        cancellation: CancellationToken | None = None,
    ) -> bytes:
        if profiling.enabled("matrix_thumbnail"):
            with profiling.region("matrix_thumbnail"):
                return self._load_asset(reference, width=width, height=height, cancellation=cancellation)
        return self._load_asset(reference, width=width, height=height, cancellation=cancellation)

    def _load_asset(
        self,
        reference: MatrixAssetRef,
        *,
        width: int,
        height: int,
        cancellation: CancellationToken | None,
    ) -> bytes:
        if cancellation is not None and cancellation.cancelled:
            return b""
        external_path = str(reference.metadata.get("external_path") or "")
        is_remote_project = getattr(self.service, "is_remote_project", None)
        remote = callable(is_remote_project) and is_remote_project(self.project_id)
        if external_path and not remote:
            path = Path(external_path)
            with open_regular_read(path, root=path.parent) as stream:
                source = stream.read()
        else:
            source = self.service.read_project_blob(self.project_id, reference.source_key)
        image = QImage.fromData(source)
        if image.isNull():
            raise ValueError(f"unsupported image asset: {reference.source_key}")
        scaled = image.scaled(
            max(1, int(width)),
            max(1, int(height)),
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        if scaled.width() > width or scaled.height() > height:
            left = max(0, (scaled.width() - int(width)) // 2)
            top = max(0, (scaled.height() - int(height)) // 2)
            scaled = scaled.copy(left, top, max(1, int(width)), max(1, int(height)))
        output = QBuffer()
        output.open(QIODevice.OpenModeFlag.WriteOnly)
        if not scaled.save(output, "PNG"):
            raise ValueError("could not encode thumbnail")
        return output.data().data()


__all__ = ["KrakenMatrixAssetSource", "KrakenMatrixDataSource", "matrix_session_scope"]
