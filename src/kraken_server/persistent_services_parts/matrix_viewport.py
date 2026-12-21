"""persistent_services: matrix viewport."""
from __future__ import annotations
import base64
import logging
import os
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

import sqlalchemy as sa
from kraken_core.frame_matrix.prepared_tiles import (
    building_tiles,
    content_stamp,
    grid_size,
    pyramid_for,
    regenerate_layer_pyramids,
    schedule_key,
    tile_build_scope,
)
from kraken_manager.domain.common import (
    RepresentationId,
    validate_uuid,
)
from kraken_manager.domain.project import (
    RepresentationKind,
)
from kraken_server.dataset_members import dataset_member_table
from kraken_server.services import NotFoundError, ValidationError

from kraken_server.persistent_services_parts.layer_source_scan import (
    _layer_id,
    _project_id,
)


_LOGGER = logging.getLogger(__name__)
# Shared across imports so simultaneous uploads do not create a pool per layer.
_PREVIEW_WORKERS = min(8, os.process_cpu_count() or 1)
_PREVIEW_POOL = ThreadPoolExecutor(max_workers=_PREVIEW_WORKERS, thread_name_prefix="matrix-import")
# Membership catalog (see kraken_server.dataset_members); the Alembic revision owns
# the schema, the viewport only reads it through Core. Chunked IN lists keep both
# SQLite and PostgreSQL parameter limits safe on a full-layer viewport.
_DATASET_MEMBER = dataset_member_table(sa.MetaData())
_DATASET_QUERY_CHUNK = 500


def _dataset_label_date(created_at: datetime) -> str:
    """Local ``дд.мм.гггг`` stamp, matching the pipeline block footer convention."""
    stamp = created_at.astimezone() if created_at.tzinfo is not None else created_at
    return stamp.strftime("%d.%m.%Y")


class MatrixViewportMixin:
    supports_known_previews = True
    supports_preview_prefixes = True
    supports_binary_details = True
    supports_separate_raster = True

    def _raster_pyramid(self, project_id, layer_id, representation_ids):
        try:
            selected = tuple(dict.fromkeys(validate_uuid(str(rep), field="representation_id") for rep in representation_ids))
            project_id, layer_id = str(_project_id(project_id)), str(_layer_id(layer_id))
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        read = getattr(self.projections, "matrix_raster_stamp", None)
        if read is not None:
            stamp = read(project_id, layer_id, representations=selected)
            if stamp is None:
                raise NotFoundError("Unknown raster layer or representation")
            if stamp is not NotImplemented:
                return self._prepared_pyramid(project_id, layer_id, selected), stamp
        layer = self.projections.get_layer(_layer_id(layer_id))
        if layer is None or str(layer.project_id) != project_id:
            raise NotFoundError(layer_id)
        if selected and len(self._matrix_representations(layer.id, selected)) != len(selected):
            raise NotFoundError("Unknown raster page representation")
        return self._prepared_pyramid(project_id, layer_id, selected), object()

    def matrix_raster_index(self, project_id, layer_id, representation_ids):
        from kraken_core.frame_matrix.transport import RASTER_STREAM_LIMIT
        pyramid, stamp = self._raster_pyramid(project_id, layer_id, representation_ids)
        revisions = pyramid.raster_revisions(stamp)
        return {"pages": [(x, y, digest) for (x, y), digest in revisions.items()], "max_batch_pages": RASTER_STREAM_LIMIT}

    def matrix_raster_page(self, project_id, layer_id, representation_ids, column, row, *, packed_pixels=False) -> bytes:
        pyramid, stamp = self._raster_pyramid(project_id, layer_id, representation_ids)
        frames = self._prepared_pyramid(project_id, layer_id, ())
        try:
            pyramid.raster_revisions(stamp)
            return pyramid.raster_page(column, row, frames.frame_tile,
                                       read_pixels=frames.frame_pixels if packed_pixels else None,
                                       cache_directory=frames.directory)
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc

    def matrix_raster_pages(self, project_id, layer_id, representation_ids, pages, *, compact=False):
        pyramid, stamp = self._raster_pyramid(project_id, layer_id, representation_ids)
        frames = self._prepared_pyramid(project_id, layer_id, ())
        try:
            return pyramid.read_raster_batch(pages, stamp, frames, compact=compact)
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc

    def matrix_raster_window(self, project_id, layer_id, representation_ids, masks, *, compact=False, neighbors=False):
        pyramid, stamp = self._raster_pyramid(project_id, layer_id, representation_ids)
        frames = self._prepared_pyramid(project_id, layer_id, ())
        try:
            return pyramid.read_raster_window(masks, stamp, frames, compact=compact, neighbors=neighbors,
                                             executor=_PREVIEW_POOL)
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc

    def matrix_detail_viewport(self, project_id: str, *, known_previews: str = "", known_prefixes: str = "",
                               binary_details: bool = False, include_previews: bool = True, **options) -> dict[str, Any]:
        cache = getattr(self, "_detail_metadata", None)
        payload = (self.matrix_viewport(project_id, **options) if cache is None else
                   cache.read(project_id, options, self.projections.matrix_read_snapshot, self.matrix_viewport))
        if not include_previews or not payload["cells"] or len(payload["cells"]) > (256 if binary_details else 128):
            return payload
        # The viewport has already selected and authorized the image. Its
        # pixels depend only on the digest, including in a filtered view.
        pyramid = self._prepared_pyramid(project_id, options["layer_id"], ())
        known = set(known_previews.split(","))
        prefixes = set(known_prefixes.split(","))
        payload = {**payload, "cells": tuple(cell.copy() for cell in payload["cells"])}
        for cell in payload["cells"]:
            digest = cell.get("asset_sha256")
            if digest and digest not in known and digest[:24] not in prefixes:
                preview = pyramid.frame_tile(cell)
                if preview:
                    if binary_details:
                        cell["preview_bytes"] = preview
                    else:
                        cell["preview_png"] = base64.b64encode(preview).decode("ascii")
        return payload

    def _prepare_frame_previews(self, project_id: str, layer_id: str, digests: Iterable[str]) -> None:
        try:
            pyramid = self._prepared_pyramid(project_id, layer_id, ())
            # Consume results (and surface worker failures) before acknowledging import.
            for _ in _PREVIEW_POOL.map(pyramid.prepare_frame_preview, dict.fromkeys(digests), buffersize=_PREVIEW_WORKERS):
                pass
        except Exception:
            # The images have already committed. A viewport or a retried
            # import will build any previews missing from this batch.
            _LOGGER.exception("Could not prepare matrix previews for layer %s", layer_id)

    def _prepare_raster_pages(self, project_id, layer_id, representation_ids):
        try:
            pyramid, stamp = self._raster_pyramid(project_id, layer_id, representation_ids)
            frames = self._prepared_pyramid(project_id, layer_id, ())
            pyramid.prepare_raster_pages(stamp, frames, _PREVIEW_POOL)
        except Exception:
            # Sources are committed. Individual missing pages can still be built on read.
            _LOGGER.exception("Could not finish preparing matrix raster pages for layer %s", layer_id)

    def frame_cells(self, project_id, layer_id, representation_id, *, as_of=None, bounds=None, frame_id=None):
        from kraken_manager.application.frame_queries import FrameQueryService
        from kraken_manager.infrastructure.filesystem._codec import encode_model

        _project_id(project_id)
        _layer_id(layer_id)
        validate_uuid(str(representation_id), field="representation_id")

        store = getattr(self, "performer_store", None)
        queries = FrameQueryService(
            self.projections, events=self.events,
            performers=lambda **filters: () if store is None else store.list(**filters),
        )
        return [encode_model(item) for item in queries.frame_cells(
            project_id, layer_id, representation_id, as_of=as_of, bounds=bounds, frame_id=frame_id,
        )]

    def matrix_viewport(
        self,
        project_id: str,
        *,
        layer_id: str,
        representation_ids: Iterable[str] = (),
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        lod: int,
        include_missing: bool = True,
    ) -> dict[str, Any]:
        try:
            project_model = self.projections.get_project(_project_id(project_id))
        except (TypeError, ValueError) as exc:
            raise ValidationError("Invalid project id") from exc
        if project_model is None:
            raise NotFoundError(project_id)
        if not (1 <= x1 <= x2 <= project_model.width and 1 <= y1 <= y2 <= project_model.height):
            raise ValidationError("Viewport is outside the project grid")
        if lod < 0 or lod > 24:
            raise ValidationError("LOD must be between 0 and 24")
        layer_identifier = _layer_id(layer_id)
        layer = self.projections.get_layer(layer_identifier)
        if layer is None or str(layer.project_id) != project_id:
            raise NotFoundError(layer_id)
        representations = self._matrix_representations(layer_identifier, representation_ids)
        priority = {
            "image_ready": 1,
            "vectorized": 3,
            "in_review": 4,
            "returned_changed": 6,
            "approved": 7,
            "changes_requested": 8,
            "error": 10,
        }
        merged: dict[tuple[int, int], dict[str, Any]] = {}
        coverage: dict[str, set[tuple[int, int]]] = {}
        newest = ""
        bounds = (x1, y1, x2, y2)
        full = (1, 1, project_model.width, project_model.height)
        matrix_artifacts = getattr(self.projections, "matrix_artifacts", None)
        if matrix_artifacts is not None:
            pairs = matrix_artifacts(project_model.id, layer_identifier, representations, None if bounds == full else bounds)
            grouped = {identifier: [] for identifier in representations}
            active_versions = {}
            for series, version in pairs:
                grouped[series.representation_id].append(series)
                active_versions[str(series.id)] = version
        else:
            grouped = {
                identifier: tuple(
                    series for series in self.projections.list_artifact_series(
                        project_model.id, layer_id=layer_identifier, representation_id=identifier
                    ) if str(series.project_id) == project_id
                )
                for identifier in representations
            }
            active_versions = self._active_artifact_versions(series for rows in grouped.values() for series in rows)
        for identifier, series_rows in grouped.items():
            representation = representations[identifier]
            current_coverage = coverage.setdefault(str(representation.id), set())
            for series in series_rows:
                version = active_versions.get(str(series.id))
                cursor = version
                coordinate: tuple[int, int] | None = None
                visited: set[str] = set()
                while cursor is not None and str(cursor.id) not in visited:
                    visited.add(str(cursor.id))
                    raw_x = cursor.parameters.get("x")
                    raw_y = cursor.parameters.get("y")
                    if (
                        isinstance(raw_x, int)
                        and not isinstance(raw_x, bool)
                        and isinstance(raw_y, int)
                        and not isinstance(raw_y, bool)
                    ):
                        coordinate = (raw_x, raw_y)
                        break
                    cursor = (
                        None
                        if cursor.parent_version_id is None
                        else self.projections.get_artifact_version(
                            cursor.parent_version_id
                        )
                    )
                if version is None or coordinate is None or series.frame_id is None:
                    continue
                x, y = coordinate
                if not (x1 <= x <= x2 and y1 <= y <= y2):
                    continue
                current_coverage.add(coordinate)
                newest = max(newest, version.created_at.isoformat())
                status = (
                    "image_ready"
                    if representation.kind is RepresentationKind.IMAGE
                    else "vectorized"
                )
                cell = {
                    "artifact_version_id": str(version.id),
                    "frame_id": str(series.frame_id),
                    "sha256": version.sha256,
                    "status": status,
                    "x": x,
                    "y": y,
                    "modified_at": version.created_at.isoformat(),
                    "review_status": "not_checked",
                }
                if representation.kind is RepresentationKind.IMAGE and version.blob is not None:
                    cell.update(
                        {
                            "asset_sha256": version.blob.sha256,
                            "asset_source_key": str(version.id),
                            "asset_revision": str(version.id),
                            "asset_media_type": version.media_type,
                        }
                    )
                previous = merged.get(coordinate)
                if previous is None or priority[status] >= priority.get(
                    str(previous.get("status")), 0
                ):
                    if previous is not None:
                        for field in (
                            "asset_sha256",
                            "asset_source_key",
                            "asset_revision",
                            "asset_media_type",
                        ):
                            if field in previous and field not in cell:
                                cell[field] = previous[field]
                    merged[coordinate] = cell
                elif "asset_source_key" in cell:
                    previous.update(
                        {
                            key: value
                            for key, value in cell.items()
                            if key.startswith("asset_")
                        }
                    )
        review_status = {
            "issued": "in_review",
            "partially_returned": "in_review",
            "awaiting_acceptance": "returned_changed",
            "changes_requested": "changes_requested",
        }
        cells_by_frame = {
            str(cell["frame_id"]): cell for cell in merged.values()
        }
        base_status = {frame_id: cell["status"] for frame_id, cell in cells_by_frame.items()}
        batches = sorted(
            self.projections.list_review_batches(project_model.id, layer_id=layer_identifier),
            key=lambda batch: (batch.created_at, str(batch.id)),
        )
        # The matrix "Исполнитель" channel is the reviewer assigned to a frame's check, not
        # the author of the displayed version (who vectorized a frame belongs to the layer
        # block). Resolve the covering batch's assignee once per reviewer.
        reviewers: dict[str, tuple[str, str]] = {}
        store = getattr(self, "performer_store", None)
        reviewer_ids = tuple({str(batch.assignee_id) for batch in batches})
        if store is not None and reviewer_ids:
            for reviewer in store.list(performer_ids=reviewer_ids, include_archived=True):
                reviewers[str(reviewer.id)] = (
                    reviewer.color or "",
                    "".join(part[:1] for part in reviewer.name.split()[:2]).upper(),
                )
        accepted_versions = {
            str(identifier)
            for event in self._pipeline_events(project_id, event_types=("ReviewBatchAccepted",))
            for identifier in event.payload.get("candidate_version_ids", ())
        } if any(batch.state.value == "completed" for batch in batches) else set()
        for batch in batches:
            status = review_status.get(batch.state.value)
            if status is None and batch.state.value != "completed":
                continue
            for item in batch.items:
                cell = cells_by_frame.get(str(item.frame_id))
                if cell is not None:
                    version = cell["artifact_version_id"]
                    if status is not None and version not in (str(item.vector_version_id), str(item.image_version_id)):
                        continue
                    if batch.state.value == "completed" and (
                        version not in (str(item.vector_version_id), str(item.image_version_id))
                        and version not in accepted_versions
                    ):
                        continue
                    cell["status"] = status or base_status[str(item.frame_id)]
                    cell["review_status"] = "checked" if batch.state.value == "completed" else "in_review"
                    performer_color, performer_initials = reviewers.get(str(batch.assignee_id), ("", ""))
                    cell["performer_color"] = performer_color
                    cell["performer_initials"] = performer_initials
        managed = {
            str(identifier)
            for identifier, representation in representations.items()
            if representation.source == "managed-import"
        }
        if lod == 0 and include_missing and managed:
            for y in range(y1, y2 + 1):
                for x in range(x1, x2 + 1):
                    missing = tuple(
                        identifier
                        for identifier in managed
                        if (x, y) not in coverage.get(identifier, set())
                    )
                    if missing:
                        cell = merged.setdefault(
                            (x, y),
                            {
                                "artifact_version_id": "",
                                "frame_id": str(project_model.frame_id_at(x, y)),
                                "sha256": "",
                                "x": x,
                                "y": y,
                            },
                        )
                        cell.update(
                            {
                                "status": "error",
                                "missing": True,
                                "missing_representation_ids": missing,
                            }
                        )
        if lod == 0:
            self._attach_dataset_membership(project_model.id, layer_identifier, merged.values())
        cells = tuple(
            sorted(merged.values(), key=lambda value: (value["y"], value["x"]))
        )
        if lod > 0:
            span = 1 << lod
            buckets: dict[tuple[int, int], dict[str, Any]] = {}
            for cell in cells:
                bucket_x = (int(cell["x"]) - 1) // span
                bucket_y = (int(cell["y"]) - 1) // span
                bucket = buckets.setdefault(
                    (bucket_x, bucket_y),
                    {
                        "bounds": {
                            "x1": bucket_x * span + 1,
                            "y1": bucket_y * span + 1,
                            "x2": min(project_model.width, (bucket_x + 1) * span),
                            "y2": min(project_model.height, (bucket_y + 1) * span),
                        },
                        "materialized_count": 0,
                        "status_counts": {},
                    },
                )
                bucket["materialized_count"] += 1
                counts = bucket["status_counts"]
                status = str(cell.get("status", "empty"))
                counts[status] = counts.get(status, 0) + 1
        payload = {
            "project_id": project_id,
            "layer_id": layer_id,
            "bounds": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "lod": lod,
            "revision": newest or str(project_model.revision),
            "cells": cells if lod == 0 else (),
            "aggregates": (
                tuple(buckets[key] for key in sorted(buckets)) if lod > 0 else ()
            ),
        }
        self._schedule_matrix_tiles(project_id, layer_id, representation_ids, str(payload["revision"]))
        return payload

    def _attach_dataset_membership(self, project_id, layer_id, cells: Iterable[dict[str, Any]]) -> None:
        """Add выборка membership to viewport cells; the hot path uses batched queries only.

        A выборка accumulates dataset-role versions in one artifact series (its
        pipeline block).  The newest version of each series (``created_at``
        highest, id lexicographic as tie-break) is resolved independently of the
        membership rows, and an entry is emitted only when the frame's membership
        row points at that newest version — a frame dropped from the выборка by a
        later edit stops reporting it, and one выборка always names one id.
        Cells without membership omit the key, keeping payloads small and
        backward compatible.  Frames repeat across project layers, so only
        series of the viewport's layer count.
        """
        engine = getattr(self, "engine", None)
        if engine is None:
            return
        cells_by_frame = {str(cell["frame_id"]): cell for cell in cells if cell.get("frame_id")}
        if not cells_by_frame:
            return
        try:
            memberships: list[tuple[str, str]] = []
            identifiers = tuple(cells_by_frame)
            with engine.connect() as connection:
                for offset in range(0, len(identifiers), _DATASET_QUERY_CHUNK):
                    statement = sa.select(
                        _DATASET_MEMBER.c.frame_id,
                        _DATASET_MEMBER.c.dataset_artifact_version_id,
                    ).where(_DATASET_MEMBER.c.frame_id.in_(identifiers[offset:offset + _DATASET_QUERY_CHUNK]))
                    memberships.extend(
                        (str(frame_id), str(version_id))
                        for frame_id, version_id in connection.execute(statement)
                    )
            if not memberships:
                return
            versions = self.projections.list_artifact_versions_by_ids(
                tuple(dict.fromkeys(version_id for _frame_id, version_id in memberships))
            )
            series_ids = tuple(dict.fromkeys(
                str(version.series_id) for version in versions.values() if version.series_id is not None
            ))
            if not series_ids:
                return
            layer_series: set[str] = set()
            for offset in range(0, len(series_ids), _DATASET_QUERY_CHUNK):
                chunk = series_ids[offset:offset + _DATASET_QUERY_CHUNK]
                layer_series.update(
                    str(series.id)
                    for series in self.projections.list_artifact_series(
                        project_id, layer_id=layer_id, series_ids=chunk
                    )
                )
            if not layer_series:
                return
            # Newest per series across the whole series, not just the versions a
            # frame still belongs to: superseded publications must not highlight.
            # Both projection stores chunk this lookup internally (500/1000 keys).
            newest_by_series: dict[str, str] = {}
            for series_id, series_versions in self.projections.list_artifact_versions_for_series(
                tuple(sorted(layer_series))
            ).items():
                if series_versions:
                    newest = max(series_versions, key=lambda version: (version.created_at, str(version.id)))
                    newest_by_series[str(series_id)] = str(newest.id)
            newest: dict[str, dict[str, tuple[datetime, str]]] = {}
            for frame_id, version_id in memberships:
                version = versions.get(version_id)
                if version is None:
                    continue
                dataset_id = str(version.series_id)
                if dataset_id not in layer_series or newest_by_series.get(dataset_id) != version_id:
                    continue
                candidates = newest.setdefault(frame_id, {})
                previous = candidates.get(dataset_id)
                if previous is None or (version.created_at, version_id) > previous:
                    candidates[dataset_id] = (version.created_at, version_id)
            for frame_id, candidates in newest.items():
                cell = cells_by_frame.get(frame_id)
                if cell is None:
                    continue
                cell["datasets"] = [
                    {
                        "id": version_id,
                        # The label is rendered in the server's local calendar day.
                        "label": f"Выборка от {_dataset_label_date(created_at)}",
                        "created_at": created_at.isoformat(),
                    }
                    for created_at, version_id in sorted(candidates.values(), reverse=True)
                ]
        except Exception:
            # Derived display data: any lookup failure (databases older than the
            # membership migration included) must leave the matrix renderable.
            _LOGGER.warning("Could not resolve dataset membership for project %s", project_id, exc_info=True)
            return

    def _schedule_matrix_tiles(self, project_id, layer_id, representation_ids, stamp: str) -> None:
        if building_tiles():
            return
        try:
            self._prepared_pyramid(project_id, layer_id, representation_ids).note_content_stamp(stamp)
        except Exception:
            _LOGGER.exception("Could not schedule matrix tiles for %s", layer_id)

    def _matrix_representations(self, layer_identifier, representation_ids):
        identifiers = tuple(RepresentationId(validate_uuid(str(value), field="representation_id")) for value in representation_ids)
        selected = (
            (self.projections.get_representation(identifier) for identifier in identifiers)
            if identifiers else self.projections.list_representations(layer_identifier)
        )
        return {rep.id: rep for rep in selected if rep is not None and rep.layer_id == layer_identifier}

    def _prepared_pyramid(self, project_id, layer_id, representation_ids):
        representation_ids = tuple(representation_ids)

        def load_index():
            with tile_build_scope():
                project = self.get_project(project_id)
                width, height = grid_size(project)
                read_index = getattr(self.projections, "matrix_tile_index", None)
                if read_index is not None:
                    layer_identifier = _layer_id(layer_id)
                    layer = self.projections.get_layer(layer_identifier)
                    if layer is None or str(layer.project_id) != project_id:
                        raise NotFoundError(layer_id)
                    selected = self._matrix_representations(layer_identifier, representation_ids)
                    index = read_index(project_id, layer_id, selected, width, height)
                    if index is not None:
                        stamp, cells = index
                        return stamp or content_stamp(project, ""), width, height, cells
                # Fallback (SQLite stores; Postgres normally takes the fast path
                # above): this viewport render also resolves dataset membership.
                viewport = self.matrix_viewport(
                    project_id,
                    layer_id=layer_id,
                    representation_ids=representation_ids,
                    x1=1,
                    y1=1,
                    x2=width,
                    y2=height,
                    lod=0,
                    include_missing=False,
                )
                stamp = str(viewport.get("revision") or content_stamp(project, ""))
            return stamp, width, height, tuple(viewport.get("cells") or ())

        def read_image(cell: Mapping[str, object]) -> bytes | None:
            digest = str(cell.get("asset_sha256") or "")
            if not digest:
                return None
            try:
                # The index already resolved this project's active image version.
                return self.uow_factory.blobs.read(digest)
            except (OSError, ValueError, KeyError, RuntimeError):
                _LOGGER.warning("Skipping mosaic source at (%s, %s)", cell.get("x"), cell.get("y"), exc_info=True)
                return None

        def notify_ready() -> None:
            from kraken_server.outbox import enqueue_notice

            with self.engine.begin() as connection:
                enqueue_notice(connection, project_id, "tiles.ready", "layer", layer_id)

        return pyramid_for(
            self,
            schedule_key(project_id, layer_id, representation_ids),
            load_index,
            read_image,
            on_ready=notify_ready,
            shared_previews=self._prepared_pyramid(project_id, layer_id, ()) if representation_ids else None,
        )

    def prepare_matrix_tiles(self, project_id: str, *, layer_id: str, representation_ids: Iterable[str] = ()) -> None:
        representation_ids = tuple(representation_ids)
        self._prepare_raster_pages(project_id, layer_id, representation_ids)
        self._prepared_pyramid(project_id, layer_id, representation_ids).build_now()

    def regenerate_matrix_tiles(self, project_id: str, *, layer_id: str | None = None) -> int:
        project = self.get_project(project_id)
        if project is None:
            raise NotFoundError(project_id)
        layers = self.list_layers(project_id)
        selected = [layer for layer in layers if layer_id is None or str(layer["id"]) == str(layer_id)]
        if layer_id is not None and not selected:
            raise NotFoundError(layer_id)
        for layer in selected:
            identifier = str(layer["id"])
            regenerate_layer_pyramids(
                self, project_id, identifier,
                lambda identifier=identifier: self._prepared_pyramid(project_id, identifier, ()),
            )
        return len(selected)

    def matrix_mosaic(
        self,
        project_id: str,
        *,
        layer_id: str,
        representation_ids: Iterable[str] = (),
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        orientation: str = "y_down",
    ) -> bytes:
        try:
            layer_id = str(_layer_id(layer_id))
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        return self._prepared_pyramid(project_id, layer_id, representation_ids).read(
            x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2), orientation=str(orientation),
        )
