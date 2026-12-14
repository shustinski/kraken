"""Frame read-model policies shared by all storage implementations."""

from __future__ import annotations
from datetime import datetime
from kraken_manager.domain.common import (
    LayerId,
    ProjectId,
    RepresentationId,
)
from kraken_manager.domain.project import (
    RepresentationKind,
)

from kraken_manager.application.results import FrameCellSnapshot, KarakalAnalysisRun
from collections.abc import Callable, Iterable
from typing import Protocol
from kraken_manager.application.ports import ProjectionStore
from kraken_manager.domain.identity import Performer
from kraken_manager.domain.events import EventEnvelope


class FrameIndex(Protocol):
    def rows(self, project_id, layer_id, representation_id, bounds) -> tuple: ...


class FrameQueryService:
    def __init__(
        self,
        projection: ProjectionStore,
        *,
        events,
        performers: Callable[..., Iterable[Performer]],
        frame_index: FrameIndex | None = None,
    ):
        self._projections = projection
        self._events = events
        self._performers = performers
        self._frame_index = frame_index

    def frame_cells(
        self,
        project_id: ProjectId | str,
        layer_id: LayerId | str,
        representation_id: RepresentationId | str,
        *,
        as_of: datetime | None = None,
        bounds: tuple[int, int, int, int] | None = None,
        frame_id: str | None = None,
    ) -> tuple[FrameCellSnapshot, ...]:
        project = self._projections.get_project(ProjectId(str(project_id)), as_of=as_of)
        if project is None:
            return ()
        if bounds is not None and not (
            1 <= bounds[0] <= bounds[2] <= project.width and 1 <= bounds[1] <= bounds[3] <= project.height
        ):
            raise ValueError("Viewport is outside the project grid")
        projection = self._projections
        representation = projection.get_representation(RepresentationId(str(representation_id)), as_of=as_of)
        if representation is None or str(representation.layer_id) != str(layer_id):
            return ()
        cells: dict[str, FrameCellSnapshot] = {}
        coordinates = {}
        if self._frame_index is not None and bounds is not None and as_of is None and frame_id is None:
            rows = self._frame_index.rows(project.id, layer_id, representation.id, bounds)
            series_list = tuple(row[0] for row in rows)
            active_versions = {str(row[0].id): row[1] for row in rows}
            coordinates = {str(row[0].id): row[2] for row in rows}
        else:
            series_list = projection.list_artifact_series(
                project.id,
                layer_id=LayerId(str(layer_id)),
                representation_id=representation.id,
                frame_id=frame_id,
                as_of=as_of,
            )
            active_versions = (
                projection.list_active_artifact_versions(series.id for series in series_list) if as_of is None else None
            )
        if not series_list:
            return ()
        if active_versions is None:
            active_versions = {str(series.id): projection.get_active_artifact_version(series.id, as_of=as_of)
                               for series in series_list}
        versions = tuple(version for version in active_versions.values() if version is not None)
        if not versions:
            return ()
        performers = {str(item.principal_id): item for item in self._performers(
            principal_ids=tuple({str(version.author_principal_id) for version in versions}),
        ) if item.principal_id is not None}
        accepted_versions = self._events.accepted_review_versions(
            project.id, tuple(str(version.id) for version in versions), as_of=as_of,
        )
        selected_frames = tuple(str(series.frame_id) for series in series_list if series.frame_id is not None)
        confidence = self._events.karakal_frame_confidence(project.id, layer_id, selected_frames, as_of=as_of)
        for series in series_list:
            version = active_versions.get(str(series.id))
            cursor = version
            coordinate: tuple[int, int] | None = coordinates.get(str(series.id))
            visited: set[str] = set()
            while coordinate is None and cursor is not None and str(cursor.id) not in visited:
                visited.add(str(cursor.id))
                x, y = cursor.parameters.get("x"), cursor.parameters.get("y")
                if (
                    isinstance(x, int)
                    and not isinstance(x, bool)
                    and isinstance(y, int)
                    and not isinstance(y, bool)
                    and 1 <= x <= project.width
                    and 1 <= y <= project.height
                ):
                    coordinate = (x, y)
                    break
                cursor = (
                    None
                    if cursor.parent_version_id is None
                    else projection.get_artifact_version(cursor.parent_version_id, as_of=as_of)
                )
            if version is None or coordinate is None or series.frame_id is None:
                continue
            status = "image_ready" if representation.kind is RepresentationKind.IMAGE else "vectorized"
            performer = performers.get(str(version.author_principal_id))
            cells[str(series.frame_id)] = FrameCellSnapshot(
                coordinate[0],
                coordinate[1],
                status,
                str(series.frame_id),
                str(version.id),
                version.sha256,
                version.created_at.isoformat(),
                "" if performer is None else performer.color,
                "" if performer is None else "".join(part[:1] for part in performer.name.split()[:2]).upper(),
                "checked" if str(version.id) in accepted_versions else "not_checked",
                confidence.get(str(series.frame_id)),
            )
        review_status = {
            "issued": "in_review",
            "partially_returned": "in_review",
            "awaiting_acceptance": "returned_changed",
            "changes_requested": "changes_requested",
        }
        base_status = {frame_id: cell.status for frame_id, cell in cells.items()}
        batches = sorted(
            projection.list_review_batches(project.id, layer_id=LayerId(str(layer_id)),
                                           frame_ids=tuple(cells), as_of=as_of),
            key=lambda batch: (batch.created_at, str(batch.id)),
        )
        # The matrix "Исполнитель" is the reviewer assigned to the frame's check, not the
        # author of the displayed version (who vectorized it is shown in the layer block).
        reviewers: dict[str, object] = {}
        reviewer_ids = tuple({str(batch.assignee_id) for batch in batches})
        if reviewer_ids:
            reviewers = {
                str(item.id): item
                for item in self._performers(performer_ids=reviewer_ids, include_archived=True)
            }
        for batch in batches:
            status = review_status.get(batch.state.value)
            if status is None and batch.state.value != "completed":
                continue
            reviewer = reviewers.get(str(batch.assignee_id))
            reviewer_color = "" if reviewer is None else reviewer.color
            reviewer_initials = "" if reviewer is None else "".join(
                part[:1] for part in reviewer.name.split()[:2]).upper()
            for item in batch.items:
                previous = cells.get(str(item.frame_id))
                if previous is not None:
                    version = str(previous.artifact_version_id)
                    if status is not None and version not in (str(item.vector_version_id), str(item.image_version_id)):
                        continue
                    if batch.state.value == "completed" and (
                        version not in (str(item.vector_version_id), str(item.image_version_id))
                        and version not in accepted_versions
                    ):
                        continue
                    cells[str(item.frame_id)] = FrameCellSnapshot(
                        previous.x,
                        previous.y,
                        status or base_status[str(item.frame_id)],
                        previous.frame_id,
                        previous.artifact_version_id,
                        previous.sha256,
                        previous.modified_at,
                        reviewer_color,
                        reviewer_initials,
                        "checked" if batch.state.value == "completed" else "in_review",
                        previous.quality,
                    )
        return tuple(
            sorted(
                (
                    item
                    for item in cells.values()
                    if bounds is None or bounds[0] <= item.x <= bounds[2] and bounds[1] <= item.y <= bounds[3]
                ),
                key=lambda item: (item.y, item.x),
            )
        )

    def latest_analysis(self, project_id, layer_id, *, as_of=None):
        event = self._events.latest_karakal_event(project_id, layer_id, as_of=as_of)
        return None if event is None else karakal_analysis_from_event(event)


def latest_karakal_analysis(history, project_id, layer_id, *, as_of=None, latest_event=None) -> KarakalAnalysisRun | None:
    if latest_event is not None:
        event = latest_event(project_id, layer_id, as_of=as_of)
    else:
        event = next((item for item in reversed(history(
            project_id, as_of=as_of, event_types=("KarakalAnalysisPublished",), scope_id=str(layer_id),
        )) if item.event_type == "KarakalAnalysisPublished" and str(item.payload.get("layer_id", "")) == str(layer_id)), None)
    return None if event is None else karakal_analysis_from_event(event)


def karakal_analysis_from_event(event: EventEnvelope) -> KarakalAnalysisRun:
    payload = event.payload
    return KarakalAnalysisRun(
        run_id=str(payload["run_id"]),
        project_id=str(event.project_id),
        layer_id=str(payload["layer_id"]),
        publication_sequence=int(payload["publication_sequence"]),
        created_at=event.recorded_at.isoformat(),
        frame_confidence={
            str(identifier): float(value) for identifier, value in dict(payload.get("frame_confidence", {})).items()
        },
        report=dict(payload.get("report", {})),
        parameters=dict(payload.get("parameters", {})),
        plugin_version=str(payload.get("plugin_version", "")),
    )
