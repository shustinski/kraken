"""Reapply a BDT stitch-layout to the frames of one image representation.

The target of a relayout is always the layer's active image (source)
representation.  The algorithm is deliberately order-independent and
converges on re-run (crash-safe):

1. Snapshot the current placement: every non-archived frame series with an
   active version whose parameters carry valid ``(x, y)`` coordinates.  The
   coordinate truth is ``parameters.x`` / ``parameters.y`` of the active
   version.
2. Match frames to BDT records by casefolded file stem.  Frames whose stem is
   absent from the BDT stay in place (relaxed policy).  BDT records whose stem
   has no frame become report entries (``unmatched_bdt_records``).
3. A blocking conflict exists only when a permutation cannot resolve: a BDT
   target coordinate is occupied by a frame that is itself absent from the
   BDT, or non-terminal work (issued/running
   work orders, open review batches) overlaps an affected coordinate.
4. Apply writes the correct content at every BDT target coordinate whose
   active content does not already carry the expected file stem.  The write
   references the immutable blob of the source version from the pre-move
   snapshot — no content is re-uploaded — so cycles of displaced frames need
   no special ordering.  Writing a new active version into the deterministic
   target series never destroys the content of any other coordinate.  A
   deterministic target series that an earlier layout vacated is restored
   from the archive as part of the same apply.
5. Coordinates that held a matched frame, receive no correct content, and are
   not another move's target are vacated by archiving their frame series
   (this is the only way to make a frame empty).

Crash safety: every artifact write and archive carries a deterministic
idempotency key derived from the operation key (``{key}:{x}:{y}`` for the
version, ``{key}:{x}:{y}:series`` / ``:archive`` / ``:unarchive`` for series
operations), and
the completed report is stored as ``LayerBdtLayoutAppliedV1`` on the layer
stream under the operation key itself.  Any re-run with the same key replays
the stored report; a partially applied run recomputes from the snapshot, finds
already-correct coordinates unchanged, and finishes the remaining writes.
"""

from __future__ import annotations

from typing import Any

from kraken_manager.application.artifact_lifecycle import (
    ArchiveArtifactSeriesHandler,
    UnarchiveArtifactSeriesHandler,
)
from kraken_manager.application.dto import (
    AddArtifactVersionCommand,
    ArchiveArtifactSeriesCommand,
    CommandContext,
    CreateArtifactSeriesCommand,
    StoredContent,
    UnarchiveArtifactSeriesCommand,
)
from kraken_manager.application.errors import ConcurrencyError, ConflictError
from kraken_manager.application.use_cases import AddArtifactVersionHandler, CreateArtifactSeriesHandler
from kraken_manager.domain.artifacts import (
    ArtifactScope,
    ArtifactSeries,
    ArtifactVersion,
    deterministic_frame_series_id,
)
from kraken_manager.domain.bdt import parse_bdt
from kraken_manager.domain.common import ArtifactSeriesId
from kraken_manager.domain.events import ActorSnapshot, EventEnvelope, ProgramSnapshot
from kraken_manager.domain.identity import Permission, Principal
from kraken_manager.domain.project import FrameCoordinate, Layer, Project, Representation, deterministic_frame_id
from kraken_manager.domain.work_orders import WorkOrderState
from kraken_manager.domain.workflows import ReviewBatchState

LAYOUT_EVENT_TYPE = "LayerBdtLayoutAppliedV1"
_LAYOUT_PROGRAM = ProgramSnapshot("Раскладка BDT", "1")
_ACTIVE_ORDER_STATES = frozenset({WorkOrderState.ISSUED, WorkOrderState.RUNNING})
_OPEN_REVIEW_STATES = frozenset({
    ReviewBatchState.DRAFT,
    ReviewBatchState.ISSUED,
    ReviewBatchState.PARTIALLY_RETURNED,
    ReviewBatchState.AWAITING_ACCEPTANCE,
    ReviewBatchState.CHANGES_REQUESTED,
})


def _version_stem_key(version: ArtifactVersion) -> str:
    basename = version.filename.replace("\\", "/").rsplit("/", 1)[-1]
    return (basename.rsplit(".", 1)[0] if "." in basename else basename).casefold()


def _placed_frames(
    *,
    projections: Any,
    project: Project,
    layer: Layer,
    representation: Representation,
) -> tuple[dict[tuple[int, int], tuple[ArtifactSeries, ArtifactVersion]], dict[str, tuple[int, int]]]:
    """Snapshot (coordinate -> (series, active version)) and (stem key -> coordinate)."""
    current: dict[tuple[int, int], tuple[ArtifactSeries, ArtifactVersion]] = {}
    by_stem: dict[str, tuple[int, int]] = {}
    series_list = projections.list_artifact_series(
        project.id, layer_id=layer.id, representation_id=representation.id
    )
    active = projections.list_active_artifact_versions(series.id for series in series_list)
    for series in series_list:
        version = active.get(str(series.id))
        if version is None:
            continue
        parameters = version.parameters or {}
        x, y = parameters.get("x"), parameters.get("y")
        if (
            isinstance(x, bool) or isinstance(y, bool)
            or not isinstance(x, int) or not isinstance(y, int)
            or not (1 <= x <= project.width and 1 <= y <= project.height)
        ):
            continue
        current[(x, y)] = (series, version)
        by_stem.setdefault(_version_stem_key(version), (x, y))
    return current, by_stem


def _selection_bounding_box(selection: Any) -> tuple[int, int, int, int] | None:
    """Inclusive (x1, y1, x2, y2) outer bound of a frame selection, if any."""
    x_low = y_low = None
    x_high = y_high = None
    for rectangle in getattr(selection, "rectangles", ()):
        x_low = rectangle.x1 if x_low is None else min(x_low, rectangle.x1)
        y_low = rectangle.y1 if y_low is None else min(y_low, rectangle.y1)
        x_high = rectangle.x2 if x_high is None else max(x_high, rectangle.x2)
        y_high = rectangle.y2 if y_high is None else max(y_high, rectangle.y2)
    for row_range in getattr(selection, "row_ranges", ()):
        x_low = row_range.x_start if x_low is None else min(x_low, row_range.x_start)
        y_low = row_range.y if y_low is None else min(y_low, row_range.y)
        x_high = row_range.x_end if x_high is None else max(x_high, row_range.x_end)
        y_high = row_range.y if y_high is None else max(y_high, row_range.y)
    if x_low is None or y_low is None:
        return None
    return int(x_low), int(y_low), int(x_high), int(y_high)


def _work_conflicts(
    *,
    projections: Any,
    project: Project,
    layer: Layer,
    affected_coordinates: set[tuple[int, int]],
) -> list[str]:
    """Blocking conflicts with non-terminal work that overlaps the affected frames."""
    conflicts: list[str] = []
    coordinates = tuple(FrameCoordinate(x, y) for (x, y) in sorted(affected_coordinates))
    affected_x1 = min(coordinate.x for coordinate in coordinates)
    affected_y1 = min(coordinate.y for coordinate in coordinates)
    affected_x2 = max(coordinate.x for coordinate in coordinates)
    affected_y2 = max(coordinate.y for coordinate in coordinates)
    for order in projections.list_work_orders(project.id):
        if str(order.layer_id) != str(layer.id) or order.state not in _ACTIVE_ORDER_STATES:
            continue
        # Cheap bounding-box prefilter: the exact per-coordinate check below is
        # O(affected), which is far too slow for a whole-grid relayout.
        bounds = _selection_bounding_box(order.selection)
        if bounds is not None and (
            bounds[2] < affected_x1 or bounds[0] > affected_x2
            or bounds[3] < affected_y1 or bounds[1] > affected_y2
        ):
            continue
        if any(order.selection.contains(coordinate) for coordinate in coordinates):
            conflicts.append(
                f"На кадры раскладки выдано или выполняется задание ({order.state.value}): {order.instructions or order.id}"
            )
    affected_frame_ids = frozenset(
        str(deterministic_frame_id(project.id, x, y)) for (x, y) in affected_coordinates
    )
    for batch in projections.list_active_review_batches(project.id, layer.id):
        if batch.state not in _OPEN_REVIEW_STATES:
            continue
        if any(str(item.frame_id) in affected_frame_ids for item in batch.items):
            conflicts.append(f"На кадры раскладки открыта проверка: {batch.instructions or batch.id}")
    return conflicts


def apply_bdt_layout(
    *,
    principal: Principal,
    project: Project,
    layer: Layer,
    representation: Representation,
    stitching_version_id: str,
    stitching_bytes: bytes,
    idempotency_key: str,
    dry_run: bool = False,
    expected_stream_revision: int | None = None,
    projections: Any,
    events: Any,
    uow_factory: Any,
    profiles: Any,
    clock: Any,
    gitlab_identity_verified: bool = True,
) -> dict[str, Any]:
    """Reconcile the representation's frames with the BDT layout; return a report.

    ``projections``/``events`` are the project-scoped stores used for reads,
    the idempotent replay and the completion event.  Moves reference existing
    immutable blobs, so no frame content is ever re-uploaded.  The caller
    authorizes MANAGE_STRUCTURE and validates the stitching version before
    calling.
    """
    if isinstance(dry_run, str):
        raise ValueError("dry_run must be a boolean")
    stream_id = f"layer-pipeline:{layer.id}"
    report_base: dict[str, Any] = {
        "layer_id": str(layer.id),
        "representation_id": str(representation.id),
        "stitching_version_id": str(stitching_version_id),
    }
    if not dry_run:
        replayed = _replay(events, project, idempotency_key, representation)
        if replayed is not None:
            return replayed

    document = parse_bdt(stitching_bytes)
    if not document.valid:
        raise ValueError("Файл раскладки BDT повреждён: " + document.errors[0].message)
    mapping = document.mapping()

    current, by_stem = _placed_frames(
        projections=projections, project=project, layer=layer, representation=representation
    )
    blocking: list[str] = []

    max_x = max((x for x, _y in mapping.values()), default=0)
    max_y = max((y for _x, y in mapping.values()), default=0)
    if max_x > project.width or max_y > project.height:
        blocking.append(
            f"bdt_grid_mismatch: раскладка задает координаты до ({max_x}, {max_y}), "
            f"а сетка проекта {project.width} x {project.height}"
        )

    # Duplicate stems among placed frames make the content mapping ambiguous.
    stem_counts: dict[str, int] = {}
    for (_x, _y), (_series, version) in current.items():
        key = _version_stem_key(version)
        stem_counts[key] = stem_counts.get(key, 0) + 1
    for key, count in sorted(stem_counts.items()):
        if count > 1:
            blocking.append(f"в представлении несколько кадров с именем файла {key!r}")

    unmatched_frames = sum(1 for key in stem_counts if key not in mapping)
    unmatched_records = []
    moves: list[dict[str, Any]] = []
    restores: list[tuple[ArtifactSeries, tuple[int, int]]] = []
    unchanged = 0
    matched = 0
    for record in sorted(document.records, key=lambda item: (item.y, item.x, item.key)):
        source_coordinate = by_stem.get(record.key)
        if source_coordinate is None:
            unmatched_records.append({"stem": record.stem, "x": record.x, "y": record.y})
            continue
        matched += 1
        source_series, source_version = current[source_coordinate]
        target = (record.x, record.y)
        occupant = current.get(target)
        if occupant is not None and _version_stem_key(occupant[1]) != record.key:
            if _version_stem_key(occupant[1]) not in mapping:
                blocking.append(
                    f"кадр {occupant[1].filename!r} в позиции ({record.x}, {record.y}) не описан в файле BDT "
                    f"и мешает разместить там {source_version.filename!r}"
                )
        if source_coordinate == target:
            unchanged += 1
            continue
        target_series_id = deterministic_frame_series_id(representation.id, deterministic_frame_id(project.id, *target))
        if occupant is None:
            target_series = projections.get_artifact_series(ArtifactSeriesId(str(target_series_id)))
            if target_series is not None and target_series.archived:
                # A series this or an earlier layout vacated is restored below;
                # refusing it here would make vacated coordinates unusable forever.
                restores.append((target_series, (record.x, record.y)))
        moves.append({
            "x": record.x,
            "y": record.y,
            "from_x": source_coordinate[0],
            "from_y": source_coordinate[1],
            "series_id": target_series_id,
            "source_series": source_series,
            "source_version": source_version,
        })

    report: dict[str, Any] = {
        **report_base,
        "dry_run": bool(dry_run),
        "matched": matched,
        "moved": len(moves),
        "unchanged": unchanged,
        "unmatched_frames": unmatched_frames,
        "unmatched_bdt_records": unmatched_records,
        "blocking_conflicts": blocking,
    }

    if not moves and not blocking:
        if dry_run:
            return report
        # Nothing to move: still record the successful application for audit.

    affected: set[tuple[int, int]] = set()
    for move in moves:
        affected.add((move["from_x"], move["from_y"]))
        affected.add((move["x"], move["y"]))
    # A source coordinate is vacated unless another move writes correct content
    # there.  A BDT record without a matching frame places nothing, so a
    # coordinate claimed only by such an unmatched record must still be vacated
    # — otherwise the moved frame would stay active at both places forever.
    receiving = {(move["x"], move["y"]) for move in moves}
    vacated: list[tuple[ArtifactSeries, tuple[int, int]]] = []
    for move in moves:
        coordinate = (move["from_x"], move["from_y"])
        if coordinate not in receiving:
            vacated.append((move["source_series"], coordinate))
    if affected:
        blocking.extend(_work_conflicts(
            projections=projections, project=project, layer=layer, affected_coordinates=affected
        ))
    report["blocking_conflicts"] = blocking
    if blocking:
        if dry_run:
            return report
        raise ConflictError("Раскладка по BDT отклонена: " + "; ".join(blocking))
    if dry_run:
        return report

    # Every artifact write, series restore/create/vacate and the completion
    # event run inside ONE unit of work.  A single commit means a concurrent
    # reader of the active-version projection (the BDT engine's own
    # ``list_active_artifact_versions`` or an HTTP ``GET /frames``) never sees a
    # half-applied placement — a frame active at two coordinates, or a
    # coordinate holding neither the old nor the new content — and a failure
    # part-way rolls the whole relayout back so the placement stays
    # byte-identical instead of becoming permanently inconsistent.
    add_versions = AddArtifactVersionHandler(uow_factory, profiles, clock)
    create_series = CreateArtifactSeriesHandler(uow_factory, profiles, clock)
    archive_series = ArchiveArtifactSeriesHandler(uow_factory, profiles, clock)
    unarchive_series = UnarchiveArtifactSeriesHandler(uow_factory, profiles, clock)
    with uow_factory() as uow:
        authorized, _ = add_versions._load_project_and_authorize(
            uow,
            project_id=project.id,
            actor=principal,
            permission=Permission.IMPORT_ARTIFACT,
            gitlab_identity_verified=gitlab_identity_verified,
        )
        # Optimistic-concurrency gate before the first mutation: a stale
        # If-Match must leave the placement byte-identical and write no
        # completion event.  None of the operations below appends to the
        # layer-pipeline stream, so this revision stays valid for the completion
        # append at the end of the same transaction.
        revision = uow.event_store.current_revision(stream_id)
        if expected_stream_revision is not None and expected_stream_revision != revision:
            raise ConcurrencyError(
                f"Expected layer stream revision {expected_stream_revision}, found {revision}"
            )
        for series, (x, y) in sorted(set(restores), key=lambda item: (item[1][1], item[1][0])):
            current = uow.projections.get_artifact_series(series.id)
            if current is None or not current.archived:
                continue
            unarchive_series.record(uow, authorized, UnarchiveArtifactSeriesCommand(
                context=CommandContext(
                    actor=principal,
                    gitlab_identity_verified=gitlab_identity_verified,
                    idempotency_key=f"{idempotency_key}:{x}:{y}:unarchive",
                ),
                project_id=project.id,
                series_id=series.id,
                expected_series_revision=current.revision,
            ))
        for move in moves:
            x, y = move["x"], move["y"]
            source_version: ArtifactVersion = move["source_version"]
            per_key = f"{idempotency_key}:{x}:{y}"
            frame_id = str(deterministic_frame_id(project.id, x, y))
            series_id = ArtifactSeriesId(str(move["series_id"]))
            if uow.projections.get_artifact_series(series_id) is None:
                create_series.record(uow, authorized, CreateArtifactSeriesCommand(
                    context=CommandContext(
                        actor=principal,
                        gitlab_identity_verified=gitlab_identity_verified,
                        idempotency_key=f"{per_key}:series",
                    ),
                    project_id=project.id,
                    scope=ArtifactScope.FRAME_REPRESENTATION,
                    name=source_version.filename,
                    layer_id=layer.id,
                    representation_id=representation.id,
                    frame_id=frame_id,
                    series_id=series_id,
                    file_history="batch",
                    batch_key=idempotency_key,
                ))
            add_versions.record(
                uow,
                AddArtifactVersionCommand(
                    context=CommandContext(
                        actor=principal,
                        gitlab_identity_verified=gitlab_identity_verified,
                        idempotency_key=per_key,
                    ),
                    project_id=project.id,
                    series_id=series_id,
                    filename=source_version.filename,
                    media_type=source_version.media_type,
                    expected_series_revision=uow.event_store.current_revision(
                        f"artifact-series:{series_id}"
                    ),
                    input_version_ids=(source_version.id,),
                    tool_name="Раскладка кадров по BDT",
                    parameters={
                        "x": x,
                        "y": y,
                        "mapping": "bdt-relayout",
                        "source_frame_id": str(move["source_series"].frame_id or ""),
                    },
                    expected_sha256=source_version.sha256,
                    file_history="batch",
                    batch_key=idempotency_key,
                ),
                # The content already lives in an immutable blob: reference it
                # instead of streaming every frame through the blob store again.
                StoredContent(blob=source_version.blob, already_existed=True),
                project=authorized,
            )
        for series, (x, y) in sorted(vacated, key=lambda item: (item[1][1], item[1][0])):
            current = uow.projections.get_artifact_series(series.id)
            if current is None or current.archived:
                continue
            archive_series.record(uow, authorized, ArchiveArtifactSeriesCommand(
                context=CommandContext(
                    actor=principal,
                    gitlab_identity_verified=gitlab_identity_verified,
                    idempotency_key=f"{idempotency_key}:vacate:{x}:{y}",
                ),
                project_id=project.id,
                series_id=series.id,
                expected_series_revision=current.revision,
            ))

        event = EventEnvelope.create(
            stream_id=stream_id,
            project_id=project.id,
            revision=revision + 1,
            event_type=LAYOUT_EVENT_TYPE,
            payload=report,
            actor=ActorSnapshot.from_principal(principal),
            program=_LAYOUT_PROGRAM,
            recorded_at=clock.now(),
            idempotency_key=idempotency_key,
        )
        uow.event_store.append(stream_id, expected_revision=revision, events=(event,))
        uow.commit()
    return report


def _replay(events: Any, project: Project, idempotency_key: str, representation: Representation) -> dict[str, Any] | None:
    """Return the stored report of a completed application, if any."""
    prior = events.find_by_idempotency_key(project.id, idempotency_key)
    for event in reversed(tuple(prior)):
        if (
            event.event_type == LAYOUT_EVENT_TYPE
            and str(event.payload.get("representation_id")) == str(representation.id)
        ):
            report = dict(event.payload)
            # The event codec round-trips JSON arrays as tuples; reports always use lists.
            report["blocking_conflicts"] = [str(item) for item in report.get("blocking_conflicts") or ()]
            report["unmatched_bdt_records"] = [
                dict(record) for record in report.get("unmatched_bdt_records") or ()
            ]
            return report
    return None


__all__ = ["LAYOUT_EVENT_TYPE", "apply_bdt_layout"]
