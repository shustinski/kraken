"""Rebuild human-readable review archives from immutable versions and events."""

from __future__ import annotations

import hashlib
import csv
import io
import json
import re
from collections.abc import Iterable, Mapping
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from kraken_manager.domain.common import ArtifactVersionId, ReviewBatchId
from kraken_manager.domain.artifacts import ArtifactVersion
from kraken_core.safe_files import contained_path, make_contained_directories, open_regular_read
from kraken_manager.infrastructure.filesystem._codec import encode_model
from kraken_manager.infrastructure.workspace_files import _atomic_json
from kraken_server.vector_sets import synchronize_vector_layer, vector_frame_filename, vector_set_directory

if TYPE_CHECKING:
    from kraken_server.persistent_services import PostgresServerServices


def _safe_name(value: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value).strip(" .")[:100] or "Исполнитель"


def _csv_bytes(rows: Iterable[Iterable[object]]) -> bytes:
    stream = io.StringIO(newline="")
    csv.writer(stream, delimiter=";").writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def _write_decisions(root: Path, payload: bytes) -> None:
    """Extend the derived ledger only when its existing rows still match history."""
    destination = contained_path(root, ("Решения.csv",))
    if destination.exists():
        with open_regular_read(destination, root=root) as source:
            existing = source.read()
        if not payload.startswith(existing):
            raise ValueError(f"Review decision ledger differs from its recorded history: {destination}")
        if payload == existing:
            return
    temporary = None
    try:
        with NamedTemporaryFile(dir=root, prefix=".review-", delete=False) as target:
            temporary = Path(target.name)
            target.write(payload)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_snapshot(root: Path, relative: Path, chunks: Iterable[bytes], digest: str) -> None:
    make_contained_directories(root, relative.parts[:-1])
    destination = contained_path(root, relative.parts)
    if destination.exists():
        with open_regular_read(destination, root=root) as source:
            existing = hashlib.file_digest(source, "sha256").hexdigest()
        if existing != digest:
            raise ValueError(f"Review archive file differs from its recorded version: {destination}")
        return
    temporary = None
    try:
        with NamedTemporaryFile(dir=destination.parent, prefix=".review-", delete=False) as target:
            temporary = Path(target.name)
            actual = hashlib.sha256()
            for chunk in chunks:
                target.write(chunk)
                actual.update(chunk)
        if actual.hexdigest() != digest:
            raise ValueError(f"Review blob differs from its recorded hash: {destination}")
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def sync_review_archive(
    service: PostgresServerServices,
    project_id: str,
    batch_id: str,
    *,
    synchronize_layer: bool = True,
) -> dict[str, object]:
    """Materialize one batch idempotently, including historical unchanged returns."""
    batch = service.projections.get_review_batch(ReviewBatchId(batch_id))
    if batch is None or str(batch.project_id) != project_id:
        raise ValueError("Review batch was not found in the project")
    events = service.events.load_stream(f"review-batch:{batch.id}")
    if not any(event.event_type == "ReviewBatchIssued" for event in events):
        return {"batch_id": batch_id, "directory": None, "returns": 0}
    created = next(
        (
            event
            for event in service.events.load_stream(f"layer:{batch.layer_id}")
            if event.event_type == "ReviewBatchCreated" and str(event.payload.get("review_batch_id")) == batch_id
        ),
        None,
    )
    performer = None if service.performer_store is None else service.performer_store.get(batch.assignee_id)
    name = str(created.payload.get("assignee_name", "")) if created is not None else ""
    if not name:
        name = performer.name if performer is not None else str(batch.assignee_id)
    versions: dict[str, ArtifactVersion] = {}
    representations = set()
    for item in batch.items:
        version = service.projections.get_artifact_version(item.vector_version_id)
        if version is None:
            raise ValueError("Review archive base version is missing")
        series = service.projections.get_artifact_series(version.series_id)
        if series is None:
            raise ValueError("Review archive artifact series is missing")
        representations.add(str(series.representation_id))
        versions[str(item.frame_id)] = version
    if len(representations) != 1:
        raise ValueError("A review archive requires one CIF set per batch")
    representation_id = next(iter(representations))
    directory = vector_set_directory(service, project_id, str(batch.layer_id), representation_id)
    if directory is None:
        return {"batch_id": batch_id, "directory": None, "returns": 0}
    relative_root = ("Проверки", f"{batch.created_at:%Y-%m-%d %H-%M-%S} {batch.id} — {_safe_name(name)}")
    filenames: dict[str, str] = {}
    counts = Counter(version.filename.casefold() for version in versions.values())
    for frame_id, version in versions.items():
        filenames[frame_id] = vector_frame_filename(
            version.filename, str(version.series_id), counts[version.filename.casefold()] > 1
        )
    returns = [event for event in events if event.event_type == "ReviewReturnCommitted"]
    files = getattr(service, "workspace_files", None)
    lock = nullcontext() if files is None else files.registry.mutation_lock(project_id)
    with lock, service.uow_factory() as uow:
        originals_path = contained_path(directory, (".originals.json",))
        if originals_path.exists():
            with open_regular_read(originals_path, root=directory) as stream:
                original_names = json.load(stream)
            if not isinstance(original_names, dict):
                raise ValueError("Invalid original CIF index")
            for frame_id, version in versions.items():
                original = original_names.get(str(version.series_id))
                if original is not None:
                    filenames[frame_id] = str(original["filename"])
        index_path = contained_path(directory, (".reviews.json",))
        if index_path.exists():
            with open_regular_read(index_path, root=directory) as stream:
                index = json.load(stream)
            if not isinstance(index, dict):
                raise ValueError("Invalid review archive index")
        else:
            index = {}
        representation = service.projections.get_representation(representation_id)
        if representation is None:
            raise ValueError("Review CIF set was not found")
        if batch_id not in index:
            index[batch_id] = {"directory": relative_root[1], "performer": name, "set_name": representation.name}
            _atomic_json(index_path, index)
        entry = index[batch_id]
        name = str(entry["performer"])
        relative_root = ("Проверки", str(entry["directory"]))
        root = make_contained_directories(directory, relative_root)

        def snapshot(version: ArtifactVersion, folder: str, frame_id: str) -> None:
            if version.blob is None:
                raise ValueError("Review archive requires a managed artifact blob")
            relative = Path(folder) / filenames[frame_id]
            _write_snapshot(root, relative, uow.blobs.iter_bytes(version.blob), version.sha256)

        for frame_id, version in versions.items():
            snapshot(version, "Выдано", frame_id)
        issued = next(event for event in events if event.event_type == "ReviewBatchIssued")
        issue_metadata = json.dumps(
            {
                "review_batch_id": batch_id,
                "performer": name,
                "issued_at": issued.recorded_at.isoformat(),
                "issued_by": encode_model(issued.actor),
                "files": [
                    {
                        "frame_id": frame_id,
                        "filename": filenames[frame_id],
                        "version_id": str(version.id),
                        "sha256": version.sha256,
                    }
                    for frame_id, version in versions.items()
                ],
            },
            ensure_ascii=False,
            indent=2,
        ).encode("utf-8")
        _write_snapshot(
            root, Path("Выдано") / "выдача.json", (issue_metadata,), hashlib.sha256(issue_metadata).hexdigest()
        )
        issue_csv = _csv_bytes(
            [
                ("Файл", "Исходная версия", "Набор CIF", "SHA-256", "Исполнитель"),
                *(
                    (filenames[frame_id], str(version.id), str(entry["set_name"]), version.sha256, name)
                    for frame_id, version in versions.items()
                ),
            ]
        )
        _write_snapshot(root, Path("Выдано.csv"), (issue_csv,), hashlib.sha256(issue_csv).hexdigest())
        for number, event in enumerate(returns, 1):
            candidates = {
                str(item["relative_path"]).casefold(): str(item["version_id"])
                for item in event.payload.get("candidate_files", ())
                if isinstance(item, Mapping)
            }
            for comparison in event.payload.get("comparisons", ()):
                if not isinstance(comparison, Mapping) or comparison.get("status") not in {
                    "unchanged",
                    "changed",
                    "stale_base_conflict",
                }:
                    continue
                frame_id = str(comparison["frame_id"])
                base = versions[frame_id]
                identifier = candidates.get(str(comparison["relative_path"]).casefold())
                version = (
                    base
                    if identifier is None
                    else service.projections.get_artifact_version(ArtifactVersionId(identifier))
                )
                if version is None or version.sha256 != comparison.get("returned_sha256"):
                    raise ValueError("Returned review version cannot be reconstructed exactly")
                snapshot(version, f"Возврат {number:02d}", frame_id)
            metadata = json.dumps(
                {
                    "review_batch_id": batch_id,
                    "performer": name,
                    "returned_at": event.recorded_at.isoformat(),
                    "revision": event.revision,
                    "comparisons": encode_model(event.payload.get("comparisons", ())),
                },
                ensure_ascii=False,
                indent=2,
            ).encode("utf-8")
            _write_snapshot(
                root, Path(f"Возврат {number:02d}") / "возврат.json", (metadata,), hashlib.sha256(metadata).hexdigest()
            )
        decision_labels = {
            "ReviewBatchAccepted": "Принято",
            "ReviewChangesRequested": "На доработку",
            "ReviewBatchCancelled": "Отменено",
        }
        decision_rows: list[tuple[object, ...]] = [("Дата", "Кто принял решение", "Возврат", "Решение", "Комментарий")]
        return_number = 0
        for event in events:
            if event.event_type == "ReviewReturnCommitted":
                return_number += 1
                if event.payload.get("state") == "completed":
                    decision_rows.append(
                        (
                            event.recorded_at.isoformat(),
                            event.actor.display_name,
                            f"Возврат {return_number:02d}",
                            "Завершено при возврате без изменений",
                            "Историческое автоматическое завершение",
                        )
                    )
            if event.event_type in decision_labels:
                decision_rows.append(
                    (
                        event.recorded_at.isoformat(),
                        event.actor.display_name,
                        f"Возврат {return_number:02d}" if return_number else "",
                        decision_labels[event.event_type],
                        event.payload.get("reason", ""),
                    )
                )
        if len(decision_rows) > 1:
            _write_decisions(root, _csv_bytes(decision_rows))
    if synchronize_layer:
        synchronize_vector_layer(service, project_id, str(batch.layer_id))
    return {"batch_id": batch_id, "directory": str(root), "returns": len(returns)}
