"""Readable CIF sets rebuilt from authoritative artifact versions and review events."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import shutil
from collections import Counter
from collections.abc import Callable, Iterator
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse
from uuid import uuid4

from kraken_core.safe_files import (
    contained_path,
    ensure_regular_directory,
    make_contained_directories,
    open_regular_read,
)
from kraken_manager.domain.artifacts import ArtifactVersion
from kraken_manager.domain.project import Representation, RepresentationKind, StructureState, primary_cif
from kraken_manager.infrastructure.workspace_files import _atomic_json
from kraken_manager.workspace import WorkspaceValidationError, validate_workspace_name

if TYPE_CHECKING:
    from kraken_manager.application.dto import ReviewPackagePlan
    from kraken_manager.domain.workflows import ReviewBatch
    from kraken_server.persistent_services import PostgresServerServices


def _label(value: str) -> str:
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value).strip().rstrip(".")
    return validate_workspace_name(value, field_name="Название набора CIF")


def vector_frame_filename(filename: str, series_id: str, duplicate: bool = False) -> str:
    """Keep imported names, disambiguating every member of a duplicate group."""
    name = validate_workspace_name(filename, field_name="Имя CIF")
    return f"{Path(name).stem} — {series_id[:8]}{Path(name).suffix}" if duplicate else name


def _layer_directory(service: PostgresServerServices, project_id: str, layer_id: str) -> Path | None:
    files = getattr(service, "workspace_files", None)
    binding = None if files is None else files.registry.get_project(project_id)
    if binding is None:
        return None
    layer = service.projections.get_layer(layer_id)
    if layer is None or str(layer.project_id) != project_id:
        raise WorkspaceValidationError("Слой не принадлежит проекту")
    name = validate_workspace_name(layer.name, field_name="Название слоя")
    return make_contained_directories(binding.derived_project_dir, ("vectors", name))


def _json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open_regular_read(path, root=path.parent) as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise WorkspaceValidationError(f"Invalid CIF workspace metadata: {path}")
    return value


def _set_directory(
    service: PostgresServerServices, parent: Path, project_id: str, layer_id: str, representation_id: str
) -> Path:
    representation = service.projections.get_representation(representation_id)
    if (
        representation is None
        or str(representation.project_id) != project_id
        or str(representation.layer_id) != layer_id
        or representation.kind is not RepresentationKind.VECTOR
    ):
        raise WorkspaceValidationError("Набор CIF не принадлежит слою")
    index_path = contained_path(parent, (".cif-sets.json",))
    index = _json(index_path)
    sets = make_contained_directories(parent, ("Наборы CIF",))
    label = index.get(representation_id)
    if label is None:
        base = _label(representation.name)
        label = base
        suffix = 2
        existing = {str(item).casefold() for item in index.values()}
        while label.casefold() in existing or contained_path(sets, (label,)).exists():
            label = f"{base} ({suffix})"
            suffix += 1
        index[representation_id] = label
        _atomic_json(index_path, index)
    return make_contained_directories(sets, (str(label),))


def vector_set_directory(
    service: PostgresServerServices, project_id: str, layer_id: str, representation_id: str
) -> Path | None:
    """Resolve one stable set directory; names may collide or later be renamed."""
    files = getattr(service, "workspace_files", None)
    if files is None:
        return None
    with files.registry.mutation_lock(project_id):
        parent = _layer_directory(service, project_id, layer_id)
        return None if parent is None else _set_directory(service, parent, project_id, layer_id, representation_id)


def _content(service: PostgresServerServices, version: ArtifactVersion) -> Iterator[bytes]:
    if version.blob is not None:
        yield from service.uow_factory.blobs.iter_bytes(version.blob)
        return
    uri = version.external.uri
    parsed = urlparse(uri)
    if parsed.scheme == "file":
        raw = str(Path.from_uri(uri))
    elif parsed.scheme and len(parsed.scheme) != 1:
        raise WorkspaceValidationError("Only local external CIF files can be materialized")
    else:
        raw = uri
    path = Path(service.resolve_storage_path(raw)).absolute()
    series = service.projections.get_artifact_series(version.series_id)
    files = service.workspace_files
    binding = files.registry.get_project(str(series.project_id))
    layer = files.registry.get_layer(str(series.project_id), str(series.layer_id))
    roots = [getattr(service, "source_root", None), getattr(service, "derived_root", None)]
    if binding is not None:
        roots.extend((binding.source_project_dir, binding.derived_project_dir))
    if layer is not None:
        roots.extend((layer.image_directory, layer.import_root))
    trusted_root = None
    for value in roots:
        if value:
            root = Path(service.resolve_storage_path(value)).absolute()
            if path.is_relative_to(root):
                trusted_root = ensure_regular_directory(root)
                path = contained_path(trusted_root, path.relative_to(root).parts)
                break
    if trusted_root is None:
        raise WorkspaceValidationError("External CIF is outside trusted workspace roots")
    with open_regular_read(path, root=trusted_root) as stream:
        yield from iter(lambda: stream.read(1024 * 1024), b"")


def _write_version(service: PostgresServerServices, version: ArtifactVersion, target: Path) -> None:
    digest = hashlib.sha256()
    size = 0
    temporary = contained_path(target.parent, (f".cif-{uuid4().hex}",))
    try:
        with temporary.open("xb") as stream:
            for chunk in _content(service, version):
                digest.update(chunk)
                size += len(chunk)
                stream.write(chunk)
        if digest.hexdigest() != version.sha256 or size != version.size_bytes:
            raise WorkspaceValidationError(f"CIF SHA-256/size mismatch: {version.filename}")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _original(service: PostgresServerServices, version: ArtifactVersion) -> ArtifactVersion:
    seen = {version.id}
    while version.parent_version_id is not None:
        parent = service.projections.get_artifact_version(version.parent_version_id)
        if parent is None or parent.series_id != version.series_id or parent.id in seen:
            raise WorkspaceValidationError("CIF version history is missing or cyclic")
        seen.add(parent.id)
        version = parent
    return version


def _review_statuses(
    service: PostgresServerServices, project_id: str, layer_id: str
) -> tuple[dict[str, str], dict[str, str]]:
    statuses: dict[str, str] = {}
    ongoing: dict[str, str] = {}
    labels = {
        "issued": "На проверке",
        "partially_returned": "Возвращён частично",
        "awaiting_acceptance": "Ожидает принятия",
        "changes_requested": "Требует исправлений",
    }
    for batch in service.projections.list_review_batches(project_id, layer_id=layer_id):
        for item in batch.items:
            if batch.state.value in labels:
                ongoing[str(item.vector_version_id)] = labels[batch.state.value]
        for event in service.events.load_stream(
            f"review-batch:{batch.id}", event_types=("ReviewReturnCommitted", "ReviewBatchAccepted")
        ):
            if event.event_type == "ReviewBatchAccepted":
                for identifier in event.payload.get("candidate_version_ids", ()):
                    statuses[str(identifier)] = "Проверен"
                for identifier in event.payload.get("confirmed_version_ids", ()):
                    statuses[str(identifier)] = "Проверен"
            elif event.event_type == "ReviewReturnCommitted":
                # Historical returns stored only comparisons. Unchanged bytes
                # confirm exactly the issued version, never a newer replacement.
                if batch.state.value == "completed":
                    for item in event.payload.get("comparisons", ()):
                        if item.get("status") == "unchanged" and item.get("expected_version_id"):
                            statuses[str(item["expected_version_id"])] = "Проверен"
    return statuses, ongoing


def _preserve_current(current: Path, manifest_path: Path) -> bool:
    """Do not discard unregistered files or local edits during publication."""
    if not current.exists():
        return False
    previous = _json(manifest_path)
    for path in current.iterdir():
        expected = previous.get(path.name)
        if expected is None or not path.is_file() or path.is_symlink():
            return True
        stat = path.stat()
        if expected.get("file_stat") != [stat.st_size, stat.st_mtime_ns]:
            with open_regular_read(path, root=current) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
                    return True
    return False


def _materialize_set(
    service: PostgresServerServices,
    parent: Path,
    project_id: str,
    layer_id: str,
    representation: Representation,
) -> list[tuple[str, ArtifactVersion]]:
    """Preserve every version in one set; return its non-archived active files.

    The caller holds the workspace registry lock.
    """
    current_versions: list[tuple[str, ArtifactVersion]] = []
    directory = _set_directory(service, parent, project_id, layer_id, str(representation.id))
    originals = make_contained_directories(directory, ("Исходные",))
    manifest_path = contained_path(directory, (".originals.json",))
    manifest = _json(manifest_path)
    series = service.projections.list_artifact_series(
        project_id,
        layer_id=layer_id,
        representation_id=representation.id,
        scopes=("frame_representation",),
        include_archived=True,
    )
    active = service.projections.list_active_artifact_versions(item.id for item in series)
    histories = service.projections.list_artifact_versions_for_series(item.id for item in series)
    filenames = {
        str(item.id): manifest.get(str(item.id), {}).get("filename", active[str(item.id)].filename)
        for item in series
        if str(item.id) in active
    }
    duplicates = Counter(name.casefold() for name in filenames.values())
    names: set[str] = set()
    for item in series:
        version = active.get(str(item.id))
        if version is None:
            continue
        key = str(item.id)
        entry = manifest.get(key)
        if entry is None:
            history_versions = histories.get(key, ())
            original = (
                min(history_versions, key=lambda value: (value.created_at, str(value.id)))
                if history_versions
                else _original(service, version)
            )
            name = vector_frame_filename(original.filename, key, duplicates[original.filename.casefold()] > 1)
            entry = {"version_id": str(original.id), "filename": name, "sha256": original.sha256}
        name = validate_workspace_name(entry["filename"], field_name="Имя CIF")
        if name.casefold() in names:
            raise WorkspaceValidationError(f"Duplicate CIF filename: {name}")
        names.add(name.casefold())
        target = contained_path(originals, (name,))
        if target.exists():
            stat = target.stat()
            if entry.get("file_stat") != [stat.st_size, stat.st_mtime_ns]:
                with open_regular_read(target, root=originals) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                        raise WorkspaceValidationError(f"Original CIF was changed: {name}")
        else:
            original = next((value for value in histories.get(key, ()) if str(value.id) == entry["version_id"]), None)
            if original is None:
                raise WorkspaceValidationError("Original CIF version was not found")
            _write_version(service, original, target)
        stat = target.stat()
        entry["file_stat"] = [stat.st_size, stat.st_mtime_ns]
        history = entry.setdefault("history", {})
        for older in histories.get(key, ()):
            if str(older.id) == entry["version_id"]:
                continue
            archive = make_contained_directories(directory, ("Версии",))
            archived_name = f"{Path(name).stem} — {older.id}{Path(name).suffix}"
            target_version = contained_path(archive, (archived_name,))
            if target_version.exists():
                stat = target_version.stat()
                recorded = history.get(str(older.id))
                if not isinstance(recorded, dict) or recorded.get("file_stat") != [
                    stat.st_size,
                    stat.st_mtime_ns,
                ]:
                    with open_regular_read(target_version, root=archive) as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != older.sha256:
                            raise WorkspaceValidationError(f"Historical CIF was changed: {archived_name}")
            else:
                _write_version(service, older, target_version)
            stat = target_version.stat()
            history[str(older.id)] = {"filename": archived_name, "file_stat": [stat.st_size, stat.st_mtime_ns]}
        manifest[key] = entry
        if not item.archived:
            current_versions.append((name, version))
    _atomic_json(manifest_path, manifest)
    return current_versions


def _publish_current(
    service: PostgresServerServices,
    parent: Path,
    selected_name: str,
    current_versions: list[tuple[str, ArtifactVersion]],
    statuses: dict[str, str],
    ongoing: dict[str, str],
) -> str | None:
    """Replace the current generation and CSV, retaining local edits and rollback data.

    All source versions are committed; the caller holds the registry lock.
    """
    stage = make_contained_directories(parent, (f".current-{uuid4().hex}",))
    current = contained_path(parent, ("Текущий",))
    backup = contained_path(parent, (f".previous-{uuid4().hex}",))
    current_manifest = contained_path(parent, (".current-files.json",))
    keep_previous = _preserve_current(current, current_manifest)
    previous_files = _json(current_manifest)
    if keep_previous:
        backup = contained_path(
            parent,
            ("Сохранённый текущий — " + datetime.now().strftime("%Y-%m-%d %H-%M-%S") + f" — {uuid4().hex[:6]}",),
        )
    csv_path = contained_path(parent, ("Состояние слоя.csv",))
    csv_stage = contained_path(parent, (f".state-{uuid4().hex}.csv",))
    published = False
    try:
        text = io.StringIO(newline="")
        writer = csv.writer(text, delimiter=";")
        writer.writerow(
            ("Кадр", "Набор CIF", "Версия", "Источник версии", "Статус проверки", "Текущая проверка", "SHA-256")
        )
        next_manifest = {}
        for name, version in sorted(current_versions):
            target = contained_path(stage, (name,))
            previous = previous_files.get(name)
            existing = contained_path(current, (name,)) if current.exists() else None
            reuse = False
            if not keep_previous and existing is not None and existing.is_file() and previous:
                stat = existing.stat()
                reuse = previous.get("sha256") == version.sha256 and previous.get("file_stat") == [
                    stat.st_size,
                    stat.st_mtime_ns,
                ]
            if reuse:
                # Both links belong to this replaceable current generation,
                # never to an immutable archive or a preserved manual copy.
                try:
                    os.link(existing, target)
                except OSError:
                    shutil.copyfile(existing, target)
            else:
                _write_version(service, version, target)
            status = statuses.get(str(version.id), "Не проверен")
            origin = (
                "Исходный CIF"
                if version.parent_version_id is None
                else "Принятая проверка"
                if status == "Проверен"
                else version.tool_name or "Версия CIF"
            )
            writer.writerow(
                (
                    name,
                    selected_name,
                    str(version.id),
                    origin,
                    status,
                    ongoing.get(str(version.id), ""),
                    version.sha256,
                )
            )
            stat = (stage / name).stat()
            next_manifest[name] = {"sha256": version.sha256, "file_stat": [stat.st_size, stat.st_mtime_ns]}
        csv_stage.write_text(text.getvalue(), encoding="utf-8-sig", newline="")
        if current.exists():
            os.rename(current, backup)
        try:
            os.rename(stage, current)
            os.replace(csv_stage, csv_path)
            published = True
        except BaseException:
            if current.exists():
                shutil.rmtree(current)
            if backup.exists():
                os.rename(backup, current)
            raise
    finally:
        if stage.exists():
            shutil.rmtree(stage)
        if published and not keep_previous and backup.exists():
            shutil.rmtree(backup)
        csv_stage.unlink(missing_ok=True)
    _atomic_json(current_manifest, next_manifest)
    return str(backup) if keep_previous else None


def synchronize_vector_layer(
    service: PostgresServerServices,
    project_id: str,
    layer_id: str,
    *,
    representation_id: str | None = None,
    include_all_sets: bool = False,
) -> dict[str, object]:
    """Backfill selected/changed sets and publish the selected set's current versions.

    The registry lock serializes workspace writers. Failed reads or digest checks
    leave the previous current directory and CSV intact; retry repairs a failed
    post-commit materialization from the same authoritative database state.
    """
    files = getattr(service, "workspace_files", None)
    if files is None:
        return {"materialized": False, "reason": "Project workspace is not configured"}
    with files.registry.mutation_lock(project_id):
        parent = _layer_directory(service, project_id, layer_id)
        if parent is None:
            return {"materialized": False, "reason": "Project workspace is not registered"}
        representations = service.projections.list_representations(
            layer_id, kind=RepresentationKind.VECTOR, include_archived=True
        )
        selected = primary_cif(item for item in representations if item.state is not StructureState.ARCHIVED)
        statuses, ongoing = _review_statuses(service, project_id, layer_id)
        current_versions: list[tuple[str, ArtifactVersion]] = []
        sets_count = 0
        for representation in representations:
            if not include_all_sets and representation != selected and str(representation.id) != representation_id:
                continue
            versions = _materialize_set(service, parent, project_id, layer_id, representation)
            if selected is not None and representation.id == selected.id:
                current_versions = versions
            sets_count += 1

        preserved = _publish_current(
            service, parent, "" if selected is None else selected.name, current_versions, statuses, ongoing
        )
        return {
            "materialized": True,
            "directory": str(parent),
            "sets": sets_count,
            "current_files": len(current_versions),
            "active_representation_id": None if selected is None else str(selected.id),
            "preserved_current": preserved,
        }


def synchronize_vector_series(service: PostgresServerServices, project_id: str, series_id: str) -> None:
    """Refresh the readable workspace after a single public artifact mutation."""
    if getattr(service, "workspace_files", None) is None:
        return
    series = service.projections.get_artifact_series(series_id)
    if series is None or series.representation_id is None or series.layer_id is None:
        return
    representation = service.projections.get_representation(series.representation_id)
    if representation is not None and representation.kind is RepresentationKind.VECTOR:
        synchronize_vector_layer(service, project_id, str(series.layer_id), representation_id=str(representation.id))


def _verified_current_chunks(path: Path, root: Path, digest: str, size_bytes: int) -> Iterator[bytes]:
    checksum = hashlib.sha256()
    size = 0
    with open_regular_read(path, root=root) as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
            size += len(chunk)
            yield chunk
    if checksum.hexdigest() != digest or size != size_bytes:
        raise WorkspaceValidationError(f"Current CIF changed while exporting: {path.name}")


def current_review_readers(
    service: PostgresServerServices,
    batch: ReviewBatch,
    plan: ReviewPackagePlan,
    readers: dict[str, Callable[[], Iterator[bytes]]],
) -> dict[str, Callable[[], Iterator[bytes]]]:
    """Read a first issue from verified current files; image readers stay unchanged."""
    files = getattr(service, "workspace_files", None)
    if files is None or files.registry.get_project(str(batch.project_id)) is None:
        return readers
    with files.registry.mutation_lock(str(batch.project_id)):
        parent = _layer_directory(service, str(batch.project_id), str(batch.layer_id))
        if parent is None:
            raise WorkspaceValidationError("Project workspace disappeared before review export")
        selected = primary_cif(service.projections.list_representations(batch.layer_id, kind=RepresentationKind.VECTOR))
        if selected is None:
            raise WorkspaceValidationError("No current CIF set is selected")
        series = service.projections.list_artifact_series(
            batch.project_id, layer_id=batch.layer_id, representation_id=selected.id, scopes=("frame_representation",)
        )
        active = service.projections.list_active_artifact_versions(item.id for item in series)
        versions = {str(version.id): version for version in active.values()}
        directory = _set_directory(service, parent, str(batch.project_id), str(batch.layer_id), str(selected.id))
        originals = _json(contained_path(directory, (".originals.json",)))
        current = contained_path(parent, ("Текущий",))
        result = dict(readers)
        for item in plan.manifest.files:
            if item.role != "vector":
                continue
            version = versions.get(str(item.artifact_version_id))
            if version is None or version.sha256 != item.sha256:
                raise WorkspaceValidationError("The review version is no longer current")
            original = originals.get(str(version.series_id))
            if original is None:
                raise WorkspaceValidationError("Current CIF has not been materialized")
            path = contained_path(current, (str(original["filename"]),))
            result[item.relative_path] = partial(
                _verified_current_chunks, path, current, item.sha256, version.size_bytes
            )
        return result
