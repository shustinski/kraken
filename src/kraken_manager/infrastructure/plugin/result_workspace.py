"""Publish approved plugin outputs as verified, directly usable workspace files."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path
from uuid import uuid4

from kraken_core.plugin_protocol import safe_relative_path
from kraken_core.safe_files import contained_path, make_contained_directories, open_regular_read
from kraken_manager.application.ports import PluginResultContentReader
from kraken_manager.domain.workflows import PluginFrameOutcome, PluginFrameResultV1, PluginJob, PluginResultManifestV1
from kraken_manager.infrastructure.filesystem._codec import encode_model
from kraken_manager.infrastructure.plugin.vector_workspace import materialize_vector_result, remove_vector_result
from kraken_manager.infrastructure.review.package import ReviewPackageLimits, _walk_regular_files, _zip_members
from kraken_manager.infrastructure.workspace_files import WorkspaceFileService, _atomic_json
from kraken_manager.workspace import WorkspaceValidationError, validate_workspace_name

_LAYOUT = {
    "frames.dataset.prepare.v1": ("dataset", "Выборка", frozenset({"dataset"})),
    "dataset.model.train.v1": ("result", "Модель", frozenset({"model"})),
    "frames.binary-segment.v1": ("result", "Распознавание", frozenset({"binary-image", "binary", "confidence"})),
    "frames.binary-segment.v2": ("result", "Распознавание", frozenset({"binary-image", "binary", "confidence"})),
}
MATERIALIZED_RESULT_CAPABILITIES = frozenset({"frames.vectorize.v1", *_LAYOUT})
_RECEIPT = ".kraken-result.json"
_PUBLICATIONS = "Публикации"
_PUBLICATION_INDEX = ".kraken-publications.json"
_RESERVED = frozenset(name.casefold() for name in (_RECEIPT, _PUBLICATIONS, _PUBLICATION_INDEX))


def _outputs(manifest: PluginResultManifestV1, roles: frozenset[str]) -> dict[str, PluginFrameResultV1]:
    outputs = {}
    seen = set(_RESERVED)
    for item in manifest.results:
        if item.outcome is not PluginFrameOutcome.SUCCEEDED:
            continue
        if item.role not in roles or item.relative_path is None or item.sha256 is None:
            raise WorkspaceValidationError("Unexpected file role in the published plugin result")
        relative = safe_relative_path(item.relative_path)
        name = validate_workspace_name(Path(relative).name, field_name="Имя результата")
        if name.casefold() in seen:
            raise WorkspaceValidationError(f"Published output filenames collide: {name}")
        seen.add(name.casefold())
        outputs[name] = item
    return outputs


def _provenance(job: PluginJob, manifest: PluginResultManifestV1, outputs: dict[str, PluginFrameResultV1]) -> dict:
    return {
        "schema_version": 1,
        "job_id": str(job.id),
        "operation": job.capability,
        "target_representation_id": str(job.target_representation_id),
        "plugin_name": manifest.plugin_name,
        "plugin_version": manifest.plugin_version,
        "parameters_applied": encode_model(manifest.parameters_applied),
        "outputs": {
            name: {
                "relative_path": item.relative_path,
                "sha256": item.sha256,
                "role": item.role,
                "media_type": item.media_type,
                "frame_id": str(item.frame_id),
                "output_id": str(item.output_id),
            }
            for name, item in outputs.items()
        },
    }


def _copy_outputs(
    root: Path,
    outputs: dict[str, PluginFrameResultV1],
    manifest: PluginResultManifestV1,
    reader: PluginResultContentReader,
) -> None:
    for name, item in outputs.items():
        digest = hashlib.sha256()
        with contained_path(root, (name,)).open("xb") as stream:
            for chunk in reader.iter_output(manifest, item.relative_path):
                digest.update(chunk)
                stream.write(chunk)
        if digest.hexdigest() != item.sha256:
            raise WorkspaceValidationError(f"Published output has a bad SHA-256: {name}")


def _expanded_files(
    root: Path, outputs: dict[str, PluginFrameResultV1], limits: ReviewPackageLimits, *, extract: bool
) -> dict[str, str]:
    """Derive expanded hashes from verified upstream ZIP bytes, never from a receipt."""
    expected = {name: item.sha256 for name, item in outputs.items()}
    occupied = {name.casefold() for name in expected} | _RESERVED
    directories: set[str] = set()
    total = 0
    entries = 0
    for name, item in outputs.items():
        if item.media_type != "application/zip" and Path(name).suffix.casefold() != ".zip":
            continue
        with open_regular_read(contained_path(root, (name,)), root=root) as stream, zipfile.ZipFile(stream) as archive:
            members = _zip_members(archive, limits)
            entries += len(members)
            if entries > limits.max_entries:
                raise WorkspaceValidationError("Published archives contain too many entries")
            for info, relative, directory in members:
                parts = tuple(relative.split("/"))
                folded = relative.casefold()
                parents = {"/".join(parts[:index]).casefold() for index in range(1, len(parts))}
                if folded in occupied or parents & occupied or (not directory and folded in directories):
                    raise WorkspaceValidationError(f"Archive path collides with another output: {relative}")
                directories.update(parents)
                if directory:
                    directories.add(folded)
                    if extract:
                        make_contained_directories(root, parts)
                    continue
                occupied.add(folded)
                target = contained_path(root, parts)
                if extract:
                    make_contained_directories(root, parts[:-1])
                digest = hashlib.sha256()
                size = 0
                # The destination is absent in a private publication stage; on
                # retry only the immutable source archive is read here.
                with archive.open(info) as source:
                    destination = target.open("xb") if extract else None
                    try:
                        while chunk := source.read(1024 * 1024):
                            total += len(chunk)
                            size += len(chunk)
                            if size > min(limits.max_file_bytes, info.file_size) or total > limits.max_total_bytes:
                                raise WorkspaceValidationError("Expanded plugin output exceeds the size limit")
                            digest.update(chunk)
                            if destination is not None:
                                destination.write(chunk)
                    finally:
                        if destination is not None:
                            destination.close()
                if size != info.file_size:
                    raise WorkspaceValidationError(f"Archive member size mismatch: {relative}")
                expected[relative] = digest.hexdigest()
    return expected


def _read_metadata(path: Path, limits: ReviewPackageLimits) -> dict:
    with open_regular_read(path, root=path.parent) as stream:
        raw = stream.read(limits.max_manifest_bytes + 1)
    if len(raw) > limits.max_manifest_bytes:
        raise WorkspaceValidationError("Plugin result metadata exceeds the size limit")
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise WorkspaceValidationError("Invalid plugin result metadata")
    return result


def _snapshot_files(root: Path, limits: ReviewPackageLimits) -> dict[str, Path]:
    """Inspect approved native files without imposing ZIP limits on model/PNG bytes."""
    actual = {}
    index = contained_path(root, (_PUBLICATION_INDEX,))
    if index.exists():
        _read_metadata(index, limits)
    for entry in root.iterdir():
        path = contained_path(root, (entry.name,))
        if index.exists() and entry.name in {_PUBLICATION_INDEX, _PUBLICATIONS}:
            continue
        if path.is_dir():
            for relative, member in _walk_regular_files(path, limits):
                actual[f"{entry.name}/{relative}"] = member
        else:
            actual[entry.name] = path
    return actual


def _verify_existing(
    root: Path, provenance: dict, outputs: dict[str, PluginFrameResultV1], limits: ReviewPackageLimits
) -> None:
    receipt = _read_metadata(contained_path(root, (_RECEIPT,)), limits)
    if not isinstance(receipt, dict) or {key: value for key, value in receipt.items() if key != "files"} != provenance:
        raise WorkspaceValidationError("The existing result belongs to different outputs")
    # Authenticate archives before using their members as the expected snapshot.
    for name, item in outputs.items():
        with open_regular_read(contained_path(root, (name,)), root=root) as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != item.sha256:
                raise WorkspaceValidationError(f"Published output was changed: {name}")
    expected = _expanded_files(root, outputs, limits, extract=False)
    actual = _snapshot_files(root, limits)
    if set(actual) != set(expected) | {_RECEIPT}:
        raise WorkspaceValidationError("The existing result folder has different files")
    for relative, digest in expected.items():
        if relative in outputs:
            continue  # Already authenticated above; large native models need one pass.
        with open_regular_read(actual[relative], root=root) as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise WorkspaceValidationError(f"Published output was changed: {relative}")
    if receipt.get("files") != expected:
        raise WorkspaceValidationError("The result integrity receipt was changed")


def _publication_directory(base: Path, provenance: dict, limits: ReviewPackageLimits) -> Path:
    """Keep successive committed partial/full publications immutable within one job."""
    if not base.exists():
        return base
    first = _read_metadata(contained_path(base, (_RECEIPT,)), limits)
    first_provenance = {key: value for key, value in first.items() if key != "files"}
    if first_provenance == provenance:
        return base
    for key in ("job_id", "operation", "target_representation_id"):
        if first.get(key) != provenance[key]:
            raise WorkspaceValidationError("The existing result belongs to a different job")
    index_path = contained_path(base, (_PUBLICATION_INDEX,))
    index = _read_metadata(index_path, limits) if index_path.exists() else {}
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    publications = make_contained_directories(base, (_PUBLICATIONS,))
    label = index.get(fingerprint)
    if label is None:
        number = 2
        while (label := f"Публикация {number}") in index.values() or contained_path(publications, (label,)).exists():
            number += 1
        index[fingerprint] = label
        _atomic_json(index_path, index)
    return contained_path(publications, (validate_workspace_name(label, field_name="Публикация"),))


def _dataset_pairs(root: Path) -> None:
    images = contained_path(root, ("images",))
    labels = contained_path(root, ("cif",))
    pairs = (
        [(path, labels / f"{path.stem}.cif") for path in images.iterdir() if path.is_file()] if images.is_dir() else []
    )
    if not pairs or any(not label.is_file() for _image, label in pairs):
        raise WorkspaceValidationError("Dataset must contain images and matching CIF labels")


def materialize_plugin_result(
    workspace_files: WorkspaceFileService | None,
    *,
    job: PluginJob,
    layer_name: str,
    manifest: PluginResultManifestV1,
    reader: PluginResultContentReader,
    limits: ReviewPackageLimits | None = None,
) -> Path | None:
    """Materialize only after the caller has committed/approved domain outputs."""
    if job.capability == "frames.vectorize.v1":
        return materialize_vector_result(
            workspace_files, job=job, layer_name=layer_name, manifest=manifest, reader=reader
        )
    layout = _LAYOUT.get(job.capability)
    if workspace_files is None or layout is None:
        return None
    if str(manifest.job_id) != str(job.id):
        raise WorkspaceValidationError("Plugin result belongs to another job")
    limits = limits or ReviewPackageLimits()
    category, label, roles = layout
    outputs = _outputs(manifest, roles)
    if not outputs:
        return None
    provenance = _provenance(job, manifest, outputs)
    with workspace_files.registry.mutation_lock(str(job.project_id)):
        binding = workspace_files.registry.get_project(str(job.project_id))
        if binding is None or workspace_files.registry.plugin_result_removed(str(job.project_id), str(job.id)):
            return None
        layer = workspace_files.registry.get_layer(str(job.project_id), str(job.layer_id))
        current_layer_name = layer_name if layer is None else layer.layer_name
        parent = make_contained_directories(
            binding.derived_project_dir,
            (category, validate_workspace_name(current_layer_name, field_name="Название слоя")),
        )
        directories = workspace_files.registry.plugin_result_directories(str(job.project_id))
        saved = directories.get(str(job.id))
        if saved is not None:
            parts = Path(saved).parts
            if len(parts) != 3 or parts[0] != category:
                raise WorkspaceValidationError("The registered plugin result has an incompatible path")
            destination = contained_path(binding.derived_project_dir, parts)
        else:
            base = label + " — " + job.created_at.astimezone().strftime("%d.%m.%Y %H-%M-%S")
            destination = contained_path(parent, (base,))
            number = 2
            registered = {value.casefold() for value in directories.values()}
            while (
                destination.exists()
                or str(destination.relative_to(binding.derived_project_dir)).casefold() in registered
            ):
                destination = contained_path(parent, (f"{base} ({number})",))
                number += 1
            workspace_files.registry.save_plugin_result_directory(
                str(job.project_id), str(job.id), str(destination.relative_to(binding.derived_project_dir))
            )
        destination = _publication_directory(destination, provenance, limits)
        if destination.exists():
            _verify_existing(destination, provenance, outputs, limits)
            return destination
        stage = make_contained_directories(destination.parent, (f".result-{uuid4().hex}",))
        try:
            _copy_outputs(stage, outputs, manifest, reader)
            expected = _expanded_files(stage, outputs, limits, extract=True)
            if category == "dataset":
                _dataset_pairs(stage)
            receipt = json.dumps({**provenance, "files": expected}, ensure_ascii=False, indent=2).encode("utf-8")
            if len(receipt) > limits.max_manifest_bytes:
                raise WorkspaceValidationError("Plugin result metadata exceeds the size limit")
            contained_path(stage, (_RECEIPT,)).write_bytes(receipt)
            os.rename(stage, destination)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
        return destination


def remove_plugin_result(workspace_files: WorkspaceFileService | None, *, project_id: str, job_id: str) -> None:
    """Delete one registered result and prevent a delayed retry from recreating it."""
    if workspace_files is None:
        return
    saved = workspace_files.registry.plugin_result_directories(project_id).get(job_id)
    if saved is not None and Path(saved).parts and Path(saved).parts[0] == "vector":
        remove_vector_result(workspace_files, project_id=project_id, job_id=job_id)
        return
    with workspace_files.registry.mutation_lock(project_id):
        binding = workspace_files.registry.get_project(project_id)
        if binding is None:
            return
        directories = workspace_files.registry.plugin_result_directories(project_id)
        saved = directories.get(job_id)
        destination = None
        if saved is not None:
            parts = Path(saved).parts
            if len(parts) != 3 or parts[0] not in {"dataset", "result"}:
                raise WorkspaceValidationError("Only an individual plugin result folder can be deleted")
            if sum(value.casefold() == saved.casefold() for value in directories.values()) != 1:
                raise WorkspaceValidationError("The result folder belongs to multiple jobs")
            destination = contained_path(binding.derived_project_dir, parts)
            if destination.exists() and not destination.is_dir():
                raise WorkspaceValidationError("The plugin result path is not a directory")
        workspace_files.registry.mark_plugin_result_removed(project_id, job_id)
        if destination is not None and destination.exists():
            shutil.rmtree(destination)
        workspace_files.registry.forget_plugin_result_directory(project_id, job_id)


__all__ = ["MATERIALIZED_RESULT_CAPABILITIES", "materialize_plugin_result", "remove_plugin_result"]
