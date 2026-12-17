"""Kraken Agent bridge for the interactive Contour application.

Inputs come from contained staging files or authenticated, immutable server
streams. Results stay inside the per-job staging directory until publication.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import monotonic

from kraken_core.asset_source import ServerAssetSource
from kraken_core.plugin_protocol import (
    PluginFrameInput,
    PluginFrameOutput,
    PluginJobManifest,
    PluginJobOutcome,
    PluginOperation,
    PluginResultManifest,
    WorkspacePluginContextV1,
    WorkspacePluginResultV1,
    safe_relative_path,
)

from .__version__ import __version__
from .infrastructure.runtime_config import config_string

_LOGGER = logging.getLogger(__name__)


JOB_ENV = "KRAKEN_JOB_MANIFEST"
RESULT_ENV = "KRAKEN_RESULT_MANIFEST"
STAGING_ENV = "KRAKEN_STAGING_ROOT"
_MAX_MANIFEST_BYTES = 16 * 1024 * 1024
# Only real image exports become composition rows; hidden service files
# (Explorer's desktop.ini, thumbnails) and stray notes must not appear there.
_COMPOSITION_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})


def recognition_parameters(window: object) -> dict[str, object]:
    """Use the native Contour JSON format so exports can be loaded unchanged."""
    widget = window._widget
    return {
        "format": "contour-recognition-settings",
        "version": 2,
        "pipeline": widget.get_pipeline(),
        "recognition_settings": widget._current_contour_settings().to_dict(),
    }


def _ensure_processing_finished(window: object) -> None:
    widget = window._widget
    if (
        widget._batch_processor.is_running or getattr(widget, "_preview_running_request_id", None) is not None
        or getattr(widget, "_antialias_running", False) or getattr(widget, "_fix_internal_contours_running", False)
    ):
        raise KrakenBridgeError("Дождитесь завершения обработки перед возвратом результатов в Kraken")


class KrakenBridgeError(RuntimeError):
    """Raised when a managed plugin job is unsafe or malformed."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_workspace_root(value: str | os.PathLike[str]) -> Path:
    raw = Path(value)
    if raw.is_symlink():
        raise KrakenBridgeError("Kraken staging root must not be a symbolic link")
    try:
        root = raw.resolve(strict=True)
    except OSError as exc:
        raise KrakenBridgeError(f"Kraken staging root is unavailable: {raw}") from exc
    if not root.is_dir():
        raise KrakenBridgeError("Kraken staging root is not a directory")
    return root


def _resolve_direct_child(
    root: Path,
    value: str | os.PathLike[str],
    *,
    must_exist: bool,
) -> Path:
    raw = Path(value)
    if raw.is_symlink():
        raise KrakenBridgeError(f"Symbolic links are not accepted: {raw}")
    try:
        candidate = raw.resolve(strict=must_exist)
    except OSError as exc:
        raise KrakenBridgeError(f"Kraken bridge path is unavailable: {raw}") from exc
    if candidate.parent != root:
        raise KrakenBridgeError(f"Kraken bridge path must be a direct staging child: {raw}")
    return candidate


def _resolve_relative_file(root: Path, relative_path: str) -> Path:
    normalized = safe_relative_path(relative_path)
    cursor = root
    for part in normalized.split("/"):
        cursor = cursor / part
        if cursor.is_symlink():
            raise KrakenBridgeError(f"Staged path contains a symbolic link: {relative_path}")
    try:
        candidate = cursor.resolve(strict=True)
    except OSError as exc:
        raise KrakenBridgeError(f"Staged input is missing: {relative_path}") from exc
    if root not in candidate.parents or not candidate.is_file():
        raise KrakenBridgeError(f"Staged input is not a regular contained file: {relative_path}")
    return candidate


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    if temporary.exists() or temporary.is_symlink():
        raise KrakenBridgeError(f"Temporary result path already exists: {temporary.name}")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write(path: Path, payload: str) -> None:
    _atomic_write_bytes(path, payload.encode("utf-8"))


@dataclass(frozen=True, slots=True)
class DatasetCompositionMember:
    """One frame of the dataset composition shown in the Contour panel."""

    stem: str
    frame_id: str
    x: int
    y: int
    image_path: str
    # False when the composition folder holds the image but no CIF label; the
    # panel then warns that the frame is not export-ready yet.
    has_cif: bool = True


@dataclass(frozen=True, slots=True)
class ContourKrakenSession:
    """Validated view of staged or streamed inputs for one Contour job."""

    manifest: PluginJobManifest
    staging_root: Path
    job_manifest_path: Path
    result_manifest_path: Path
    input_paths: tuple[Path, ...]
    output_directory: Path
    server_source: ServerAssetSource | None = None
    vector_paths: tuple[Path, ...] = ()
    # Image stems (casefolded) removed from an edited composition; they stay out
    # of the exported archive and manifest even if the frames get re-exported.
    excluded_stems: set[str] = field(default_factory=set)

    @classmethod
    def load(
        cls,
        *,
        job_manifest: str | os.PathLike[str],
        result_manifest: str | os.PathLike[str],
        staging_root: str | os.PathLike[str],
    ) -> ContourKrakenSession:
        root = _resolve_workspace_root(staging_root)
        manifest_path = _resolve_direct_child(root, job_manifest, must_exist=True)
        result_path = _resolve_direct_child(root, result_manifest, must_exist=False)
        if result_path.exists() or result_path.is_symlink():
            raise KrakenBridgeError("Kraken result manifest already exists")
        if not manifest_path.is_file() or manifest_path.stat().st_size > _MAX_MANIFEST_BYTES:
            raise KrakenBridgeError("Kraken job manifest is not a regular, reasonably sized file")
        try:
            manifest = PluginJobManifest.from_json(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            raise KrakenBridgeError(f"Invalid Kraken job manifest: {exc}") from exc
        if manifest.operation not in {
            PluginOperation.VECTORIZE_FRAMES.value,
            PluginOperation.PREPARE_DATASET.value,
        }:
            raise KrakenBridgeError(f"Contour does not support operation {manifest.operation!r}")
        if len(manifest.inputs) > 10_000:
            raise KrakenBridgeError("Contour protocol v1 accepts at most 10000 frames per job")

        stream_transport = manifest.parameters.get("input_transport") == "server"
        stream_inputs_map: dict[str, PluginFrameInput] = {item.relative_path: item for item in manifest.inputs}
        inputs: list[Path] = []
        output_stems: set[str] = set()
        for item in manifest.inputs:
            if item.media_type not in {"image/png", "image/tiff", "image/jpeg"}:
                raise KrakenBridgeError(f"Unsupported Contour input media type: {item.media_type}")
            candidate = root / item.relative_path if stream_transport else _resolve_relative_file(root, item.relative_path)
            if not stream_transport and _sha256(candidate) != item.sha256:
                raise KrakenBridgeError(f"Staged input checksum mismatch: {item.relative_path}")
            stem_key = candidate.stem.casefold()
            if stem_key in output_stems:
                raise KrakenBridgeError(
                    "Contour job contains duplicate input stems; CIF output mapping would be ambiguous"
                )
            output_stems.add(stem_key)
            inputs.append(candidate)

        output_directory = root / "outputs"
        if output_directory.is_symlink():
            raise KrakenBridgeError("Kraken output directory must not be a symbolic link")
        output_directory.mkdir(exist_ok=True)
        output_directory = output_directory.resolve(strict=True)
        if output_directory.parent != root or not output_directory.is_dir():
            raise KrakenBridgeError("Kraken output directory escapes staging")
        vector_paths = []
        frames = {item.frame_id: item for item in manifest.inputs}
        for vector in manifest.parameters.get("vector_inputs", ()):
            frame = frames.get(vector["frame_id"])
            if frame is None:
                raise KrakenBridgeError("CIF input belongs to an unknown image frame")
            relative = str(vector["relative_path"])
            path = Path(relative)
            if path.stem != Path(frame.relative_path).stem or path.suffix.casefold() != ".cif":
                raise KrakenBridgeError("CIF input does not match its image filename")
            if stream_transport:
                # Serve the label straight from the authenticated stream when the
                # frame is opened; nothing is downloaded to disk up front.
                stream_inputs_map[relative] = PluginFrameInput(
                    frame_id=str(vector["frame_id"]), x=frame.x, y=frame.y,
                    artifact_version_id=str(vector["artifact_version_id"]), sha256=str(vector["sha256"]),
                    media_type="chemical/x-cif", relative_path=relative,
                )
                vector_paths.append(root / relative)
                continue
            staged = _resolve_relative_file(root, relative)
            if _sha256(staged) != vector["sha256"]:
                raise KrakenBridgeError("Staged CIF input checksum mismatch")
            vector_paths.append(staged)
        server_source = (
            ServerAssetSource(
                base_url=str(manifest.parameters.get("server_url", "")), job_id=manifest.job_id,
                inputs=stream_inputs_map, token=os.environ.get("KRAKEN_ASSET_TOKEN", ""),
            )
            if stream_transport
            else None
        )
        session = cls(
            manifest=manifest,
            staging_root=root,
            job_manifest_path=manifest_path,
            result_manifest_path=result_path,
            input_paths=tuple(inputs),
            output_directory=output_directory,
            server_source=server_source,
            vector_paths=tuple(vector_paths),
        )
        if session.is_dataset_edit:
            # The edit session starts from the edited version's unpacked composition
            # (spec: «Вход сессии редактирования: развёрнутые images/+cif/»).
            session._seed_dataset_edit_outputs()
        return session

    @property
    def is_dataset_edit(self) -> bool:
        """True when this dataset-prepare job edits a published dataset version."""
        if self.manifest.operation != PluginOperation.PREPARE_DATASET.value:
            return False
        edit_of = self.manifest.parameters.get("edit_of")
        return isinstance(edit_of, Mapping) and bool(edit_of.get("artifact_version_id"))

    def composition_members(self) -> tuple[DatasetCompositionMember, ...]:
        """Frames of the current composition shown in the panel.

        An edit session composes the job's pinned inputs minus the dropped
        stems; a create session reflects whatever the user has already
        exported into the dataset copy, recomputed on every call.
        """
        if not self.is_dataset_edit:
            return self._exported_composition_members()
        return tuple(
            DatasetCompositionMember(
                stem=Path(item.relative_path).stem,
                frame_id=item.frame_id,
                x=item.x,
                y=item.y,
                image_path=str(source_path),
            )
            for item, source_path in zip(self.manifest.inputs, self.input_paths, strict=True)
            if Path(item.relative_path).stem.casefold() not in self.excluded_stems
        )

    def _exported_composition_members(self) -> tuple[DatasetCompositionMember, ...]:
        """Live rows for a create session: one per stem exported into the copy.

        Mapped stems (a manifest input shares the stem) come first in matrix
        coordinate order and carry the workspace INPUT path, so double-click
        opens the real frame. Stray stems follow alphabetically and cannot
        activate anything.
        """
        images = self.output_directory / "images"
        labels = self.output_directory / "cif"
        stems: dict[str, str] = {}  # casefolded stem -> displayed file stem
        label_keys: set[str] = set()
        if images.is_dir():
            for path in sorted(images.glob("*")):
                if (
                    path.is_file()
                    and not path.name.startswith(".")
                    and path.suffix.lower() in _COMPOSITION_IMAGE_SUFFIXES
                ):
                    stems.setdefault(path.stem.casefold(), path.stem)
        if labels.is_dir():
            for path in sorted(labels.glob("*.cif")):
                if path.is_file():
                    stems.setdefault(path.stem.casefold(), path.stem)
                    label_keys.add(path.stem.casefold())
        inputs_by_stem = {
            Path(item.relative_path).stem.casefold(): (item, source_path)
            for item, source_path in zip(self.manifest.inputs, self.input_paths, strict=True)
        }
        mapped = sorted(
            (key for key in stems if key in inputs_by_stem),
            key=lambda key: (inputs_by_stem[key][0].y, inputs_by_stem[key][0].x),
        )
        stray = sorted(key for key in stems if key not in inputs_by_stem)
        members: list[DatasetCompositionMember] = []
        for key in (*mapped, *stray):
            frame = inputs_by_stem.get(key)
            members.append(
                DatasetCompositionMember(
                    stem=stems[key],
                    frame_id=frame[0].frame_id if frame is not None else "",
                    x=frame[0].x if frame is not None else 0,
                    y=frame[0].y if frame is not None else 0,
                    image_path=str(frame[1]) if frame is not None else "",
                    has_cif=key in label_keys,
                )
            )
        return tuple(members)

    def drop_dataset_member(self, stem: str) -> None:
        """Remove a member from the export scope and delete its exported files."""

        normalized = str(stem).strip().casefold()
        if not normalized:
            return
        for directory, suffix in ((self.output_directory / "images", "*"), (self.output_directory / "cif", "*.cif")):
            if not directory.is_dir():
                continue
            for path in directory.glob(suffix):
                if path.is_file() and path.stem.casefold() == normalized:
                    path.unlink(missing_ok=True)
        if self.is_dataset_edit:
            # An edit must keep the dropped frame out of the republished archive
            # even if persistence writes its copy back. In a create session a
            # later re-export is a legitimate way to add the frame again, so
            # nothing is excluded there.
            self.excluded_stems.add(normalized)

    def _member_bytes(self, relative_path: str) -> bytes:
        """Authoritative bytes of one manifest input, checksum-verified in transit."""
        if self.server_source is not None:
            try:
                with self.server_source.open(relative_path) as stream:
                    return stream.read()
            except Exception as exc:
                raise KrakenBridgeError(f"Could not fetch the edited выборка member {relative_path}: {exc}") from exc
        return _resolve_relative_file(self.staging_root, relative_path).read_bytes()

    def _seed_dataset_edit_outputs(self) -> None:
        """Unpack the edited выборка into ``outputs/images`` + ``outputs/cif``.

        Persistence rewrites only frames the user edits, so an archive built from
        the outputs alone would silently shrink the выборка to touched frames.
        Seeding every member from the job's pinned image and CIF versions keeps
        untouched members byte-identical to the edited version. Files an earlier
        interrupted run already exported are never replaced: they hold edits.
        """
        images = self.output_directory / "images"
        labels = self.output_directory / "cif"
        images.mkdir(exist_ok=True)
        labels.mkdir(exist_ok=True)
        for item in self.manifest.inputs:
            source = Path(item.relative_path)
            # Same target naming as the dataset exporter (a suffixless source becomes PNG).
            name = source.name if source.suffix else f"{source.stem}.png"
            target = images / name
            if not target.exists() and not target.is_symlink():
                _atomic_write_bytes(target, self._member_bytes(item.relative_path))
        for vector in self.manifest.parameters.get("vector_inputs", ()):
            target = labels / f"{Path(vector['relative_path']).stem}.cif"
            if not target.exists() and not target.is_symlink():
                _atomic_write_bytes(target, self._member_bytes(str(vector["relative_path"])))

    def build_result(self) -> PluginResultManifest:
        if self.manifest.operation == "frames.dataset.prepare.v1":
            return self._dataset_result()
        outputs: list[PluginFrameOutput] = []
        missing: list[str] = []
        for index, (frame, source_path) in enumerate(zip(self.manifest.inputs, self.input_paths, strict=True), start=1):
            output_path = self.output_directory / f"{source_path.stem}.cif"
            if not output_path.exists():
                missing.append(frame.frame_id)
                continue
            if output_path.is_symlink():
                raise KrakenBridgeError(f"Contour output is a symbolic link: {output_path.name}")
            resolved = output_path.resolve(strict=True)
            if resolved.parent != self.output_directory or not resolved.is_file():
                raise KrakenBridgeError(f"Contour output escapes staging: {output_path.name}")
            from .local_batch_resume import is_complete_cif

            if not is_complete_cif(resolved):
                # An interrupted write is not a result; the frame is recomputed.
                missing.append(frame.frame_id)
                continue
            outputs.append(
                PluginFrameOutput(
                    output_id=f"{self.manifest.job_id}:contour:{index}",
                    frame_id=frame.frame_id,
                    relative_path=resolved.relative_to(self.staging_root).as_posix(),
                    sha256=_sha256(resolved),
                    media_type="application/x-cif",
                    role="vector",
                )
            )
        if not outputs:
            raise KrakenBridgeError("No CIF results were saved; nothing can be returned to Kraken")
        outcome = PluginJobOutcome.SUCCEEDED.value if not missing else PluginJobOutcome.PARTIAL.value
        errors = () if not missing else (f"Missing CIF results for {len(missing)} frame(s): {', '.join(missing)}",)
        return PluginResultManifest(
            job_id=self.manifest.job_id,
            outcome=outcome,
            plugin_id="contour",
            plugin_version=__version__,
            outputs=tuple(outputs),
            applied_parameters=dict(self.manifest.parameters),
            errors=errors,
        )

    def _frame_ids_by_stem(self) -> dict[str, str]:
        """Map input image/CIF stems to frame ids, the same pairing the session matrix uses."""
        frame_ids = {Path(item.relative_path).stem.casefold(): item.frame_id for item in self.manifest.inputs}
        for vector in self.manifest.parameters.get("vector_inputs", ()):
            stem = Path(vector["relative_path"]).stem.casefold()
            frame_id = vector["frame_id"]
            mapped = frame_ids.get(stem)
            if mapped is not None and mapped != frame_id:
                raise KrakenBridgeError(
                    f"CIF input disagrees with the image frame mapped to stem {stem!r}: "
                    f"{frame_id!r} versus {mapped!r}"
                )
            frame_ids[stem] = frame_id
        return frame_ids

    def _dataset_result(self) -> PluginResultManifest:
        archives = sorted(
            path
            for path in self.output_directory.rglob("*")
            if path.is_file() and not path.is_symlink() and path.suffix.casefold() == ".zip"
        )
        images = self.output_directory / "images"
        labels = self.output_directory / "cif"
        # Sample folders are authoritative; a previous ZIP is only a snapshot.
        if images.exists() or labels.exists() or not archives:
            from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

            excluded = self.excluded_stems
            pairs = [
                (path, labels / f"{path.stem}.cif")
                for path in sorted(images.glob("*"))
                if path.is_file() and path.stem.casefold() not in excluded
            ]
            if not pairs:
                raise KrakenBridgeError("Выборка пуста: в составе выборки не осталось кадров")
            if any(not label.is_file() for _image, label in pairs):
                raise KrakenBridgeError("Export samples with images and CIF labels before returning the dataset")
            frame_ids = self._frame_ids_by_stem()
            # Unknown stems stay archived but cannot be attributed to a frame.
            items = [
                {
                    "frame_id": frame_ids[image.stem.casefold()],
                    "image": image.relative_to(self.output_directory).as_posix(),
                    "cif": label.relative_to(self.output_directory).as_posix(),
                }
                for image, label in pairs
                if image.stem.casefold() in frame_ids
            ]
            archive = self.output_directory / "dataset.zip"
            temporary = self.output_directory / ".dataset.zip.tmp"
            try:
                with ZipFile(temporary, "x", compression=ZIP_DEFLATED) as stream:
                    for image, label in pairs:
                        for path in (image, label):
                            _resolve_relative_file(self.staging_root, path.relative_to(self.staging_root).as_posix())
                            stream.write(path, path.relative_to(self.output_directory).as_posix())
                    stream.writestr(
                        "manifest/frames.json",
                        json.dumps({"schema_version": 1, "items": items}, separators=(",", ":")),
                        # Repetitive manifest rows make the zip-bomb heuristic
                        # reject high-ratio deflate; the file stays stored.
                        compress_type=ZIP_STORED,
                    )
                os.replace(temporary, archive)
            finally:
                temporary.unlink(missing_ok=True)
            archives = [archive]
        outputs: list[PluginFrameOutput] = []
        for index, archive in enumerate(archives, start=1):
            resolved = archive.resolve(strict=True)
            if self.output_directory not in resolved.parents and resolved.parent != self.output_directory:
                raise KrakenBridgeError(f"Dataset archive escapes staging: {archive.name}")
            frame = self.manifest.inputs[0]
            outputs.append(
                PluginFrameOutput(
                    output_id=f"{self.manifest.job_id}:dataset:{index}",
                    frame_id=frame.frame_id,
                    relative_path=resolved.relative_to(self.staging_root).as_posix(),
                    sha256=_sha256(resolved),
                    media_type="application/zip",
                    role="dataset",
                )
            )
        return PluginResultManifest(
            job_id=self.manifest.job_id,
            outcome=PluginJobOutcome.SUCCEEDED.value,
            plugin_id="contour",
            plugin_version=__version__,
            outputs=tuple(outputs),
            applied_parameters=dict(self.manifest.parameters),
        )

    def write_result(self, result: PluginResultManifest | None = None) -> PluginResultManifest:
        resolved = result or self.build_result()
        if resolved.job_id != self.manifest.job_id:
            raise KrakenBridgeError("Refusing to write a result for another Kraken job")
        if self.result_manifest_path.exists() or self.result_manifest_path.is_symlink():
            raise KrakenBridgeError("Kraken result manifest already exists")
        _atomic_write(self.result_manifest_path, resolved.to_json())
        return resolved

    def publish_saved_results(self) -> bool:
        """Write result.json from CIFs already on disk, including a partial set.

        Closing the window is the end of the interactive job. Kraken reads
        result.json after the process exits, so a close without the return
        action would otherwise fail with a missing-file error.
        """
        path = self.result_manifest_path
        if path.exists() or path.is_symlink():
            return False
        if self.is_dataset_edit:
            # An explicit «Вернуть результаты в Kraken» is the only publication
            # point for an edit session: the seeded composition is the edited
            # version itself, so closing without returning must roll the
            # выборка back rather than republish it untouched.
            return False
        try:
            self.write_result()
        except KrakenBridgeError:
            return False
        return True

    def attach_return_action(self, window: object) -> None:
        """Install an explicit UI callback without coupling to project storage."""

        from PyQt6.QtCore import QTimer
        from PyQt6.QtGui import QAction, QKeySequence
        from PyQt6.QtWidgets import QMainWindow, QMenu, QMessageBox

        if not isinstance(window, QMainWindow):
            raise TypeError("Contour Kraken bridge requires a QMainWindow")
        window._kraken_session = self
        window._pending_persisted_session_restore = False
        batch_progress = getattr(window._widget, "batchProgress", None)
        if self.manifest.operation == PluginOperation.VECTORIZE_FRAMES.value and batch_progress is not None:
            progress_path = self.staging_root / "progress.json"
            last_progress_write = 0.0
            pending_progress: tuple[int, int] | None = None
            retry_progress = QTimer(window)
            retry_progress.setSingleShot(True)

            def write_progress() -> None:
                nonlocal pending_progress
                if pending_progress is None:
                    return
                completed, total = pending_progress
                try:
                    _atomic_write(
                        progress_path,
                        json.dumps({
                            "job_id": self.manifest.job_id,
                            "completed": completed,
                            "total": total,
                            "fraction": completed / total if total else 0.0,
                        }),
                    )
                except PermissionError:
                    # The Agent can briefly hold the old file open on Windows.
                    # Retry the latest snapshot without sleeping in the Qt slot.
                    if not retry_progress.isActive():
                        _LOGGER.warning("Progress file is busy; retrying publication: %s", progress_path)
                    retry_progress.start(500)
                    return
                pending_progress = None
                retry_progress.stop()

            retry_progress.timeout.connect(write_progress)

            def publish_batch_progress(completed: int, total: int) -> None:
                nonlocal last_progress_write, pending_progress
                pending_progress = completed, total
                now = monotonic()
                if completed < total and now - last_progress_write < 0.5:
                    return
                last_progress_write = now
                write_progress()

            batch_progress.connect(publish_batch_progress)
            batch_finished = getattr(window._widget, "batchFinished", None)
            if batch_finished is not None:
                def publish_final_progress() -> None:
                    nonlocal last_progress_write
                    resume = getattr(window._widget, "_managed_batch_resume", None)
                    if resume is not None:
                        last_progress_write = float("-inf")
                        publish_batch_progress(len(resume.completed()), resume.total)

                batch_finished.connect(publish_final_progress)
        # Staging names contain coordinates, not unique numeric frame suffixes.
        # Always use the manifest identity, including for local Agent jobs.
        if self.input_paths:
            from .infrastructure.cif_source import AssetCifLoader
            from .infrastructure.image_source import AssetImageLoader
            from .infrastructure.settings_store import IMAGE_LIST_MODE_EXPLICIT

            widget = window._widget
            widget._pending_restore_vector_paths = []
            widget._pending_cif_directory_state = None
            # Mirror the workspace bridge's robustness resets: drop any pending
            # directory re-index and clear the indexed-directory pin so a stale
            # host CIF directory cannot resurface during the image-list rebuild.
            # The managed job has no CIF directory: its vector context is the
            # manifest's pinned CIFs, not the host's persisted CIF directory.
            widget._pending_cif_directory_path_after_images = None
            widget._indexed_cif_directory = None
            vector_paths = list(self.vector_paths)
            if self.manifest.operation == PluginOperation.VECTORIZE_FRAMES.value:
                from .managed_batch_ui import attach_managed_resume

                resume = attach_managed_resume(widget, self)
                if resume is not None:
                    # Finished CIFs from an earlier run replace the job's input CIFs.
                    finished = resume.completed_cifs()
                    stems = {path.stem.casefold() for path in finished}
                    vector_paths = [path for path in vector_paths if path.stem.casefold() not in stems] + finished
            if hasattr(widget, "replace_sources"):
                from .application.sources import SOURCE_VECTORS, files_source

                # The job's pinned CIFs (and its own finished CIFs) are the only vector source.
                widget.replace_sources(
                    SOURCE_VECTORS,
                    files_source(SOURCE_VECTORS, vector_paths, locked=True) if vector_paths else None,
                )
            elif hasattr(widget, "_workspace"):
                widget._workspace.set_cif_index({path.stem.casefold(): str(path) for path in vector_paths})
            if self.server_source is not None:
                loader = AssetImageLoader(self.server_source, self.staging_root)
                widget._source_image_loader = loader
                widget._batch_processor.image_loader = loader
                cif_loader = AssetCifLoader(self.server_source, self.staging_root)
                widget._source_cif_loader = cif_loader
                widget._cif_sources_are_streamed = True
                if hasattr(widget, "_workspace"):
                    widget._workspace.set_vectors_are_immutable(True)
            width = int(self.manifest.parameters.get("project_width") or max(item.x for item in self.manifest.inputs))
            if hasattr(widget, "apply_launch_frames_per_row"):
                from .application.frame_matrix_layout import coerce_frames_per_row

                frames_per_row = coerce_frames_per_row(self.manifest.parameters.get("project_width"))
                if frames_per_row is not None:
                    widget.apply_launch_frames_per_row(frames_per_row)
            widget._source_frame_numbers = {
                str(path): (item.y - 1) * width + item.x - 1
                for path, item in zip(self.input_paths, self.manifest.inputs, strict=True)
            }
            if hasattr(widget, "replace_sources"):
                from .application.sources import SOURCE_IMAGES, files_source

                widget._set_image_list_mode(IMAGE_LIST_MODE_EXPLICIT)
                widget.replace_sources(
                    SOURCE_IMAGES,
                    files_source(SOURCE_IMAGES, [str(path) for path in self.input_paths], locked=True),
                )
            else:
                widget.load_images([str(path) for path in self.input_paths], image_list_mode=IMAGE_LIST_MODE_EXPLICIT)
        if (
            self.manifest.operation == PluginOperation.PREPARE_DATASET.value
            and hasattr(window._widget, "setup_dataset_composition")
        ):
            widget = window._widget
            if self.is_dataset_edit:
                checkbox = getattr(widget, "dataset_mode_checkbox", None)
                if checkbox is not None and not checkbox.isChecked():
                    # Edits must keep persisting into the dataset copy so the
                    # re-exported archive contains them; the launch normally does
                    # this via --dataset-dir, this guards direct session attaches.
                    checkbox.setChecked(True)
            # Both dataset modes show «Состав выборки»: an edit session shows the
            # pinned composition, a create session the frames exported so far.
            # The mode flag steers the panel wording and must be set before the
            # first setup call. The provider lets the panel re-read the
            # composition after writes.
            widget._dataset_composition_is_edit = self.is_dataset_edit
            widget._dataset_composition_remove_handler = self.drop_dataset_member
            widget._dataset_composition_provider = self.composition_members
            widget.setup_dataset_composition(self.composition_members())
        if hasattr(window._widget, "lock_paths_for_kraken"):
            # Results are always collected from the job's staging directory,
            # so none of the visible paths can change what Kraken receives.
            window._widget.lock_paths_for_kraken(lock_destinations=True)
        menu_bar = window.menuBar()
        assert menu_bar is not None
        menu = QMenu("Kraken", window)
        menu_bar.addMenu(menu)
        action = QAction("Вернуть результаты в Kraken", window)
        action.setShortcut(QKeySequence(config_string("shortcuts", "return_to_kraken", "Ctrl+Shift+Return")))

        def return_results() -> None:
            try:
                _ensure_processing_finished(window)
                if not window._widget.confirm_ok_to_leave_current_vectors():
                    return
                resume = getattr(window._widget, "_managed_batch_resume", None)
                parameters = recognition_parameters(window)
                built = self.build_result()
                if resume is not None or getattr(window._widget, "_managed_batch_resume_error", None):
                    from .local_batch_resume import result_parameters

                    # Record which settings produced which returned frame; with
                    # a damaged local state none of them is known.
                    groups = (
                        resume.groups()
                        if resume is not None
                        else [{"settings": None, "frame_ids": sorted(item.frame_id for item in built.outputs)}]
                    )
                    parameters = result_parameters(parameters, groups)
                result = replace(built, applied_parameters=parameters)
                if result.outcome == PluginJobOutcome.PARTIAL.value:
                    answer = QMessageBox.question(
                        window,
                        "Kraken",
                        "Сохранены не все CIF. Вернуть частичный результат в Kraken?",
                    )
                    if answer != QMessageBox.StandardButton.Yes:
                        return
                self.write_result(result)
                if resume is not None and result.outcome == PluginJobOutcome.SUCCEEDED.value:
                    try:
                        resume.state.mark_complete()
                    except OSError:
                        _LOGGER.warning("Could not mark the local Contour run complete", exc_info=True)
            except Exception as exc:
                _LOGGER.exception("Failed to return the interactive result to Kraken")
                QMessageBox.critical(window, "Kraken", f"Не удалось вернуть результат:\n{exc}")
                return
            window.close()

        action.triggered.connect(return_results)
        menu.addAction(action)
        window.__dict__["_kraken_return_action"] = action


@dataclass(frozen=True, slots=True)
class ContourWorkspaceSession:
    """Direct local-filesystem session using the two-root Kraken workspace."""

    context: WorkspacePluginContextV1
    context_path: Path
    input_directory: Path
    output_directory: Path
    result_manifest_path: Path
    vector_directory: Path | None = None

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> ContourWorkspaceSession:
        raw = Path(path)
        if raw.is_symlink():
            raise KrakenBridgeError("Workspace context must not be a symbolic link")
        try:
            context_path = raw.resolve(strict=True)
            context = WorkspacePluginContextV1.read(context_path)
        except (OSError, UnicodeError, ValueError) as exc:
            raise KrakenBridgeError(f"Invalid Kraken workspace context: {exc}") from exc
        if context.plugin_id != "contour":
            raise KrakenBridgeError("Workspace context is not intended for Contour")
        if context.operation not in {
            PluginOperation.VECTORIZE_FRAMES.value,
            PluginOperation.PREPARE_DATASET.value,
        }:
            raise KrakenBridgeError(
                f"Contour does not support operation {context.operation!r}"
            )
        try:
            input_directory = Path(context.input_directories["images"]).resolve(
                strict=True
            )
            output_directory = Path(context.proposed_output_directory).resolve(
                strict=True
            )
        except (KeyError, OSError) as exc:
            raise KrakenBridgeError("Workspace input or output directory is unavailable") from exc
        if (
            input_directory.is_symlink()
            or output_directory.is_symlink()
            or not input_directory.is_dir()
            or not output_directory.is_dir()
        ):
            raise KrakenBridgeError("Workspace paths must be regular directories")
        result_manifest_path = Path(context.result_manifest_path).resolve(strict=False)
        if result_manifest_path.exists() or result_manifest_path.is_symlink():
            raise KrakenBridgeError("Workspace result manifest already exists")
        vector_directory = None
        if vectors := context.input_directories.get("vectors"):
            raw_vectors = Path(vectors)
            if raw_vectors.is_symlink():
                raise KrakenBridgeError("Workspace vector directory must be a regular directory")
            try:
                vector_directory = raw_vectors.resolve(strict=True)
            except OSError as exc:
                raise KrakenBridgeError("Workspace vector directory is unavailable") from exc
            if not vector_directory.is_dir():
                raise KrakenBridgeError("Workspace vector directory must be a regular directory")
        return cls(
            context,
            context_path,
            input_directory,
            output_directory,
            result_manifest_path,
            vector_directory,
        )

    def _selected_output_directory(self, window: object) -> Path:
        widget = getattr(window, "_widget", None)
        edit_name = (
            "dataset_dir_edit"
            if self.context.operation == PluginOperation.PREPARE_DATASET.value
            else "output_dir_edit"
        )
        edit = getattr(widget, edit_name, None)
        value = str(edit.text()).strip() if edit is not None else str(self.output_directory)
        candidate = Path(value).expanduser()
        if not candidate.is_absolute() or candidate.is_symlink():
            raise KrakenBridgeError("Result directory must be an absolute regular directory")
        candidate.mkdir(parents=True, exist_ok=True)
        resolved = candidate.resolve(strict=True)
        if not resolved.is_dir():
            raise KrakenBridgeError("Result directory is unavailable")
        return resolved

    def attach_return_action(self, window: object) -> None:
        from PyQt6.QtGui import QAction, QKeySequence
        from PyQt6.QtWidgets import QMainWindow, QMenu, QMessageBox

        if not isinstance(window, QMainWindow):
            raise TypeError("Contour Kraken bridge requires a QMainWindow")
        window._pending_persisted_session_restore = False
        widget = window._widget
        widget._pending_restore_vector_paths = []
        widget._pending_cif_directory_state = None
        widget._pending_cif_directory_path_after_images = None
        widget._indexed_cif_directory = str(self.vector_directory) if self.vector_directory else None
        vector_paths = (
            [path for path in self.vector_directory.glob("*.cif") if path.is_file()] if self.vector_directory else []
        )
        if hasattr(widget, "replace_sources"):
            from .application.sources import SOURCE_VECTORS, files_source

            # Index the staged vectors now instead of waiting for a folder scan.
            widget.replace_sources(
                SOURCE_VECTORS,
                files_source(SOURCE_VECTORS, vector_paths, locked=True) if vector_paths else None,
            )
        elif hasattr(widget, "_workspace"):
            widget._workspace.set_cif_index({path.stem.casefold(): str(path) for path in vector_paths})
        if hasattr(widget, "lock_paths_for_kraken"):
            # Kraken only proposes the result folder: _selected_output_directory
            # reads whatever the user picks, so the destination stays editable.
            widget.lock_paths_for_kraken(lock_destinations=False)
        menu_bar = window.menuBar()
        assert menu_bar is not None
        menu = QMenu("Kraken", window)
        menu_bar.addMenu(menu)
        action = QAction("Вернуть результаты в Kraken", window)
        action.setShortcut(QKeySequence(config_string("shortcuts", "return_to_kraken", "Ctrl+Shift+Return")))

        def return_results() -> None:
            try:
                _ensure_processing_finished(window)
                if not window._widget.confirm_ok_to_leave_current_vectors():
                    return
                output = self._selected_output_directory(window)
                if self.context.operation == PluginOperation.PREPARE_DATASET.value:
                    outputs = tuple(
                        path
                        for directory in (output / "images", output / "cif")
                        if directory.is_dir()
                        for path in directory.iterdir()
                        if path.is_file()
                    )
                else:
                    outputs = tuple(output.glob("*.cif"))
                if not outputs:
                    raise KrakenBridgeError(
                        "В выбранной папке нет результатов для возврата в Kraken"
                    )
                WorkspacePluginResultV1(
                    run_id=self.context.run_id,
                    plugin_id="contour",
                    operation=self.context.operation,
                    outcome=PluginJobOutcome.SUCCEEDED.value,
                    output_directory=str(output),
                    provenance={
                        "plugin_version": __version__,
                        "file_count": len(outputs),
                        "parameters": recognition_parameters(window),
                    },
                ).write(self.result_manifest_path)
            except Exception as exc:
                _LOGGER.exception("Failed to write the Contour result manifest")
                QMessageBox.critical(
                    window,
                    "Kraken",
                    f"Не удалось вернуть результат:\n{exc}",
                )
                return
            QMessageBox.information(
                window,
                "Kraken",
                "Результаты переданы Kraken. Окно Contour можно закрыть.",
            )
            window.close()

        action.triggered.connect(return_results)
        menu.addAction(action)
        window.__dict__["_kraken_return_action"] = action


def _validated_ui_arguments(arguments: Sequence[str]) -> list[str]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--language", choices=("ru", "en"))
    parser.add_argument("--frames-per-row", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--no-qss", action="store_true")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--log-file")
    try:
        _, unknown = parser.parse_known_args(list(arguments))
    except SystemExit as exc:
        raise KrakenBridgeError("Invalid Contour UI option in managed mode") from exc
    if unknown:
        raise KrakenBridgeError(
            "Managed Contour jobs accept only display/logging options; unexpected arguments: "
            + " ".join(unknown)
        )
    return list(arguments)


def prepare_contour_launch(
    argv: Sequence[str],
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[ContourKrakenSession | ContourWorkspaceSession | None, list[str]]:
    """Extract bridge options and return the controlled Contour argv."""

    environment = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--kraken-job-manifest")
    parser.add_argument("--kraken-result-manifest")
    parser.add_argument("--kraken-staging-root")
    parser.add_argument("--kraken-workspace-context")
    namespace, remaining = parser.parse_known_args(list(argv))
    values = {
        "job_manifest": namespace.kraken_job_manifest or environment.get(JOB_ENV),
        "result_manifest": namespace.kraken_result_manifest or environment.get(RESULT_ENV),
        "staging_root": namespace.kraken_staging_root or environment.get(STAGING_ENV),
    }
    if namespace.kraken_workspace_context:
        if any(values.values()):
            raise KrakenBridgeError(
                "Agent staging and direct workspace modes cannot be combined"
            )
        safe_ui_arguments = _validated_ui_arguments(remaining)
        workspace_session = ContourWorkspaceSession.load(
            namespace.kraken_workspace_context
        )
        destination_option = (
            "--dataset-dir"
            if workspace_session.context.operation
            == PluginOperation.PREPARE_DATASET.value
            else "--output-dir"
        )
        controlled = [
            *safe_ui_arguments,
            "--input-dir",
            str(workspace_session.input_directory),
            destination_option,
            str(workspace_session.output_directory),
        ]
        if workspace_session.vector_directory is not None:
            controlled.extend(("--cif-dir", str(workspace_session.vector_directory)))
        return workspace_session, controlled
    if not any(values.values()):
        return None, list(argv)
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise KrakenBridgeError("Incomplete Kraken bridge configuration: " + ", ".join(missing))
    safe_ui_arguments = _validated_ui_arguments(remaining)
    session = ContourKrakenSession.load(
        job_manifest=str(values["job_manifest"]),
        result_manifest=str(values["result_manifest"]),
        staging_root=str(values["staging_root"]),
    )
    destination_option = (
        "--dataset-dir"
        if session.manifest.operation == PluginOperation.PREPARE_DATASET.value
        else "--output-dir"
    )
    from .application.frame_matrix_layout import with_frames_per_row_argument

    safe_ui_arguments = with_frames_per_row_argument(
        safe_ui_arguments,
        session.manifest.parameters.get("project_width"),
    )
    controlled = [
        *safe_ui_arguments,
        destination_option,
        str(session.output_directory),
        *(str(path) for path in session.input_paths if session.server_source is None),
    ]
    if session.server_source is not None:
        inputs_directory = session.staging_root / "inputs"
        inputs_directory.mkdir(exist_ok=True)
        controlled.extend(("--input-dir", str(inputs_directory)))
    return session, controlled


__all__ = [
    "ContourKrakenSession",
    "ContourWorkspaceSession",
    "DatasetCompositionMember",
    "KrakenBridgeError",
    "prepare_contour_launch",
]
