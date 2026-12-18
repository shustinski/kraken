"""Kraken Agent bridge for NeuralImage recognition and training jobs.

Only staged inputs and a staged, hash-pinned model are accepted. The bridge
uses NeuralImage's existing recognition runtime and returns immutable,
lossless one-channel PNG masks containing only values 0 and 255.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4
from kraken_core.asset_source import ServerAssetSource


from kraken_core.plugin_protocol import (
    PluginAsset,
    PluginAssetScope,
    PluginFrameInput,
    PluginFrameOutput,
    PluginJobManifest,
    PluginJobManifestV2,
    PluginJobOutcome,
    PluginOperation,
    PluginResultManifest,
    PluginResultPublicationV2,
    WorkspacePluginContextV1,
    WorkspacePluginResultV1,
    parse_plugin_job_json,
    safe_relative_path,
)

from neuralimage.lib.version import APP_VERSION

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QMainWindow, QMenu

    from neuralimage.infrastructure.dataset_source import DatasetStreamSource


JOB_ENV = "KRAKEN_JOB_MANIFEST"
RESULT_ENV = "KRAKEN_RESULT_MANIFEST"
STAGING_ENV = "KRAKEN_STAGING_ROOT"
_MAX_MANIFEST_BYTES = 16 * 1024 * 1024


class KrakenBridgeError(RuntimeError):
    """Raised when a NeuralImage managed job is unsafe or malformed."""


def _add_kraken_menu(window: QMainWindow) -> QMenu:
    menu_bar = window.menuBar()
    menu = menu_bar.addMenu("Kraken") if menu_bar is not None else None
    if menu is None:
        raise KrakenBridgeError("Не удалось создать меню возврата результатов в Kraken")
    return menu


def _training_parameters(directory: Path) -> dict[str, object]:
    """Read the snapshot written by the training task, not later UI edits."""
    snapshots = tuple(directory.rglob("neuralimage_workflow.json"))
    if not snapshots:
        return {}
    if len(snapshots) != 1:
        raise KrakenBridgeError("Выберите каталог одного обучения с одним файлом neuralimage_workflow.json")
    if snapshots[0].is_symlink() or snapshots[0].stat().st_size > _MAX_MANIFEST_BYTES:
        raise KrakenBridgeError("Файл параметров обучения должен быть обычным JSON-файлом допустимого размера")
    payload = json.loads(snapshots[0].read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise KrakenBridgeError("Параметры обучения должны содержать JSON-объект")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _expected_sha256(value: object, field_name: str) -> str:
    result = str(value or "").strip().lower()
    if len(result) != 64 or any(char not in "0123456789abcdef" for char in result):
        raise KrakenBridgeError(f"{field_name} must contain 64 hexadecimal characters")
    return result


def _root(value: str | os.PathLike[str]) -> Path:
    raw = Path(value)
    if raw.is_symlink():
        raise KrakenBridgeError("Kraken staging root must not be a symbolic link")
    try:
        resolved = raw.resolve(strict=True)
    except OSError as exc:
        raise KrakenBridgeError(f"Kraken staging root is unavailable: {raw}") from exc
    if not resolved.is_dir():
        raise KrakenBridgeError("Kraken staging root is not a directory")
    return resolved


def _direct_child(root: Path, value: str | os.PathLike[str], *, exists: bool) -> Path:
    raw = Path(value)
    if raw.is_symlink():
        raise KrakenBridgeError(f"Symbolic links are not accepted: {raw}")
    try:
        resolved = raw.resolve(strict=exists)
    except OSError as exc:
        raise KrakenBridgeError(f"Kraken bridge path is unavailable: {raw}") from exc
    if resolved.parent != root:
        raise KrakenBridgeError(f"Kraken bridge path must be a direct staging child: {raw}")
    return resolved


def _contained_file(root: Path, relative_path: str) -> Path:
    normalized = safe_relative_path(relative_path)
    cursor = root
    for part in normalized.split("/"):
        cursor = cursor / part
        if cursor.is_symlink():
            raise KrakenBridgeError(f"Staged path contains a symbolic link: {relative_path}")
    try:
        resolved = cursor.resolve(strict=True)
    except OSError as exc:
        raise KrakenBridgeError(f"Staged file is missing: {relative_path}") from exc
    if root not in resolved.parents or not resolved.is_file():
        raise KrakenBridgeError(f"Staged path is not a contained regular file: {relative_path}")
    return resolved


def _atomic_text(path: Path, payload: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    if temporary.exists() or temporary.is_symlink():
        raise KrakenBridgeError(f"Temporary path already exists: {temporary.name}")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        # The agent reads progress.json concurrently to report progress; on Windows a
        # rename over a file the reader still has open raises AccessDenied. Tolerate the
        # brief sharing collision instead of aborting an otherwise healthy training run.
        from kraken_core.safe_files import replace_atomic_with_retry

        replace_atomic_with_retry(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_copy(source: Path, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    if destination.exists() or destination.is_symlink() or temporary.exists() or temporary.is_symlink():
        raise KrakenBridgeError(f"Refusing to overwrite staged output: {destination.name}")
    try:
        with source.open("rb") as reader, temporary.open("xb") as writer:
            shutil.copyfileobj(reader, writer, length=1024 * 1024)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _bool_parameter(parameters: Mapping[str, Any], name: str, default: bool) -> bool:
    value = parameters.get(name, default)
    if not isinstance(value, bool):
        raise KrakenBridgeError(f"{name} must be a boolean")
    return value


def _positive_int(parameters: Mapping[str, Any], name: str, default: int, *, maximum: int) -> int:
    value = parameters.get(name, default)
    if isinstance(value, bool):
        raise KrakenBridgeError(f"{name} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise KrakenBridgeError(f"{name} must be an integer") from exc
    if result < 1 or result > maximum:
        raise KrakenBridgeError(f"{name} must be between 1 and {maximum}")
    return result


def _patch_size(parameters: Mapping[str, Any]) -> tuple[int, int]:
    value = parameters.get("patch_size", 256)
    if isinstance(value, bool):
        raise KrakenBridgeError("patch_size must be an integer or a two-item array")
    if isinstance(value, int):
        pair = (value, value)
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            pair = (int(value[0]), int(value[1]))
        except (TypeError, ValueError) as exc:
            raise KrakenBridgeError("patch_size values must be integers") from exc
    else:
        raise KrakenBridgeError("patch_size must be an integer or a two-item array")
    if any(item < 16 or item > 8192 for item in pair):
        raise KrakenBridgeError("patch_size values must be between 16 and 8192")
    return pair


@dataclass(frozen=True, slots=True)
class HeadlessOptions:
    model_path: Path
    model_sha256: str
    model_version: str
    patch_size: tuple[int, int]
    batch_size: int
    overlap: int
    use_auto_threshold: bool
    threshold: float
    tta: bool
    postprocess_enabled: bool
    postprocess_kernel_size: int
    confidence_tta: bool = False

    @classmethod
    def from_session(cls, session: "NeuralImageKrakenSession") -> "HeadlessOptions":
        parameters = session.manifest.parameters
        model, model_hash = session._verified_model()
        patch_size = _patch_size(parameters)
        overlap_raw = parameters.get("overlap", 0)
        if isinstance(overlap_raw, bool):
            raise KrakenBridgeError("overlap must be an integer")
        try:
            overlap = int(overlap_raw)
        except (TypeError, ValueError) as exc:
            raise KrakenBridgeError("overlap must be an integer") from exc
        if overlap < 0 or overlap >= min(patch_size):
            raise KrakenBridgeError("overlap must be non-negative and smaller than patch_size")
        try:
            threshold = float(parameters.get("threshold", 0.5))
        except (TypeError, ValueError) as exc:
            raise KrakenBridgeError("threshold must be a number") from exc
        if not 0.0 <= threshold <= 1.0:
            raise KrakenBridgeError("threshold must be between 0 and 1")
        model_version = str(parameters.get("model_version", "")).strip() or f"sha256:{model_hash[:12]}"
        return cls(
            model_path=model,
            model_sha256=model_hash,
            model_version=model_version,
            patch_size=patch_size,
            batch_size=_positive_int(parameters, "batch_size", 1, maximum=1024),
            overlap=overlap,
            use_auto_threshold=_bool_parameter(parameters, "use_auto_threshold", False),
            threshold=threshold,
            tta=_bool_parameter(parameters, "tta", False),
            postprocess_enabled=_bool_parameter(parameters, "postprocess_enabled", False),
            postprocess_kernel_size=_positive_int(
                parameters,
                "postprocess_kernel_size",
                3,
                maximum=255,
            ),
            confidence_tta=_bool_parameter(parameters, "confidence_tta", False),
        )

    def provenance(self) -> dict[str, Any]:
        return {
            "format": "neuralimage-inference-settings",
            "version": 1,
            "model_sha256": self.model_sha256,
            "model_version": self.model_version,
            "patch_size": list(self.patch_size),
            "batch_size": self.batch_size,
            "overlap": self.overlap,
            "use_auto_threshold": self.use_auto_threshold,
            "threshold": self.threshold,
            "tta": self.tta,
            "postprocess_enabled": self.postprocess_enabled,
            "postprocess_kernel_size": self.postprocess_kernel_size,
            "lossless_binary_png": True,
            "confidence_tta": self.confidence_tta,
        }


@dataclass(frozen=True, slots=True)
class NeuralImageKrakenSession:
    manifest: PluginJobManifest | PluginJobManifestV2
    staging_root: Path
    result_manifest_path: Path
    frame_inputs: tuple[PluginFrameInput | PluginAsset, ...]
    input_paths: tuple[Path, ...]
    output_directory: Path
    server_source: ServerAssetSource | None = None

    @classmethod
    def load(
        cls,
        *,
        job_manifest: str | os.PathLike[str],
        result_manifest: str | os.PathLike[str],
        staging_root: str | os.PathLike[str],
    ) -> "NeuralImageKrakenSession":
        root = _root(staging_root)
        job_path = _direct_child(root, job_manifest, exists=True)
        result_path = _direct_child(root, result_manifest, exists=False)
        if result_path.exists() or result_path.is_symlink():
            raise KrakenBridgeError("Kraken result manifest already exists")
        if not job_path.is_file() or job_path.stat().st_size > _MAX_MANIFEST_BYTES:
            raise KrakenBridgeError("Kraken job manifest is not a regular, reasonably sized file")
        try:
            manifest = parse_plugin_job_json(job_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            raise KrakenBridgeError(f"Invalid Kraken job manifest: {exc}") from exc
        if manifest.operation not in {
            PluginOperation.BINARY_SEGMENT_FRAMES.value,
            PluginOperation.BINARY_SEGMENT_FRAMES_V2.value,
            PluginOperation.GENERATE_FRAME_CONFIDENCE.value,
        }:
            raise KrakenBridgeError(f"NeuralImage does not support operation {manifest.operation!r}")
        frame_inputs = (
            tuple(manifest.inputs)
            if isinstance(manifest, PluginJobManifest)
            else tuple(
                item for item in manifest.inputs if item.scope is PluginAssetScope.FRAME and item.role == "source"
            )
        )
        if not frame_inputs:
            raise KrakenBridgeError("NeuralImage requires source frame inputs")
        if len(frame_inputs) > 10_000:
            raise KrakenBridgeError("NeuralImage accepts at most 10000 frames per job")
        inputs: list[Path] = []
        server_mode = manifest.parameters.get("input_transport") == "server"
        if server_mode and not isinstance(manifest, PluginJobManifest):
            raise KrakenBridgeError("Server image streams require the frame job protocol")
        stems: set[str] = set()
        for item in frame_inputs:
            if item.media_type not in {"image/png", "image/tiff", "image/jpeg"}:
                raise KrakenBridgeError(f"Unsupported NeuralImage input media type: {item.media_type}")
            path = (
                root / safe_relative_path(item.relative_path)
                if server_mode
                else _contained_file(root, item.relative_path)
            )
            if not server_mode and _sha256(path) != item.sha256:
                raise KrakenBridgeError(f"Staged input checksum mismatch: {item.relative_path}")
            if path.stem.casefold() in stems:
                raise KrakenBridgeError(
                    "NeuralImage job contains duplicate input stems; native output mapping would be ambiguous"
                )
            stems.add(path.stem.casefold())
            inputs.append(path)
        output_directory = root / "outputs"
        if output_directory.is_symlink():
            raise KrakenBridgeError("Kraken output directory must not be a symbolic link")
        output_directory.mkdir(exist_ok=True)
        output_directory = output_directory.resolve(strict=True)
        if output_directory.parent != root or not output_directory.is_dir():
            raise KrakenBridgeError("Kraken output directory escapes staging")
        server_source = None
        if server_mode and isinstance(manifest, PluginJobManifest):
            server_source = ServerAssetSource(
                str(manifest.parameters.get("server_url", "")),
                manifest.job_id,
                {str(root / item.relative_path): item for item in manifest.inputs},
                os.environ.get("KRAKEN_ASSET_TOKEN", ""),
            )
        return cls(manifest, root, result_path, frame_inputs, tuple(inputs), output_directory, server_source)

    def write_result(
        self,
        result: PluginResultManifest | PluginResultPublicationV2,
    ) -> PluginResultManifest | PluginResultPublicationV2:
        if result.job_id != self.manifest.job_id:
            raise KrakenBridgeError("Refusing to write a result for another Kraken job")
        if self.result_manifest_path.exists() or self.result_manifest_path.is_symlink():
            raise KrakenBridgeError("Kraken result manifest already exists")
        _atomic_text(self.result_manifest_path, result.to_json())
        return result

    def failed_result(
        self,
        error: Exception | str,
    ) -> PluginResultManifest | PluginResultPublicationV2:
        message = str(error).strip() or type(error).__name__
        if isinstance(self.manifest, PluginJobManifestV2):
            return PluginResultPublicationV2(
                job_id=self.manifest.job_id,
                publication_id=str(uuid4()),
                sequence=1,
                plugin_id="neuralimage",
                plugin_version=APP_VERSION,
                outputs=(),
                outcome=PluginJobOutcome.FAILED.value,
                report={"errors": [message[:10_000]]},
                final=True,
            )
        return PluginResultManifest(
            job_id=self.manifest.job_id,
            outcome=PluginJobOutcome.FAILED.value,
            plugin_id="neuralimage",
            plugin_version=APP_VERSION,
            errors=(message[:10_000],),
        )

    def _success_result(
        self,
        outputs: list[PluginFrameOutput],
        provenance: dict[str, Any],
    ) -> PluginResultManifest | PluginResultPublicationV2:
        if isinstance(self.manifest, PluginJobManifestV2):
            by_frame = {
                str(item.frame_id): item
                for item in self.frame_inputs
                if isinstance(item, PluginAsset) and item.frame_id is not None
            }
            return PluginResultPublicationV2(
                job_id=self.manifest.job_id,
                publication_id=str(uuid4()),
                sequence=1,
                plugin_id="neuralimage",
                plugin_version=APP_VERSION,
                outputs=tuple(
                    PluginAsset(
                        asset_id=output.output_id,
                        role="confidence" if output.role == "confidence" else "binary",
                        scope=PluginAssetScope.FRAME,
                        relative_path=output.relative_path,
                        sha256=output.sha256,
                        media_type=output.media_type,
                        frame_id=output.frame_id,
                        representation_id=(
                            self.manifest.target_representation_ids[0]
                            if self.manifest.target_representation_ids
                            else None
                        ),
                        x=by_frame[output.frame_id].x,
                        y=by_frame[output.frame_id].y,
                    )
                    for output in outputs
                ),
                applied_parameters=provenance,
                final=True,
            )
        return PluginResultManifest(
            job_id=self.manifest.job_id,
            outcome=PluginJobOutcome.SUCCEEDED.value,
            plugin_id="neuralimage",
            plugin_version=APP_VERSION,
            outputs=tuple(outputs),
            applied_parameters=provenance,
        )

    def _verified_model(self) -> tuple[Path, str]:
        parameters = self.manifest.parameters
        relative_model = str(parameters.get("model_relative_path", "")).strip()
        if not relative_model:
            raise KrakenBridgeError("model_relative_path is required; NeuralImage only reads staged models")
        model = _contained_file(self.staging_root, relative_model)
        model_hash = _expected_sha256(parameters.get("model_sha256"), "model_sha256")
        if _sha256(model) != model_hash:
            raise KrakenBridgeError("Staged model checksum does not match model_sha256")
        return model, model_hash

    def _materialize_server_frames(self) -> None:
        """Stream server inputs to their staging paths so the desktop window can open the folder.

        ``ServerAssetSource.open`` verifies each input's SHA-256 while reading, so a
        written file is exactly the immutable frame the job pinned.
        """
        if self.server_source is None:
            return
        for frame, path in zip(self.frame_inputs, self.input_paths, strict=True):
            if path.exists() or path.is_symlink():
                cached = _contained_file(self.staging_root, frame.relative_path)
                if _sha256(cached) != frame.sha256:
                    raise KrakenBridgeError(f"Staged input checksum mismatch: {frame.relative_path}")
                continue
            if self.staging_root not in path.resolve().parents:
                raise KrakenBridgeError("Server frame path escapes staging")
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.{os.getpid()}.part")
            try:
                with self.server_source.open(str(path)) as stream, temporary.open("xb") as writer:
                    shutil.copyfileobj(stream, writer, length=1024 * 1024)
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)

    def _write_progress(self, completed_count: int) -> None:
        total_frames = len(self.frame_inputs)
        _atomic_text(
            self.staging_root / "progress.json",
            json.dumps(
                {
                    "job_id": self.manifest.job_id,
                    "completed": completed_count,
                    "total": total_frames,
                    "fraction": min(0.99, completed_count / total_frames) if total_frames else 0.0,
                }
            ),
        )

    def _collect_interactive_result(
        self, completed: Mapping[Path, Path]
    ) -> PluginResultManifest | PluginResultPublicationV2:
        """Turn the desktop session's completed masks into a manifest-ready job result.

        Validate every mask before copying. An interrupted copy may reuse identical
        staged outputs but cannot overwrite a publication.
        """
        if self.result_manifest_path.exists() or self.result_manifest_path.is_symlink():
            raise KrakenBridgeError("Kraken result manifest already exists")
        frame_positions = dict(self.manifest.parameters.get("frame_positions", {}))
        copies: list[tuple[str, Path, Path]] = []
        used: set[Path] = set()
        missing: list[str] = []
        for index, (frame, source) in enumerate(zip(self.frame_inputs, self.input_paths, strict=True), start=1):
            output = completed.get(source.resolve(strict=True))
            if output is None:
                missing.append(str(frame.frame_id))
                continue
            output = output.resolve(strict=True)
            if self.output_directory not in output.parents:
                raise KrakenBridgeError(f"Нейросеть вернула результат вне рабочей папки: {output.name}")
            if output in used:
                raise KrakenBridgeError("Одна маска назначена нескольким кадрам")
            used.add(output)
            _validate_binary_png(output)
            try:
                position = int(frame_positions.get(frame.frame_id, index - 1))
            except TypeError, ValueError:
                position = index - 1
            if position < 0:
                raise KrakenBridgeError(f"Frame {frame.frame_id} has an invalid negative filename position")
            destination = self.output_directory / f"{index:06d}_{frame.x}_{frame.y}_{position}.png"
            if destination.is_symlink():
                raise KrakenBridgeError(f"Invalid output destination: {destination.name}")
            if destination.exists() and _sha256(destination) != _sha256(output):
                raise KrakenBridgeError(f"Refusing to overwrite staged output: {destination.name}")
            copies.append((str(frame.frame_id), output, destination))
        if missing:
            raise KrakenBridgeError(
                f"NeuralImage ещё не обработал {len(missing)} кадр(ов). Завершите распознавание и повторите возврат."
            )
        outputs: list[PluginFrameOutput] = []
        for index, (frame_id, output, destination) in enumerate(copies, start=1):
            if not destination.exists():
                _atomic_copy(output, destination)
            outputs.append(
                PluginFrameOutput(
                    output_id=f"{self.manifest.job_id}:neuralimage:{index}",
                    frame_id=frame_id,
                    relative_path=destination.relative_to(self.staging_root).as_posix(),
                    sha256=_sha256(destination),
                    media_type="image/png",
                    role="binary-image",
                )
            )
        return self._success_result(outputs, {"mode": "interactive"})

    def run_interactive(self) -> None:
        """Open the full NeuralImage window for this job's frames and pinned model.

        The person recognizes with the regular desktop machinery (its workers,
        progress bars and settings), then returns results through the Kraken menu.
        """
        from PyQt6.QtGui import QAction, QKeySequence
        from PyQt6.QtWidgets import QMainWindow, QMessageBox

        from .controller import AppController
        from .lib.data_interfaces import WorkMode

        model, _ = self._verified_model()
        self._materialize_server_frames()

        controller = AppController(ui_only=False)
        presenter = getattr(controller, "main_window_presenter", None)
        window = getattr(presenter, "view", None)
        state = getattr(presenter, "main_window_state", None)
        if presenter is None or not isinstance(window, QMainWindow) or state is None:
            raise KrakenBridgeError("NeuralImage interactive recognition requires the full desktop presenter")

        completed: dict[Path, Path] = {}
        sources = set(self.input_paths)

        def capture_metrics(payload: object) -> None:
            if not isinstance(payload, dict) or payload.get("type") != "recognition_completed":
                return
            try:
                source = Path(str(payload["source_path"])).resolve(strict=True)
                output = Path(str(payload["output_path"])).resolve(strict=True)
            except KeyError, OSError, ValueError:
                logging.getLogger(__name__).warning("Invalid recognition completion event", exc_info=True)
                return
            if source not in sources or masks_directory not in output.parents:
                return
            completed[source] = output
            try:
                self._write_progress(len(completed))
            except OSError:
                logging.getLogger(__name__).warning("Could not publish recognition progress", exc_info=True)

        frames_directory = self.staging_root / "inputs"
        masks_directory = self.output_directory / "masks"
        if masks_directory.is_symlink() or masks_directory.resolve().parent != self.output_directory:
            raise KrakenBridgeError("Mask directory escapes staging")
        masks_directory.mkdir(exist_ok=True)
        presenter.message_bus.subscribe("metrics", capture_metrics)
        presenter.kraken_recognition_inputs = self.input_paths
        window.rb_recognition.click()
        window.set_source_path(str(frames_directory))
        window.set_result_path(str(masks_directory))
        window.lbl_source.setEnabled(False)
        window.lbl_result.setEnabled(False)
        presenter.settings_panel.recognition_binarize_output_check_box.setChecked(True)
        presenter.settings_panel.recognition_binarize_output_check_box.setEnabled(False)
        window.model_path.setText(str(model))
        window.model_path.setEnabled(False)
        state.work_mode = WorkMode.recognition_only.value
        state.source_folder = str(frames_directory)
        state.result_folder = str(masks_directory)
        state.model_path = str(model)

        menu = _add_kraken_menu(window)
        action = QAction("Вернуть результаты в Kraken", window)
        action.setShortcut(QKeySequence("Ctrl+Shift+Return"))

        def return_results() -> None:
            try:
                if Path(window.model_path.text()).resolve() != model:
                    raise KrakenBridgeError("Модель не соответствует заданию Kraken")
                self.write_result(self._collect_interactive_result(completed.copy()))
            except Exception as exc:
                QMessageBox.critical(window, "Kraken", f"Не удалось вернуть результаты:\n{exc}")
                return
            action.setEnabled(False)
            window.allow_close()

        action.triggered.connect(return_results)
        menu.addAction(action)
        setattr(window, "_kraken_return_action", action)
        from kraken_inspector.live_host import plugin_live_control

        with plugin_live_control("neuralimage"):
            controller.exec()

    def run_headless(
        self,
    ) -> PluginResultManifest | PluginResultPublicationV2:
        try:
            options = HeadlessOptions.from_session(self)
            outputs, applied_threshold = _run_recognition(self, options)
            provenance = options.provenance()
            provenance["applied_threshold"] = applied_threshold
            if self.manifest.operation == PluginOperation.GENERATE_FRAME_CONFIDENCE.value:
                provenance["confidence_save_mode"] = "separate_grayscale"
            result = self._success_result(outputs, provenance)
        except Exception as exc:
            result = self.failed_result(exc)
        return self.write_result(result)


def _validate_binary_png(path: Path) -> None:
    from PIL import Image

    if path.is_symlink() or not path.is_file():
        raise KrakenBridgeError(f"NeuralImage output is not a regular file: {path.name}")
    with Image.open(path) as image:
        image.load()
        if image.format != "PNG" or image.mode != "L":
            raise KrakenBridgeError("NeuralImage managed output must be a one-channel PNG")
        histogram = image.histogram()
    if any(histogram[index] for index in range(1, 255)):
        raise KrakenBridgeError("NeuralImage managed output contains values other than 0 and 255")


def _run_recognition(
    session: NeuralImageKrakenSession,
    options: HeadlessOptions,
) -> tuple[list[PluginFrameOutput], float | None]:
    # Heavy ML imports remain behind the headless execution boundary so CLI
    # validation and standalone UI startup do not eagerly load torch.
    from .lib.data_interfaces import RecognitionParameters
    from .lib.message_bus import MessageBus

    native_directory = session.output_directory / ".neuralimage-native"
    if native_directory.is_symlink():
        raise KrakenBridgeError("Native output directory must not be a symbolic link")
    native_directory.mkdir(exist_ok=True)
    native_directory = native_directory.resolve(strict=True)
    if native_directory.parent != session.output_directory:
        raise KrakenBridgeError("Native output directory escapes staging")

    completed: dict[Path, Path] = {}
    phase_totals = {"prepare": 0.0, "predict": 0.0, "save": 0.0}
    timed_frames = 0
    bus = MessageBus()
    progress_path = session.staging_root / "progress.json"
    total_frames = len(session.frame_inputs)

    def publish_progress() -> None:
        payload = {
            "job_id": session.manifest.job_id,
            "completed": len(completed),
            "total": total_frames,
            "fraction": min(0.99, len(completed) / total_frames),
        }
        if timed_frames:
            payload["average_phase_ms"] = {
                phase: round(duration / timed_frames, 2) for phase, duration in phase_totals.items()
            }
        _atomic_text(progress_path, json.dumps(payload))

    publish_progress()

    def capture_metrics(payload: object) -> None:
        nonlocal timed_frames
        if not isinstance(payload, dict) or payload.get("type") != "recognition_completed":
            return
        try:
            source = Path(str(payload["source_path"])).resolve(strict=session.server_source is None)
            output = Path(str(payload["output_path"])).resolve(strict=True)
        except KeyError, OSError:
            return
        completed[source] = output
        timings = payload.get("timings_ms")
        if isinstance(timings, Mapping) and all(
            isinstance(timings.get(phase), (int, float))
            and not isinstance(timings.get(phase), bool)
            and math.isfinite(float(timings[phase]))
            and float(timings[phase]) >= 0
            for phase in phase_totals
        ):
            timed_frames += 1
            for phase in phase_totals:
                phase_totals[phase] += float(timings[phase])
        publish_progress()

    bus.subscribe("metrics", capture_metrics)
    parameters = RecognitionParameters(
        source_files=list(session.input_paths),
        result_folder=native_directory,
        model=options.model_path,
        part_size=options.patch_size,
        batch_size=options.batch_size,
        overlap=options.overlap,
        recognition_multiprocessing_enabled=False,
        binarize_output=True,
        use_auto_threshold=options.use_auto_threshold,
        threshold=options.threshold,
        postprocess_enabled=options.postprocess_enabled,
        postprocess_kernel_size=options.postprocess_kernel_size,
        recognition_tta_enabled=options.tta,
        confidence_tta_enabled=options.confidence_tta,
        confidence_save_mode="separate_grayscale"
        if session.manifest.operation == PluginOperation.GENERATE_FRAME_CONFIDENCE.value
        else "off",
        lossless_binary_png=True,
    )
    remote_address = os.environ.get("NEURALIMAGE_SERVER_URL")
    if os.environ.get("NEURALIMAGE_REMOTE_ONLY") and not remote_address:
        from PyQt6.QtCore import QSettings

        remote_address = str(QSettings("INME", "NeuralImage").value("execution/url", "http://localhost:8765"))
    if remote_address is not None:
        if session.server_source is not None:
            raise KrakenBridgeError("Remote compute does not support Kraken server streams")
        from .remote.managed import run_recognition

        applied_threshold = run_recognition(parameters, bus, remote_address, session.manifest.job_id)
    else:
        from .model.NeuralNetwork.model_train_and_recognition import NeuralRecognizer

        if session.server_source is not None:
            recognizer = NeuralRecognizer(parameters, bus, asset_source=session.server_source)
        else:
            recognizer = NeuralRecognizer(parameters, bus)
        recognizer.run(multithreading=False)
        applied_threshold = getattr(recognizer, "_resolved_output_threshold", options.threshold)

    outputs: list[PluginFrameOutput] = []
    frame_positions = dict(session.manifest.parameters.get("frame_positions", {}))
    for index, (frame, source) in enumerate(zip(session.frame_inputs, session.input_paths, strict=True), start=1):
        native = completed.get(source.resolve(strict=session.server_source is None))
        if native is None:
            raise KrakenBridgeError(f"Inference did not produce a result for frame {frame.frame_id}")
        confidence_output = session.manifest.operation == PluginOperation.GENERATE_FRAME_CONFIDENCE.value
        if confidence_output:
            from .model.NeuralNetwork.recognition_pipeline_parts.imgsew import _confidence_output_root

            candidate = _confidence_output_root(native_directory) / source.with_suffix(".jpg").name
            if not candidate.is_file():
                raise KrakenBridgeError(f"Модель не создала confidence для кадра {frame.frame_id}")
            native = _contained_file(session.staging_root, candidate.relative_to(session.staging_root).as_posix())
        if session.output_directory not in native.parents:
            raise KrakenBridgeError("Inference returned an output outside its staging directory")
        if not confidence_output:
            _validate_binary_png(native)
        else:
            from PIL import Image

            with Image.open(native) as confidence_image:
                if confidence_image.format != "JPEG" or confidence_image.mode != "L":
                    raise KrakenBridgeError("Confidence должен быть одноканальным изображением JPEG")
        try:
            position = int(frame_positions.get(frame.frame_id, index - 1))
        except TypeError, ValueError:
            position = index - 1
        if position < 0:
            raise KrakenBridgeError(f"Frame {frame.frame_id} has an invalid negative filename position")
        destination = session.output_directory / (
            f"{index:06d}_{frame.x}_{frame.y}_{position}{'.jpg' if confidence_output else '.png'}"
        )
        _atomic_copy(native, destination)
        if not confidence_output:
            _validate_binary_png(destination)
        outputs.append(
            PluginFrameOutput(
                output_id=f"{session.manifest.job_id}:neuralimage:{index}",
                frame_id=frame.frame_id,
                relative_path=destination.relative_to(session.staging_root).as_posix(),
                sha256=_sha256(destination),
                media_type="image/jpeg" if confidence_output else "image/png",
                role="confidence" if confidence_output else "binary-image",
            )
        )
    return outputs, None if applied_threshold is None else float(applied_threshold)


@dataclass(frozen=True, slots=True)
class NeuralImageWorkspaceSession:
    context: WorkspacePluginContextV1
    images_directory: Path
    cif_directory: Path
    output_directory: Path
    result_manifest_path: Path

    @classmethod
    def load(cls, context_path: str | os.PathLike[str]) -> "NeuralImageWorkspaceSession":
        raw = Path(context_path)
        if raw.is_symlink():
            raise KrakenBridgeError("Workspace context must not be a symbolic link")
        try:
            context = WorkspacePluginContextV1.read(raw.resolve(strict=True))
            images = Path(context.input_directories["images"]).resolve(strict=True)
            cif = Path(context.input_directories["cif"]).resolve(strict=True)
            output = Path(context.proposed_output_directory).resolve(strict=True)
        except (KeyError, OSError, UnicodeError, ValueError) as exc:
            raise KrakenBridgeError(f"Invalid NeuralImage workspace context: {exc}") from exc
        if context.plugin_id != "neuralimage":
            raise KrakenBridgeError("Workspace context is not intended for NeuralImage")
        if context.operation != PluginOperation.TRAIN_MODEL.value:
            raise KrakenBridgeError(f"Interactive NeuralImage does not support {context.operation!r}")
        if not images.is_dir() or not cif.is_dir() or not output.is_dir():
            raise KrakenBridgeError("NeuralImage workspace directories are unavailable")
        result_path = Path(context.result_manifest_path).resolve(strict=False)
        if result_path.exists() or result_path.is_symlink():
            raise KrakenBridgeError("Workspace result manifest already exists")
        return cls(context, images, cif, output, result_path)

    def attach(self, controller: object) -> None:
        from PyQt6.QtGui import QAction, QKeySequence
        from PyQt6.QtWidgets import QMainWindow, QMessageBox

        presenter = getattr(controller, "main_window_presenter", None)
        window = getattr(presenter, "view", None)
        state = getattr(presenter, "main_window_state", None)
        if not isinstance(window, QMainWindow) or state is None:
            raise KrakenBridgeError("NeuralImage workspace mode requires the full desktop presenter")
        window.set_jpg_path(str(self.images_directory))
        window.set_label_path(str(self.cif_directory))
        window.set_result_path(str(self.output_directory))
        state.sample_folder = str(self.images_directory)
        state.label_folder = str(self.cif_directory)
        state.result_folder = str(self.output_directory)
        menu = _add_kraken_menu(window)
        action = QAction("Вернуть результаты в Kraken", window)
        action.setShortcut(QKeySequence("Ctrl+Shift+Return"))

        def return_results() -> None:
            try:
                selected_text = str(window.lbl_result.text()).strip()
                selected = Path(selected_text).expanduser()
                if not selected.is_absolute() or selected.is_symlink():
                    raise KrakenBridgeError("Папка результата должна быть абсолютным обычным каталогом")
                selected = selected.resolve(strict=True)
                outputs = tuple(path for path in selected.rglob("*") if path.is_file() and not path.is_symlink())
                if not outputs:
                    raise KrakenBridgeError("В папке результата нет модели, checkpoint или отчёта")
                WorkspacePluginResultV1(
                    run_id=self.context.run_id,
                    plugin_id="neuralimage",
                    operation=self.context.operation,
                    outcome=PluginJobOutcome.SUCCEEDED.value,
                    output_directory=str(selected),
                    provenance={
                        "plugin_version": APP_VERSION,
                        "file_count": len(outputs),
                        "parameters": _training_parameters(selected),
                    },
                ).write(self.result_manifest_path)
            except Exception as exc:
                QMessageBox.critical(
                    window,
                    "Kraken",
                    f"Не удалось вернуть результат:\n{exc}",
                )
                return
            QMessageBox.information(
                window,
                "Kraken",
                "Модель и отчёты переданы Kraken. NeuralImage можно закрыть.",
            )
            window.close()

        action.triggered.connect(return_results)
        menu.addAction(action)
        setattr(window, "_kraken_return_action", action)


class NeuralImageTrainSession:
    """Interactive training job. The model is returned from the job workspace."""

    def __init__(
        self,
        manifest: PluginJobManifest | PluginJobManifestV2,
        staging_root: Path,
        result_manifest_path: Path,
    ) -> None:
        self.manifest = manifest
        self.staging_root = staging_root
        self.result_manifest_path = result_manifest_path
        self.output_directory = staging_root / "outputs"
        self.dataset_source: DatasetStreamSource | None = None

    @classmethod
    def load(
        cls,
        *,
        job_manifest: str | os.PathLike[str],
        result_manifest: str | os.PathLike[str],
        staging_root: str | os.PathLike[str],
    ) -> "NeuralImageTrainSession":
        root = _root(staging_root)
        job_path = _direct_child(root, job_manifest, exists=True)
        result_path = _direct_child(root, result_manifest, exists=False)
        if result_path.exists() or result_path.is_symlink():
            raise KrakenBridgeError("Kraken result manifest already exists")
        try:
            manifest = parse_plugin_job_json(job_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            raise KrakenBridgeError(f"Invalid Kraken job manifest: {exc}") from exc
        if manifest.operation != PluginOperation.TRAIN_MODEL.value:
            raise KrakenBridgeError(f"NeuralImage training does not support {manifest.operation!r}")
        output_directory = root / "outputs"
        output_directory.mkdir(exist_ok=True)
        return cls(manifest, root, result_path)

    def publish_model(self, selected_model: Path | None = None) -> PluginResultManifest | PluginResultPublicationV2:
        models = tuple(
            path
            for path in self.output_directory.rglob("*")
            if path.is_file()
            and not path.is_symlink()
            and path.suffix.casefold() in {".onnx", ".pt", ".pth", ".h5", ".keras"}
        )
        if not models:
            raise KrakenBridgeError("В папке результата нет модели")
        if selected_model is not None:
            selected = selected_model.resolve(strict=True)
            if selected not in {path.resolve(strict=True) for path in models}:
                raise KrakenBridgeError("Select a model inside the job output directory")
            models = (selected,)
        if len(models) != 1:
            raise KrakenBridgeError("Select the model to return to Kraken")
        parameters = _training_parameters(models[0].parent)
        # Both manifest versions require at least one input.
        source = self.manifest.inputs[0]
        outputs = tuple(
            PluginFrameOutput(
                output_id=f"{self.manifest.job_id}:model:{index}",
                frame_id=source.frame_id or self.manifest.job_id,
                relative_path=path.resolve(strict=True).relative_to(self.staging_root).as_posix(),
                sha256=_sha256(path),
                media_type="application/octet-stream",
                role="model",
            )
            for index, path in enumerate(models, start=1)
        )
        if isinstance(self.manifest, PluginJobManifestV2):
            result = PluginResultPublicationV2(
                job_id=self.manifest.job_id,
                publication_id=str(uuid4()),
                sequence=1,
                plugin_id="neuralimage",
                plugin_version=APP_VERSION,
                final=True,
                applied_parameters=parameters,
                outputs=tuple(
                    PluginAsset(
                        asset_id=output.output_id,
                        role="model",
                        scope=PluginAssetScope.FRAME,
                        relative_path=output.relative_path,
                        sha256=output.sha256,
                        media_type=output.media_type,
                        frame_id=source.frame_id,
                        x=source.x,
                        y=source.y,
                    )
                    for output in outputs
                ),
            )
        else:
            result = PluginResultManifest(
                job_id=self.manifest.job_id,
                outcome=PluginJobOutcome.SUCCEEDED.value,
                plugin_id="neuralimage",
                plugin_version=APP_VERSION,
                outputs=outputs,
                applied_parameters=parameters,
            )
        _atomic_text(self.result_manifest_path, result.to_json())
        return result

    def prepare_dataset(self, *, max_members=100000, max_unpacked_bytes=64 * 1024**3) -> tuple[Path, Path]:
        from contextlib import ExitStack
        from zipfile import ZipFile
        import stat
        from kraken_core.safe_files import (
            contained_path,
            ensure_regular_directory,
            make_contained_directories,
            open_exclusive_write,
            open_regular_read,
        )

        inputs = tuple(self.manifest.inputs)
        if len(inputs) != 1 or inputs[0].media_type != "application/zip":
            raise KrakenBridgeError("Training requires a published dataset ZIP")
        if getattr(self.manifest, "parameters", {}).get("input_transport") == "server":
            from kraken_core.asset_source import ServerAssetSource
            from neuralimage.infrastructure.dataset_source import DatasetStreamSource

            if not isinstance(self.manifest, PluginJobManifest):
                raise KrakenBridgeError("Server dataset streams require the frame job protocol")
            source = ServerAssetSource(
                str(self.manifest.parameters.get("server_url", "")),
                self.manifest.job_id,
                {item.relative_path: item for item in inputs},
                os.environ.get("KRAKEN_ASSET_TOKEN", ""),
            )
            self.dataset_source = DatasetStreamSource.load(
                source, inputs[0].relative_path, self.staging_root / "dataset"
            )
            for directory in (self.dataset_source.image_root, self.dataset_source.label_root):
                directory.mkdir(parents=True, exist_ok=True)
            return self.dataset_source.image_root, self.dataset_source.label_root
        archive = _contained_file(self.staging_root, inputs[0].relative_path)
        destination = self.staging_root / "dataset"
        destination.mkdir(exist_ok=False)
        ensure_regular_directory(destination)
        with ExitStack() as stack:
            archive_file = stack.enter_context(open_regular_read(archive, root=self.staging_root))
            digest = hashlib.file_digest(archive_file, "sha256").hexdigest()
            if digest != inputs[0].sha256:
                raise KrakenBridgeError("Dataset checksum does not match the job")
            archive_file.seek(0)
            stream = stack.enter_context(ZipFile(archive_file))
            members = stream.infolist()
            if len(members) > max_members or sum(member.file_size for member in members) > max_unpacked_bytes:
                raise KrakenBridgeError(
                    "Staged dataset exceeds member/expanded-byte limits; use partitioned or streamed inputs"
                )
            names: set[str] = set()
            files = set()
            for member in members:
                name = safe_relative_path(member.filename.rstrip("/"))
                if stat.S_ISLNK(member.external_attr >> 16) or name.casefold() in names:
                    raise KrakenBridgeError("Dataset contains symbolic links or duplicate paths")
                names.add(name.casefold())
                if not member.is_dir():
                    files.add(name.casefold())
            for name in names:
                parts = tuple(name.split("/"))
                if any("/".join(parts[:index]) in files for index in range(1, len(parts))):
                    raise KrakenBridgeError("Dataset file/directory paths conflict")
            for member in members:
                parts = tuple(safe_relative_path(member.filename.rstrip("/")).split("/"))
                if member.is_dir():
                    make_contained_directories(destination, parts)
                    continue
                make_contained_directories(destination, parts[:-1])
                target = contained_path(destination, parts)
                with stream.open(member) as source, open_exclusive_write(target) as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
        images, labels = destination / "images", destination / "cif"
        pairs = [(path, labels / f"{path.stem}.cif") for path in images.glob("*") if path.is_file()]
        if not pairs or any(not label.is_file() for _image, label in pairs):
            raise KrakenBridgeError("Dataset must contain images and matching CIF labels")
        return images, labels

    def run_headless(self):
        from neuralimage.managed_training import run_training

        return run_training(self)

    def run_interactive(self) -> None:
        from neuralimage.controller import AppController
        from PyQt6.QtGui import QAction, QKeySequence
        from PyQt6.QtWidgets import QFileDialog, QMainWindow, QMessageBox

        images, labels = self.prepare_dataset()
        controller = AppController(ui_only=False)
        presenter = getattr(controller, "main_window_presenter", None)
        window = getattr(presenter, "view", None)
        if presenter is None or not isinstance(window, QMainWindow):
            raise KrakenBridgeError("NeuralImage training requires the desktop window")
        from neuralimage.lib.data_interfaces import WorkMode

        training_mode = getattr(window, "rb_train_only", None)
        if training_mode is not None:
            training_mode.click()
        window.set_result_path(str(self.output_directory))
        window.set_jpg_path(str(images))
        window.set_label_path(str(labels))
        state = presenter.main_window_state
        state.work_mode = WorkMode.train_only.value
        state.sample_folder = str(images)
        state.label_folder = str(labels)
        state.result_folder = str(self.output_directory)
        presenter.kraken_dataset_source = self.dataset_source
        presenter.kraken_training_output_directory = self.output_directory
        if self.dataset_source is not None:
            presenter._calculate_expected_samples()
        menu = _add_kraken_menu(window)
        action = QAction("Вернуть модель в Kraken", window)
        action.setShortcut(QKeySequence("Ctrl+Shift+Return"))

        def return_model() -> None:
            try:
                models = tuple(
                    path
                    for path in self.output_directory.rglob("*")
                    if path.is_file() and path.suffix.casefold() in {".onnx", ".pt", ".pth", ".h5", ".keras"}
                )
                selected = None
                if len(models) > 1:
                    filename, _filter = QFileDialog.getOpenFileName(
                        window,
                        "Модель для Kraken",
                        str(self.output_directory),
                        "Модели (*.onnx *.pt *.pth *.h5 *.keras)",
                    )
                    if not filename:
                        return
                    selected = Path(filename)
                self.publish_model(selected)
            except Exception as exc:
                QMessageBox.critical(window, "Kraken", f"Не удалось вернуть модель:\n{exc}")
                return
            QMessageBox.information(window, "Kraken", "Модель передана Kraken. NeuralImage можно закрыть.")
            window.close()

        action.triggered.connect(return_model)
        menu.addAction(action)
        setattr(window, "_kraken_return_action", action)
        from kraken_inspector.live_host import plugin_live_control

        with plugin_live_control("neuralimage"):
            controller.exec()


def load_session_from_values(
    *,
    job_manifest: str | None,
    result_manifest: str | None,
    staging_root: str | None,
    environ: Mapping[str, str] | None = None,
) -> NeuralImageKrakenSession | NeuralImageTrainSession | None:
    environment = os.environ if environ is None else environ
    values = {
        "job_manifest": job_manifest or environment.get(JOB_ENV),
        "result_manifest": result_manifest or environment.get(RESULT_ENV),
        "staging_root": staging_root or environment.get(STAGING_ENV),
    }
    if not any(values.values()):
        return None
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise KrakenBridgeError("Incomplete Kraken bridge configuration: " + ", ".join(missing))
    try:
        preview = parse_plugin_job_json(Path(str(values["job_manifest"])).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise KrakenBridgeError(f"Invalid Kraken job manifest: {exc}") from exc
    if preview.operation == PluginOperation.TRAIN_MODEL.value:
        return NeuralImageTrainSession.load(
            job_manifest=str(values["job_manifest"]),
            result_manifest=str(values["result_manifest"]),
            staging_root=str(values["staging_root"]),
        )
    return NeuralImageKrakenSession.load(
        job_manifest=str(values["job_manifest"]),
        result_manifest=str(values["result_manifest"]),
        staging_root=str(values["staging_root"]),
    )


__all__ = [
    "HeadlessOptions",
    "KrakenBridgeError",
    "NeuralImageKrakenSession",
    "NeuralImageWorkspaceSession",
    "load_session_from_values",
]
