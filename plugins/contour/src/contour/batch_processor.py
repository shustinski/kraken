from __future__ import annotations

import contextlib
import logging
import multiprocessing as mp
import os
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field, replace
from queue import Empty
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from kraken_core.asset_source import AssetDownloadProfile
from PyQt6.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal

from .application.processing import (
    BatchFrameTiming,
    BatchImageMetadata,
    BatchImageResult,
    ContourExtractionSettings,
    DisplaySettings,
    SaveOptions,
)
from .application.use_cases.processing import process_image_path as run_image_processing
from .batch_worker import BatchChunkRequest, BatchChunkResult, configure_worker_runtime, process_batch_chunk
from .i18n import active_language, tr
from .infrastructure.profiling import (
    batch_recognition_group_size,
    batch_recognition_profiling_enabled,
    profiling_top_lines,
    write_profile_report,
)
from .pipeline import PreprocessingPipeline

_LOGGER = logging.getLogger(__name__)

_MB = 1024 * 1024
# With BLAS limited to one thread a worker commits ~70 MB after import and
# peaks near 220 MB on a 2000x2000 frame; leave room for heavier pipelines.
_DEFAULT_WORKER_MEMORY_MB = 512
# Thread-pool sizes read by numpy's OpenBLAS (and other native math libraries)
# when they load. OpenBLAS commits a buffer per thread at import, ~750 MB per
# process on a 32-core machine, which workers never use: they run one frame
# at a time and parallelism comes from the process pool.
_WORKER_NATIVE_THREAD_VARS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def limit_worker_native_threads() -> None:
    """Make spawned batch workers load native math libraries single-threaded.

    Spawned workers inherit this process's environment and import numpy while
    unpickling their task, before any pool initializer runs, so the limit has
    to be set here before the pool starts. Values the user set are kept.
    """
    for name in _WORKER_NATIVE_THREAD_VARS:
        os.environ.setdefault(name, "1")
# Headroom left for the UI process, the multiprocessing manager and the OS.
_DEFAULT_MEMORY_RESERVE_MB = 2048


def _env_megabytes(name: str, default: int) -> int:
    with contextlib.suppress(ValueError, TypeError):
        return max(1, int(os.environ.get(name, str(default))))
    return default


def _available_memory_bytes() -> int | None:
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def memory_limited_worker_count(
    requested: int,
    *,
    available_bytes: int | None,
    per_worker_bytes: int | None = None,
    reserve_bytes: int | None = None,
) -> int:
    """Cap the worker count so every worker fits in currently available RAM.

    ``cpu_count()`` alone over-subscribes memory on many-core machines: each
    spawned worker holds its own copy of the vision stack, so 32 workers can
    need more RAM than the machine has and push the system into swap.
    """
    requested = max(1, int(requested))
    if available_bytes is None:
        return requested
    if per_worker_bytes is None:
        per_worker_bytes = _env_megabytes("CONTOUR_BATCH_WORKER_MEMORY_MB", _DEFAULT_WORKER_MEMORY_MB) * _MB
    if reserve_bytes is None:
        reserve_bytes = _env_megabytes("CONTOUR_BATCH_MEMORY_RESERVE_MB", _DEFAULT_MEMORY_RESERVE_MB) * _MB
    budget = max(0, int(available_bytes) - int(reserve_bytes))
    fitting = budget // max(1, int(per_worker_bytes))
    return max(1, min(requested, int(fitting)))


@dataclass(slots=True)
class BatchRunSummary:
    """Per-run statistics kept for the final log line.

    Holds only timings and utilization, never per-frame polygons: those are
    already delivered through ``signals.result`` and keeping another copy for
    the whole run grows the UI process with every processed frame.
    """

    timings: list[BatchFrameTiming] = field(default_factory=list)
    utilizations: list[float] = field(default_factory=list)

    def add(self, chunk: BatchChunkResult) -> None:
        self.timings.extend(item.timing for item in chunk.metadata if item.error is None)
        diagnostics = chunk.diagnostics
        if diagnostics is not None and diagnostics.frame_count > 0:
            self.utilizations.append(diagnostics.utilization)


@dataclass(slots=True)
class BatchRecognitionProfile:
    group_size: int = 50
    started_at: float = field(default_factory=perf_counter)
    completed: int = 0
    group_start: int = 1
    errors: int = 0
    timings: list[BatchFrameTiming] = field(default_factory=list)
    function_stats: dict[tuple[str, int, str], list[float]] = field(default_factory=dict)
    asset_profiles: list[AssetDownloadProfile] = field(default_factory=list)
    slowest_load_path: str = ""
    slowest_load_ms: float = 0.0

    def add_chunk(self, chunk: BatchChunkResult, *, now: float | None = None) -> str | None:
        if not chunk.metadata:
            return None
        for item in chunk.metadata:
            self.completed += 1
            if item.error:
                self.errors += 1
            else:
                self.timings.append(item.timing)
                if item.timing.image_loading_ms > self.slowest_load_ms:
                    self.slowest_load_ms = item.timing.image_loading_ms
                    self.slowest_load_path = item.image_path
        for key, calls, primitive_calls, own_seconds, cumulative_seconds in chunk.function_stats:
            totals = self.function_stats.setdefault(key, [0.0, 0.0, 0.0, 0.0])
            totals[0] += calls
            totals[1] += primitive_calls
            totals[2] += own_seconds
            totals[3] += cumulative_seconds
        self.asset_profiles.extend(chunk.asset_profiles)
        if self.completed - self.group_start + 1 < self.group_size:
            return None
        return self.finish(now=now)

    def finish(self, *, now: float | None = None) -> str | None:
        count = self.completed - self.group_start + 1
        if count <= 0:
            return None
        finished_at = perf_counter() if now is None else now
        wall_seconds = max(1e-6, finished_at - self.started_at)
        timings = self.timings
        success_count = len(timings)

        def average(name: str) -> str:
            return f"{sum(getattr(timing, name) for timing in timings) / max(1, success_count):.1f}"

        summary = _diagnostic_line(
            "batch_recognition_profile",
            frames=f"{self.group_start}-{self.completed}",
            count=count,
            successful=success_count,
            errors=self.errors,
            wall_ms=f"{wall_seconds * 1000:.1f}",
            throughput_fps=f"{count / wall_seconds:.2f}",
            avg_frame_ms=average("total_frame_ms"),
            max_frame_ms=f"{max((timing.total_frame_ms for timing in timings), default=0.0):.1f}",
            avg_load_ms=average("image_loading_ms"),
            max_load_ms=f"{self.slowest_load_ms:.1f}",
            slowest_load_image=repr(self.slowest_load_path),
            avg_threshold_ms=average("threshold_ms"),
            avg_morphology_ms=average("morphology_ms"),
            avg_contour_ms=average("contour_extraction_ms"),
            avg_postprocessing_ms=average("postprocessing_ms"),
            avg_save_ms=average("saving_ms"),
        )
        ranked = sorted(self.function_stats.items(), key=lambda item: item[1][3], reverse=True)
        top_lines = profiling_top_lines("batch_recognition", 20)
        lines = [summary, "[contour batch functions] sort=cumulative calls own_ms cumulative_ms function"]
        for (filename, line, name), (calls, _primitive, own, cumulative) in ranked[:top_lines]:
            lines.append(f"{int(calls):7d} {own * 1000:9.1f} {cumulative * 1000:13.1f} {filename}:{line}({name})")
        if self.asset_profiles:
            transfers = self.asset_profiles
            def server_average(name: str) -> str:
                values = [value for item in transfers if (value := getattr(item, name)) is not None]
                return f"{sum(values) / len(values):.1f}" if values else "n/a"

            def server_value(item: AssetDownloadProfile, name: str) -> str:
                value = getattr(item, name)
                return "n/a" if value is None else f"{value:.1f}"

            lines.append(
                "[contour asset downloads] "
                f"count={len(transfers)} bytes={sum(item.bytes_received for item in transfers)} "
                f"avg_headers_ms={sum(item.headers_ms for item in transfers) / len(transfers):.1f} "
                f"avg_body_ms={sum(item.body_ms for item in transfers) / len(transfers):.1f} "
                f"avg_read_ms={sum(item.read_ms for item in transfers) / len(transfers):.1f} "
                f"avg_hash_ms={sum(item.hash_ms for item in transfers) / len(transfers):.1f} "
                f"avg_decode_ms={sum(item.decode_ms for item in transfers) / len(transfers):.1f} "
                f"avg_server_prepare_ms={server_average('server_prepare_ms')} "
                f"avg_server_auth_ms={server_average('server_auth_ms')} "
                f"avg_server_manifest_ms={server_average('server_manifest_ms')} "
                f"avg_server_metadata_ms={server_average('server_metadata_ms')} "
                f"avg_server_stream_setup_ms={server_average('server_stream_setup_ms')}"
            )
            for item in sorted(transfers, key=lambda value: value.headers_ms + value.body_ms, reverse=True)[:5]:
                lines.append(
                    "[contour asset download] "
                    f"id={item.transfer_id or 'n/a'} path={item.relative_path!r} "
                    f"bytes={item.bytes_received} headers_ms={item.headers_ms:.1f} "
                    f"body_ms={item.body_ms:.1f} read_ms={item.read_ms:.1f} "
                    f"hash_ms={item.hash_ms:.1f} "
                    f"server_prepare_ms={server_value(item, 'server_prepare_ms')} "
                    f"server_auth_ms={server_value(item, 'server_auth_ms')} "
                    f"server_manifest_ms={server_value(item, 'server_manifest_ms')} "
                    f"server_metadata_ms={server_value(item, 'server_metadata_ms')} "
                    f"server_stream_setup_ms={server_value(item, 'server_stream_setup_ms')} "
                    f"verify_ms={item.verify_ms:.1f} decode_ms={item.decode_ms:.1f} "
                    f"error={item.error or 'none'}"
                )
        report = "\n".join(lines)
        self.group_start = self.completed + 1
        self.started_at = finished_at
        self.errors = 0
        self.timings = []
        self.function_stats = {}
        self.asset_profiles = []
        self.slowest_load_path = ""
        self.slowest_load_ms = 0.0
        return report


def configure_batch_runtime() -> None:
    limit_worker_native_threads()
    cv2.setNumThreads(1)
    try:
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass


def process_image_path(
    image_path: str,
    pipeline_config: dict,
    contour_settings: ContourExtractionSettings,
    output_directory: str | None = None,
    save_options: SaveOptions | None = None,
    display_settings: DisplaySettings | None = None,
    pipeline: PreprocessingPipeline | None = None,
) -> BatchImageResult:
    return run_image_processing(
        image_path=image_path,
        pipeline_config=pipeline_config,
        contour_settings=contour_settings,
        output_directory=output_directory,
        save_options=save_options,
        display_settings=display_settings,
        pipeline=pipeline,
        include_images_in_result=False,
    )


class BatchQueueSignals(QObject):
    result = pyqtSignal(object)
    error = pyqtSignal(str, str)
    progress = pyqtSignal(int, int)
    finished = pyqtSignal()
    log = pyqtSignal(str)
    diagnostics = pyqtSignal(object)


def _batch_process_worker(
    file_queue,
    result_queue,
    cancel_event,
    pipeline_config: dict,
    contour_settings: ContourExtractionSettings,
    output_directory: str | None,
    save_options: SaveOptions,
    display_settings: DisplaySettings,
    ui_language: str,
) -> None:
    """Compatibility worker used by older tests; production batch uses chunks."""
    configure_worker_runtime()
    pipeline = PreprocessingPipeline.from_dict(pipeline_config)
    while not cancel_event.is_set():
        try:
            image_path = file_queue.get_nowait()
        except Empty:
            break

        result_queue.put(("log", tr("processing_log", language=ui_language, image_path=image_path)))
        try:
            result = process_image_path(
                image_path=image_path,
                pipeline_config=pipeline_config,
                contour_settings=contour_settings,
                output_directory=output_directory,
                save_options=save_options,
                display_settings=display_settings,
                pipeline=pipeline,
            )
            result_queue.put(("result", result))
        except Exception as exc:
            result_queue.put(("error", image_path, str(exc)))
        finally:
            result_queue.put(("progress", image_path))

    result_queue.put(("worker_done", mp.current_process().pid))


class BatchQueueRunnable(QRunnable):
    def __init__(
        self,
        image_paths: list[str],
        pipeline_config: dict,
        contour_settings: ContourExtractionSettings,
        output_directory: str | None,
        save_options: SaveOptions,
        display_settings: DisplaySettings,
        max_workers: int,
        ui_language: str,
        chunk_size: int = 16,
        progress_interval_seconds: float = 0.05,
        image_loader: Callable[[str], np.ndarray] | None = None,
        stop_grace_seconds: float = 10.0,
    ) -> None:
        super().__init__()
        self.image_paths = list(image_paths)
        self.stop_grace_seconds = max(0.0, float(stop_grace_seconds))
        self.image_loader = image_loader
        self.pipeline_config = dict(pipeline_config)
        self.contour_settings = replace(contour_settings)
        self.output_directory = output_directory
        self.save_options = replace(save_options)
        self.display_settings = replace(display_settings)
        self.max_workers = max(1, int(max_workers))
        self.chunk_size = max(1, int(chunk_size))
        self.ui_language = active_language(ui_language)
        self.progress_interval_seconds = max(0.05, float(progress_interval_seconds))
        self.signals = BatchQueueSignals()
        self._cancel_event: Any | None = None
        self._stop_requested = False
        self._stop_forwarded = False

    def stop(self) -> None:
        """Request cancellation; safe to call from the UI thread at any moment.

        Only a local flag is set here. The runner thread forwards it to the
        workers' manager Event: a manager call from the UI thread blocks it on
        IPC and raises once the runner has already shut the manager down.
        """
        self._stop_requested = True

    def _forward_stop(self) -> bool:
        """Runner thread: pass a requested stop to the workers once. Returns the stop state."""
        if self._stop_requested and not self._stop_forwarded and self._cancel_event is not None:
            self._stop_forwarded = True
            try:
                self._cancel_event.set()
            except (OSError, EOFError):
                _LOGGER.warning("Batch workers could not be told to stop; waiting for their chunks", exc_info=True)
        return self._stop_requested

    def run(self) -> None:
        configure_batch_runtime()
        completed = 0
        total = len(self.image_paths)
        started_at = perf_counter()
        last_progress_emit = 0.0
        last_emitted_completed = -1
        summary = BatchRunSummary()
        profile_functions = batch_recognition_profiling_enabled()
        recognition_profile = (
            BatchRecognitionProfile(group_size=batch_recognition_group_size(), started_at=started_at)
            if profile_functions
            else None
        )
        futures: dict[Any, int] = {}
        chunks = self._build_chunk_requests(profile_functions=profile_functions)

        manager = None
        try:
            context = mp.get_context("spawn")
            manager = context.Manager()
            self._cancel_event = manager.Event()
            progress_counter = manager.Value("i", 0)
            progress_lock = manager.Lock()
            self._forward_stop()
            requested_workers = min(self.max_workers, max(1, len(chunks)))
            available_bytes = _available_memory_bytes()
            worker_count = memory_limited_worker_count(requested_workers, available_bytes=available_bytes)
            self.signals.log.emit(
                _diagnostic_line(
                    "batch_start",
                    process_count=worker_count,
                    requested_processes=requested_workers,
                    available_mb="n/a" if available_bytes is None else available_bytes // _MB,
                    chunk_size=self.chunk_size,
                    chunks=len(chunks),
                    total=total,
                )
            )
            self.signals.progress.emit(0, total)
            last_emitted_completed = 0
            with ProcessPoolExecutor(
                max_workers=worker_count,
                mp_context=context,
                initializer=configure_worker_runtime,
            ) as executor:
                pending_chunks = deque(chunks)
                while pending_chunks and len(futures) < worker_count:
                    request = pending_chunks.popleft()
                    future = executor.submit(
                        process_batch_chunk,
                        request,
                        self._cancel_event,
                        progress_counter,
                        progress_lock,
                    )
                    futures[future] = request.chunk_id

                stop_deadline: float | None = None
                while futures:
                    done, _pending = wait(tuple(futures), timeout=0.05, return_when=FIRST_COMPLETED)
                    stopping = self._forward_stop()
                    if stopping and stop_deadline is None:
                        stop_deadline = perf_counter() + self.stop_grace_seconds
                    if stopping and not done and stop_deadline is not None and perf_counter() >= stop_deadline:
                        # Workers had their grace period; frames they still hold
                        # have no published CIF and are recomputed on Continue.
                        self.signals.log.emit(_diagnostic_line("batch_workers_terminated", active_chunks=len(futures)))
                        _terminate_workers(executor)
                        futures.clear()
                        break
                    live_completed = max(completed, int(progress_counter.value))
                    if live_completed != last_emitted_completed:
                        self.signals.progress.emit(live_completed, total)
                        last_emitted_completed = live_completed
                        last_progress_emit = perf_counter()
                    if not done:
                        now = perf_counter()
                        if now - last_progress_emit >= self.progress_interval_seconds:
                            self.signals.progress.emit(live_completed, total)
                            self.signals.diagnostics.emit(
                                {
                                    "type": "runtime",
                                    "completed": live_completed,
                                    "total": total,
                                    "active_chunks": len(futures),
                                    "queued_chunks": len(pending_chunks),
                                    "throughput_fps": live_completed / max(1e-6, now - started_at),
                                }
                            )
                            last_progress_emit = now
                        if stopping:
                            for future in futures:
                                future.cancel()
                            pending_chunks.clear()
                        continue

                    for future in done:
                        chunk_id = futures.pop(future)
                        try:
                            chunk_result = future.result()
                        except Exception as exc:
                            _LOGGER.exception("Batch chunk %s failed", chunk_id)
                            self.signals.error.emit("", f"Chunk {chunk_id} failed: {exc}")
                            chunk_result = BatchChunkResult(chunk_id=chunk_id)
                        summary.add(chunk_result)
                        if recognition_profile is not None:
                            report = recognition_profile.add_chunk(chunk_result)
                            if report is not None:
                                self.signals.log.emit(report)
                                write_profile_report(report)
                        for item in chunk_result.metadata:
                            completed += 1
                            if item.error:
                                _LOGGER.error("Batch item failed for %s: %s", item.image_path, item.error)
                                self.signals.error.emit(item.image_path, item.error)
                            else:
                                self.signals.result.emit(item)
                            live_completed = max(completed, int(progress_counter.value))
                            if live_completed != last_emitted_completed:
                                self.signals.progress.emit(live_completed, total)
                                last_emitted_completed = live_completed
                                last_progress_emit = perf_counter()
                        if chunk_result.diagnostics is not None:
                            self.signals.diagnostics.emit(chunk_result.diagnostics)
                            self.signals.log.emit(_format_chunk_diagnostics(chunk_result.diagnostics))
                        if not stopping and pending_chunks:
                            request = pending_chunks.popleft()
                            next_future = executor.submit(
                                process_batch_chunk,
                                request,
                                self._cancel_event,
                                progress_counter,
                                progress_lock,
                            )
                            futures[next_future] = request.chunk_id

                executor.shutdown(wait=True, cancel_futures=True)
            self._emit_summary(summary, completed, total, started_at)
        except Exception as exc:
            _LOGGER.exception("Batch processing failed")
            self.signals.error.emit("", str(exc))
            self.stop()
        finally:
            if recognition_profile is not None:
                report = recognition_profile.finish()
                if report is not None:
                    self.signals.log.emit(report)
                    write_profile_report(report)
            if manager is not None:
                with contextlib.suppress(Exception):
                    manager.shutdown()
            self.signals.finished.emit()

    def _build_chunk_requests(self, *, profile_functions: bool = False) -> list[BatchChunkRequest]:
        requests: list[BatchChunkRequest] = []
        settings_payload = self.contour_settings.to_dict()
        save_payload = self.save_options.to_dict()
        display_payload = self.display_settings.to_dict()
        start = 0
        while start < len(self.image_paths):
            # Give the final frames to individual workers. A fixed final chunk
            # otherwise leaves most processes idle behind one expensive frame.
            remaining = len(self.image_paths) - start
            size = 1 if remaining <= self.max_workers * self.chunk_size else self.chunk_size
            requests.append(
                BatchChunkRequest(
                    chunk_id=len(requests) + 1,
                    image_paths=tuple(self.image_paths[start : start + size]),
                    pipeline_config=dict(self.pipeline_config),
                    contour_settings=dict(settings_payload),
                    output_directory=self.output_directory,
                    save_options=dict(save_payload),
                    display_settings=dict(display_payload),
                    image_loader=self.image_loader,
                    profile_functions=profile_functions,
                )
            )
            start += size
        return requests

    def _emit_summary(
        self,
        summary: BatchRunSummary,
        completed: int,
        total: int,
        started_at: float,
    ) -> None:
        elapsed = max(1e-6, perf_counter() - started_at)
        timings = summary.timings
        avg_total = sum(t.total_frame_ms for t in timings) / max(1, len(timings))
        avg_load = sum(t.image_loading_ms for t in timings) / max(1, len(timings))
        avg_contour = sum(t.contour_extraction_ms for t in timings) / max(1, len(timings))
        avg_save = sum(t.saving_ms for t in timings) / max(1, len(timings))
        utilization = summary.utilizations
        avg_utilization = sum(utilization) / max(1, len(utilization))
        self.signals.log.emit(
            _diagnostic_line(
                "batch_summary",
                completed=completed,
                total=total,
                throughput_fps=f"{completed / elapsed:.2f}",
                avg_frame_ms=f"{avg_total:.1f}",
                avg_load_ms=f"{avg_load:.1f}",
                avg_contour_ms=f"{avg_contour:.1f}",
                avg_save_ms=f"{avg_save:.1f}",
                avg_worker_utilization=f"{avg_utilization:.2f}",
            )
        )


class BatchProcessor(QObject):
    resultReady = pyqtSignal(object)
    progressChanged = pyqtSignal(int, int)
    finished = pyqtSignal()
    logMessage = pyqtSignal(str)
    errorOccurred = pyqtSignal(str, str)
    diagnosticsChanged = pyqtSignal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._thread_pool = QThreadPool(self)
        self._thread_pool.setExpiryTimeout(-1)
        self._results: dict[str, BatchImageMetadata] = {}
        self._completed = 0
        self._total = 0
        self._cancel_requested = False
        self._max_workers = 1
        self._chunk_size = _default_chunk_size()
        self._pipeline_config: dict = {}
        self._contour_settings = ContourExtractionSettings()
        self._output_directory: str | None = None
        self._save_options = SaveOptions()
        self._display_settings = DisplaySettings()
        self._ui_language = active_language()
        self._running = False
        self._runner: BatchQueueRunnable | None = None
        self.image_loader: Callable[[str], np.ndarray] | None = None

    @property
    def is_running(self) -> bool:
        return self._running

    def set_ui_language(self, language: str | None) -> None:
        self._ui_language = active_language(language)

    def start(
        self,
        image_paths: Iterable[str],
        pipeline_config: dict,
        contour_settings: ContourExtractionSettings,
        output_directory: str | None,
        save_options: SaveOptions,
        display_settings: DisplaySettings,
        max_workers: int = 4,
        chunk_size: int | None = None,
    ) -> None:
        if self._running:
            raise RuntimeError(tr("batch_already_running_log", language=self._ui_language))

        image_list = [path for path in image_paths]
        self._results = {}
        self._completed = 0
        self._total = len(image_list)
        self._cancel_requested = False
        self._max_workers = max(1, int(max_workers))
        self._chunk_size = max(1, int(chunk_size or _default_chunk_size()))
        self._pipeline_config = dict(pipeline_config)
        self._contour_settings = replace(contour_settings)
        self._output_directory = output_directory
        self._save_options = replace(save_options)
        self._display_settings = replace(display_settings)
        self._running = True
        self._thread_pool.setMaxThreadCount(1)

        if self._total == 0:
            self.logMessage.emit(tr("batch_skipped_no_images_log", language=self._ui_language))
            self._running = False
            self.finished.emit()
            return

        self.logMessage.emit(tr("batch_started_log", language=self._ui_language, count=self._total))
        runner = BatchQueueRunnable(
            image_paths=image_list,
            pipeline_config=self._pipeline_config,
            contour_settings=self._contour_settings,
            output_directory=self._output_directory,
            save_options=self._save_options,
            display_settings=self._display_settings,
            max_workers=self._max_workers,
            chunk_size=self._chunk_size,
            ui_language=self._ui_language,
            image_loader=self.image_loader,
        )
        runner.signals.result.connect(self._on_worker_result)
        runner.signals.error.connect(self._on_worker_error)
        runner.signals.progress.connect(self._on_worker_progress)
        runner.signals.log.connect(self.logMessage.emit)
        runner.signals.diagnostics.connect(self.diagnosticsChanged.emit)
        runner.signals.finished.connect(self._finish)
        self._runner = runner
        self._thread_pool.start(runner)

    def stop(self) -> None:
        if not self._running:
            return
        self._cancel_requested = True
        if self._runner is not None:
            self._runner.stop()
        self.logMessage.emit(tr("batch_stop_requested_log", language=self._ui_language))

    def results(self) -> dict[str, BatchImageMetadata]:
        return dict(self._results)

    def _on_worker_result(self, result: BatchImageMetadata) -> None:
        self._results[result.image_path] = result
        self.resultReady.emit(result)

    def _on_worker_error(self, image_path: str, message: str) -> None:
        self.errorOccurred.emit(image_path, message)

    def _on_worker_progress(self, completed: int, total: int) -> None:
        self._completed = completed
        self._total = total
        self.progressChanged.emit(self._completed, self._total)

    def _finish(self) -> None:
        if not self._running:
            return
        self._running = False
        if self._cancel_requested:
            self.logMessage.emit(tr("batch_stopped_log", language=self._ui_language))
        else:
            self.logMessage.emit(tr("batch_finished_log", language=self._ui_language))
        self._runner = None
        self.finished.emit()


def run_batch_benchmark(
    image_path: str,
    *,
    repeats: int,
    pipeline_config: dict,
    contour_settings: ContourExtractionSettings,
    output_directory: str | None,
    save_options: SaveOptions,
    display_settings: DisplaySettings,
    max_workers: int,
    chunk_size: int,
) -> dict[str, Any]:
    """Headless benchmark helper for repeated-frame long-run stability checks."""
    configure_batch_runtime()
    repeated = [image_path for _ in range(max(1, int(repeats)))]
    context = mp.get_context("spawn")
    manager = context.Manager()
    cancel_event = manager.Event()
    chunks = [
        BatchChunkRequest(
            chunk_id=index,
            image_paths=tuple(repeated[start : start + chunk_size]),
            pipeline_config=dict(pipeline_config),
            contour_settings=contour_settings.to_dict(),
            output_directory=output_directory,
            save_options=save_options.to_dict(),
            display_settings=display_settings.to_dict(),
        )
        for index, start in enumerate(range(0, len(repeated), max(1, int(chunk_size))), start=1)
    ]
    started = perf_counter()
    try:
        with ProcessPoolExecutor(
            max_workers=max(1, int(max_workers)),
            mp_context=context,
            initializer=configure_worker_runtime,
        ) as executor:
            futures = [executor.submit(process_batch_chunk, request, cancel_event) for request in chunks]
            results = [future.result() for future in futures]
    finally:
        manager.shutdown()
    elapsed = perf_counter() - started
    frame_times = [m.timing.total_frame_ms for r in results for m in r.metadata if m.error is None]
    midpoint = max(1, len(frame_times) // 2)
    first_half = frame_times[:midpoint]
    second_half = frame_times[midpoint:]
    return {
        "frames": len(frame_times),
        "elapsed_seconds": elapsed,
        "throughput_fps": len(frame_times) / max(1e-6, elapsed),
        "avg_frame_ms": sum(frame_times) / max(1, len(frame_times)),
        "first_half_avg_ms": sum(first_half) / max(1, len(first_half)),
        "second_half_avg_ms": sum(second_half) / max(1, len(second_half)),
        "degradation_ratio": (sum(second_half) / max(1, len(second_half)))
        / max(1e-6, (sum(first_half) / max(1, len(first_half)))),
    }


def run_sequential_benchmark(
    image_path: str,
    *,
    repeats: int,
    pipeline_config: dict,
    contour_settings: ContourExtractionSettings,
    output_directory: str | None,
    save_options: SaveOptions,
    display_settings: DisplaySettings,
) -> dict[str, Any]:
    from .application.use_cases.processing import process_image_path_timed

    configure_batch_runtime()
    pipeline = PreprocessingPipeline.from_dict(pipeline_config)
    frame_times: list[float] = []
    started = perf_counter()
    for _index in range(max(1, int(repeats))):
        _result, timing = process_image_path_timed(
            image_path=image_path,
            pipeline_config=pipeline_config,
            contour_settings=contour_settings,
            output_directory=output_directory,
            save_options=save_options,
            display_settings=display_settings,
            pipeline=pipeline,
        )
        frame_times.append(float(timing.total_frame_ms))
    elapsed = perf_counter() - started
    midpoint = max(1, len(frame_times) // 2)
    first_half = frame_times[:midpoint]
    second_half = frame_times[midpoint:]
    return {
        "frames": len(frame_times),
        "elapsed_seconds": elapsed,
        "throughput_fps": len(frame_times) / max(1e-6, elapsed),
        "avg_frame_ms": sum(frame_times) / max(1, len(frame_times)),
        "first_half_avg_ms": sum(first_half) / max(1, len(first_half)),
        "second_half_avg_ms": sum(second_half) / max(1, len(second_half)),
        "degradation_ratio": (sum(second_half) / max(1, len(second_half)))
        / max(1e-6, (sum(first_half) / max(1, len(first_half)))),
    }


def _terminate_workers(executor: ProcessPoolExecutor) -> None:
    """Kill pool processes that ignored cancellation, without waiting on them."""
    terminate = getattr(executor, "terminate_workers", None)  # Python 3.14+
    if callable(terminate):
        with contextlib.suppress(Exception):
            terminate()
            return
    for process in list((getattr(executor, "_processes", None) or {}).values()):
        with contextlib.suppress(Exception):
            process.terminate()
    with contextlib.suppress(Exception):
        executor.shutdown(wait=False, cancel_futures=True)


def _default_chunk_size() -> int:
    with contextlib.suppress(ValueError, TypeError):
        return max(1, int(os.environ.get("CONTOUR_BATCH_CHUNK_SIZE", "16")))
    return 16


def _diagnostic_line(kind: str, **fields: Any) -> str:
    payload = " ".join(f"{key}={value}" for key, value in fields.items())
    return f"[contour batch] {kind} {payload}".strip()


def _format_chunk_diagnostics(diagnostics: Any) -> str:
    rss = "n/a" if diagnostics.rss_mb is None else f"{diagnostics.rss_mb:.1f}MB"
    return _diagnostic_line(
        "chunk_done",
        chunk=diagnostics.chunk_id,
        pid=diagnostics.worker_pid,
        frames=diagnostics.frame_count,
        wall_ms=f"{diagnostics.wall_ms:.1f}",
        utilization=f"{diagnostics.utilization:.2f}",
        rss=rss,
    )
