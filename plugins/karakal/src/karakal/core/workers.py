"""Background Qt workers for the extended validation gradient widget."""

from __future__ import annotations

import logging
import os
from dataclasses import replace
from functools import partial
from time import monotonic
from threading import Event
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from PyQt6.QtCore import QObject, pyqtSignal

from .domain import BuildOptions, BuildResult, FolderSpec, FrameRecord, ModelSpec
from .repository_shared import BuildCancelledError
from .grid_anomaly import (
    DEBRIS_ANALYSIS_FLOOR_PX,
    GridDamageAnalysisConfig,
    GridCellReferenceProfile,
    GridFrameAnalysisResult,
    analyze_grid_frame_chunk,
    analyze_grid_frame_sources_chunk,
    configure_grid_worker_process,
    load_cached_grid_frame_result,
    _cell_error_config,
    resolve_reference_profile,
    uses_normal_bank,
)
from .performance import (
    CELLS_MEMORY_SHARE,
    CELLS_WORKER_BYTES,
    PerformanceConfig,
    load_performance_config,
    memory_limited_workers,
)
from .sparse_cells import (
    DEFAULT_SPARSE_FREE_SIDES,
    DEFAULT_SPARSE_REACH_SITES,
    SPARSE_REASON,
    layer_frames,
    mark_sparse_cells,
    normalize_free_sides,
    normalize_reach,
)
from .pair_agreement import analyze_network_disagreement_chunk
from .pair_conflict import analyze_class_conflict_chunk, is_agreement_key, layer_verdicts
from .profiling import ProfileSnapshot, ProfilerRun, WorkerProfilePacket, activate_profiler, export_profile
from .analytics import collect_frame_records, compute_build_result_analytics
from .frame_details import load_frame_detail_base, load_frame_detail_findings, load_frame_detail_model_confidence


def _grid_inspection_frame_timeout_seconds() -> float:
    try:
        return max(5.0, float(os.environ.get("KARAKAL_GRID_INSPECTION_FRAME_TIMEOUT", "20") or "20"))
    except Exception:
        return 20.0


def _grid_inspection_execution_settings(config: PerformanceConfig | None = None) -> tuple[str, int, int, int]:
    performance = config or load_performance_config()
    mode = "sequential" if performance.sequential_debug_mode or not performance.parallel_enabled else "process"
    workers = performance.cpu_workers
    if mode == "process":
        # Eight processes of the cell check next to the dirt search's pool do not fit an 8 GB machine.
        workers = memory_limited_workers(workers, CELLS_WORKER_BYTES, share=CELLS_MEMORY_SHARE)
    return mode, workers, performance.batch_size, performance.opencv_threads


_LOGGER = logging.getLogger(__name__)


def _profiled_grid_chunk(
    chunk: tuple[tuple[str, str], ...],
    config: GridDamageAnalysisConfig,
    use_cache: bool,
    reference_profile: GridCellReferenceProfile | None,
    read_cache: bool,
    write_cache: bool,
    performance: PerformanceConfig,
) -> tuple[tuple[dict[str, GridFrameAnalysisResult], dict[str, str]], WorkerProfilePacket]:
    profiler = ProfilerRun("validation_grid_worker", performance)
    with (
        activate_profiler(profiler),
        profiler.stage(
            "validation.grid.worker_batch",
            frame_count=len(chunk),
            batch_count=1,
        ),
    ):
        result = analyze_grid_frame_chunk(
            chunk,
            config,
            use_cache,
            reference_profile=reference_profile,
            read_cache=read_cache,
            write_cache=write_cache,
        )
    return result, profiler.worker_packet(
        f"pid-{os.getpid()}",
        processed_frames=len(chunk),
        processed_batches=1,
    )


def _profiled_grid_sources_chunk(
    chunk: tuple[tuple[str, str, str], ...],
    config: GridDamageAnalysisConfig,
    use_cache: bool,
    reference_profile: GridCellReferenceProfile | None,
    single_source_layer: str | None,
    performance: PerformanceConfig,
    requested_layers: tuple[str, ...] | None = None,
) -> tuple[tuple[dict[str, dict[str, GridFrameAnalysisResult]], dict[str, str]], WorkerProfilePacket]:
    profiler = ProfilerRun("validation_grid_worker", performance)
    with (
        activate_profiler(profiler),
        profiler.stage(
            "validation.grid.worker_batch",
            frame_count=len(chunk),
            batch_count=1,
        ),
    ):
        result = analyze_grid_frame_sources_chunk(
            chunk,
            config,
            use_cache,
            reference_profile=reference_profile,
            single_source_layer=single_source_layer,
            requested_layers=requested_layers,
        )
    return result, profiler.worker_packet(
        f"pid-{os.getpid()}",
        processed_frames=len(chunk),
        processed_batches=1,
    )


def sparse_cells_on(config: GridDamageAnalysisConfig) -> bool:
    types = config.enabled_reason_types
    return types is None or SPARSE_REASON in set(types)


def settle_sparse_layer(
    payloads: dict[str, object],
    records,
    model_id: str,
    *,
    frames_per_row: int,
    reach_sites: float | tuple[float, float],
    min_free_sides: int = DEFAULT_SPARSE_FREE_SIDES,
    cancelled=None,
    info_out: dict | None = None,
) -> dict[str, object]:
    """Sparse cells of one layer, marked once all its frames are analysed (core.sparse_cells).

    ``payloads`` hold a result per frame, or results per layer of a frame; the entries that changed
    are updated in place and returned in the same shape.
    """

    keys_paths: list[tuple[str, str]] = []
    tiles: dict[str, tuple[int, int]] = {}
    for record in records:
        key = str(getattr(record, "key", "") or "")
        if not key or key not in payloads:
            continue
        masks = getattr(record, "model_mask_paths", {}) or {}
        probs = getattr(record, "model_prob_paths", {}) or {}
        if model_id:
            path = str(masks.get(model_id) or probs.get(model_id) or "")
        else:
            path = str(next(iter(masks.values()), "") or getattr(record, "first_path", "") or "")
        keys_paths.append((key, path))
        identity = getattr(record, "identity", None)
        if identity is not None and getattr(identity, "tile_x", None) is not None and getattr(identity, "tile_y", None) is not None:
            tiles[key] = (int(identity.tile_x), int(identity.tile_y))
    frames = layer_frames(keys_paths, int(frames_per_row), tiles)
    layers: list[str | None] = []
    for value in payloads.values():
        names = list(value) if isinstance(value, dict) else [None]
        for name in names:
            if name not in layers:
                layers.append(name)
    changed: dict[str, object] = {}
    # With a bank of normal cells both layers of a frame hold one and the same result object: the
    # step (it reads the masks of neighbour frames to find their seams) is then done once.
    done: list[tuple[dict[str, object], dict[str, object], dict[str, object]]] = []
    for layer in layers:
        if layer is None:
            results = {key: value for key, value in payloads.items() if not isinstance(value, dict)}
        else:
            results = {key: value.get(layer) for key, value in payloads.items() if isinstance(value, dict)}
        same = next(
            (
                (updated, info)
                for earlier, updated, info in done
                if earlier.keys() == results.keys() and all(earlier[key] is results[key] for key in results)
            ),
            None,
        )
        if same is not None:
            updated, info = same[0], dict(same[1])
        else:
            updated, info = mark_sparse_cells(
                results, frames, reach_sites=reach_sites, min_free_sides=min_free_sides, cancelled=cancelled
            )
            done.append((results, updated, info))
        _LOGGER.info("sparse cells layer=%s/%s %s", model_id, layer or "", info)
        if info_out is not None and info.get("pitch") and (layer in (None, "binary") or model_id not in info_out):
            info_out[model_id] = dict(info)
        for key, result in updated.items():
            if layer is None:
                changed[key] = result
            else:
                entry = changed.get(key)
                if entry is None:
                    entry = changed[key] = dict(payloads[key])
                entry[layer] = result
    payloads.update(changed)
    return changed


class WorkerBase(QObject):
    """Provide cancellation and signal plumbing for background workers."""

    PROGRESS_MIN_INTERVAL_SECONDS = 0.10
    FRAME_STATE_MIN_INTERVAL_SECONDS = 0.05

    progress = pyqtSignal(int, int, str)
    frameStateChanged = pyqtSignal(str, str)
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()
    frameStatesChanged = pyqtSignal(object, str)
    profilingUpdated = pyqtSignal(object)
    profilingFinished = pyqtSignal(object)

    def __init__(
        self,
        *,
        performance_config: PerformanceConfig | None = None,
        analysis_type: str = "validation",
    ) -> None:
        super().__init__()
        self._performance_config = performance_config or load_performance_config()
        self._profiler = ProfilerRun(analysis_type, self._performance_config)
        self._cancel_requested = Event()
        # Set = running, cleared = paused. Workers stop at their next cancellation check.
        self._resume_allowed = Event()
        self._resume_allowed.set()
        self._last_progress_emit_at = 0.0
        self._last_profile_emit_at = 0.0
        self._last_frame_state_emit_at = 0.0
        self._emitted_running_keys: set[str] = set()

    def request_cancel(self) -> None:
        self._cancel_requested.set()
        self._resume_allowed.set()

    def request_pause(self) -> None:
        """Hold the work at the next checkpoint (the current chunk of frames still finishes)."""

        self._resume_allowed.clear()

    def request_resume(self) -> None:
        self._resume_allowed.set()

    @property
    def paused(self) -> bool:
        return not self._resume_allowed.is_set()

    def _is_cancelled(self) -> bool:
        """Checkpoint of the worker thread: waits here while paused, then answers «cancelled?»."""

        while not self._resume_allowed.wait(0.1):
            if self._cancel_requested.is_set():
                break
        return self._cancel_requested.is_set()

    def _emit_progress(self, current: int, total: int, key: str, *, force: bool = False) -> None:
        current_i = int(current)
        total_i = int(total)
        now = monotonic()
        if (
            force
            or current_i <= 0
            or (total_i > 0 and current_i >= total_i)
            or now - self._last_progress_emit_at >= self._performance_config.progress_update_interval_ms / 1000.0
        ):
            self._last_progress_emit_at = now
            self.progress.emit(current_i, total_i, str(key or ""))
        if self._profiler.enabled:
            self._profiler.set_counter("frames.processed", max(0, current_i))
            self._profiler.set_counter("frames.total", max(0, total_i))
            if now - self._last_profile_emit_at >= self._performance_config.profiling_ui_refresh_interval_ms / 1000.0:
                self._last_profile_emit_at = now
                self.profilingUpdated.emit(self._profiler.snapshot())

    def _emit_frame_state(self, key: str, status: str) -> None:
        normalized_key = str(key or "")
        if not normalized_key:
            return
        normalized_status = str(status or "running")
        if normalized_status == "running":
            if normalized_key in self._emitted_running_keys:
                return
            self._emitted_running_keys.add(normalized_key)
            self.frameStateChanged.emit(normalized_key, normalized_status)
            return
        if normalized_key in self._emitted_running_keys:
            self._emitted_running_keys.discard(normalized_key)
            self.frameStateChanged.emit(normalized_key, normalized_status)

    def _emit_frame_states(self, keys, status: str) -> None:
        normalized_status = str(status or "running")
        normalized_keys = tuple(dict.fromkeys(str(key or "") for key in keys if str(key or "")))
        if not normalized_keys:
            return
        if normalized_status == "running":
            changed = tuple(key for key in normalized_keys if key not in self._emitted_running_keys)
            self._emitted_running_keys.update(changed)
        else:
            changed = tuple(key for key in normalized_keys if key in self._emitted_running_keys)
            self._emitted_running_keys.difference_update(changed)
        if changed:
            self.frameStatesChanged.emit(changed, normalized_status)

    @property
    def profiler(self) -> ProfilerRun:
        return self._profiler

    def _finish_profiling(self) -> ProfileSnapshot:
        snapshot = self._profiler.snapshot()
        self.profilingUpdated.emit(snapshot)
        if self._profiler.enabled:
            try:
                export_profile(snapshot, self._performance_config.profiling_directory, self._performance_config)
            except OSError as error:
                _LOGGER.warning("Could not export Karakal profile %s: %s", snapshot.run_id, error)
        self.profilingFinished.emit(snapshot)
        return snapshot


class FrameIndexWorker(WorkerBase):
    """Index all shared frames across the selected model folders."""

    def __init__(
        self,
        model_specs: tuple[ModelSpec, ...],
        options: BuildOptions,
        original_folder: FolderSpec | None,
        *,
        performance_config: PerformanceConfig | None = None,
    ) -> None:
        super().__init__(performance_config=performance_config, analysis_type="validation_index")
        self._model_specs = model_specs
        self._options = options
        self._original_folder = original_folder

    def run(self) -> None:
        from .diagnostics import log_event, log_exception, stage_enter, stage_exit

        with activate_profiler(self._profiler):
            try:
                self._emit_progress(0, 1, "index:start", force=True)
                stage_enter("validation.prepare.index", models=len(self._model_specs), pid=os.getpid())
                with self._profiler.stage("validation.prepare.index", frame_count=len(self._model_specs)):
                    result = collect_frame_records(
                        self._model_specs,
                        self._options,
                        original_folder=self._original_folder,
                        cancel_check=self._is_cancelled,
                        progress_callback=self._emit_progress,
                    )
            except BuildCancelledError as error:
                stage_exit("validation.prepare.index", status="cancelled")
                log_event("index.cancelled", error=str(error))
                self.cancelled.emit()
                return
            except Exception as error:
                stage_exit("validation.prepare.index", status="failed")
                log_exception("FrameIndexWorker.run", error)
                _LOGGER.exception("Frame indexing failed")
                self.failed.emit(str(error))
                return
            finally:
                self._finish_profiling()
        stage_exit("validation.prepare.index", status="ok", records=len(result.records))
        log_event("index.finished", records=len(result.records))
        self.finished.emit(result)


class AnalyticsWorker(WorkerBase):
    """Compute frame-level analytics for an indexed build result."""

    def __init__(
        self,
        build_result: BuildResult,
        metric_key: str,
        excluded_record_keys: set[str] | None = None,
        *,
        performance_config: PerformanceConfig | None = None,
        include_attention_issues: bool = False,
    ) -> None:
        super().__init__(performance_config=performance_config, analysis_type="validation_metrics")
        self._build_result = build_result
        self._metric_key = metric_key
        self._excluded_record_keys = {str(key) for key in (excluded_record_keys or set()) if str(key)}
        self._include_attention_issues = bool(include_attention_issues)

    def run(self) -> None:
        from .diagnostics import log_event, log_exception, stage_enter, stage_exit

        with activate_profiler(self._profiler):
            try:
                self._emit_progress(0, max(1, len(self._build_result.records)), "analytics:start", force=True)
                stage_enter(
                    "analytics.run",
                    frames=len(self._build_result.records),
                    pid=os.getpid(),
                    metric=str(self._metric_key),
                )
                with self._profiler.stage("validation.metrics", frame_count=len(self._build_result.records)):
                    result = compute_build_result_analytics(
                        self._build_result,
                        metric_key=self._metric_key,
                        excluded_record_keys=self._excluded_record_keys,
                        progress_callback=self._emit_progress,
                        state_callback=self._emit_frame_state,
                        cancel_check=self._is_cancelled,
                        include_attention_issues=self._include_attention_issues,
                    )
            except BuildCancelledError as error:
                stage_exit("analytics.run", status="cancelled")
                log_event("analytics.cancelled", error=str(error))
                self.cancelled.emit()
                return
            except Exception as error:
                stage_exit("analytics.run", status="failed")
                log_exception("AnalyticsWorker.run", error)
                _LOGGER.exception("Validation analytics failed")
                self.failed.emit(str(error))
                return
            finally:
                self._finish_profiling()
        from .analytics import last_analytics_worker_plan

        plan = last_analytics_worker_plan()
        stage_exit("analytics.run", status="ok", workers=plan.get("selected"))
        log_event("analytics.finished", workers=plan.get("selected"), thread_pool=plan.get("use_thread_pool"))
        self.finished.emit(result)


class GridInspectionWorker(WorkerBase):
    """Compute grid-damage results for all indexed frames in the background."""

    FRAME_TIMEOUT_SECONDS = _grid_inspection_frame_timeout_seconds()
    PARTIAL_RESULT_BATCH_SIZE = 256
    partialResultsReady = pyqtSignal(object)
    analysisErrors = pyqtSignal(object)
    # model id, the run's normal-cell profile (built here, not in the UI thread)
    referenceProfileReady = pyqtSignal(str, object)

    def __init__(
        self,
        records: tuple[FrameRecord, ...] | list[FrameRecord],
        config: GridDamageAnalysisConfig | None = None,
        *,
        model_id: str | None = None,
        reference_profile: GridCellReferenceProfile | None = None,
        use_cache: bool = True,
        performance_config: PerformanceConfig | None = None,
        frames_per_row: int = 0,
        sparse_reach_sites: float | tuple[float, float] = DEFAULT_SPARSE_REACH_SITES,
        sparse_free_sides: int = DEFAULT_SPARSE_FREE_SIDES,
    ) -> None:
        super().__init__(performance_config=performance_config, analysis_type="validation_grid")
        self._records = tuple(records)
        self._config = (config or GridDamageAnalysisConfig()).normalized()
        self._model_id = str(model_id or "")
        self._frames_per_row = int(frames_per_row)
        self._sparse_reach_sites = normalize_reach(sparse_reach_sites)
        self._sparse_free_sides = normalize_free_sides(sparse_free_sides)
        # What the sparse step found per layer (its lattice pitch for the settings hint).
        self.sparse_info: dict[str, dict] = {}
        self._reference_profile = reference_profile
        self._use_cache = bool(use_cache)
        self._partial_result_buffer: dict[str, GridFrameAnalysisResult] = {}
        self._analysis_errors: dict[str, str] = {}

    def _prepare_reference_profile(self) -> None:
        """Build the run's bank of normal cells when the presenter passed only a request for it."""

        before = self._reference_profile
        with self._profiler.stage("validation.grid.normal_bank"):
            self._reference_profile = resolve_reference_profile(before, self._config)
        if self._reference_profile is not before:
            self.referenceProfileReady.emit(self._model_id, self._reference_profile)

    def _settle_sparse(self, payloads: dict) -> None:
        """Sparse cells need every frame of the layer: marked after the frames, then sent again."""

        if self._is_cancelled() or not payloads or not sparse_cells_on(self._config):
            return
        with self._profiler.stage("validation.grid.sparse_cells", frame_count=len(payloads)):
            changed = settle_sparse_layer(
                payloads,
                self._records,
                self._model_id,
                frames_per_row=self._frames_per_row,
                reach_sites=self._sparse_reach_sites,
                min_free_sides=self._sparse_free_sides,
                cancelled=self._is_cancelled,
                info_out=self.sparse_info,
            )
        if changed:
            self._queue_partial_results(changed, force=True)

    def _source_path(self, record: FrameRecord) -> str:
        model_masks = getattr(record, "model_mask_paths", {}) or {}
        if self._model_id and model_masks.get(self._model_id):
            return str(model_masks[self._model_id] or "")
        if model_masks:
            return str(next(iter(model_masks.values())) or "")
        # Untyped frames keep the mask on first_path. The photo on original_path
        # is not a mask, so it stays out of the grid source.
        return str(getattr(record, "first_path", "") or "")

    def run(self) -> None:
        with activate_profiler(self._profiler):
            try:
                self._partial_result_buffer.clear()
                self._analysis_errors.clear()
                self._emit_progress(0, 0, "", force=True)
                self._prepare_reference_profile()
                payloads: dict[str, GridFrameAnalysisResult] = {}
                cfg = replace(self._config, include_debug_payload=False, debug=False)
                records = [
                    (str(getattr(record, "key", "") or ""), self._source_path(record))
                    for record in self._records
                    if str(getattr(record, "key", "") or "") and self._source_path(record)
                ]
                total = len(records)
                completed = 0
                with self._profiler.stage("validation.grid.cache_lookup", frame_count=total):
                    if self._use_cache:
                        records, completed = self._partition_cached_records(records, cfg, payloads, total)
                mode, max_workers, chunk_size, opencv_threads = _grid_inspection_execution_settings(
                    self._performance_config
                )
                chunks = tuple(
                    tuple(records[offset : offset + chunk_size]) for offset in range(0, len(records), chunk_size)
                )
                with self._profiler.stage(
                    "validation.grid.worker_pool", frame_count=len(records), batch_count=len(chunks)
                ):
                    if mode == "sequential" or len(records) <= chunk_size:
                        self._run_sequential_chunks(chunks, cfg, payloads, total, completed=completed)
                    else:
                        try:
                            self._run_process_chunks(
                                chunks, cfg, payloads, total, max_workers, opencv_threads, completed=completed
                            )
                        except (OSError, RuntimeError) as error:
                            _LOGGER.warning("Grid process pool failed; continuing sequentially: %s", error)
                            remaining = tuple(
                                tuple((key, path_text) for key, path_text in chunk if key not in payloads)
                                for chunk in chunks
                            )
                            self._run_sequential_chunks(
                                tuple(chunk for chunk in remaining if chunk),
                                cfg,
                                payloads,
                                total,
                                completed=len(payloads),
                            )
                self._flush_partial_results()
                self._settle_sparse(payloads)
                if self._is_cancelled():
                    self._profiler.increment("runs.cancelled")
                    self.cancelled.emit()
                    return
            except Exception as error:
                _LOGGER.exception("Grid inspection failed")
                self.failed.emit(str(error))
                return
            finally:
                self._finish_profiling()
        self.finished.emit(payloads)

    def _queue_partial_results(self, payloads: dict[str, GridFrameAnalysisResult], *, force: bool = False) -> None:
        if payloads:
            self._partial_result_buffer.update(payloads)
        if force or len(self._partial_result_buffer) >= self.PARTIAL_RESULT_BATCH_SIZE:
            self._flush_partial_results()

    def _flush_partial_results(self) -> None:
        if not self._partial_result_buffer:
            return
        self.partialResultsReady.emit(dict(self._partial_result_buffer))
        self._partial_result_buffer.clear()

    def _partition_cached_records(
        self,
        records: list[tuple[str, str]],
        config: GridDamageAnalysisConfig,
        payloads: dict[str, GridFrameAnalysisResult],
        total: int,
    ) -> tuple[list[tuple[str, str]], int]:
        misses: list[tuple[str, str]] = []
        completed = 0
        for key, path_text in records:
            if self._is_cancelled():
                break
            result = load_cached_grid_frame_result(
                path_text,
                frame_id=key,
                config=config,
                reference_profile=self._reference_profile,
            )
            if isinstance(result, GridFrameAnalysisResult):
                payloads[key] = result
                completed += 1
                self._queue_partial_results({key: result})
                if completed % self.PARTIAL_RESULT_BATCH_SIZE == 0:
                    self._emit_progress(completed, total, key)
            else:
                misses.append((key, path_text))
        if completed:
            last_key = next(reversed(payloads))
            self._emit_progress(completed, total, last_key, force=completed >= total)
        return misses, completed

    def _apply_chunk_result(
        self,
        chunk: tuple[tuple[str, str], ...],
        result: tuple[dict[str, GridFrameAnalysisResult], dict[str, str]],
        payloads: dict[str, GridFrameAnalysisResult],
        *,
        completed: int,
        total: int,
    ) -> int:
        chunk_payloads, errors = result
        if errors:
            self._analysis_errors.update(errors)
            self._profiler.increment("frames.errors", len(errors))
            grouped: dict[str, int] = {}
            for message in errors.values():
                grouped[message] = grouped.get(message, 0) + 1
            _LOGGER.warning("Grid batch completed with errors: %s", grouped)
            self.analysisErrors.emit(dict(errors))
        if chunk_payloads:
            payloads.update(chunk_payloads)
            self._queue_partial_results(chunk_payloads)
        next_completed = min(total, completed + len(chunk))
        last_key = chunk[-1][0] if chunk else ""
        self._emit_progress(next_completed, total, last_key, force=next_completed >= total)
        return next_completed

    def _run_sequential_chunks(
        self,
        chunks: tuple[tuple[tuple[str, str], ...], ...],
        config: GridDamageAnalysisConfig,
        payloads: dict[str, GridFrameAnalysisResult],
        total: int,
        *,
        completed: int,
    ) -> int:
        for chunk in chunks:
            if self._is_cancelled():
                break
            result = analyze_grid_frame_chunk(
                chunk,
                config,
                self._use_cache,
                reference_profile=self._reference_profile,
                read_cache=False,
                write_cache=self._use_cache,
            )
            completed = self._apply_chunk_result(chunk, result, payloads, completed=completed, total=total)
        return completed

    def _run_process_chunks(
        self,
        chunks: tuple[tuple[tuple[str, str], ...], ...],
        config: GridDamageAnalysisConfig,
        payloads: dict[str, GridFrameAnalysisResult],
        total: int,
        max_workers: int,
        opencv_threads: int,
        *,
        completed: int,
    ) -> None:
        executor = ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=configure_grid_worker_process,
            initargs=(opencv_threads,),
        )
        pending: dict[object, tuple[tuple[tuple[str, str], ...], float | None]] = {}
        submitted = 0
        fallback_chunks: list[tuple[tuple[str, str], ...]] = []
        try:
            while not self._is_cancelled() and (submitted < len(chunks) or pending):
                while submitted < len(chunks) and len(pending) < max_workers * 2:
                    chunk = chunks[submitted]
                    submitted += 1
                    try:
                        if self._profiler.enabled and self._performance_config.profiling_collect_worker_stats:
                            future = executor.submit(
                                _profiled_grid_chunk,
                                chunk,
                                config,
                                self._use_cache,
                                self._reference_profile,
                                False,
                                self._use_cache,
                                self._performance_config,
                            )
                        else:
                            future = executor.submit(
                                analyze_grid_frame_chunk,
                                chunk,
                                config,
                                self._use_cache,
                                reference_profile=self._reference_profile,
                                read_cache=False,
                                write_cache=self._use_cache,
                            )
                    except (OSError, RuntimeError) as error:
                        _LOGGER.warning("Could not submit grid batch; scheduling sequential fallback: %s", error)
                        fallback_chunks.append(chunk)
                        fallback_chunks.extend(chunks[submitted:])
                        submitted = len(chunks)
                        break
                    pending[future] = (chunk, None)
                    self._profiler.set_counter("worker.queue.depth", len(pending))
                if not pending:
                    break
                done, _not_done = wait(tuple(pending), timeout=0.05, return_when=FIRST_COMPLETED)
                now = monotonic()
                # The budget starts when a worker picks the chunk up. Counting queue
                # time timed out whole chunks on slow machines before they even ran.
                for future, (chunk, started_at) in tuple(pending.items()):
                    if started_at is None and (future.running() or future.done()):
                        pending[future] = (chunk, now)
                timed_out = {
                    future
                    for future, (chunk, started_at) in pending.items()
                    if started_at is not None
                    and now - started_at >= self.FRAME_TIMEOUT_SECONDS * max(1, len(chunk))
                }
                for future in set(done) | timed_out:
                    entry = pending.pop(future, None)
                    self._profiler.set_counter("worker.queue.depth", len(pending))
                    if entry is None:
                        continue
                    chunk, _started_at = entry
                    if future in timed_out and not future.done():
                        # Do not mark frames as timeout errors: recompute with the same
                        # analyzer on this thread so validation quality is preserved.
                        future.cancel()
                        _LOGGER.warning(
                            "Grid worker batch timed out after %.1fs; scheduling sequential fallback (%d frame(s))",
                            self.FRAME_TIMEOUT_SECONDS * max(1, len(chunk)),
                            len(chunk),
                        )
                        fallback_chunks.append(chunk)
                        continue
                    try:
                        result = future.result()
                        if len(result) == 2 and isinstance(result[1], WorkerProfilePacket):
                            result, packet = result
                            self._profiler.merge_worker(packet)
                    except Exception as error:
                        _LOGGER.warning("Grid worker batch failed; scheduling sequential fallback: %s", error)
                        fallback_chunks.append(chunk)
                        continue
                    completed = self._apply_chunk_result(chunk, result, payloads, completed=completed, total=total)
            if fallback_chunks and not self._is_cancelled():
                completed = self._run_sequential_chunks(
                    tuple(fallback_chunks),
                    config,
                    payloads,
                    total,
                    completed=completed,
                )
        finally:
            for future in pending:
                future.cancel()
            executor.shutdown(wait=False, cancel_futures=True)


class PairedGridInspectionWorker(GridInspectionWorker):
    """Compute selected grid matrices for one model layer."""

    def __init__(
        self,
        records: tuple[FrameRecord, ...] | list[FrameRecord],
        model_id: str,
        config: GridDamageAnalysisConfig | None = None,
        *,
        reference_profile: GridCellReferenceProfile | None = None,
        use_cache: bool = True,
        performance_config: PerformanceConfig | None = None,
        requested_layers: tuple[str, ...] | None = None,
        frames_per_row: int = 0,
        sparse_reach_sites: float | tuple[float, float] = DEFAULT_SPARSE_REACH_SITES,
        sparse_free_sides: int = DEFAULT_SPARSE_FREE_SIDES,
    ) -> None:
        super().__init__(
            records,
            config,
            reference_profile=reference_profile,
            use_cache=use_cache,
            performance_config=performance_config,
            frames_per_row=frames_per_row,
            sparse_reach_sites=sparse_reach_sites,
            sparse_free_sides=sparse_free_sides,
        )
        self._model_id = str(model_id)
        layers = tuple(
            str(layer)
            for layer in (requested_layers or ("confidence", "binary"))
            if str(layer) in {"confidence", "binary"}
        )
        self._requested_layers = layers or ("confidence", "binary")

    def _paired_records(self) -> list[tuple[str, str, str]]:
        records: list[tuple[str, str, str]] = []
        for record in self._records:
            key = str(getattr(record, "key", "") or "")
            binary_path = str((getattr(record, "model_mask_paths", {}) or {}).get(self._model_id) or "")
            confidence_path = str((getattr(record, "model_prob_paths", {}) or {}).get(self._model_id) or "")
            if key and (binary_path or confidence_path):
                records.append((key, confidence_path, binary_path))
        return records

    def _resolve_single_source_layer(
        self,
        records: list[tuple[str, str, str]],
        config: GridDamageAnalysisConfig,
    ) -> str | None:
        _ = config
        has_confidence = any(bool(confidence_path) for _key, confidence_path, _binary_path in records)
        has_binary = any(bool(binary_path) for _key, _confidence_path, binary_path in records)
        if has_binary:
            return "binary"
        if has_confidence:
            return "confidence"
        return None

    def _apply_pair_chunk_result(
        self,
        chunk: tuple[tuple[str, str, str], ...],
        result: tuple[dict[str, dict[str, GridFrameAnalysisResult]], dict[str, str]],
        payloads: dict[str, dict[str, GridFrameAnalysisResult]],
        *,
        completed: int,
        total: int,
    ) -> int:
        chunk_payloads, errors = result
        if errors:
            self._analysis_errors.update(errors)
            self._profiler.increment("frames.errors", len(errors))
            grouped: dict[str, int] = {}
            for message in errors.values():
                grouped[message] = grouped.get(message, 0) + 1
            _LOGGER.warning("Paired grid batch completed with errors: %s", grouped)
            self.analysisErrors.emit(dict(errors))
        if chunk_payloads:
            payloads.update(chunk_payloads)
            self._queue_partial_results(chunk_payloads)
        next_completed = min(total, completed + len(chunk))
        last_key = chunk[-1][0] if chunk else ""
        self._emit_progress(next_completed, total, last_key, force=next_completed >= total)
        return next_completed

    def _run_pair_sequential(
        self,
        chunks: tuple[tuple[tuple[str, str, str], ...], ...],
        config: GridDamageAnalysisConfig,
        payloads: dict[str, dict[str, GridFrameAnalysisResult]],
        total: int,
        *,
        completed: int = 0,
        single_source_layer: str | None = None,
    ) -> int:
        for chunk in chunks:
            if self._is_cancelled():
                break
            result = analyze_grid_frame_sources_chunk(
                chunk,
                config,
                self._use_cache,
                reference_profile=self._reference_profile,
                single_source_layer=single_source_layer,
                requested_layers=self._requested_layers,
            )
            completed = self._apply_pair_chunk_result(chunk, result, payloads, completed=completed, total=total)
        return completed

    def run(self) -> None:
        with activate_profiler(self._profiler):
            try:
                self._partial_result_buffer.clear()
                self._analysis_errors.clear()
                self._emit_progress(0, 0, "", force=True)
                self._prepare_reference_profile()
                payloads: dict[str, dict[str, GridFrameAnalysisResult]] = {}
                config = replace(self._config, include_debug_payload=False, debug=False)
                records = self._paired_records()
                with self._profiler.stage("validation.grid.source_detection", frame_count=len(records)):
                    single_source_layer = self._resolve_single_source_layer(records, config)
                total = len(records)
                mode, max_workers, chunk_size, opencv_threads = _grid_inspection_execution_settings(
                    self._performance_config
                )
                chunks = tuple(tuple(records[offset : offset + chunk_size]) for offset in range(0, total, chunk_size))
                with self._profiler.stage("validation.grid.worker_pool", frame_count=total, batch_count=len(chunks)):
                    if mode == "sequential" or total <= chunk_size:
                        self._run_pair_sequential(
                            chunks,
                            config,
                            payloads,
                            total,
                            single_source_layer=single_source_layer,
                        )
                    else:
                        try:
                            self._run_pair_process(
                                chunks,
                                config,
                                payloads,
                                total,
                                max_workers,
                                opencv_threads,
                                single_source_layer=single_source_layer,
                            )
                        except (OSError, RuntimeError) as error:
                            _LOGGER.warning("Paired grid process pool failed; continuing sequentially: %s", error)
                            remaining = tuple(
                                tuple(item for item in chunk if item[0] not in payloads) for chunk in chunks
                            )
                            self._run_pair_sequential(
                                tuple(chunk for chunk in remaining if chunk),
                                config,
                                payloads,
                                total,
                                completed=len(payloads),
                                single_source_layer=single_source_layer,
                            )
                self._flush_partial_results()
                self._settle_sparse(payloads)
                if self._is_cancelled():
                    self._profiler.increment("runs.cancelled")
                    self.cancelled.emit()
                    return
            except Exception as error:
                _LOGGER.exception("Paired grid inspection failed")
                self.failed.emit(str(error))
                return
            finally:
                self._finish_profiling()
        self.finished.emit(payloads)

    def _run_pair_process(
        self,
        chunks: tuple[tuple[tuple[str, str, str], ...], ...],
        config: GridDamageAnalysisConfig,
        payloads: dict[str, dict[str, GridFrameAnalysisResult]],
        total: int,
        max_workers: int,
        opencv_threads: int,
        *,
        single_source_layer: str | None,
    ) -> None:
        executor = ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=configure_grid_worker_process,
            initargs=(opencv_threads,),
        )
        pending: dict[object, tuple[tuple[tuple[str, str, str], ...], float | None]] = {}
        submitted = 0
        completed = 0
        fallback_chunks: list[tuple[tuple[str, str, str], ...]] = []
        try:
            while not self._is_cancelled() and (submitted < len(chunks) or pending):
                while submitted < len(chunks) and len(pending) < max_workers * 2:
                    chunk = chunks[submitted]
                    submitted += 1
                    try:
                        if self._profiler.enabled and self._performance_config.profiling_collect_worker_stats:
                            future = executor.submit(
                                _profiled_grid_sources_chunk,
                                chunk,
                                config,
                                self._use_cache,
                                self._reference_profile,
                                single_source_layer,
                                self._performance_config,
                                self._requested_layers,
                            )
                        else:
                            future = executor.submit(
                                analyze_grid_frame_sources_chunk,
                                chunk,
                                config,
                                self._use_cache,
                                reference_profile=self._reference_profile,
                                single_source_layer=single_source_layer,
                                requested_layers=self._requested_layers,
                            )
                    except (OSError, RuntimeError) as error:
                        _LOGGER.warning("Could not submit paired grid batch; scheduling sequential fallback: %s", error)
                        fallback_chunks.append(chunk)
                        fallback_chunks.extend(chunks[submitted:])
                        submitted = len(chunks)
                        break
                    pending[future] = (chunk, None)
                    self._profiler.set_counter("worker.queue.depth", len(pending))
                if not pending:
                    break
                done, _not_done = wait(tuple(pending), timeout=0.05, return_when=FIRST_COMPLETED)
                now = monotonic()
                for future, (chunk, started_at) in tuple(pending.items()):
                    if started_at is None and (future.running() or future.done()):
                        pending[future] = (chunk, now)
                timed_out = {
                    future
                    for future, (chunk, started_at) in pending.items()
                    if started_at is not None
                    and now - started_at >= self.FRAME_TIMEOUT_SECONDS * max(1, len(chunk))
                }
                for future in set(done) | timed_out:
                    entry = pending.pop(future, None)
                    self._profiler.set_counter("worker.queue.depth", len(pending))
                    if entry is None:
                        continue
                    chunk, _started_at = entry
                    if future in timed_out and not future.done():
                        future.cancel()
                        _LOGGER.warning(
                            "Paired grid worker batch timed out after %.1fs; scheduling sequential fallback (%d frame(s))",
                            self.FRAME_TIMEOUT_SECONDS * max(1, len(chunk)),
                            len(chunk),
                        )
                        fallback_chunks.append(chunk)
                        continue
                    try:
                        result = future.result()
                        if len(result) == 2 and isinstance(result[1], WorkerProfilePacket):
                            result, packet = result
                            self._profiler.merge_worker(packet)
                    except Exception as error:
                        _LOGGER.warning("Paired grid worker batch failed; scheduling sequential fallback: %s", error)
                        fallback_chunks.append(chunk)
                        continue
                    completed = self._apply_pair_chunk_result(chunk, result, payloads, completed=completed, total=total)
            if fallback_chunks and not self._is_cancelled():
                self._run_pair_sequential(
                    tuple(fallback_chunks),
                    config,
                    payloads,
                    total,
                    completed=completed,
                    single_source_layer=single_source_layer,
                )
        finally:
            for future in pending:
                future.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
            self._profiler.set_counter("worker.queue.depth", 0)


class MultiModelGridInspectionWorker(WorkerBase):
    """Compute grid matrices for several model layers, then the pairs of layers, in one job.

    A ones/zeros pair gives conflicts, a pair of one cell class the cells only one network found;
    the key of the pair tells which.

    Emits ``multiModelResultsReady`` with every finished batch and ``finished`` with all results.
    The output shape is ``{model_id: {frame_key: {layer_key: GridFrameAnalysisResult}}}``; a pair
    is stored under its pair key with the single layer ``conflict``.
    Progress counts every (model, frame) and (pair, frame) item so the UI keeps ticking across them.
    ``model_ids`` may be empty: then only the pairs are computed.
    """

    multiModelResultsReady = pyqtSignal(object)
    analysisErrors = pyqtSignal(object)
    modelStarted = pyqtSignal(str, int, int)  # model or pair key, index (1-based), total
    referenceProfileReady = pyqtSignal(str, object)

    def __init__(
        self,
        records: tuple[FrameRecord, ...] | list[FrameRecord],
        model_ids: tuple[str, ...],
        config: GridDamageAnalysisConfig | None = None,
        *,
        reference_profiles: dict[str, GridCellReferenceProfile | None] | None = None,
        use_cache: bool = True,
        performance_config: PerformanceConfig | None = None,
        requested_layers: tuple[str, ...] | None = None,
        conflict_pairs: tuple[tuple[str, str, str], ...] = (),
        frames_per_row: dict[str, int] | int = 0,
        sparse_reach_sites: float | tuple[float, float] = DEFAULT_SPARSE_REACH_SITES,
        sparse_free_sides: int = DEFAULT_SPARSE_FREE_SIDES,
        layer_results: dict[str, dict[str, GridFrameAnalysisResult]] | None = None,
    ) -> None:
        super().__init__(performance_config=performance_config, analysis_type="validation_grid")
        self._records = tuple(records)
        self._model_ids = tuple(str(model_id) for model_id in model_ids if str(model_id))
        # Finished frame results of layers not analysed in this job ({model: {frame: result}}), made
        # with the banks and settings given here: a ones/zeros pair reads their debris from them.
        self._layer_results = {str(key): value for key, value in (layer_results or {}).items() if value}
        self._config = (config or GridDamageAnalysisConfig()).normalized()
        self._use_cache = bool(use_cache)
        base_layers = tuple(
            str(layer)
            for layer in (requested_layers or ("confidence", "binary"))
            if str(layer) in {"confidence", "binary"}
        )
        self._requested_layers = base_layers or ("confidence", "binary")
        self._reference_profiles: dict[str, GridCellReferenceProfile | None] = {
            str(key): value for key, value in (reference_profiles or {}).items()
        }
        # (pair key, first model id, second model id)
        self._conflict_pairs = tuple((str(key), str(ones), str(zeros)) for key, ones, zeros in conflict_pairs)
        self._analysis_errors: dict[str, str] = {}
        # Frames per row of each layer (or one for all): neighbour frames of the sparse cells.
        self._frames_per_row = frames_per_row
        self._sparse_reach_sites = normalize_reach(sparse_reach_sites)
        self._sparse_free_sides = normalize_free_sides(sparse_free_sides)
        # What the sparse step found per layer (its lattice pitch for the settings hint).
        self.sparse_info: dict[str, dict] = {}
        self._multi_buffer: dict[str, dict[str, dict]] = {}
        self._multi_buffer_frames = 0
        self._multi_buffer_since = 0.0

    def _paired_records_for(self, model_id: str) -> list[tuple[str, str, str]]:
        records: list[tuple[str, str, str]] = []
        for record in self._records:
            key = str(getattr(record, "key", "") or "")
            binary_path = str((getattr(record, "model_mask_paths", {}) or {}).get(model_id) or "")
            confidence_path = str((getattr(record, "model_prob_paths", {}) or {}).get(model_id) or "")
            if key and (binary_path or confidence_path):
                records.append((key, confidence_path, binary_path))
        return records

    def _conflict_records_for(self, ones_id: str, zeros_id: str) -> list[tuple[str, str, str]]:
        """Frames where both networks of the pair have a mask."""

        records: list[tuple[str, str, str]] = []
        for record in self._records:
            key = str(getattr(record, "key", "") or "")
            paths = getattr(record, "model_mask_paths", {}) or {}
            ones_path = str(paths.get(ones_id) or "")
            zeros_path = str(paths.get(zeros_id) or "")
            if key and ones_path and zeros_path:
                records.append((key, ones_path, zeros_path))
        return records

    @staticmethod
    def _resolve_single_source_layer(records: list[tuple[str, str, str]]) -> str | None:
        has_confidence = any(bool(confidence_path) for _key, confidence_path, _binary_path in records)
        has_binary = any(bool(binary_path) for _key, _confidence_path, binary_path in records)
        if has_binary:
            return "binary"
        if has_confidence:
            return "confidence"
        return None

    def _plans(self) -> list[tuple[str, list[tuple[str, str, str]]]]:
        plans: list[tuple[str, list[tuple[str, str, str]]]] = []
        for model_id in self._model_ids:
            plans.append((model_id, self._paired_records_for(model_id)))
        return plans

    def _layer_bank(self, model_id: str):
        """Ready bank of normal cells of a layer (built now when the run only asked for it), or None."""

        requested = self._reference_profiles.get(model_id)
        with self._profiler.stage("validation.grid.normal_bank"):
            profile = resolve_reference_profile(requested, self._config)
        if profile is not requested:
            self._reference_profiles[model_id] = profile
            self.referenceProfileReady.emit(model_id, profile)
        bank = getattr(profile, "normal_bank", None)
        return bank if bank is not None and bank.ready else None

    def _pair_analysis(self, key: str):
        """The chunk function of a pair; None for networks of one class without a bank of normal
        cells: without it nothing tells a cell from dirt, and such a pair is not computed."""

        _key, first_id, second_id = next(item for item in self._conflict_pairs if item[0] == key)
        first_bank, second_bank = self._layer_bank(first_id), self._layer_bank(second_id)
        if not is_agreement_key(key):
            if first_bank is None or second_bank is None:
                missing = [
                    name
                    for name, bank in ((first_id, first_bank), (second_id, second_bank))
                    if bank is None
                ]
                _LOGGER.warning(
                    "Class-conflict pair %s (%s vs %s) has no ready normal bank for %s; running without debris filtering",
                    key,
                    first_id,
                    second_id,
                    ", ".join(missing),
                )
            return partial(
                analyze_class_conflict_chunk,
                ones_bank=first_bank,
                zeros_bank=second_bank,
                use_cache=self._use_cache,
                config=self._pair_cell_config(),
            )
        if first_bank is None or second_bank is None:
            self._analysis_errors[key] = "no_normal_bank"
            self.analysisErrors.emit({key: "no_normal_bank"})
            return None
        return partial(
            analyze_network_disagreement_chunk,
            first_bank=first_bank,
            second_bank=second_bank,
            use_cache=self._use_cache,
            config=self._pair_cell_config(),
        )

    def _pair_cell_config(self):
        """The cell-check settings the layers of this run are analysed with, so a pair judges every
        piece exactly as the check of its layer does."""

        return _cell_error_config(self._config)

    def _pair_layer_verdicts(self, key: str, combined: dict):
        """For a pair: a function that adds to a chunk of frames what the check of each layer said
        about its pieces (from this job's results of the layer, else the ones given), so the pair
        does not classify the layers again. Built per chunk: only its frames are sent to the
        process. None when no layer has results."""

        _key, first_id, second_id = next(item for item in self._conflict_pairs if item[0] == key)

        def frames_of(model_id: str) -> dict:
            if not uses_normal_bank(self._reference_profiles.get(model_id), self._config):
                # The layer went the old way (no bank): its records say nothing of the bank's debris.
                return {}
            if model_id in combined:
                return {frame: next(iter(layers.values()), None) for frame, layers in combined[model_id].items() if layers}
            return dict(self._layer_results.get(model_id) or {})

        first_frames, second_frames = frames_of(first_id), frames_of(second_id)
        if not first_frames and not second_frames:
            return None
        min_area = max(int(DEBRIS_ANALYSIS_FLOOR_PX), int(self._config.debris_min_area_px))
        reason_types = self._config.enabled_reason_types

        def prepare(chunk):
            return tuple(
                (
                    frame,
                    first_path,
                    second_path,
                    layer_verdicts(first_frames.get(frame), mask_path=first_path, min_area_px=min_area, reason_types=reason_types),
                    layer_verdicts(second_frames.get(frame), mask_path=second_path, min_area_px=min_area, reason_types=reason_types),
                )
                for frame, first_path, second_path in chunk
            )

        return prepare

    def _pair_plans(self) -> list[tuple[str, list[tuple[str, str, str]]]]:
        return [
            (key, self._conflict_records_for(ones_id, zeros_id)) for key, ones_id, zeros_id in self._conflict_pairs
        ]

    def _prefetch_reference_profiles(self) -> None:
        """Resolve normal banks for every layer before pool submission."""

        for model_id in self._model_ids:
            requested = self._reference_profiles.get(model_id)
            with self._profiler.stage("validation.grid.normal_bank"):
                profile = resolve_reference_profile(requested, self._config)
            if profile is not requested:
                self._reference_profiles[model_id] = profile
                self.referenceProfileReady.emit(model_id, profile)
        for _key, ones_id, zeros_id in self._conflict_pairs:
            # Agreement pairs need banks ready before _pair_analysis runs.
            self._layer_bank(ones_id)
            self._layer_bank(zeros_id)

    def run(self) -> None:
        with activate_profiler(self._profiler):
            try:
                self._analysis_errors.clear()
                combined: dict[str, dict[str, dict[str, GridFrameAnalysisResult]]] = {}
                plans = self._plans()
                pair_plans = self._pair_plans()
                total_steps = len(plans) + len(pair_plans)
                item_total = sum(len(paired) for _key, paired in (*plans, *pair_plans))
                self._emit_progress(0, max(1, item_total), "", force=True)
                config = replace(self._config, include_debug_payload=False, debug=False)
                mode, max_workers, chunk_size, opencv_threads = _grid_inspection_execution_settings(
                    self._performance_config
                )
                self._prefetch_reference_profiles()
                shared_executor = None
                if mode != "sequential" and item_total > chunk_size:
                    try:
                        shared_executor = ProcessPoolExecutor(
                            max_workers=max_workers,
                            initializer=configure_grid_worker_process,
                            initargs=(opencv_threads,),
                        )
                    except (OSError, RuntimeError) as error:
                        _LOGGER.warning("Could not start shared multi-model pool; per-plan pools: %s", error)
                        shared_executor = None
                completed_total = 0
                step = 0
                try:
                    for model_id, paired in plans:
                        step += 1
                        if self._is_cancelled():
                            break
                        self.modelStarted.emit(model_id, int(step), int(total_steps))
                        per_model_payloads: dict[str, dict[str, GridFrameAnalysisResult]] = {}
                        combined[model_id] = per_model_payloads
                        if not paired:
                            continue
                        single_source_layer = self._resolve_single_source_layer(paired)
                        reference_profile = self._reference_profiles.get(model_id)
                        analyze = partial(
                            analyze_grid_frame_sources_chunk,
                            config=config,
                            use_cache=self._use_cache,
                            reference_profile=reference_profile,
                            single_source_layer=single_source_layer,
                            requested_layers=self._requested_layers,
                        )
                        completed_total = self._run_plan(
                            paired,
                            analyze,
                            per_model_payloads,
                            key=model_id,
                            completed_total=completed_total,
                            item_total=item_total,
                            mode=mode,
                            chunk_size=chunk_size,
                            max_workers=max_workers,
                            opencv_threads=opencv_threads,
                            executor=shared_executor,
                        )
                        self._settle_sparse(model_id, per_model_payloads, config)
                    for key, paired in pair_plans:
                        step += 1
                        if self._is_cancelled():
                            break
                        self.modelStarted.emit(key, int(step), int(total_steps))
                        per_pair_payloads: dict[str, dict[str, GridFrameAnalysisResult]] = {}
                        combined[key] = per_pair_payloads
                        if not paired:
                            continue
                        analyze = self._pair_analysis(key)
                        if analyze is None:
                            continue
                        with self._profiler.stage("validation.grid.pair_conflict", frame_count=len(paired)):
                            completed_total = self._run_plan(
                                paired,
                                analyze,
                                per_pair_payloads,
                                key=key,
                                completed_total=completed_total,
                                item_total=item_total,
                                mode=mode,
                                chunk_size=chunk_size,
                                max_workers=max_workers,
                                opencv_threads=opencv_threads,
                                executor=shared_executor,
                                prepare=self._pair_layer_verdicts(key, combined),
                            )
                finally:
                    if shared_executor is not None:
                        shared_executor.shutdown(wait=False, cancel_futures=True)
                if self._is_cancelled():
                    self._profiler.increment("runs.cancelled")
                    self.cancelled.emit()
                    return
            except Exception as error:
                _LOGGER.exception("Multi-model grid inspection failed")
                self.failed.emit(str(error))
                return
            finally:
                self._finish_profiling()
        self.finished.emit(combined)

    def _layer_frames_per_row(self, model_id: str) -> int:
        value = self._frames_per_row
        if isinstance(value, dict):
            return int(value.get(model_id) or value.get("", 0) or 0)
        return int(value or 0)

    def _settle_sparse(self, model_id: str, payloads: dict, config: GridDamageAnalysisConfig) -> None:
        """Sparse cells need every frame of the layer: marked after its frames, then sent again."""

        if self._is_cancelled() or not payloads or not sparse_cells_on(config):
            return
        with self._profiler.stage("validation.grid.sparse_cells", frame_count=len(payloads)):
            changed = settle_sparse_layer(
                payloads,
                self._records,
                model_id,
                frames_per_row=self._layer_frames_per_row(model_id),
                reach_sites=self._sparse_reach_sites,
                min_free_sides=self._sparse_free_sides,
                cancelled=self._is_cancelled,
                info_out=self.sparse_info,
            )
        if changed:
            self._flush_multi_results()
            self.multiModelResultsReady.emit({model_id: {str(frame): dict(value) for frame, value in changed.items()}})

    MULTI_RESULT_BATCH_FRAMES = 256
    MULTI_RESULT_BATCH_SECONDS = 0.2

    def _queue_multi_results(self, key: str, chunk_payloads: dict[str, dict[str, GridFrameAnalysisResult]]) -> None:
        """Finished chunks go to the window in batches: a signal per chunk of 16 frames made the
        window rebuild its lists thousands of times on a big run."""

        if not chunk_payloads:
            return
        if not self._multi_buffer:
            self._multi_buffer_since = monotonic()
        bucket = self._multi_buffer.setdefault(key, {})
        for frame, value in chunk_payloads.items():
            bucket[str(frame)] = dict(value)
        self._multi_buffer_frames += len(chunk_payloads)
        if (
            self._multi_buffer_frames >= self.MULTI_RESULT_BATCH_FRAMES
            or monotonic() - self._multi_buffer_since >= self.MULTI_RESULT_BATCH_SECONDS
        ):
            self._flush_multi_results()

    def _flush_multi_results(self) -> None:
        if not self._multi_buffer:
            return
        batch, self._multi_buffer = self._multi_buffer, {}
        self._multi_buffer_frames = 0
        self.multiModelResultsReady.emit(batch)

    def _run_plan(self, *args, **kwargs) -> int:
        try:
            return self._run_plan_chunks(*args, **kwargs)
        finally:
            self._flush_multi_results()

    def _run_plan_chunks(
        self,
        paired: list[tuple[str, str, str]],
        analyze,
        payloads: dict[str, dict[str, GridFrameAnalysisResult]],
        *,
        key: str,
        completed_total: int,
        item_total: int,
        mode: str,
        chunk_size: int,
        max_workers: int,
        opencv_threads: int,
        executor=None,
        prepare=None,
    ) -> int:
        """``prepare`` turns a chunk into the entries ``analyze`` gets, just before it runs."""

        chunks = tuple(tuple(paired[offset : offset + chunk_size]) for offset in range(0, len(paired), chunk_size))
        if mode == "sequential" or len(paired) <= chunk_size:
            return self._run_sequential(
                chunks, analyze, payloads, key=key, completed_total=completed_total, item_total=item_total, prepare=prepare
            )
        try:
            return self._run_process(
                chunks,
                analyze,
                payloads,
                key=key,
                completed_total=completed_total,
                item_total=item_total,
                max_workers=max_workers,
                opencv_threads=opencv_threads,
                executor=executor,
                prepare=prepare,
            )
        except (OSError, RuntimeError) as error:
            _LOGGER.warning("Multi-model grid process pool failed; continuing sequentially: %s", error)
            remaining = tuple(tuple(item for item in chunk if item[0] not in payloads) for chunk in chunks)
            return self._run_sequential(
                tuple(chunk for chunk in remaining if chunk),
                analyze,
                payloads,
                key=key,
                completed_total=completed_total,
                item_total=item_total,
                prepare=prepare,
            )

    def _apply_chunk(
        self,
        chunk: tuple[tuple[str, str, str], ...],
        chunk_payloads: dict[str, dict[str, GridFrameAnalysisResult]],
        errors: dict[str, str],
        *,
        payloads: dict[str, dict[str, GridFrameAnalysisResult]],
        key: str,
        completed_total: int,
        item_total: int,
    ) -> int:
        if errors:
            self._analysis_errors.update({f"{key}:{frame}": value for frame, value in errors.items()})
            self._profiler.increment("frames.errors", len(errors))
            self.analysisErrors.emit(dict(errors))
        if chunk_payloads:
            payloads.update(chunk_payloads)
            self._queue_multi_results(key, chunk_payloads)
        next_completed = min(item_total, completed_total + len(chunk))
        last_key = chunk[-1][0] if chunk else ""
        self._emit_progress(next_completed, max(1, item_total), last_key, force=next_completed >= item_total)
        return next_completed

    def _run_sequential(
        self,
        chunks: tuple[tuple[tuple[str, str, str], ...], ...],
        analyze,
        payloads: dict[str, dict[str, GridFrameAnalysisResult]],
        *,
        key: str,
        completed_total: int,
        item_total: int,
        prepare=None,
    ) -> int:
        for chunk in chunks:
            if self._is_cancelled():
                break
            chunk_payloads, errors = analyze(prepare(chunk) if prepare is not None else chunk)
            completed_total = self._apply_chunk(
                chunk,
                chunk_payloads,
                errors,
                payloads=payloads,
                key=key,
                completed_total=completed_total,
                item_total=item_total,
            )
        return completed_total

    def _run_process(
        self,
        chunks: tuple[tuple[tuple[str, str, str], ...], ...],
        analyze,
        payloads: dict[str, dict[str, GridFrameAnalysisResult]],
        *,
        key: str,
        completed_total: int,
        item_total: int,
        max_workers: int,
        opencv_threads: int,
        executor=None,
        prepare=None,
    ) -> int:
        owns_executor = executor is None
        if owns_executor:
            executor = ProcessPoolExecutor(
                max_workers=max_workers,
                initializer=configure_grid_worker_process,
                initargs=(opencv_threads,),
            )
        pending: dict[object, tuple[tuple[tuple[str, str, str], ...], float | None]] = {}
        submitted = 0
        fallback_chunks: list[tuple[tuple[str, str, str], ...]] = []
        timeout_seconds = _grid_inspection_frame_timeout_seconds()
        try:
            while not self._is_cancelled() and (submitted < len(chunks) or pending):
                while submitted < len(chunks) and len(pending) < max_workers * 2:
                    chunk = chunks[submitted]
                    submitted += 1
                    try:
                        future = executor.submit(analyze, prepare(chunk) if prepare is not None else chunk)
                    except (OSError, RuntimeError) as error:
                        _LOGGER.warning("Could not submit multi-model grid batch; sequential fallback: %s", error)
                        fallback_chunks.append(chunk)
                        fallback_chunks.extend(chunks[submitted:])
                        submitted = len(chunks)
                        break
                    pending[future] = (chunk, None)
                if not pending:
                    break
                done, _not_done = wait(tuple(pending), timeout=0.05, return_when=FIRST_COMPLETED)
                now = monotonic()
                for future, (chunk, started_at) in tuple(pending.items()):
                    if started_at is None and (future.running() or future.done()):
                        pending[future] = (chunk, now)
                timed_out = {
                    future
                    for future, (chunk, started_at) in pending.items()
                    if started_at is not None
                    and now - started_at >= timeout_seconds * max(1, len(chunk))
                }
                for future in set(done) | timed_out:
                    entry = pending.pop(future, None)
                    if entry is None:
                        continue
                    chunk, _started_at = entry
                    if future in timed_out and not future.done():
                        future.cancel()
                        _LOGGER.warning(
                            "Multi-model grid worker batch timed out after %.1fs; sequential fallback (%d frame(s))",
                            timeout_seconds * max(1, len(chunk)),
                            len(chunk),
                        )
                        fallback_chunks.append(chunk)
                        continue
                    try:
                        chunk_payloads, errors = future.result()
                    except Exception as error:
                        _LOGGER.warning("Multi-model grid worker batch failed; sequential fallback: %s", error)
                        fallback_chunks.append(chunk)
                        continue
                    completed_total = self._apply_chunk(
                        chunk,
                        chunk_payloads,
                        errors,
                        payloads=payloads,
                        key=key,
                        completed_total=completed_total,
                        item_total=item_total,
                    )
            if fallback_chunks and not self._is_cancelled():
                completed_total = self._run_sequential(
                    tuple(fallback_chunks),
                    analyze,
                    payloads,
                    key=key,
                    completed_total=completed_total,
                    item_total=item_total,
                    prepare=prepare,
                )
        finally:
            for future in pending:
                future.cancel()
            if owns_executor and executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
        return completed_total


class DetailPayloadWorker(WorkerBase):
    """Load the base detail payload without blocking the UI thread."""

    def __init__(
        self,
        record: FrameRecord,
        build_result: BuildResult,
        model_id: str | None,
        max_side: int | None,
        *,
        performance_config: PerformanceConfig | None = None,
    ) -> None:
        super().__init__(performance_config=performance_config, analysis_type="validation_detail")
        self._record = record
        self._build_result = build_result
        self._model_id = model_id
        self._max_side = max_side

    def run(self) -> None:
        with activate_profiler(self._profiler):
            try:
                self._emit_progress(0, 0, "", force=True)
                with self._profiler.stage("validation.ui.detail.prepare", frame_id=self._record.key, frame_count=1):
                    payload = load_frame_detail_base(
                        self._record,
                        self._build_result,
                        model_id=self._model_id,
                        max_side=self._max_side,
                    )
            except Exception as error:
                _LOGGER.exception("Detail payload loading failed for %s", self._record.key)
                self.failed.emit(str(error))
                return
            finally:
                self._finish_profiling()
        self.finished.emit(payload)


class DetailFindingsWorker(WorkerBase):
    """Gather (and compute what the run did not) every finding of one frame for the frame window."""

    def __init__(
        self,
        record: FrameRecord,
        build_result: BuildResult,
        *,
        performance_config: PerformanceConfig | None = None,
    ) -> None:
        super().__init__(performance_config=performance_config, analysis_type="validation_detail_findings")
        self._record = record
        self._build_result = build_result

    def run(self) -> None:
        with activate_profiler(self._profiler):
            try:
                with self._profiler.stage("validation.ui.detail.findings", frame_id=self._record.key, frame_count=1):
                    payload = load_frame_detail_findings(self._record, self._build_result)
            except Exception as error:
                _LOGGER.exception("Detail findings failed for %s", self._record.key)
                self.failed.emit(str(error))
                return
            finally:
                self._finish_profiling()
        self.finished.emit(payload)


class DetailConfidenceWorker(WorkerBase):
    """Compute heavy confidence/debug payload for one selected model in background."""

    def __init__(
        self,
        record: FrameRecord,
        build_result: BuildResult,
        model_id: str | None,
        max_side: int | None,
        detail_payload: dict[str, object],
        *,
        performance_config: PerformanceConfig | None = None,
    ) -> None:
        super().__init__(performance_config=performance_config, analysis_type="validation_detail_confidence")
        self._record = record
        self._build_result = build_result
        self._model_id = model_id
        self._max_side = max_side
        self._detail_payload = dict(detail_payload)
        self._detail_payload["model_confidence"] = dict((detail_payload.get("model_confidence") or {}))

    def run(self) -> None:
        with activate_profiler(self._profiler):
            try:
                self._emit_progress(0, 0, "", force=True)
                with self._profiler.stage("validation.confidence.detail", frame_id=self._record.key, frame_count=1):
                    payload = load_frame_detail_model_confidence(
                        self._record,
                        self._build_result,
                        model_id=self._model_id,
                        max_side=self._max_side,
                        detail_payload=self._detail_payload,
                    )
            except Exception as error:
                _LOGGER.exception("Detail confidence loading failed for %s", self._record.key)
                self.failed.emit(str(error))
                return
            finally:
                self._finish_profiling()
        self.finished.emit(payload)


class AttentionIssuesWorker(WorkerBase):
    """Build attention markers off the UI thread for the details dialog."""

    def __init__(
        self,
        *,
        values,
        mask,
        original,
        source: str,
        model_id: str,
        compute_mode: str,
        performance_config: PerformanceConfig | None = None,
    ) -> None:
        super().__init__(performance_config=performance_config, analysis_type="validation_detail_attention")
        self._values = values
        self._mask = mask
        self._original = original
        self._source = str(source or "output")
        self._model_id = str(model_id or "")
        self._compute_mode = str(compute_mode or "lightweight")

    def run(self) -> None:
        from .attention_issues import attention_issues_to_payload, build_attention_issues

        with activate_profiler(self._profiler):
            try:
                self._emit_progress(0, 0, "", force=True)
                with self._profiler.stage(
                    "validation.ui.detail.attention",
                    frame_id=self._model_id or "attention",
                    frame_count=1,
                ):
                    issues = build_attention_issues(
                        self._values,
                        self._mask,
                        original=self._original,
                        source=self._source,
                        model_id=self._model_id,
                        compute_mode=self._compute_mode,
                    )
                    payload = {
                        "model_id": self._model_id,
                        "compute_mode": self._compute_mode,
                        "issues": attention_issues_to_payload(issues),
                    }
            except Exception as error:
                _LOGGER.exception("Attention issues loading failed for %s", self._model_id)
                self.failed.emit(str(error))
                return
            finally:
                self._finish_profiling()
        self.finished.emit(payload)


# Preferred alias for the analytics worker used by the widget.
MetricsWorker = AnalyticsWorker

# Backward-compatible alias for legacy lite imports.
MismatchWorker = AnalyticsWorker
