"""Presenter for Karakal."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import threading
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from functools import partial
from datetime import datetime
from heapq import heappush, heapreplace
from math import isfinite
from pathlib import Path
from time import perf_counter

from PyQt6 import sip
from PyQt6.QtCore import QObject, QSignalBlocker, QThread, QTimer, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import (
    QApplication,
    QColorDialog,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QCheckBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from kraken_core.analysis_protocol import (
    AnalysisParameter,
    AnalysisProfileKind,
    AnalysisScaleMode,
    AnalysisSourceRole,
)

from ..core.score_scale import (
    format_metric_value,
    metric_badge_style,
    percentile_level_key,
    relative_goodness,
    score_badge_style,
)
from ..core.analysis_modes import (
    CONFIDENCE_COMPARISON_MODE,
    INTRA_MODEL_CONFIDENCE_MODE,
    INTER_MODEL_ANALYSIS_MODE,
    HEURISTIC_CHECK_DISPLAY_KEYS,
    MODEL_OUTPUT_CONFIDENCE_MODE,
    RISK_ANALYSIS_MODES,
    SINGLE_RESULT_RISK_DISPLAY_KEYS,
    POINT_OBJECT_TYPE,
    POLYGON_OBJECT_TYPE,
    confidence_metric_family,
    default_confidence_model_id,
    default_metric_key,
    display_metric_keys,
    geometry_mode_for_object_type,
    metric_level_key,
    object_type_from_geometry_mode,
    percentile_basis_keys,
    resolve_analysis_context,
)
from ..core.analysis_profiles import (
    DEFAULT_ANALYSIS_PROFILE,
    SINGLE_SOURCE_PROFILES,
    AnalysisPreflightReport,
    analysis_profile_definition,
    auto_validation_profile,
    build_standalone_preflight,
)
from ..core.heuristic_check import folder_holds_photos
from ..core.findings import frame_findings, summarize_findings
from ..core.topology_events import DETECTOR_TOPOLOGY
from ..core.photo_consistency import DETECTOR_PHOTO
from ..core.features import (
    show_conductor_zone,
    show_confidence_defects,
    show_grid_examples,
    show_other_mode_export,
    show_pair_matrices,
    show_reference_frame,
    tester_build,
)
from ..core.grid_error_export import (
    export_grid_cell_defect_frames,
    export_type_slug,
)
from ..core.backend_constants import (
    BCE_SCORE_CAP,
)
from ..core.domain import (
    BuildOptions,
    BuildResult,
    ComparisonPairSelection,
    ComparisonTarget,
    FolderSpec,
    FrameIdentity,
    FrameRecord,
    ModelSpec,
)
from ..core.grid_narrowing import (
    DISPLAY_ONLY_REASON_TYPES,
    GridNarrowing,
    can_narrow,
    default_run_debris_min_area,
    narrow_grid_frame_result,
)
from ..core.sparse_cells import (
    DEFAULT_SPARSE_FREE_SIDES,
    DEFAULT_SPARSE_REACH_SITES,
    SPARSE_REASON,
    copy_sparse_marks,
    normalize_free_sides,
    normalize_reach,
    run_pitch,
)
from ..core.pair_agreement import (
    AGREEMENT_MAX_COVER,
    AGREEMENT_REASON,
    AgreementThresholds,
    filter_network_disagreement,
)
from ..core.pair_conflict import _recount as _recount_pair
from ..core.pair_conflict import (
    CONFLICT_ANALYSIS_FLOOR_PX,
    CONFLICT_MIN_AREA_PX,
    CONFLICT_MIN_CELL_SHARE,
    PAIR_CONFLICT_LAYER,
    ConflictThresholds,
    filter_class_conflicts,
    pair_key,
    agreement_key,
    is_agreement_key,
    parse_pair_key,
)
from ..core.grid_calibration import GridCalibration, GridCellExample, reference_from_normal_examples, reference_pairs
from ..core.grid_anomaly import (
    DEBRIS_ANALYSIS_FLOOR_PX,
    DEBRIS_MIN_AREA_PX,
    GridDamageAnalysisConfig,
    GridFrameAnalysisResult,
    RunProfileRequest,
    estimate_run_normal_profile,
    with_bank_edits,
    uses_normal_bank,
)
from ..core.image_formats import SUPPORTED_IMAGE_EXTENSION_SET
from ..core.project_profile import AnalysisSourceBinding, KarakalAnalysisProfileV1, SourceBindingKind
from ..core.exports import (
    available_result_layer_exports,
    export_record_assets,
    export_result_layer_jpgs,
    export_result_layers_jpgs,
)
from ..core.metric_keys import (
    _parse_model_metric_key,
    combined_pair_metric_key,
    confidence_pair_metric_key,
    compute_metric_percentiles,
    metric_higher_is_better,
    metric_value_for_record,
    pair_metric_key,
    parse_combined_pair_metric_key,
    parse_confidence_pair_metric_key,
    parse_pair_metric_key,
)
from ..core.workers import (
    AnalyticsWorker,
    FrameIndexWorker,
    GridInspectionWorker,
    MultiModelGridInspectionWorker,
    PairedGridInspectionWorker,
    WorkerBase,
)
from ..infra.services import KarakalSettingsService
from ..ui.details_dialog import ExtendFrameDetailsDialog
from ..ui.grid_tuning_dialog import GridTuningDialog
from ..ui.matrix_view import MatrixLayoutConfig, build_matrix_layout
from ..ui.ui_components import FolderRowWidget
from ..ui.toolbar_icons import toolbar_icon
from ..ui.ui_constants import (
    DEFAULT_CELL_SIZE,
    DEFAULT_BOUNDARY_RADIUS,
    DEFAULT_COMPARISON_TARGET,
    DEFAULT_CONFIDENCE_UNCERTAINTY_DELTA,
    DEFAULT_CONFIDENCE_UNCERTAINTY_PROFILE,
    DEFAULT_SINGLE_RESULT_SENSITIVITY,
    DEFAULT_FRAMES_PER_ROW,
    FRAMES_PER_ROW_RANGE,
    DEFAULT_GEOMETRY_MODE,
    DEFAULT_GRADIENT_NAME,
    DEFAULT_MATRIX_COLUMNS,
    DEFAULT_MATRIX_LAYOUT_MODE,
    DEFAULT_MATRIX_SCORE_VIEW_MODE,
    DEFAULT_MATRIX_METRIC_KEY,
    DEFAULT_MASK_THRESHOLD,
    DEFAULT_MATRIX_ROWS,
    GRID_INSPECTION_DEFAULT_ERROR_TYPES,
    GRID_INSPECTION_DAMAGE_METRIC_KEY,
    GRID_INSPECTION_ERROR_TYPE_OPTIONS,
    GRID_INSPECTION_PRESET_VALUES,
    GRID_INSPECTION_TUNING_KEYS,
    apply_class_conflict_checkbox,
    grid_inspection_error_type_icon,
    DEFAULT_POINT_CONFIDENCE_RADIUS,
    DEFAULT_POINT_EXTRACTION_MODE,
    DEFAULT_POLYGON_CONFIDENCE_SUMMARY,
    DEFAULT_POLYGON_COMPARE_PROFILE,
    DEFAULT_TOTAL_FRAMES,
    FOLDER_BANK_EXCLUDED_ROLE,
    FOLDER_BANK_FILE_ROLE,
    FOLDER_CHECKED_ROLE,
    FOLDER_CONFIDENCE_ROLE,
    FOLDER_CONFIDENCE_EXPANDED_ROLE,
    FOLDER_FRAMES_PER_ROW_ROLE,
    FOLDER_CELL_CLASS_ROLE,
    FOLDER_MANUAL_CELLS_ROLE,
    FOLDER_MARKUP_ROLE,
    FOLDER_ORIGINAL_ROLE,
    FOLDER_LABEL_ROLE,
    FOLDER_ROW_MIN_HEIGHT,
    MATRIX_METRIC_OPTIONS,
    PERCENTILE_BAND_BOUNDS,
    PERCENTILE_BAND_TITLES,
    CONFIDENCE_UNCERTAINTY_PROFILE_VALUES,
    POLYGON_COMPARE_PROFILE_VALUES,
)
from .state import ExtendMatrixTabState

_PRESENTER_ORPHAN_THREADS: set[tuple[QThread, object]] = set()


class _GridDetailsAnalyzeWorker(QObject):
    """Run analyze_grid_frame_path off the UI thread when opening details."""

    finished = pyqtSignal(object, object, object)

    def __init__(self, analyze_callable) -> None:
        super().__init__()
        self._analyze_callable = analyze_callable

    def run(self) -> None:
        try:
            result, cells = self._analyze_callable()
            self.finished.emit(result, cells, None)
        except Exception as error:  # noqa: BLE001 - surfaced to UI
            self.finished.emit(None, (), error)


class _GridErrorTreeWorker(QObject):
    """Build the «By dirt zones» tree (dirt_error_tree.build_tree) off the UI thread."""

    # generation of the request, layer nodes (None: stopped or failed)
    finished = pyqtSignal(int, object)

    def __init__(self, snapshot, generation: int, cancel: threading.Event) -> None:
        super().__init__()
        self._snapshot = snapshot
        self._generation = int(generation)
        self._cancel = cancel

    def run(self) -> None:
        from ..core.dirt_error_tree import TreeBuildCancelled, build_tree

        layers = None
        try:
            layers = build_tree(self._snapshot, self._cancel.is_set)
        except TreeBuildCancelled:
            layers = None
        except Exception:  # noqa: BLE001 - the old tree stays; the reason goes to the log
            _LOGGER.exception("Dirt error tree build failed")
        self._snapshot = None
        self.finished.emit(self._generation, layers)


def _release_presenter_orphan(worker: object, thread: QThread) -> None:
    _PRESENTER_ORPHAN_THREADS.discard((thread, worker))
    if worker is not None and hasattr(worker, "deleteLater"):
        worker.deleteLater()
    thread.deleteLater()


PAIR_ROLE_MODEL_IDS = int(Qt.ItemDataRole.UserRole) + 40
PAIR_OPERATION_ORDER = ("xor", "iou", "dice")
PAIR_OPERATION_LABELS = {"xor": "XOR", "iou": "IoU", "dice": "Dice"}
PAIR_OPERATION_SHORT_LABELS = {"xor": "X", "iou": "I", "dice": "D"}
GRID_INSPECTION_ERROR_LIST_LIMIT = 1000
_LOGGER = logging.getLogger(__name__)


# Layer of ``grid_inspection_payloads_by_layer`` with the conflicts of the shown layer's pairs.
PAIR_MARKS_LAYER = "pair_conflict"


@dataclass(frozen=True, slots=True)
class GridLayerPair:
    """Two layers of one object: a ones and a zeros layer (a place both paint is an error), or two
    layers of one cell class (a cell only one of them found is a place to check)."""

    key: str
    first_id: str
    second_id: str
    first_name: str
    second_name: str
    # "" for ones/zeros; "ones" or "zeros" for two networks of that class.
    same_class: str = ""

    @property
    def is_agreement(self) -> bool:
        return bool(self.same_class)


@dataclass
class _DirtFilterRefreshContext:
    """One-toggle snapshot: settings shared by matrix merge, detached windows and the error list."""

    narrowing: object | None
    hide_in_dirt: bool
    selected_error_types: tuple[str, ...]
    conflict_pairs: tuple[GridLayerPair, ...]
    # Reused region tuples so cell_dirt_level cache keys stay stable within the refresh.
    regions_cache: dict[tuple, tuple] = field(default_factory=dict)
    # Unified payloads per matrix selection (shared by windows on the same layer).
    payloads_by_selection: dict[str, dict[str, object]] = field(default_factory=dict)


def _example_pairs(value: object) -> tuple[tuple[str, tuple[tuple[str, float], ...]], ...]:
    if not isinstance(value, list):
        return ()
    pairs = []
    for item in value:
        if not isinstance(item, dict):
            continue
        features = item.get("features")
        if not isinstance(features, dict):
            continue
        pairs.append((str(item.get("label") or ""), tuple((str(key), float(number)) for key, number in features.items())))
    return tuple(pairs)


# The pair-type filters and where the operator's choice is kept while the filter is unavailable.
PAIR_FILTER_WISHES = {"class_conflict": "_class_conflict_user_wants", "network_only": "_network_only_user_wants"}


def _own_enabled(checkbox) -> bool:
    """The checkbox's own switch, whatever its group says (the group is off while nothing is loaded)."""

    test = getattr(checkbox, "testAttribute", None)
    if not callable(test):
        return bool(checkbox.isEnabled())
    # WA_Disabled is set by a disabled parent too; WA_ForceDisabled only by the checkbox itself.
    return not test(Qt.WidgetAttribute.WA_ForceDisabled)


class KarakalPresenter(QObject):
    """Coordinate UI state, background workers and matrix tabs."""

    # A profile was saved or loaded: the home page lists the profiles again.
    profilesChanged = pyqtSignal()

    def __init__(self, view, settings_service: KarakalSettingsService) -> None:
        super().__init__(view)
        self._view = view
        self._settings_service = settings_service
        from ..core.data_folder import set_data_root

        # Projects, profiles and exports live in the data folder chosen in the settings.
        set_data_root(self._settings_service.load_data_folder() or None)
        self._worker_thread: QThread | None = None
        self._worker = None
        self._worker_kind: str | None = None
        self._active_compute_state: ExtendMatrixTabState | None = None
        self._export_folder: Path | None = None
        self._saved_validation_mask_payload: dict[str, object] = (
            self._settings_service.load_validation_mask_payload() or {}
        )
        self._folder_check_guard = False
        self._pair_matrix_guard = False
        self._pair_defaults_initialized = False
        self._comparison_pair_operations: dict[tuple[str, str], set[str]] = {}
        self._pair_operation_buttons: dict[tuple[str, str, str], QPushButton] = {}
        self._tab_states: dict[object, ExtendMatrixTabState] = {}
        self._pending_build_snapshot: dict[str, object] | None = None
        self._details_dialogs: list[ExtendFrameDetailsDialog] = []
        # Extra matrix windows of the current run (not saved in the project).
        self._detached_matrix_windows: list = []
        self._grid_tuning_preset = "balanced"
        try:
            stored = GridCalibration.from_payload(self._settings_service.load_grid_calibration_payload())
        except Exception:
            _LOGGER.warning("Ignoring unreadable grid calibration", exc_info=True)
            stored = GridCalibration()
        if tester_build():
            stored = GridCalibration()
        self._grid_calibration_confirmed = stored
        self._grid_calibration = stored
        self._class_conflict_user_wants = True
        # The operator's wish for «Only one network found», kept while its checkbox is unavailable.
        self._network_only_user_wants = True
        self._grid_custom_tuning = None
        self._grid_preview_tuning = None
        self._grid_debris_min_area_px = int(DEBRIS_MIN_AREA_PX)
        # Sparse cell: no other cell along its row and column within this many lattice pitches.
        # «Auto» searches DEFAULT_SPARSE_REACH_SITES pitches on both axes; off, the operator's X and Y.
        self._grid_sparse_reach_auto = True
        self._grid_sparse_reach = (float(DEFAULT_SPARSE_REACH_SITES), float(DEFAULT_SPARSE_REACH_SITES))
        # Sparse when at least this many of the four sides have no neighbour in the area.
        self._grid_sparse_free_sides = int(DEFAULT_SPARSE_FREE_SIDES)
        self._pair_conflict_min_area_px = int(CONFLICT_MIN_AREA_PX)
        self._pair_conflict_min_share = float(CONFLICT_MIN_CELL_SHARE)
        self._pair_agreement_max_cover = float(AGREEMENT_MAX_COVER)
        # Pairs the operator took out of the next run in the pair matrix; every other pair is computed.
        self._pair_skipped: set[str] = set()
        # Pairs of one class the last run could not compute: a layer has no bank of normal cells.
        self._pair_no_bank: set[str] = set()
        self._pair_matrix_auto_opened = False
        self._grid_pair_buttons: dict[str, QPushButton] = {}
        self._active_grid_pair_only = False
        # Slider drags and typing settle before the open frames are re-analyzed.
        self._grid_debris_refresh_timer = QTimer(self)
        self._grid_debris_refresh_timer.setSingleShot(True)
        self._grid_debris_refresh_timer.setInterval(250)
        self._grid_debris_refresh_timer.timeout.connect(self._refresh_details_after_debris_change)
        self._grid_types_refresh_timer = QTimer(self)
        self._grid_types_refresh_timer.setSingleShot(True)
        self._grid_types_refresh_timer.setInterval(150)
        self._grid_types_refresh_timer.timeout.connect(self._apply_grid_view_settings)
        self._grid_tuning_dialog = None
        self._grid_frame_examples: dict[str, list[dict[str, object]]] = {}
        self._details_view_payload: dict[str, object] = self._settings_service.load_details_view_payload() or {}
        self._request_generation = 0
        self._active_request_generation: int | None = None
        self._active_processing_keys: set[str] = set()
        self._active_grid_inspection_partial_keys: set[str] | None = None
        self._app_mode_refresh_generation = 0
        self._active_progress_current = 0
        self._active_progress_total = 0
        self._active_progress_key = ""
        self._deferred_analytics_restart: tuple[ExtendMatrixTabState, bool] | None = None
        self._histogram_update_generation = 0
        self._last_active_tab_state: ExtendMatrixTabState | None = None
        self._analysis_profile = DEFAULT_ANALYSIS_PROFILE
        self._auto_profile_syncing = False
        self._preflight_signature: tuple[object, ...] | None = None
        self._preflight_report: AnalysisPreflightReport | None = None
        self._auto_compute_after_build = False
        self._auto_compute_state_after_cleanup: ExtendMatrixTabState | None = None
        self._frame_sets_controller = None
        if getattr(view, "grid_inspection_legend", None) is not None and getattr(
            view, "grid_inspection_matrix_views", None
        ):
            from .frame_sets_controller import FrameSetsController

            self._frame_sets_controller = FrameSetsController(self)
        from .bank_controller import BankController

        # Edits of the layers' banks of normal cells: not an error, taking examples out, bank files, undo.
        self._bank_controller = BankController(self)
        self._dirt_controller = None
        if getattr(view, "dirt_controls", None) is not None:
            from .dirt_controller import DirtController

            self._dirt_controller = DirtController(self, view.dirt_controls)
            self._dirt_controller.resultsChanged.connect(self._on_dirt_results_changed)
        from .project_controller import ProjectController

        # Computed runs saved as projects and opened again without recomputing.
        self._project_controller = ProjectController(self)
        self._batch_controller = None
        if getattr(view, "home_page", None) is not None:
            from .batch_controller import BatchController

            # The home page: compute and export, the matrix of a snapshot, recent selections.
            self._batch_controller = BatchController(self, view.home_page)

    def __getattr__(self, name: str):
        return getattr(self._view, name)

    def _live_ui_mode(self):
        from ..core.performance import LiveUiMode, load_performance_config

        config = getattr(getattr(self, "_view", None), "performance_config", None)
        if config is not None and hasattr(config, "live_ui_mode"):
            return config.live_ui_mode
        return load_performance_config().live_ui_mode

    def _defer_live_ui(self) -> bool:
        """Skip mid-run matrix/errors/dirt paints; progress bar still updates."""

        from ..core.performance import LiveUiMode

        mode = self._live_ui_mode()
        return mode in {LiveUiMode.DEFERRED, LiveUiMode.OFF}

    def _later(self, msec: int, callback) -> None:
        """Run callback after msec on a timer of this presenter: when the window (and with it the
        presenter) is gone, the timer is gone too and the call never reaches deleted widgets."""

        timer = QTimer(self)
        timer.setSingleShot(True)

        def _run(*_args) -> None:
            # QTimer.timeout may be delivered with 0 args; do not forward them into lambdas that
            # only declare defaulted captures (pytest-qt teardown otherwise sees missing ``s``).
            callback()

        timer.timeout.connect(_run)
        timer.timeout.connect(timer.deleteLater)
        timer.start(max(0, int(msec)))

    def _current_tab_state(self) -> ExtendMatrixTabState | None:
        widget = self.matrix_tabs.currentWidget()
        if widget is None:
            if self._last_active_tab_state is not None and any(
                candidate is self._last_active_tab_state for candidate in self._tab_states.values()
            ):
                return self._last_active_tab_state
            return None
        state = self._tab_states.get(widget)
        if state is not None:
            return state
        if self._last_active_tab_state is not None and any(
            candidate is self._last_active_tab_state for candidate in self._tab_states.values()
        ):
            return self._last_active_tab_state
        return None

    @staticmethod
    def _set_row_visible(row: object | None, visible: bool) -> None:
        if row is not None and hasattr(row, "setVisible"):
            row.setVisible(bool(visible))

    def _selected_analysis_mode(self) -> str:
        return str(self.analysis_mode_combo.currentData() or INTER_MODEL_ANALYSIS_MODE)

    def _selected_grid_error_types(self) -> tuple[str, ...]:
        ctx = getattr(self, "_dirt_filter_refresh_context", None)
        if isinstance(ctx, _DirtFilterRefreshContext):
            return ctx.selected_error_types
        checks = getattr(self, "grid_error_type_checks", {}) or {}
        selected: list[str] = []
        for _label_key, error_type in GRID_INSPECTION_ERROR_TYPE_OPTIONS:
            checkbox = checks.get(str(error_type)) if isinstance(checks, dict) else None
            if str(error_type) in PAIR_FILTER_WISHES and checkbox is not None and not _own_enabled(checkbox):
                # Unavailable now (no such pair ticked): the operator's choice still holds.
                if getattr(self, PAIR_FILTER_WISHES[str(error_type)], True):
                    selected.append(str(error_type))
                continue
            if checkbox is None:
                selected.append(str(error_type))
                continue
            try:
                if checkbox.isChecked():
                    selected.append(str(error_type))
            except Exception:
                selected.append(str(error_type))
        return tuple(selected)

    def _selected_grid_compute_layers(self) -> tuple[str, ...]:
        keys = self._grid_inspection_layer_keys()
        checks = getattr(self, "grid_layer_compute_checks", {}) or {}
        selected: list[str] = []
        for layer_key in keys:
            if layer_key == "confidence" and not show_confidence_defects():
                continue
            checkbox = checks.get(str(layer_key)) if isinstance(checks, dict) else None
            if checkbox is None:
                selected.append(str(layer_key))
                continue
            try:
                if checkbox.isChecked():
                    selected.append(str(layer_key))
            except Exception:
                selected.append(str(layer_key))
        return tuple(selected) or ("confidence",)

    def _selected_grid_display_layer(self) -> str:
        compute_layers = self._selected_grid_compute_layers()
        combo = getattr(self, "grid_layer_display_combo", None)
        preferred = ""
        if combo is not None:
            try:
                preferred = str(combo.currentData() or "")
            except Exception:
                preferred = ""
        if preferred in compute_layers:
            return preferred
        return compute_layers[0] if compute_layers else "confidence"

    def _on_grid_layer_compute_selection_changed(self, *_args) -> None:
        checks = getattr(self, "grid_layer_compute_checks", {}) or {}
        selected = self._selected_grid_compute_layers()
        if not selected and isinstance(checks, dict):
            fallback = checks.get("binary") if not show_confidence_defects() else None
            fallback = fallback or checks.get("confidence") or next(iter(checks.values()), None)
            if fallback is not None:
                blocker = QSignalBlocker(fallback)
                fallback.setChecked(True)
                del blocker
                selected = self._selected_grid_compute_layers()
        display = self._selected_grid_display_layer()
        combo = getattr(self, "grid_layer_display_combo", None)
        if combo is not None and str(combo.currentData() or "") != display:
            index = combo.findData(display)
            if index >= 0:
                blocker = QSignalBlocker(combo)
                combo.setCurrentIndex(index)
                del blocker

    def _on_grid_layer_display_selection_changed(self, *_args) -> None:
        combo = getattr(self, "grid_layer_display_combo", None)
        checks = getattr(self, "grid_layer_compute_checks", {}) or {}
        if combo is None or not isinstance(checks, dict):
            return
        layer_key = str(combo.currentData() or "")
        checkbox = checks.get(layer_key)
        if checkbox is not None and not checkbox.isChecked():
            blocker = QSignalBlocker(checkbox)
            checkbox.setChecked(True)
            del blocker

    @staticmethod
    def _normalize_grid_error_types(value: object) -> tuple[str, ...]:
        allowed = tuple(str(error_type) for _label_key, error_type in GRID_INSPECTION_ERROR_TYPE_OPTIONS)
        allowed_set = set(allowed)
        # Settings that name no types are of versions with the zone off by default: they keep it off.
        unnamed = tuple(item for item in GRID_INSPECTION_DEFAULT_ERROR_TYPES if item != "conductor_zone")
        if value is None:
            return unnamed
        if isinstance(value, str):
            raw_values = (value,)
        else:
            try:
                raw_values = tuple(value)  # type: ignore[arg-type]
            except Exception:
                return unnamed
        selected = tuple(
            error_type
            for error_type in allowed
            if error_type in {str(item) for item in raw_values} and error_type in allowed_set
        )
        return selected

    def _grid_tuning_values(self) -> dict[str, int]:
        custom = getattr(self, "_grid_custom_tuning", None)
        if isinstance(custom, dict) and custom:
            return {
                key: int(custom.get(key, GRID_INSPECTION_PRESET_VALUES["balanced"][key]))
                for key in GRID_INSPECTION_TUNING_KEYS
            }
        preset = str(getattr(self, "_grid_tuning_preset", "balanced") or "balanced")
        values = GRID_INSPECTION_PRESET_VALUES.get(preset) or GRID_INSPECTION_PRESET_VALUES["balanced"]
        return {key: int(values[key]) for key in GRID_INSPECTION_TUNING_KEYS}

    @staticmethod
    def _put_calibration_in_payload(payload: dict[str, object], calibration: GridCalibration | None) -> None:
        if calibration is None:
            return
        if isinstance(calibration.reference, dict) and calibration.reference:
            payload["calibration_reference"] = dict(calibration.reference)
        payload["calibration_fingerprint"] = calibration.fingerprint()
        payload["example_influence"] = float(calibration.example_influence)
        payload["calibration_examples"] = [
            {"label": item["label"], "features": dict(item["features"])} for item in calibration.example_records()
        ]
        if calibration.calibration_frame_keys:
            payload["calibration_frame_keys"] = list(calibration.calibration_frame_keys)

    def _grid_inspection_config_payload(self) -> dict[str, object]:
        payload: dict[str, object] = dict(self._grid_tuning_values())
        # Disagreement of two networks is no finding of the cell analysis.
        payload["enabled_error_types"] = [
            item for item in self._selected_grid_error_types() if item != AGREEMENT_REASON
        ]
        payload["requested_layers"] = list(self._selected_grid_compute_layers())
        payload["display_layer"] = "unified"
        payload["tuning_preset"] = str(getattr(self, "_grid_tuning_preset", "balanced") or "balanced")
        payload["debris_min_area_px"] = int(getattr(self, "_grid_debris_min_area_px", DEBRIS_MIN_AREA_PX))
        # The run keeps debris down to this size; the operator's size is applied on display.
        payload["debris_analysis_floor_px"] = float(DEBRIS_ANALYSIS_FLOOR_PX)
        payload["sparse_reach_auto"] = bool(getattr(self, "_grid_sparse_reach_auto", True))
        manual = tuple(getattr(self, "_grid_sparse_reach", (DEFAULT_SPARSE_REACH_SITES, DEFAULT_SPARSE_REACH_SITES)))
        payload["sparse_reach_x"] = float(manual[0])
        payload["sparse_reach_y"] = float(manual[1])
        payload["sparse_free_sides"] = int(getattr(self, "_grid_sparse_free_sides", DEFAULT_SPARSE_FREE_SIDES))
        # Shown conflicts of ones/zeros pairs; applied on display, never a reason for a new run.
        payload["conflict_min_area_px"] = int(getattr(self, "_pair_conflict_min_area_px", CONFLICT_MIN_AREA_PX))
        payload["conflict_min_cell_share"] = float(getattr(self, "_pair_conflict_min_share", CONFLICT_MIN_CELL_SHARE))
        payload["agreement_max_cover"] = float(getattr(self, "_pair_agreement_max_cover", AGREEMENT_MAX_COVER))
        payload["skipped_pairs"] = sorted(getattr(self, "_pair_skipped", ()) or ())
        if not show_conductor_zone():
            payload["enabled_error_types"] = [
                item for item in payload["enabled_error_types"] if str(item) != "conductor_zone"
            ]
        # Stored apart from the types: settings of older versions always list the zone there.
        payload["conductor_zone_enabled"] = "conductor_zone" in payload["enabled_error_types"]
        # A pair's finding, never a type of the cell analysis: kept apart from the run's types.
        payload["network_only_enabled"] = AGREEMENT_REASON in set(self._selected_grid_error_types())
        if tester_build():
            return payload
        calibration = getattr(self, "_grid_calibration_confirmed", None)
        self._put_calibration_in_payload(payload, calibration)
        return payload

    def _sync_grid_tuning_slider_labels(self) -> None:
        labels = getattr(self, "grid_tuning_value_labels", {}) or {}
        sliders = getattr(self, "grid_tuning_sliders", {}) or {}
        for key, slider in sliders.items():
            label = labels.get(key)
            if label is not None:
                label.setText(str(int(slider.value())))

    def _set_grid_inspection_config_controls(self, payload: dict[str, object] | None) -> None:
        values = dict(payload or {})
        enabled_error_types = self._normalize_grid_error_types(values.get("enabled_error_types"))
        checks = getattr(self, "grid_error_type_checks", {}) or {}
        if isinstance(checks, dict):
            for _label_key, error_type in GRID_INSPECTION_ERROR_TYPE_OPTIONS:
                checkbox = checks.get(str(error_type))
                if checkbox is None:
                    continue
                blocker = QSignalBlocker(checkbox)
                if str(error_type) == "conductor_zone":
                    # On by default (main window); saved settings without the key are of versions
                    # with the zone off by default and open as they were. No settings: the default.
                    if values:
                        checkbox.setChecked(bool(values.get("conductor_zone_enabled", False)))
                elif str(error_type) == AGREEMENT_REASON:
                    self._network_only_user_wants = bool(values.get("network_only_enabled", True))
                    checkbox.setChecked(self._network_only_user_wants)
                else:
                    checkbox.setChecked(str(error_type) in enabled_error_types)
                del blocker
        raw_types = values.get("enabled_error_types")
        if raw_types is not None:
            try:
                names = {str(item) for item in raw_types}
            except TypeError:
                names = {str(raw_types)}
            self._class_conflict_user_wants = "class_conflict" in names
        self._sync_class_conflict_controls(self._current_tab_state() if hasattr(self, "matrix_tabs") else None)
        if values.get("debris_min_area_px") is not None:
            try:
                self._apply_grid_debris_min_area(int(values["debris_min_area_px"]))
            except (TypeError, ValueError):
                pass
        try:
            if "sparse_reach_auto" in values:
                self._apply_grid_sparse_reach(
                    bool(values["sparse_reach_auto"]),
                    (float(values.get("sparse_reach_x", DEFAULT_SPARSE_REACH_SITES)), float(values.get("sparse_reach_y", DEFAULT_SPARSE_REACH_SITES))),
                )
            elif values.get("sparse_reach_sites") is not None:
                # 0.4.9803-0.4.9804: one distance for both axes.
                value = float(values["sparse_reach_sites"])
                self._apply_grid_sparse_reach(value == DEFAULT_SPARSE_REACH_SITES, (value, value))
            if values.get("sparse_free_sides") is not None:
                self._apply_grid_sparse_free_sides(int(values["sparse_free_sides"]))
        except (TypeError, ValueError):
            pass
        if values.get("conflict_min_area_px") is not None or values.get("conflict_min_cell_share") is not None:
            try:
                self._apply_pair_conflict_thresholds(
                    int(values.get("conflict_min_area_px", self._pair_conflict_min_area_px)),
                    float(values.get("conflict_min_cell_share", self._pair_conflict_min_share)),
                    refresh=False,
                )
            except (TypeError, ValueError):
                pass
        if values.get("agreement_max_cover") is not None:
            try:
                self._apply_pair_agreement_cover(float(values["agreement_max_cover"]), refresh=False)
            except (TypeError, ValueError):
                pass
        skipped = values.get("skipped_pairs")
        if isinstance(skipped, (list, tuple)):
            self._pair_skipped = {str(key) for key in skipped}
        requested_layers = self._normalize_grid_layers(values.get("requested_layers"))
        layer_checks = getattr(self, "grid_layer_compute_checks", {}) or {}
        if isinstance(layer_checks, dict) and layer_checks:
            for layer_key in self._grid_inspection_layer_keys():
                checkbox = layer_checks.get(str(layer_key))
                if checkbox is None:
                    continue
                blocker = QSignalBlocker(checkbox)
                checkbox.setChecked(str(layer_key) in requested_layers)
                del blocker
        display_layer = str(values.get("display_layer") or "")
        if display_layer not in requested_layers:
            display_layer = requested_layers[0] if requested_layers else "confidence"
        combo = getattr(self, "grid_layer_display_combo", None)
        if combo is not None:
            index = combo.findData(display_layer)
            if index >= 0:
                blocker = QSignalBlocker(combo)
                combo.setCurrentIndex(index)
                del blocker

    @staticmethod
    def _normalize_grid_layers(value: object) -> tuple[str, ...]:
        allowed = ("confidence", "binary")
        allowed_set = set(allowed)
        if value is None:
            return ("confidence", "binary")
        if isinstance(value, str):
            raw_values = (value,)
        else:
            try:
                raw_values = tuple(value)  # type: ignore[arg-type]
            except Exception:
                return ("confidence", "binary")
        selected = tuple(layer for layer in allowed if layer in {str(item) for item in raw_values} and layer in allowed_set)
        return selected or ("confidence",)

    @staticmethod
    def _slider_unit(payload: dict[str, object], key: str, default: int) -> float:
        try:
            return max(0.0, min(1.0, float(payload.get(key, default)) / 100.0))
        except (TypeError, ValueError):
            return max(0.0, min(1.0, float(default) / 100.0))

    @staticmethod
    def _grid_damage_config_from_payload(payload: dict[str, object] | None) -> GridDamageAnalysisConfig:
        values = dict(payload or {})
        if not any(key in values for key in GRID_INSPECTION_TUNING_KEYS):
            values.update(GRID_INSPECTION_PRESET_VALUES["balanced"])
        fill = KarakalPresenter._slider_unit(values, "fill_sensitivity", 60)
        debris = KarakalPresenter._slider_unit(values, "debris_sensitivity", 75)
        merge = KarakalPresenter._slider_unit(values, "merge_sensitivity", 35)
        geometry = KarakalPresenter._slider_unit(values, "geometry_sensitivity", 40)
        disagreement = KarakalPresenter._slider_unit(values, "disagreement_sensitivity", 50)
        enabled_error_types = KarakalPresenter._normalize_grid_error_types(values.get("enabled_error_types"))
        # Conflicts and sparse cells are computed whatever their checkbox says; it only shows them.
        # Kept out of the filter's say here, switching them never misses the frame cache.
        enabled_error_types = tuple(enabled_error_types) + tuple(
            sorted(DISPLAY_ONLY_REASON_TYPES - set(enabled_error_types))
        )
        return GridDamageAnalysisConfig(
            include_debug_payload=False,
            debug=False,
            blur_radius=1,
            min_contour_area=max(2.0, 14.0 - 10.0 * debris),
            min_cell_size=2,
            filled_ratio_delta=max(0.04, 0.42 - 0.34 * fill),
            filled_ratio_absolute=max(0.20, 0.72 - 0.30 * fill),
            bad_score_threshold=max(0.25, 0.92 - 0.50 * disagreement),
            merged_size_ratio=max(1.10, 1.95 - 0.75 * merge),
            merged_area_ratio=max(1.10, 1.95 - 0.78 * merge),
            geometry_solidity_limit=max(0.40, min(0.95, 0.50 + 0.40 * geometry)),
            geometry_iou_threshold=0.55,
            centroid_mismatch_ratio=0.55,
            enabled_reason_types=enabled_error_types,
            scoring_mode="calibrated",
            fill_sensitivity=int(values.get("fill_sensitivity", 60)),
            debris_sensitivity=int(values.get("debris_sensitivity", 75)),
            geometry_sensitivity=int(values.get("geometry_sensitivity", 40)),
            merge_sensitivity=int(values.get("merge_sensitivity", 35)),
            # Analysis keeps all debris down to the floor; the operator's size only hides
            # debris marks on display (matrix narrowing, frame window), never other verdicts.
            debris_min_area_px=int(DEBRIS_ANALYSIS_FLOOR_PX),
            calibration_reference=reference_pairs(values.get("calibration_reference") if isinstance(values.get("calibration_reference"), dict) else None),
            calibration_examples=_example_pairs(values.get("calibration_examples")),
            example_influence=float(values.get("example_influence") or 0.5),
            calibration_fingerprint=str(values.get("calibration_fingerprint") or ""),
        ).normalized()

    def _selected_grid_damage_config(self) -> GridDamageAnalysisConfig:
        return self._grid_damage_config_from_payload(self._grid_inspection_config_payload())

    @staticmethod
    def _grid_inspection_layer_keys() -> tuple[str, ...]:
        return ("confidence", "binary")

    def _grid_inspection_views(self) -> dict[str, object]:
        """Matrix widgets of the main grid-inspection tab (active layer projection target)."""

        views = getattr(self, "grid_inspection_matrix_views", None)
        if isinstance(views, dict) and views:
            return {str(key): value for key, value in views.items()}
        view = getattr(self, "grid_inspection_matrix_view", None)
        return {"confidence": view} if view is not None else {}

    def _detached_matrix_views(self) -> list:
        return [
            window.matrix_view
            for window in list(getattr(self, "_detached_matrix_windows", ()) or ())
            if getattr(window, "matrix_view", None) is not None
        ]

    def _all_grid_matrix_views(self) -> list:
        """Tab matrices plus detached windows (dirt marks / peaks / shared chrome)."""

        views = list(self._grid_inspection_views().values())
        views.extend(self._detached_matrix_views())
        return views

    def _grid_inspection_model_id_for_state(self, state: ExtendMatrixTabState) -> str | None:
        current = str(getattr(state, "grid_inspection_model_id", "") or "")
        valid_ids = {str(spec.model_id) for spec in tuple(state.build_result.model_specs or ())}
        if current in valid_ids:
            return current
        current_item = self.folder_list.currentItem() if hasattr(self, "folder_list") else None
        if current_item is not None:
            selected = self._model_id_for_folder_item(current_item, state.build_result)
            if selected in valid_ids:
                return str(selected)
        for spec in tuple(state.build_result.model_specs or ()):
            model_id = str(spec.model_id)
            if any(
                bool((record.model_mask_paths or {}).get(model_id))
                and bool((record.model_prob_paths or {}).get(model_id))
                for record in tuple(state.build_result.records or ())
            ):
                return model_id
        specs = tuple(state.build_result.model_specs or ())
        return str(specs[0].model_id) if specs else None

    # --- Matrix layer selector (per-model / all-layers) ---------------------

    def _grid_inspection_matrix_selection(self, state: ExtendMatrixTabState | None = None) -> str:
        """Return the model id of the layer shown in the matrix."""

        state = state or self._current_tab_state()
        if state is None:
            return ""
        return str(getattr(state, "grid_inspection_matrix_selection", "") or "")

    def _sync_grid_inspection_matrix_selector(self, state: ExtendMatrixTabState | None = None) -> None:
        combo = getattr(self._view, "grid_matrix_layer_combo", None)
        row = getattr(self._view, "_grid_matrix_layer_row", None)
        if combo is None:
            return
        state = state or self._current_tab_state()
        specs = tuple(self._checked_model_specs())
        model_count = len(specs)
        current_selection = self._grid_inspection_matrix_selection(state) if state is not None else ""
        blocker = QSignalBlocker(combo)
        combo.clear()
        if model_count == 0 and state is not None:
            # Fall back to build_result model specs when the folder list is not populated (tests).
            for spec in getattr(state.build_result, "model_specs", ()) or ():
                display = str(getattr(spec, "display_name", "") or "")
                model_id = str(getattr(spec, "model_id", "") or "")
                if not model_id:
                    continue
                combo.addItem(display or model_id, model_id)
                model_count = combo.count()
        else:
            for spec in specs:
                display = str(getattr(spec, "display_name", "") or "")
                model_id = str(getattr(spec, "model_id", "") or "")
                if not model_id:
                    continue
                folder_leaf = ""
                try:
                    if spec.mask_folder is not None:
                        folder_leaf = self._folder_layer_label(Path(spec.mask_folder), with_parent=True)
                except Exception:
                    folder_leaf = ""
                same_display = sum(
                    1
                    for other in specs
                    if str(getattr(other, "display_name", "") or "") == display
                )
                label = display or model_id
                if folder_leaf and same_display >= 2:
                    # Disambiguate identical display names by folder leaf.
                    label = f"{label} ({folder_leaf})"
                combo.addItem(label, model_id)
        pairs = tuple(
            pair
            for pair in self._grid_layer_pairs()
            if combo.findData(pair.first_id) >= 0 and combo.findData(pair.second_id) >= 0
        )
        if pairs:
            combo.insertSeparator(combo.count())
            for pair in pairs:
                combo.addItem(self._grid_pair_label(pair), pair.key)
        # Every checked layer is computed; the matrix shows one: the row selected in the list,
        # or a pair chosen in the pair table (then no row is selected).
        current_item = self.folder_list.currentItem()
        target_selection = (self._model_id_for_folder_item(current_item) or "") if current_item is not None else ""
        if not target_selection or combo.findData(target_selection) < 0:
            target_selection = current_selection
        if target_selection and combo.findData(target_selection) < 0:
            target_selection = ""
        if not target_selection and combo.count() > 0:
            target_selection = str(combo.itemData(0) or "")
        if target_selection:
            index = combo.findData(target_selection)
            if index >= 0:
                combo.setCurrentIndex(index)
        del blocker
        if row is not None:
            row.setVisible(combo.count() >= 2)
        if state is not None and target_selection:
            state.grid_inspection_matrix_selection = target_selection
        self._sync_grid_pair_table_selection()

    def _on_grid_matrix_fill_mode_changed(self, *_args) -> None:
        """Switch matrix fill between cell defects and dirt peak (display only, no re-run)."""

        combo = getattr(self._view, "grid_matrix_fill_combo", None)
        if combo is None:
            return
        mode = str(combo.currentData() or "errors")
        state = self._current_tab_state()
        if state is not None:
            state.grid_matrix_fill_mode = mode
        self._apply_grid_matrix_fill_mode(mode)

    def _apply_grid_matrix_fill_mode(self, mode: str | None = None) -> None:
        state = self._current_tab_state()
        fill = str(
            mode
            or (getattr(state, "grid_matrix_fill_mode", None) if state is not None else None)
            or "errors"
        )
        if fill not in {"errors", "dirt"}:
            fill = "errors"
        combo = getattr(self._view, "grid_matrix_fill_combo", None)
        if combo is not None:
            index = combo.findData(fill)
            if index >= 0 and combo.currentIndex() != index:
                blocker = QSignalBlocker(combo)
                combo.setCurrentIndex(index)
                del blocker
        dirt = getattr(self, "_dirt_controller", None)
        peaks = dirt.frame_dirt_peaks() if dirt is not None else {}
        views = list(self._grid_inspection_views().values())
        mode_changed = any(view.grid_matrix_fill_mode() != fill for view in views)
        # Colour window frozen for the other metric must not paint the new one.
        frame_sets = getattr(self, "_frame_sets_controller", None)
        if mode_changed and frame_sets is not None and state is not None:
            model = frame_sets._model(state)
            model.frozen_window = None
        for view in views:
            peaks_setter = getattr(view, "set_dirt_peaks", None)
            if callable(peaks_setter):
                peaks_setter(peaks)
            view.set_grid_matrix_fill_mode(fill)
        if mode_changed and frame_sets is not None:
            frame_sets.refresh()

    def _matrix_layer_combo_items(self, state: ExtendMatrixTabState | None) -> list[tuple[str, str]]:
        """Labels and data for a matrix layer/pair combo (main tab or detached window)."""

        items: list[tuple[str, str]] = []
        specs = tuple(self._checked_model_specs())
        if not specs and state is not None:
            specs = tuple(getattr(state.build_result, "model_specs", ()) or ())
        for spec in specs:
            display = str(getattr(spec, "display_name", "") or "")
            model_id = str(getattr(spec, "model_id", "") or "")
            if not model_id:
                continue
            folder_leaf = ""
            try:
                if getattr(spec, "mask_folder", None) is not None:
                    folder_leaf = self._folder_layer_label(Path(spec.mask_folder), with_parent=True)
            except Exception:
                folder_leaf = ""
            same_display = sum(
                1
                for other in specs
                if str(getattr(other, "display_name", "") or "") == display
            )
            label = display or model_id
            if folder_leaf and same_display >= 2:
                label = f"{label} ({folder_leaf})"
            items.append((label, model_id))
        pairs = tuple(
            pair
            for pair in self._grid_layer_pairs()
            if any(data == pair.first_id for _label, data in items)
            and any(data == pair.second_id for _label, data in items)
        )
        for pair in pairs:
            items.append((self._grid_pair_label(pair), pair.key))
        return items

    def _unified_payloads_for_matrix_selection(self, state: ExtendMatrixTabState, selection: str) -> dict[str, object]:
        """Project stored analysis onto one layer/pair without changing tab state."""

        selection = str(selection or "")
        if not selection:
            return {}
        if self._grid_pair(selection) is not None:
            return dict(self._shown_pair_findings(state, selection))
        by_model = getattr(state, "grid_inspection_payloads_by_model", {}) or {}
        stored = by_model.get(selection) or {}
        layers: dict[str, dict[str, object]] = {key: {} for key in self._grid_inspection_layer_keys()}
        for layer_key in self._grid_inspection_layer_keys():
            payload = stored.get(layer_key)
            if payload:
                layers[layer_key] = dict(payload)
        layers[PAIR_MARKS_LAYER] = self._layer_conflict_marks(state, selection)
        ctx = getattr(self, "_dirt_filter_refresh_context", None)
        if isinstance(ctx, _DirtFilterRefreshContext) and selection in ctx.payloads_by_selection:
            return dict(ctx.payloads_by_selection[selection])
        payloads = {
            str(record_key): merged
            for record_key in {key for layer in layers.values() for key in layer}
            if (
                merged := self._merge_grid_layer_results(
                    {layer_key: layers[layer_key].get(record_key) for layer_key in layers},
                    record_key=str(record_key),
                    state=state,
                    matrix_selection=selection,
                )
            )
            is not None
        }
        if isinstance(ctx, _DirtFilterRefreshContext):
            ctx.payloads_by_selection[selection] = dict(payloads)
        return payloads

    def _open_detached_matrix_window(self, *, selection: str | None = None) -> object | None:
        """Open another matrix of the current run in its own window (session only)."""

        state = self._current_tab_state()
        if state is None or not getattr(state.build_result, "records", None):
            return None
        if self._current_app_mode() != "grid_inspection":
            return None
        from ..ui.matrix_detached_window import MatrixDetachedWindow

        window = MatrixDetachedWindow(self._t, parent=self._view)
        window.set_tab_widget(state.widget)
        items = self._matrix_layer_combo_items(state)
        initial = str(selection or self._grid_inspection_matrix_selection(state) or "")
        if initial and not any(data == initial for _label, data in items) and items:
            initial = items[0][1]
        window.populate_layers(items, current=initial)
        fill = str(getattr(state, "grid_matrix_fill_mode", None) or "errors")
        window.set_fill_mode(fill)
        window.selectionChanged.connect(self._on_detached_matrix_selection_changed)
        window.recordActivated.connect(self._on_detached_matrix_record_activated)
        window.matrix_view.contextMenuRequested.connect(self._on_grid_inspection_context_menu)
        window.closed.connect(self._forget_detached_matrix_window)
        self._detached_matrix_windows.append(window)
        self._refresh_detached_matrix_window(window)
        window.show()
        window.raise_()
        window.activateWindow()
        return window

    def _on_detached_matrix_selection_changed(self, window, _selection: str) -> None:
        self._refresh_detached_matrix_window(window)

    def _on_detached_matrix_record_activated(self, window, record) -> None:
        if record is None:
            return
        state = self._state_for_detached_window(window)
        if state is None:
            return
        self._open_record_details(record, state, matrix_selection=window.selection())

    def _state_for_detached_window(self, window) -> ExtendMatrixTabState | None:
        widget = window.tab_widget() if window is not None else None
        if widget is not None:
            state = self._tab_states.get(widget)
            if state is not None:
                return state
        return self._current_tab_state()

    def _forget_detached_matrix_window(self, window) -> None:
        self._detached_matrix_windows = [
            opened for opened in list(getattr(self, "_detached_matrix_windows", ()) or ()) if opened is not window
        ]

    def _close_detached_matrix_windows(self, *, tab_widget=None) -> None:
        """Close floating matrices; optionally only those tied to one matrix tab."""

        kept: list = []
        closing: list = []
        for window in list(getattr(self, "_detached_matrix_windows", ()) or ()):
            if tab_widget is not None and window.tab_widget() is not tab_widget:
                kept.append(window)
            else:
                closing.append(window)
        self._detached_matrix_windows = kept
        for window in closing:
            try:
                window.closed.disconnect(self._forget_detached_matrix_window)
            except (TypeError, RuntimeError):
                pass
            try:
                window.hide()
                window.close()
            except RuntimeError:
                pass

    def _refresh_detached_matrix_window(self, window) -> None:
        state = self._state_for_detached_window(window)
        view = getattr(window, "matrix_view", None)
        if state is None or view is None:
            return
        items = self._matrix_layer_combo_items(state)
        current = window.selection()
        if not any(data == current for _label, data in items):
            current = items[0][1] if items else ""
            window.populate_layers(items, current=current)
        else:
            window.populate_layers(items, current=current)
        records = list(self._display_records_for_state(state))
        # Narrow to frames of this window's layer/pair when the run has several layers.
        layer_keys = self._matrix_layer_record_keys_for_selection(state, window.selection())
        if layer_keys is not None:
            records = [record for record in records if str(record.key) in layer_keys]
        view.set_layout_config(self._matrix_layout_config(state))
        view.set_excluded_record_keys(set(state.excluded_record_keys))
        view.set_grid_inspection_visual_mode(True)
        view.set_gradient_preset(state.gradient_name or DEFAULT_GRADIENT_NAME)
        view.set_score_view_mode(
            str(state.matrix_score_view_mode or DEFAULT_MATRIX_SCORE_VIEW_MODE)
        )
        view.set_cell_size(int(getattr(state, "cell_size", DEFAULT_CELL_SIZE)))
        payloads = self._unified_payloads_for_matrix_selection(state, window.selection())
        view.set_grid_inspection_payloads(payloads, enabled=bool(payloads))
        # Always set_records: same keys take the cheap _rebuild_scene_in_place path.
        view.set_records(records, sort_mode="name", reset_view=False)
        view.finalize_grid_inspection_payloads()
        view.set_grid_matrix_fill_mode(window.fill_mode(), refresh=False)
        self._apply_dirt_to_detached_matrix_window(window)
        view.set_grid_matrix_fill_mode(window.fill_mode(), refresh=True)
        title_bit = window.layer_combo.currentText() if window.layer_combo.count() else ""
        window.setWindowTitle(
            self._t("matrix_window.title_named", name=title_bit) if title_bit else self._t("matrix_window.title")
        )

    def _dirt_layers_for_matrix_selection(self, selection: str) -> tuple[str, ...]:
        pair = self._grid_pair(selection)
        if pair is not None:
            return (str(pair.first_id), str(pair.second_id))
        model_id = self._model_id_for_matrix_selection(selection)
        return (model_id,) if model_id else ()

    def _apply_dirt_to_detached_matrix_window(self, window, *, partial: bool = False, filter_on: bool | None = None) -> None:
        """Marks / peaks / dirt filter for one floating matrix, by that window's layer."""

        view = getattr(window, "matrix_view", None)
        dirt = getattr(self, "_dirt_controller", None)
        if view is None or dirt is None:
            return
        layers = self._dirt_layers_for_matrix_selection(window.selection())
        marks: dict = {}
        for mid in layers:
            marks.update(dirt.frame_marks(mid))
        peaks = dirt.frame_dirt_peaks(layers=layers) if layers else {}
        view.set_dirt_marks(marks)
        view.set_dirt_peaks(peaks, soft=bool(partial))
        if filter_on is None:
            controls = getattr(dirt, "_controls", None)
            filter_on = bool(controls is not None and controls.filter_on() and dirt._results)
        if filter_on and layers:
            from ..core.dirt_regions import level_at_least, worst_level

            minimum = dirt._controls.filter_level()
            shown: set[str] = set()
            for mid in layers:
                for key, result in dirt.results_for(mid).items():
                    if level_at_least(worst_level(result), minimum):
                        shown.add(str(key))
            view.set_dirt_filter_keys(shown)
        else:
            view.set_dirt_filter_keys(None)

    def _apply_dirt_to_detached_matrix_windows(self, *, partial: bool = False, filter_on: bool = False) -> None:
        for window in list(getattr(self, "_detached_matrix_windows", ()) or ()):
            try:
                self._apply_dirt_to_detached_matrix_window(window, partial=partial, filter_on=filter_on)
            except RuntimeError:
                self._forget_detached_matrix_window(window)

    def _refresh_all_detached_matrix_windows(self) -> None:
        for window in list(getattr(self, "_detached_matrix_windows", ()) or ()):
            try:
                self._refresh_detached_matrix_window(window)
            except RuntimeError:
                self._forget_detached_matrix_window(window)

    def _refresh_detached_matrix_windows_for_dirt_filter(self) -> None:
        """Hide-in-dirt toggle: reproject payloads only — keep records, scroll, zoom and fill mode."""

        for window in list(getattr(self, "_detached_matrix_windows", ()) or ()):
            try:
                self._refresh_detached_matrix_window_payloads(window)
            except RuntimeError:
                self._forget_detached_matrix_window(window)

    def _refresh_detached_matrix_window_payloads(self, window) -> None:
        """Apply new unified payloads without set_records / layout rebuild."""

        state = self._state_for_detached_window(window)
        view = getattr(window, "matrix_view", None)
        if state is None or view is None:
            return
        selection = window.selection()
        payloads = self._unified_payloads_for_matrix_selection(state, selection)
        # Full projection for this selection: drop vanished keys (streaming path keeps merge-only).
        # Same frame set and layout: restyle tiles + one overview pass (no set_records / refresh_scene).
        view.update_grid_inspection_payloads(payloads, replace=True)
        view.finalize_grid_inspection_payloads()

    def _model_id_for_matrix_selection(self, selection: str) -> str:
        pair = parse_pair_key(selection)
        return pair[0] if pair is not None else str(selection or "")

    def _matrix_layer_record_keys_for_selection(
        self, state: ExtendMatrixTabState, selection: str
    ) -> set[str] | None:
        previous = getattr(state, "grid_inspection_matrix_selection", "")
        state.grid_inspection_matrix_selection = str(selection or "")
        try:
            return self._matrix_layer_record_keys(state)
        finally:
            state.grid_inspection_matrix_selection = previous

    def _on_grid_matrix_layer_selection_changed(self, *_args) -> None:
        combo = getattr(self._view, "grid_matrix_layer_combo", None)
        if combo is None:
            return
        state = self._current_tab_state()
        if state is None:
            return
        selection = str(combo.currentData() or "")
        if not selection or selection == getattr(state, "grid_inspection_matrix_selection", ""):
            return
        state.grid_inspection_matrix_selection = selection
        dirt = getattr(self, "_dirt_controller", None)
        if dirt is not None:
            dirt.refresh_views()
        pair = self._grid_pair(selection)
        if pair is None:
            state.grid_inspection_model_id = selection
            self._set_details_preferred_model_id(selection)
            item = self._folder_item_for_model_id(selection)
            if item is not None and item is not self.folder_list.currentItem():
                # The list frame and the matrix always point at the same layer.
                self.folder_list.setCurrentItem(item)
        else:
            # A pair is shown on its ones layer; no layer row keeps the frame.
            self._set_details_preferred_model_id(pair.first_id)
            if self.folder_list.currentItem() is not None:
                self.folder_list.selectionModel().clearCurrentIndex()
                self.folder_list.clearSelection()
        self._sync_grid_pair_table_selection()
        self._refresh_matrix_layer_layout(state)
        # Layer switch must be instant: no worker, just re-project stored payloads.
        self._apply_grid_inspection_active_layer_view(state, streaming=False)
        if pair is not None:
            self._ensure_grid_pair_computed(state, pair)
        self._on_grid_content_tab_changed(-1)

    # --- Pairs of layers -------------------------------------------------------------

    def _folder_cell_class(self, model_id: str) -> str:
        item = self._folder_item_for_model_id(model_id)
        return str(item.data(FOLDER_CELL_CLASS_ROLE) or "") if item is not None else ""

    def _grid_pair_unavailable_reason(self, spec_a: ModelSpec, spec_b: ModelSpec) -> str:
        """Empty when the two layers make a pair of any kind; otherwise the i18n key of why not."""

        classes = {self._folder_cell_class(str(spec_a.model_id)), self._folder_cell_class(str(spec_b.model_id))}
        if "" in classes:
            return "pairs.unavailable.classes"
        originals = [spec.original_folder for spec in (spec_a, spec_b)]
        if all(folder is not None for folder in originals):
            try:
                same = Path(originals[0]).resolve() == Path(originals[1]).resolve()
            except OSError:
                same = str(originals[0]) == str(originals[1])
            if not same:
                return "pairs.unavailable.projects"
        return ""

    def _grid_conflict_pairs(self) -> tuple[GridLayerPair, ...]:
        """Every checked ones layer with every checked zeros layer of the same source frames."""

        ctx = getattr(self, "_dirt_filter_refresh_context", None)
        if isinstance(ctx, _DirtFilterRefreshContext):
            return ctx.conflict_pairs
        specs = self._active_pair_model_specs()
        pairs: list[GridLayerPair] = []
        for ones in specs:
            if self._folder_cell_class(str(ones.model_id)) != "ones":
                continue
            for zeros in specs:
                if self._folder_cell_class(str(zeros.model_id)) != "zeros":
                    continue
                if self._grid_pair_unavailable_reason(ones, zeros):
                    continue
                pairs.append(
                    GridLayerPair(
                        key=pair_key(str(ones.model_id), str(zeros.model_id)),
                        first_id=str(ones.model_id),
                        second_id=str(zeros.model_id),
                        first_name=str(ones.display_name or ones.model_id),
                        second_name=str(zeros.display_name or zeros.model_id),
                    )
                )
        return tuple(pairs)

    def _grid_agreement_pairs(self) -> tuple[GridLayerPair, ...]:
        """Every two checked layers of one cell class and of the same source frames."""

        specs = self._active_pair_model_specs()
        pairs: list[GridLayerPair] = []
        for index, first in enumerate(specs):
            cell_class = self._folder_cell_class(str(first.model_id))
            if not cell_class:
                continue
            for second in specs[index + 1 :]:
                if self._folder_cell_class(str(second.model_id)) != cell_class:
                    continue
                if self._grid_pair_unavailable_reason(first, second):
                    continue
                pairs.append(
                    GridLayerPair(
                        key=agreement_key(str(first.model_id), str(second.model_id)),
                        first_id=str(first.model_id),
                        second_id=str(second.model_id),
                        first_name=str(first.display_name or first.model_id),
                        second_name=str(second.display_name or second.model_id),
                        same_class=cell_class,
                    )
                )
        return tuple(pairs)

    def _grid_layer_pairs(self) -> tuple[GridLayerPair, ...]:
        return self._grid_conflict_pairs() + self._grid_agreement_pairs()

    def _grid_pairs_to_compute(self) -> tuple[GridLayerPair, ...]:
        """The pairs left ticked in the pair matrix."""

        return tuple(pair for pair in self._grid_layer_pairs() if pair.key not in self._pair_skipped)

    def _on_grid_pair_compute_toggled(self, key: str, checked: bool) -> None:
        if checked:
            self._pair_skipped.discard(str(key))
        else:
            self._pair_skipped.add(str(key))
        self._refresh_pair_matrix()
        self._persist_state()

    def _grid_pair(self, key: object) -> GridLayerPair | None:
        if parse_pair_key(key) is None:
            return None
        return next((pair for pair in self._grid_layer_pairs() if pair.key == str(key)), None)

    def _grid_pair_label(self, pair: GridLayerPair) -> str:
        if pair.is_agreement:
            return self._t(
                "pairs.agreement_label",
                first=pair.first_name,
                second=pair.second_name,
                cells=self._t(f"pairs.class.{pair.same_class}"),
            )
        return self._t("pairs.label", ones=pair.first_name, zeros=pair.second_name)

    def _shown_grid_pair(self, state: ExtendMatrixTabState | None) -> GridLayerPair | None:
        return self._grid_pair(self._grid_inspection_matrix_selection(state)) if state is not None else None

    def _pair_conflict_thresholds(self) -> ConflictThresholds:
        return ConflictThresholds(
            min_area_px=int(getattr(self, "_pair_conflict_min_area_px", CONFLICT_MIN_AREA_PX)),
            min_cell_share=float(getattr(self, "_pair_conflict_min_share", CONFLICT_MIN_CELL_SHARE)),
        ).normalized()

    def _pair_agreement_thresholds(self) -> AgreementThresholds:
        return AgreementThresholds(
            max_cover=float(getattr(self, "_pair_agreement_max_cover", AGREEMENT_MAX_COVER))
        ).normalized()

    def _pair_findings_filter(self, key: str):
        """(thresholds, function of a frame result and the thresholds) of one pair."""

        if not is_agreement_key(key):
            return self._pair_conflict_thresholds(), filter_class_conflicts
        pair = self._grid_pair(key)
        labels = (
            (self._t("pairs.only_in", name=pair.first_name), self._t("pairs.only_in", name=pair.second_name))
            if pair is not None
            else ("", "")
        )
        return self._pair_agreement_thresholds(), partial(filter_network_disagreement, labels=labels)

    def _filtered_pair_conflicts(
        self,
        state: ExtendMatrixTabState,
        key: str,
        *,
        changed_keys: set[str] | None = None,
    ) -> dict[str, object]:
        """Findings of one pair at the live thresholds; streamed batches only filter their frames."""

        raw = (getattr(state, "grid_inspection_payloads_by_pair", {}) or {}).get(str(key)) or {}
        thresholds, keep = self._pair_findings_filter(str(key))
        cache = state.grid_inspection_pair_filtered
        cached = cache.get(str(key))
        if cached is not None and cached[0] == thresholds and cached[1] is raw:
            filtered = cached[2]
            frames = changed_keys if changed_keys is not None else (set(raw) - set(filtered))
            for frame_key in frames:
                if frame_key in raw:
                    filtered[frame_key] = keep(raw[frame_key], thresholds)
            return filtered
        filtered = {frame_key: keep(result, thresholds) for frame_key, result in raw.items()}
        cache[str(key)] = (thresholds, raw, filtered)
        return filtered

    def _pair_filter_shown(self, key: str) -> bool:
        """Whether a pair's findings are shown: its filter (1∩0 or «Only one network found») is on."""

        error_type = AGREEMENT_REASON if is_agreement_key(key) else "class_conflict"
        try:
            return error_type in set(self._selected_grid_error_types())
        except Exception:
            return True

    def _shown_pair_findings(self, state: ExtendMatrixTabState, key: str, *, changed_keys: set[str] | None = None) -> dict[str, object]:
        """Findings of a pair as the matrix, the error list and the export show them: none while
        the pair's filter is off (the pair matrix still counts them)."""

        filtered = self._filtered_pair_conflicts(state, key, changed_keys=changed_keys)
        if not self._pair_filter_shown(key):
            return {
                frame: _recount_pair(result, []) if isinstance(result, GridFrameAnalysisResult) else result
                for frame, result in filtered.items()
            }
        refresh_ctx = getattr(self, "_dirt_filter_refresh_context", None)
        hide = (
            bool(refresh_ctx.hide_in_dirt)
            if isinstance(refresh_ctx, _DirtFilterRefreshContext)
            else self._hide_dirt_errors_enabled()
        )
        if not hide:
            return filtered
        dirt = getattr(self, "_dirt_controller", None)
        pair = self._grid_pair(key)
        if dirt is None or not dirt.has_results() or pair is None:
            return filtered
        from ..core.dirt_error_link import filter_frame_result_by_dirt

        return {
            frame: filter_frame_result_by_dirt(
                result,
                self._dirt_regions_for_matrix_selection(state, key, str(frame), pair_only=False),
                hide_in_dirt=True,
            )
            for frame, result in filtered.items()
        }

    def _layer_conflict_marks(
        self,
        state: ExtendMatrixTabState,
        model_id: str,
        frame_keys=None,
    ) -> dict[str, object]:
        """Conflicts of the pairs a layer belongs to, named after the other network of each pair."""

        marks: dict[str, object] = {}
        for pair in self._grid_conflict_pairs():
            if model_id not in (pair.first_id, pair.second_id):
                continue
            other = pair.second_name if model_id == pair.first_id else pair.first_name
            label = self._t("pairs.conflict_with", name=other)
            filtered = self._filtered_pair_conflicts(state, pair.key)
            keys = filtered.keys() if frame_keys is None else (key for key in frame_keys if key in filtered)
            for frame_key in keys:
                result = filtered[frame_key]
                if not getattr(result, "per_cell_results", ()):
                    continue
                labelled = replace(
                    result,
                    per_cell_results=tuple(
                        replace(cell, feature_cluster_label=label) for cell in result.per_cell_results
                    ),
                )
                previous = marks.get(frame_key)
                if isinstance(previous, GridFrameAnalysisResult):
                    labelled = replace(
                        previous, per_cell_results=previous.per_cell_results + labelled.per_cell_results
                    )
                marks[frame_key] = labelled
        return marks

    def _grid_pair_conflict_frame_count(self, state: ExtendMatrixTabState | None, pair: GridLayerPair) -> int | None:
        """Frames of the pair with a shown conflict; None while the pair is not computed."""

        if state is None or not (getattr(state, "grid_inspection_payloads_by_pair", {}) or {}).get(pair.key):
            return None
        filtered = self._filtered_pair_conflicts(state, pair.key)
        return sum(1 for result in filtered.values() if getattr(result, "per_cell_results", ()))

    def _grid_pair_common_frame_count(self, state: ExtendMatrixTabState | None, pair: GridLayerPair) -> int:
        if state is None:
            return 0
        return sum(
            1
            for record in tuple(getattr(state.build_result, "records", ()) or ())
            if (record.model_mask_paths or {}).get(pair.first_id) and (record.model_mask_paths or {}).get(pair.second_id)
        )

    def _apply_pair_conflict_thresholds(self, min_area_px: int, min_share: float, *, refresh: bool = True) -> None:
        self._pair_conflict_min_area_px = max(int(CONFLICT_ANALYSIS_FLOOR_PX), int(min_area_px))
        self._pair_conflict_min_share = float(min(1.0, max(0.0, float(min_share))))
        view = self._view
        for control, value in (
            (getattr(view, "grid_conflict_min_area_spin", None), self._pair_conflict_min_area_px),
            (getattr(view, "grid_conflict_min_share_spin", None), int(round(self._pair_conflict_min_share * 100.0))),
        ):
            if control is not None and control.value() != value:
                blocker = QSignalBlocker(control)
                control.setValue(value)
                del blocker
        if not refresh:
            return
        state = self._current_tab_state() if hasattr(self, "matrix_tabs") else None
        if state is not None and (
            getattr(state, "grid_inspection_payloads_by_pair", None) or getattr(state, "grid_inspection_payloads_by_model", None)
        ):
            self._apply_grid_inspection_active_layer_view(state, streaming=False)
            self._refresh_grid_pair_details(state)
        self._refresh_pair_matrix()

    def _apply_pair_agreement_cover(self, max_cover: float, *, refresh: bool = True) -> None:
        self._pair_agreement_max_cover = AgreementThresholds(max_cover=float(max_cover)).normalized().max_cover
        control = getattr(self._view, "grid_agreement_cover_spin", None)
        value = int(round(self._pair_agreement_max_cover * 100.0))
        if control is not None and control.value() != value:
            blocker = QSignalBlocker(control)
            control.setValue(value)
            del blocker
        if not refresh:
            return
        state = self._current_tab_state() if hasattr(self, "matrix_tabs") else None
        if state is not None and getattr(state, "grid_inspection_payloads_by_pair", None):
            self._apply_grid_inspection_active_layer_view(state, streaming=False)
            self._refresh_grid_pair_details(state)
        self._refresh_pair_matrix()

    def _on_pair_agreement_cover_changed(self, *_args) -> None:
        control = getattr(self._view, "grid_agreement_cover_spin", None)
        if control is not None:
            self._apply_pair_agreement_cover(float(control.value()) / 100.0)
            self._persist_state()

    def _on_pair_conflict_thresholds_changed(self, *_args) -> None:
        view = self._view
        area = getattr(view, "grid_conflict_min_area_spin", None)
        share = getattr(view, "grid_conflict_min_share_spin", None)
        self._apply_pair_conflict_thresholds(
            int(area.value()) if area is not None else self._pair_conflict_min_area_px,
            (float(share.value()) / 100.0) if share is not None else self._pair_conflict_min_share,
        )
        self._persist_state()

    def _select_grid_pair(self, key: str) -> None:
        combo = getattr(self._view, "grid_matrix_layer_combo", None)
        state = self._current_tab_state()
        if combo is None or state is None:
            return
        self._sync_grid_inspection_matrix_selector(state)
        index = combo.findData(str(key))
        if index < 0:
            return
        if combo.currentIndex() != index:
            combo.setCurrentIndex(index)
        else:
            self._ensure_grid_pair_computed(state, self._grid_pair(key))

    def _sync_grid_pair_table_selection(self) -> None:
        state = self._current_tab_state() if hasattr(self, "matrix_tabs") else None
        shown = self._grid_inspection_matrix_selection(state) if state is not None else ""
        for key, button in tuple((getattr(self, "_grid_pair_buttons", {}) or {}).items()):
            try:
                selected = key == shown
                if bool(button.property("selected")) != selected:
                    button.setProperty("selected", selected)
                    button.style().unpolish(button)
                    button.style().polish(button)
            except RuntimeError:
                continue

    def _ensure_grid_pair_computed(self, state: ExtendMatrixTabState, pair: GridLayerPair | None) -> None:
        """A ticked pair chosen after the run (cells marked later) gets a short pass of its own.
        Before the run nothing is computed by a click: what to compute is chosen in the pair matrix."""

        if pair is None or self._worker_thread is not None or pair.key in self._pair_skipped:
            return
        if not getattr(state, "grid_inspection_payloads_by_model", None):
            return
        if (getattr(state, "grid_inspection_payloads_by_pair", {}) or {}).get(pair.key):
            return
        if not self._grid_pair_common_frame_count(state, pair):
            return
        self._start_grid_pair_conflict_pass(state, (pair,))

    def _apply_grid_inspection_active_layer_view(
        self,
        state: ExtendMatrixTabState,
        *,
        streaming: bool,
    ) -> None:
        """Re-project stored per-model payloads onto ``grid_inspection_payloads_by_layer``.

        This never triggers a worker.
        """

        selection = self._grid_inspection_matrix_selection(state)
        if not selection:
            # Empty matrix selection: keep the list on already-stored layers (batch open / cleared combo).
            layers = getattr(state, "grid_inspection_payloads_by_layer", {}) or {}
            if bool(getattr(state, "grid_inspection_results_ready", False)) and any(
                isinstance(value, dict) and value for value in layers.values()
            ):
                keys = {key for layer in layers.values() if isinstance(layer, dict) for key in layer}
                if keys and not (getattr(state, "grid_inspection_payload_by_key", None) or {}):
                    state.grid_inspection_payload_by_key = self._unified_grid_payloads_for_keys(layers, keys)
                    if not (streaming and self._defer_live_ui()):
                        self._refresh_grid_inspection_errors_panel(state)
            return
        if self._shown_grid_pair(state) is not None:
            self._apply_grid_pair_view(state, streaming=streaming)
            return
        by_model = getattr(state, "grid_inspection_payloads_by_model", {}) or {}
        layers: dict[str, dict[str, object]] = {key: {} for key in self._grid_inspection_layer_keys()}
        stored = by_model.get(selection) or {}
        for layer_key in self._grid_inspection_layer_keys():
            payload = stored.get(layer_key)
            if payload:
                layers[layer_key] = dict(payload)
        # Conflicts with the other network of a pair are marked on the layer itself too.
        layers[PAIR_MARKS_LAYER] = self._layer_conflict_marks(state, selection)
        state.grid_inspection_payloads_by_layer = layers
        active_layer = str(getattr(state, "grid_inspection_layer", "") or "")
        available_layers = [key for key in self._grid_inspection_layer_keys() if layers.get(key)]
        if not available_layers:
            available_layers = ["binary"]
        if active_layer not in available_layers:
            active_layer = available_layers[0]
        state.grid_inspection_layer = active_layer
        state.grid_inspection_results_ready = any(bool(value) for value in layers.values())
        # One processed map for the error list and the unified matrix (never a raw layer).
        unified_payloads = {
            str(record_key): merged
            for record_key in {key for layer in layers.values() for key in layer}
            if (
                merged := self._merge_grid_layer_results(
                    {layer_key: layers[layer_key].get(record_key) for layer_key in layers},
                    record_key=str(record_key),
                )
            )
            is not None
        }
        state.grid_inspection_payload_by_key = dict(unified_payloads)
        if streaming and self._defer_live_ui():
            return
        self._sync_grid_inspection_layer_tabs(state)
        views = self._grid_inspection_views()
        unified_view = views.get("unified")
        if unified_view is not None:
            unified_view.set_grid_inspection_payloads(unified_payloads, enabled=True)
        for layer_key, view in views.items():
            if layer_key == "unified":
                continue
            view.set_grid_inspection_payloads(layers.get(layer_key, {}), enabled=True)
        if not streaming:
            for view in views.values():
                view.finalize_grid_inspection_payloads()
            self._refresh_grid_sparse_reach_hint(state)
        if self._current_app_mode() == "grid_inspection" and hasattr(self, "grid_inspection_matrix_view"):
            self.grid_inspection_matrix_view.viewport().update()
        self._refresh_grid_inspection_errors_panel(state)
        self._refresh_open_details_class_conflict(state)
        if not streaming:
            self._refresh_all_detached_matrix_windows()

    def _apply_grid_pair_view(
        self, state: ExtendMatrixTabState, *, streaming: bool, refresh_detached: bool = True
    ) -> None:
        """The matrix of a ones/zeros pair: its common frames, coloured by their conflicts."""

        conflicts = dict(self._shown_pair_findings(state, self._grid_inspection_matrix_selection(state)))
        layers: dict[str, dict[str, object]] = {key: {} for key in self._grid_inspection_layer_keys()}
        # The conflicts stand in for the shown layer: lists, frame window and export read it.
        layers["binary"] = conflicts
        state.grid_inspection_payloads_by_layer = layers
        state.grid_inspection_layer = "binary"
        state.grid_inspection_payload_by_key = dict(conflicts)
        state.grid_inspection_results_ready = bool(conflicts)
        self._sync_grid_inspection_layer_tabs(state)
        views = self._grid_inspection_views()
        for view in views.values():
            view.set_grid_inspection_payloads(conflicts, enabled=True)
            if not streaming:
                view.finalize_grid_inspection_payloads()
        if self._current_app_mode() == "grid_inspection" and hasattr(self, "grid_inspection_matrix_view"):
            self.grid_inspection_matrix_view.viewport().update()
        self._refresh_grid_inspection_errors_panel(state)
        self._refresh_grid_pair_details(state)
        if not streaming and refresh_detached:
            self._refresh_all_detached_matrix_windows()

    def _stream_grid_pair_keys(self, state: ExtendMatrixTabState, changed: dict[str, set[str]]) -> None:
        """Show the conflicts of one streamed batch on the pair or on the shown layer of the pair."""

        selection = self._grid_inspection_matrix_selection(state)
        views = self._grid_inspection_views()
        touched = False
        defer = self._defer_live_ui()
        for key, frame_keys in changed.items():
            filtered = self._shown_pair_findings(state, key, changed_keys=frame_keys)
            pair = None if is_agreement_key(key) else parse_pair_key(key)
            if selection == key:
                if not state.grid_inspection_payload_by_key:
                    if defer:
                        # State-only: finish handler paints the full pair view once.
                        batch = {frame: filtered[frame] for frame in frame_keys if frame in filtered}
                        state.grid_inspection_payloads_by_layer.setdefault("binary", {}).update(batch)
                        state.grid_inspection_payload_by_key.update(batch)
                        state.grid_inspection_results_ready = True
                        continue
                    self._apply_grid_pair_view(state, streaming=True)
                    continue
                batch = {frame: filtered[frame] for frame in frame_keys if frame in filtered}
                state.grid_inspection_payloads_by_layer.setdefault("binary", {}).update(batch)
                state.grid_inspection_payload_by_key.update(batch)
                state.grid_inspection_results_ready = True
                if not defer:
                    for view in views.values():
                        view.update_grid_inspection_payloads(batch)
                touched = True
            elif pair is not None and selection in pair:
                marks = self._layer_conflict_marks(state, selection, frame_keys)
                if marks:
                    state.grid_inspection_payloads_by_layer.setdefault(PAIR_MARKS_LAYER, {}).update(marks)
                    touched = True
        if touched and not defer:
            if self._current_app_mode() == "grid_inspection" and hasattr(self, "grid_inspection_matrix_view"):
                self.grid_inspection_matrix_view.viewport().update()
            self._schedule_grid_inspection_errors_panel_refresh(state)
            self._refresh_open_details_class_conflict(state)

    def _on_grid_inspection_layer_changed(self, layer_key: str) -> None:
        state = self._current_tab_state()
        if state is None:
            return
        normalized = str(layer_key) if str(layer_key) in self._grid_inspection_layer_keys() else "confidence"
        state.grid_inspection_layer = normalized
        layers = getattr(state, "grid_inspection_payloads_by_layer", {}) or {}
        # Snapshot the map object before any rebuild so finish() can use identity (`is`).
        previous_payload = getattr(state, "grid_inspection_payload_by_key", None)
        filled_empty_map = False
        # Keep the error list on the processed unified result (same as the matrix). Do not point
        # it at a raw layer; rebuild only when the map is still empty.
        if not (previous_payload or {}):
            keys = {key for layer in layers.values() if isinstance(layer, dict) for key in layer}
            if keys:
                state.grid_inspection_payload_by_key = self._unified_grid_payloads_for_keys(layers, keys)
                filled_empty_map = True
        # The list and histogram follow payload_by_key, not the active layer tab: skip a full
        # rebuild when the map object did not change (typical layer-tab click).
        self._grid_layer_switch_payload_ref = previous_payload
        worker_busy = self._worker_thread is not None and self._worker_kind == "grid_inspection"
        if worker_busy:
            self._refresh_grid_inspection_errors_panel(state)
            self._schedule_metric_histogram_update(state)
            return
        self._grid_layer_switch_generation = int(getattr(self, "_grid_layer_switch_generation", 0) or 0) + 1
        generation = self._grid_layer_switch_generation
        self._show_progress_bar(visible=True, format_text=self._t("grid_layer.switching"))
        QApplication.processEvents()
        # Deferred mode refresh may replace payload_by_key and already rebuild the panel during
        # processEvents. Retarget the skip ref so finish() does not rebuild a second time.
        if not filled_empty_map:
            self._grid_layer_switch_payload_ref = getattr(state, "grid_inspection_payload_by_key", None)
        self._later(0, lambda s=state, g=generation: self._finish_grid_inspection_layer_switch(s, g))

    def _finish_grid_inspection_layer_switch(self, state: ExtendMatrixTabState, generation: int) -> None:
        if int(getattr(self, "_grid_layer_switch_generation", 0) or 0) != int(generation):
            return
        if state.widget not in self._tab_states or self._current_tab_state() is not state:
            if self._worker_thread is None:
                self._show_progress_bar(visible=False)
            return
        payload = getattr(state, "grid_inspection_payload_by_key", None)
        if payload is not getattr(self, "_grid_layer_switch_payload_ref", None):
            self._refresh_grid_inspection_errors_panel(state)
            self._schedule_metric_histogram_update(state)
        if self._worker_thread is None:
            self._show_progress_bar(visible=False)

    def _sync_grid_inspection_layer_tabs(self, state: ExtendMatrixTabState | None) -> None:
        tabs = getattr(self, "grid_inspection_layer_tabs", None)
        if tabs is None:
            return
        keys = self._grid_inspection_layer_keys()
        available = {key: False for key in keys}
        if state is not None and bool(getattr(state, "grid_inspection_results_ready", False)):
            layers = getattr(state, "grid_inspection_payloads_by_layer", {}) or {}
            available = {key: bool(layers.get(key)) for key in keys}
        elif state is not None:
            config = getattr(state, "grid_inspection_config_payload", {}) or {}
            requested = self._normalize_grid_layers(config.get("requested_layers"))
            model_id = self._grid_inspection_model_id_for_state(state)
            has_binary = bool(
                model_id
                and any(
                    bool((record.model_mask_paths or {}).get(str(model_id))) for record in state.build_result.records
                )
            )
            has_confidence = bool(
                model_id
                and any(
                    bool((record.model_prob_paths or {}).get(str(model_id))) for record in state.build_result.records
                )
            )
            available["confidence"] = ("confidence" in requested) and (has_confidence or has_binary)
            available["binary"] = ("binary" in requested) and has_binary
        if not any(available.values()):
            available["confidence"] = True
        for index, key in enumerate(keys):
            if index >= tabs.count():
                break
            tabs.setTabEnabled(index, bool(available.get(key, False)))
        current_key = (
            str(getattr(state, "grid_inspection_layer", "confidence") or "confidence")
            if state is not None
            else "confidence"
        )
        if not available.get(current_key, False):
            current_key = next(key for key in keys if available[key])
            if state is not None:
                state.grid_inspection_layer = current_key
        target_index = keys.index(current_key)
        if tabs.currentIndex() != target_index:
            blocker = QSignalBlocker(tabs)
            tabs.setCurrentIndex(target_index)
            del blocker
        views = getattr(self._view, "grid_inspection_matrix_views", None)
        if isinstance(views, dict) and current_key in views:
            active_view = views[current_key]
            self._view.grid_inspection_matrix_view = active_view
            if "grid_inspection_matrix_view" in self.__dict__:
                self.__dict__["grid_inspection_matrix_view"] = active_view
            legend = getattr(self._view, "grid_inspection_legend", None)
            if legend is not None and hasattr(active_view, "color_scale_info"):
                legend.set_scale_info(active_view.color_scale_info())

    def _selected_comparison_target(self) -> ComparisonTarget:
        value = str(self.comparison_target_combo.currentData() or DEFAULT_COMPARISON_TARGET)
        try:
            return ComparisonTarget(value)
        except Exception:
            return ComparisonTarget.OUTPUTS

    @staticmethod
    def _is_dynamic_pair_metric_key(metric_key: str | None) -> bool:
        text = str(metric_key or "")
        return (
            parse_pair_metric_key(text) is not None
            or parse_confidence_pair_metric_key(text) is not None
            or parse_combined_pair_metric_key(text) is not None
        )

    def _required_model_count_for_active_mode(self, analysis_mode: str | None = None) -> int:
        mode = str(analysis_mode or self._selected_analysis_mode() or INTER_MODEL_ANALYSIS_MODE)
        return 2 if mode in {INTER_MODEL_ANALYSIS_MODE, CONFIDENCE_COMPARISON_MODE} else 1

    def _required_model_count_for_build(self) -> int:
        return 1

    def _selected_object_type(self) -> str:
        return object_type_from_geometry_mode(self.geometry_mode_combo.currentData())

    def _selected_confidence_model_id(self, build_result: BuildResult | None) -> str | None:
        selected = self.metric_scope_combo.currentData()
        current = str(selected) if selected is not None else None
        return resolve_analysis_context(
            build_result,
            self._selected_analysis_mode(),
            self._selected_object_type(),
            confidence_model_id=current,
        ).confidence_model_id

    def _analysis_context_for_state(self, state: ExtendMatrixTabState | None, build_result: BuildResult | None = None):
        active_build_result = (
            build_result if build_result is not None else (state.build_result if state is not None else None)
        )
        analysis_mode = state.analysis_mode if state is not None else self._selected_analysis_mode()
        object_type = state.object_type if state is not None else self._selected_object_type()
        confidence_model_id = (
            state.confidence_model_id if state is not None else self._selected_confidence_model_id(active_build_result)
        )
        return resolve_analysis_context(
            active_build_result,
            analysis_mode,
            object_type,
            confidence_model_id=confidence_model_id,
        )

    def _excluded_record_keys_for_state(self, state: ExtendMatrixTabState | None) -> set[str]:
        if state is None:
            return set()
        return {str(key) for key in getattr(state, "excluded_record_keys", set()) if str(key)}

    def _record_is_excluded(self, state: ExtendMatrixTabState | None, record: FrameRecord | None) -> bool:
        if state is None or record is None:
            return False
        return str(record.key) in self._excluded_record_keys_for_state(state)

    def _available_metric_keys_for_state(
        self, state: ExtendMatrixTabState | None, build_result: BuildResult | None = None
    ) -> set[str]:
        source = build_result if build_result is not None else (state.build_result if state is not None else None)
        available = getattr(source, "available_metric_keys", None) if source is not None else None
        if available is None:
            return set()
        return {str(key) for key in available if str(key)}

    def _display_metric_keys_for_state(
        self, state: ExtendMatrixTabState | None, build_result: BuildResult | None = None
    ) -> tuple[str, ...]:
        context = self._analysis_context_for_state(state, build_result)
        available = self._available_metric_keys_for_state(state, build_result)
        if build_result is None:
            return tuple(display_metric_keys(context))
        if not available:
            return ()
        keys = [key for key in display_metric_keys(context) if key in available]
        if context.analysis_mode == INTER_MODEL_ANALYSIS_MODE:
            for key in getattr(build_result, "available_metric_keys", ()) or ():
                key_text = str(key)
                if (
                    (
                        parse_pair_metric_key(key_text) is not None
                        or parse_confidence_pair_metric_key(key_text) is not None
                        or parse_combined_pair_metric_key(key_text) is not None
                    )
                    and key_text in available
                    and key_text not in keys
                ):
                    keys.append(key_text)
        return tuple(keys)

    def _percentile_basis_keys_for_state(
        self, state: ExtendMatrixTabState | None, build_result: BuildResult | None = None
    ) -> tuple[str, ...]:
        if self._current_app_mode() == "grid_inspection":
            if state is not None and bool(getattr(state, "grid_inspection_payload_by_key", {}) or {}):
                return (GRID_INSPECTION_DAMAGE_METRIC_KEY,)
            return ()
        context = self._analysis_context_for_state(state, build_result)
        available = self._available_metric_keys_for_state(state, build_result)
        if build_result is None:
            return tuple(percentile_basis_keys(context))
        if not available:
            return ()
        keys = [key for key in percentile_basis_keys(context) if key in available]
        if context.analysis_mode == INTER_MODEL_ANALYSIS_MODE:
            for key in getattr(build_result, "available_metric_keys", ()) or ():
                key_text = str(key)
                if (
                    (
                        parse_pair_metric_key(key_text) is not None
                        or parse_confidence_pair_metric_key(key_text) is not None
                        or parse_combined_pair_metric_key(key_text) is not None
                    )
                    and key_text in available
                    and key_text not in keys
                ):
                    keys.append(key_text)
        return tuple(keys)

    def _default_metric_key_for_state(
        self, state: ExtendMatrixTabState | None, build_result: BuildResult | None = None
    ) -> str:
        context = self._analysis_context_for_state(state, build_result)
        if context.analysis_mode == INTER_MODEL_ANALYSIS_MODE:
            target_metric = self._default_metric_key_for_comparison_target(build_result)
            if target_metric is not None:
                return target_metric
        key = default_metric_key(context)
        available = self._available_metric_keys_for_state(state, build_result)
        if not available or key in available:
            return key
        for candidate in self._percentile_basis_keys_for_state(state, build_result):
            if candidate in available:
                return candidate
        for candidate in ("overall_frame_score", "export_priority_score", "model_model_score", "disagreement_score"):
            if candidate in available:
                return candidate
        return next(iter(sorted(available)), "overall_frame_score")

    def _default_metric_key_for_comparison_target(self, build_result: BuildResult | None) -> str | None:
        pairs = self._selected_comparison_pairs()
        pair = pairs[0] if pairs else None
        if pair is None and build_result is not None:
            option_pairs = tuple(getattr(build_result.options, "comparison_pairs", ()) or ())
            pair = option_pairs[0] if option_pairs else None
        if pair is None:
            return None
        available = set(getattr(build_result, "available_metric_keys", ()) or ())
        target = self._selected_comparison_target()
        if target == ComparisonTarget.CONFIDENCE:
            if build_result is not None and not self._pair_has_output_confidence(
                pair.model_a_id, pair.model_b_id, build_result
            ):
                return None
            key = confidence_pair_metric_key(pair.model_a_id, pair.model_b_id, "mae")
        elif target == ComparisonTarget.BOTH:
            if build_result is not None and not self._pair_has_output_confidence(
                pair.model_a_id, pair.model_b_id, build_result
            ):
                return None
            key = combined_pair_metric_key(pair.model_a_id, pair.model_b_id)
        else:
            operation = next(
                (candidate for candidate in ("dice", "iou", "xor") if candidate in pair.operations),
                str(pair.operations[0]),
            )
            key = pair_metric_key(pair.model_a_id, pair.model_b_id, operation)
        if not available or key in available or bool(getattr(build_result, "scores_computed", False)):
            return key
        return None

    @staticmethod
    def _is_base_only_build_result(build_result: BuildResult | None) -> bool:
        if build_result is None:
            return False
        specs = tuple(getattr(build_result, "model_specs", ()) or ())
        return len(specs) == 1 and str(getattr(specs[0], "model_id", "") or "") == "base_layer"

    def _fallback_metric_keys_for_build_result(self, build_result: BuildResult | None) -> list[str]:
        available = set(build_result.available_metric_keys if build_result is not None else ())
        candidates = ("overall_frame_score", "export_priority_score", "model_model_score", "disagreement_score")
        keys = [key for key in candidates if not available or key in available]
        return keys or [next(iter(sorted(available)), "overall_frame_score")]

    def _confidence_context_available(self, context, build_result: BuildResult | None) -> bool:
        return (
            context.analysis_mode in {INTRA_MODEL_CONFIDENCE_MODE, MODEL_OUTPUT_CONFIDENCE_MODE}
            and context.confidence_model_id is not None
        )

    def _has_model_output_confidence_maps(self, build_result: BuildResult | None = None) -> bool:
        if build_result is not None:
            for spec in getattr(build_result, "model_specs", ()) or ():
                if spec.prob_folder is None:
                    continue
                model_id = str(spec.model_id)
                if any(bool((record.model_prob_paths or {}).get(model_id)) for record in build_result.records):
                    return True
            if getattr(build_result, "model_specs", None):
                return False
        for spec in self._checked_model_specs():
            if spec.prob_folder is not None:
                return True
        return False

    def _has_model_output_confidence_pair(self, build_result: BuildResult | None = None) -> bool:
        if build_result is not None:
            model_ids: set[str] = set()
            for spec in getattr(build_result, "model_specs", ()) or ():
                if spec.prob_folder is None:
                    continue
                model_id = str(spec.model_id)
                if any(bool((record.model_prob_paths or {}).get(model_id)) for record in build_result.records):
                    model_ids.add(model_id)
            return len(model_ids) >= 2
        return sum(1 for spec in self._checked_model_specs() if spec.prob_folder is not None) >= 2

    def _model_has_output_confidence(self, model_id: str, build_result: BuildResult | None = None) -> bool:
        model_id = str(model_id)
        if build_result is not None:
            for spec in getattr(build_result, "model_specs", ()) or ():
                if str(spec.model_id) == model_id and spec.prob_folder is not None:
                    return True
            return any(bool((record.model_prob_paths or {}).get(model_id)) for record in build_result.records)
        for spec in self._checked_model_specs():
            if str(spec.model_id) == model_id:
                return spec.prob_folder is not None
        return False

    def _pair_has_output_confidence(self, model_a: str, model_b: str, build_result: BuildResult | None = None) -> bool:
        return self._model_has_output_confidence(model_a, build_result) and self._model_has_output_confidence(
            model_b, build_result
        )

    def _selected_target_requires_pair_confidence(self) -> bool:
        return self._selected_comparison_target() in {ComparisonTarget.CONFIDENCE, ComparisonTarget.BOTH}

    def _set_analysis_mode_option_enabled(self, mode_key: str, enabled: bool, tooltip: str = "") -> None:
        index = self.analysis_mode_combo.findData(str(mode_key))
        if index < 0:
            return
        item = self.analysis_mode_combo.model().item(index)
        if item is not None:
            if str(mode_key) == MODEL_OUTPUT_CONFIDENCE_MODE:
                base_text = self._t("analysis.mode.model_output_confidence")
                item.setText(base_text)
            elif str(mode_key) == CONFIDENCE_COMPARISON_MODE:
                base_text = self._t("analysis.mode.confidence_comparison")
                item.setText(base_text)
            item.setEnabled(bool(enabled))
            item.setToolTip(str(tooltip or ""))
            item.setForeground(QBrush(QColor("#edf3fb" if enabled else "#6f7a86")))
            font = item.font()
            font.setItalic(not bool(enabled))
            item.setFont(font)

    def _set_comparison_target_option_enabled(self, target: ComparisonTarget, enabled: bool, tooltip: str = "") -> None:
        if not hasattr(self, "comparison_target_combo"):
            return
        index = self.comparison_target_combo.findData(target.value)
        if index < 0:
            return
        item = self.comparison_target_combo.model().item(index)
        if item is None:
            return
        label_key = {
            ComparisonTarget.OUTPUTS: "comparison_target.outputs",
            ComparisonTarget.CONFIDENCE: "comparison_target.confidence",
            ComparisonTarget.BOTH: "comparison_target.both",
        }[target]
        item.setText(self._t(label_key))
        item.setEnabled(bool(enabled))
        item.setToolTip(str(tooltip or ""))
        item.setForeground(QBrush(QColor("#edf3fb" if enabled else "#6f7a86")))
        font = item.font()
        font.setItalic(not bool(enabled))
        item.setFont(font)

    def _sync_confidence_map_function_state(
        self, build_result: BuildResult | None = None, *, allow_fallback: bool = True
    ) -> bool:
        available = self._has_model_output_confidence_maps(build_result)
        pair_available = self._has_model_output_confidence_pair(build_result)
        tooltip = "" if available else self._t("hint.model_output_confidence_unavailable")
        self._set_analysis_mode_option_enabled(MODEL_OUTPUT_CONFIDENCE_MODE, available, tooltip)
        pair_tooltip = "" if pair_available else self._t("hint.confidence_comparison_unavailable")
        self._set_analysis_mode_option_enabled(CONFIDENCE_COMPARISON_MODE, pair_available, pair_tooltip)
        self._set_comparison_target_option_enabled(ComparisonTarget.OUTPUTS, True, "")
        self._set_comparison_target_option_enabled(ComparisonTarget.CONFIDENCE, pair_available, pair_tooltip)
        self._set_comparison_target_option_enabled(ComparisonTarget.BOTH, pair_available, pair_tooltip)
        # The mode falls back only when the mode itself cannot run. A confidence target with no pair
        # of confidence maps falls back alone: the confidence audit of one layer (its target is
        # «confidence») used to lose its mode here and ran the pair metrics of two models — no
        # score, a grey matrix, «nothing happens» on the run button.
        mode_unavailable = (not available and self._selected_analysis_mode() == MODEL_OUTPUT_CONFIDENCE_MODE) or (
            not pair_available and self._selected_analysis_mode() == CONFIDENCE_COMPARISON_MODE
        )
        target_unavailable = not pair_available and self._selected_comparison_target() in {
            ComparisonTarget.CONFIDENCE,
            ComparisonTarget.BOTH,
        }
        if allow_fallback and (mode_unavailable or target_unavailable):
            if mode_unavailable:
                blocker = QSignalBlocker(self.analysis_mode_combo)
                fallback_index = self.analysis_mode_combo.findData(INTER_MODEL_ANALYSIS_MODE)
                self.analysis_mode_combo.setCurrentIndex(fallback_index if fallback_index >= 0 else 0)
                del blocker
            if target_unavailable:
                blocker = QSignalBlocker(self.comparison_target_combo)
                fallback_index = self.comparison_target_combo.findData(ComparisonTarget.OUTPUTS.value)
                self.comparison_target_combo.setCurrentIndex(fallback_index if fallback_index >= 0 else 0)
                del blocker
                self._apply_comparison_target_to_states()
            self._apply_global_analysis_context_to_all_states()
        return available

    def _sync_mode_controls(
        self, state: ExtendMatrixTabState | None = None, build_result: BuildResult | None = None
    ) -> None:
        self._sync_confidence_map_function_state(build_result)
        context = self._analysis_context_for_state(state, build_result)
        is_grid_inspection_mode = self._current_app_mode() == "grid_inspection"
        is_confidence_mode = context.analysis_mode in {INTRA_MODEL_CONFIDENCE_MODE, MODEL_OUTPUT_CONFIDENCE_MODE}
        is_confidence_comparison = context.analysis_mode == CONFIDENCE_COMPARISON_MODE
        is_single_result_risk = context.analysis_mode in RISK_ANALYSIS_MODES
        has_scope_choices = bool(getattr(build_result, "model_specs", ()) if build_result is not None else ())
        is_confidence = self._confidence_context_available(context, build_result)
        is_point = context.object_type == POINT_OBJECT_TYPE
        if hasattr(self, "metric_settings_group"):
            self.metric_settings_group.setVisible(not is_grid_inspection_mode)
        self._set_row_visible(getattr(self, "_matrix_pixel_size_row", None), False)
        self._set_row_visible(getattr(self, "_matrix_layout_row", None), False)
        self._set_row_visible(getattr(self, "_matrix_total_frames_row", None), False)
        self._set_row_visible(getattr(self, "_matrix_rows_row", None), False)
        self._set_row_visible(getattr(self, "_matrix_columns_row", None), False)
        # The analysis mode follows the profile; it is not chosen by hand.
        self._set_row_visible(getattr(self, "_matrix_analysis_mode_row", None), False)
        self._set_row_visible(
            getattr(self, "_matrix_comparison_target_row", None), context.analysis_mode == INTER_MODEL_ANALYSIS_MODE
        )
        self._set_row_enabled(getattr(self, "_matrix_frames_per_row_row", None), True)
        self._set_row_visible(getattr(self, "_matrix_frames_per_row_row", None), True)
        self._set_row_visible(
            getattr(self, "_metric_scope_row", None),
            (not is_grid_inspection_mode) and (not is_confidence_comparison) and (not is_single_result_risk),
        )
        self._set_row_enabled(
            getattr(self, "_metric_scope_row", None),
            has_scope_choices
            and (not is_grid_inspection_mode)
            and (not is_confidence_comparison)
            and (not is_single_result_risk),
        )
        self._set_row_visible(
            getattr(self, "_metric_select_row", None), (not is_grid_inspection_mode) and (not is_confidence_mode)
        )
        self._set_row_visible(getattr(self, "_matrix_confidence_delta_row", None), is_confidence)
        self._set_row_visible(
            getattr(self, "_matrix_single_result_sensitivity_row", None), is_single_result_risk
        )
        self._set_row_visible(getattr(self, "_matrix_geometry_row", None), not is_single_result_risk)
        self._set_row_visible(
            getattr(self, "_matrix_polygon_confidence_summary_row", None), is_confidence and not is_point
        )
        self._set_row_visible(
            getattr(self, "_matrix_polygon_compare_profile_row", None),
            not is_confidence and not is_confidence_comparison and not is_single_result_risk and not is_point,
        )
        self._set_row_visible(
            getattr(self, "_matrix_point_radius_row", None),
            not is_confidence and not is_confidence_comparison and is_point,
        )
        self._set_row_visible(getattr(self, "_matrix_point_confidence_radius_row", None), is_confidence and is_point)
        self._set_row_visible(getattr(self, "_matrix_point_mode_row", None), is_point)
        self._set_row_visible(getattr(self, "_matrix_frame_type_filter_row", None), False)
        if hasattr(self, "_grid_inspection_tuning_group"):
            self._grid_inspection_tuning_group.setVisible(self._current_app_mode() == "grid_inspection")
        self._sync_grid_reference_controls(state if is_grid_inspection_mode else None)
        if hasattr(self, "pair_matrix_group"):
            show_pairs = (
                show_pair_matrices()
                and context.analysis_mode == INTER_MODEL_ANALYSIS_MODE
                and self._analysis_profile == AnalysisProfileKind.MODEL_COMPARISON
            ) or (
                # Ones/zeros pairs are part of the tester build too.
                self._analysis_profile == AnalysisProfileKind.GRID_DEFECTS
                and len(self._checked_model_specs()) >= 2
            )
            self.pair_matrix_group.setVisible(show_pairs)
            if show_pairs:
                self._refresh_pair_matrix()

    def _checked_model_specs(self) -> tuple[ModelSpec, ...]:
        specs: list[ModelSpec] = []
        threshold, _boundary_radius = self._selected_polygon_compare_values()
        for row in range(self.folder_list.count()):
            item = self.folder_list.item(row)
            if not bool(item.data(FOLDER_CHECKED_ROLE)):
                continue
            folder_path = Path(item.data(Qt.ItemDataRole.UserRole))
            label = str(item.data(FOLDER_LABEL_ROLE) or folder_path.name)
            confidence_path_text = str(item.data(FOLDER_CONFIDENCE_ROLE) or "").strip()
            confidence_folder = Path(confidence_path_text) if confidence_path_text else None
            original_path_text = str(item.data(FOLDER_ORIGINAL_ROLE) or "").strip()
            original_folder = Path(original_path_text) if original_path_text else None
            model_id = self._model_id_for_folder_item(item)
            specs.append(
                ModelSpec(
                    model_id=model_id,
                    display_name=label,
                    mask_folder=folder_path,
                    prob_folder=confidence_folder,
                    threshold=threshold,
                    original_folder=original_folder,
                )
            )
        return tuple(specs)

    def _model_id_for_folder_item(self, item: QListWidgetItem) -> str:
        folder_path = Path(item.data(Qt.ItemDataRole.UserRole))
        confidence_path_text = str(item.data(FOLDER_CONFIDENCE_ROLE) or "").strip()
        confidence_folder = Path(confidence_path_text) if confidence_path_text else None
        return self._stable_model_id_for_folders(folder_path, confidence_folder) or (
            f"model_{self.folder_list.row(item) + 1}"
        )

    def _folder_item_for_model_id(self, model_id: str) -> QListWidgetItem | None:
        for row in range(self.folder_list.count()):
            item = self.folder_list.item(row)
            if self._model_id_for_folder_item(item) == str(model_id):
                return item
        return None

    # --- Per-layer matrix: own frames and own width ------------------------------

    def _matrix_layer_model_id(self, state: ExtendMatrixTabState | None) -> str:
        """Model id of the shown matrix layer (of its ones layer for a pair); empty when none is chosen."""

        if state is None:
            return ""
        selection = self._grid_inspection_matrix_selection(state)
        pair = parse_pair_key(selection)
        return pair[0] if pair is not None else selection

    def _matrix_layer_record_keys(self, state: ExtendMatrixTabState) -> set[str] | None:
        """Frames of the shown layer (common frames of a pair); None when every frame of the run belongs to it."""

        selection = self._grid_inspection_matrix_selection(state)
        pair = parse_pair_key(selection)
        if pair is None and not selection:
            return None
        records = tuple(state.build_result.records or ())
        if pair is not None:
            keys = {
                record.key
                for record in records
                if all((record.model_mask_paths or {}).get(model_id) for model_id in pair)
            }
        else:
            keys = {
                record.key
                for record in records
                if (record.model_mask_paths or {}).get(selection) or (record.model_prob_paths or {}).get(selection)
            }
        if not keys or len(keys) == len(records):
            return None
        return keys

    def _layer_frames_per_row(self, model_id: str) -> int:
        item = self._folder_item_for_model_id(model_id) if model_id else None
        return max(0, int(item.data(FOLDER_FRAMES_PER_ROW_ROLE) or 0)) if item is not None else 0

    def _matrix_layout_config(self, state: ExtendMatrixTabState) -> MatrixLayoutConfig:
        """Layout of the shown layer: its own frames per row, else the one of the run."""

        frames_per_row = self._layer_frames_per_row(self._matrix_layer_model_id(state))
        if frames_per_row <= 0 or int(state.layout_config.frames_per_row) == frames_per_row:
            return state.layout_config
        return replace(state.layout_config, frames_per_row=frames_per_row)

    def _matrix_layer_signature(self, state: ExtendMatrixTabState) -> tuple[object, ...]:
        layer_keys = self._matrix_layer_record_keys(state)
        return (
            self._grid_inspection_matrix_selection(state) if layer_keys is not None else "",
            int(self._matrix_layout_config(state).frames_per_row),
        )

    def _refresh_matrix_layer_layout(self, state: ExtendMatrixTabState, *, force: bool = False) -> bool:
        """Re-place the matrix after a layer switch or a layer width change."""

        signature = self._matrix_layer_signature(state)
        if not force and signature == state.matrix_layer_signature:
            return False
        state.matrix_layer_signature = signature
        if self._current_app_mode() == "grid_inspection":
            records = list(self._display_records_for_state(state))
            layout_config = self._matrix_layout_config(state)
            for view in self._grid_inspection_views().values():
                view.set_layout_config(layout_config)
                view.set_records(records, sort_mode="name", reset_view=True)
        else:
            self._apply_tab_visual_settings(state, reset_view=True, update_histograms=False)
        return True

    def _stable_model_id_for_folders(self, mask_folder: Path | None, confidence_folder: Path | None = None) -> str:
        """Stable id from absolute folder paths (not from editable labels)."""

        from ..core.project_store import stable_model_id

        # Asked many times per batch of streamed results (pairs, cell classes, checked layers);
        # resolving a path asks the file system each time, which added up to seconds of a frozen
        # window on big runs. A folder path gives the same id for the whole session.
        key = (str(mask_folder or ""), str(confidence_folder or ""))
        cache = self.__dict__.setdefault("_stable_model_ids", {})
        found = cache.get(key)
        if found is None:
            found = cache[key] = stable_model_id(mask_folder, confidence_folder)
        return found

    def _analysis_preflight_signature_value(self) -> tuple[object, ...]:
        specs = self._checked_model_specs()
        naming = self._frame_naming()
        return (
            self._analysis_profile.value,
            (naming.mask_suffix, naming.confidence_suffix),
            tuple(
                (
                    spec.model_id,
                    str(spec.mask_folder),
                    str(spec.prob_folder) if spec.prob_folder is not None else "",
                    str(spec.original_folder) if spec.original_folder is not None else "",
                )
                for spec in specs
            ),
        )

    def _refresh_analysis_preflight(self, *, force: bool = False) -> AnalysisPreflightReport:
        signature = self._analysis_preflight_signature_value()
        if force or signature != self._preflight_signature or self._preflight_report is None:
            self._preflight_report = build_standalone_preflight(
                self._analysis_profile,
                None,
                self._checked_model_specs(),
                self._frame_naming(),
            )
            self._preflight_signature = signature
        report = self._preflight_report
        if hasattr(self._view, "set_analysis_preflight"):
            self._view.set_analysis_preflight(report)
        return report

    def _analysis_profile_availability(self) -> dict[AnalysisProfileKind, tuple[bool, str]]:
        specs = self._checked_model_specs()
        model_count = len(specs)
        confidence_count = sum(1 for spec in specs if spec.prob_folder is not None)
        has_grid_source = model_count > 0
        return {
            AnalysisProfileKind.MODEL_COMPARISON: (
                model_count >= 2,
                "" if model_count >= 2 else self._t("profile.unavailable.models"),
            ),
            AnalysisProfileKind.CONFIDENCE_AUDIT: (
                model_count >= 1 and confidence_count >= 1,
                "" if model_count >= 1 and confidence_count >= 1 else self._t("profile.unavailable.confidence"),
            ),
            AnalysisProfileKind.GRID_DEFECTS: (
                has_grid_source,
                "" if has_grid_source else self._t("profile.unavailable.grid"),
            ),
            AnalysisProfileKind.SINGLE_RESULT_RISK: (
                model_count == 1,
                "" if model_count == 1 else self._t("profile.unavailable.single_result"),
            ),
            AnalysisProfileKind.HEURISTIC_CHECK: (
                model_count == 1,
                "" if model_count == 1 else self._t("profile.unavailable.heuristic_check"),
            ),
        }

    def _on_analysis_profile_changed(self, value: str) -> None:
        profile = analysis_profile_definition(value)
        self._analysis_profile = profile.key
        controls = (
            (self.app_mode_combo, profile.app_mode),
            (self.analysis_mode_combo, profile.analysis_mode),
            (self.comparison_target_combo, profile.comparison_target),
        )
        for combo, selected_value in controls:
            blocker = QSignalBlocker(combo)
            index = combo.findData(selected_value)
            combo.setCurrentIndex(index if index >= 0 else 0)
            del blocker
        if self._analysis_profile in SINGLE_SOURCE_PROFILES:
            geometry_blocker = QSignalBlocker(self.geometry_mode_combo)
            geometry_index = self.geometry_mode_combo.findData("mask")
            self.geometry_mode_combo.setCurrentIndex(geometry_index if geometry_index >= 0 else 0)
            del geometry_blocker
            score_blocker = QSignalBlocker(self.matrix_score_view_combo)
            score_index = self.matrix_score_view_combo.findData("absolute")
            self.matrix_score_view_combo.setCurrentIndex(score_index if score_index >= 0 else 0)
            del score_blocker
            self._sync_metric_controls(None, preferred_metric_key=self._risk_profile_metric_key())
        self._preflight_signature = None
        self._on_app_mode_changed()
        self._sync_mode_controls(self._current_tab_state())
        self._sync_action_buttons()

    def _risk_profile_metric_key(self) -> str:
        """The main score of the one-source analysis that is chosen."""

        if self._analysis_profile == AnalysisProfileKind.HEURISTIC_CHECK:
            return HEURISTIC_CHECK_DISPLAY_KEYS[0]
        return SINGLE_RESULT_RISK_DISPLAY_KEYS[0]

    def _on_primary_run_requested(self) -> None:
        report = self._refresh_analysis_preflight(force=True)
        if not report.can_run:
            QMessageBox.warning(self._view, self._t("dialog.warning_title"), self._t("preflight.blocked"))
            return
        self._auto_compute_after_build = True
        self._start_build()

    def _active_pair_model_specs(self) -> tuple[ModelSpec, ...]:
        return tuple(spec for spec in self._checked_model_specs() if str(spec.model_id))

    def _pair_operations_for_profile(self) -> tuple[str, ...]:
        if self._analysis_profile == AnalysisProfileKind.GRID_DEFECTS:
            # Defect search pairs are ones/zeros layers (see _grid_conflict_pairs), not operations.
            return ()
        return ("xor", "iou", "dice")

    def _ensure_default_pair_selection(self, specs: tuple[ModelSpec, ...]) -> None:
        id_order = {str(spec.model_id): index for index, spec in enumerate(specs)}
        allowed_operations = set(self._pair_operations_for_profile())
        normalized_operations: dict[tuple[str, str], set[str]] = {}
        for (model_a, model_b), operations in self._comparison_pair_operations.items():
            model_a = str(model_a)
            model_b = str(model_b)
            if model_a not in id_order or model_b not in id_order or model_a == model_b:
                continue
            if id_order[model_a] > id_order[model_b]:
                model_a, model_b = model_b, model_a
            valid_operations = {operation for operation in operations if operation in allowed_operations}
            if valid_operations:
                normalized_operations.setdefault((model_a, model_b), set()).update(valid_operations)
        self._comparison_pair_operations = normalized_operations
        if self._comparison_pair_operations or len(specs) < 2 or self._pair_defaults_initialized:
            return
        self._comparison_pair_operations[(str(specs[0].model_id), str(specs[1].model_id))] = set(
            self._pair_operations_for_profile()
        )
        self._pair_defaults_initialized = True

    def _on_pair_operation_toggled(self, model_a: str, model_b: str, operation: str, checked: bool) -> None:
        if self._pair_matrix_guard:
            return
        key = (str(model_a), str(model_b))
        operations = self._comparison_pair_operations.setdefault(key, set())
        if checked:
            operations.add(str(operation))
        else:
            operations.discard(str(operation))
            if not operations:
                self._comparison_pair_operations.pop(key, None)
        self._refresh_active_pair_list()
        self._apply_pair_options_to_states()
        self._persist_state()
        self._sync_action_buttons()

    def _sync_grid_pair_group(self) -> None:
        """The pair matrix of the defect search follows the layers: what to compute is chosen in it
        before the run, so with two layers checked it shows and opens (once: it can be closed)."""

        enough = len(self._checked_model_specs()) >= 2
        self.pair_matrix_group.setVisible(enough)
        if not enough:
            self._pair_matrix_auto_opened = False
        elif not self._pair_matrix_auto_opened:
            self._pair_matrix_auto_opened = True
            self.pair_matrix_group.setChecked(True)

    def _refresh_pair_matrix(self) -> None:
        # The ticked pairs decide which pair filters can be switched (1∩0, «Only one network found»).
        self._sync_pair_filter_checks()
        if not hasattr(self, "pair_matrix_table"):
            return
        if self._analysis_profile == AnalysisProfileKind.GRID_DEFECTS:
            self._sync_grid_pair_group()
            self._refresh_grid_pair_table()
            return
        if hasattr(self, "active_pair_list"):
            self.active_pair_list.setVisible(True)
        specs = self._active_pair_model_specs()
        self._ensure_default_pair_selection(specs)
        if hasattr(self, "pair_matrix_group"):
            self.pair_matrix_group.setTitle(self._pair_matrix_title())
        table = self.pair_matrix_table
        self._pair_matrix_guard = True
        try:
            self._pair_operation_buttons.clear()
            table.clear()
            row_specs = specs[:-1]
            column_specs = specs[1:]
            table.setRowCount(len(row_specs))
            table.setColumnCount(len(column_specs))
            table.setHorizontalHeaderLabels(
                [self._pair_header_label(index + 1, spec) for index, spec in enumerate(column_specs)]
            )
            table.setVerticalHeaderLabels(
                [self._pair_header_label(index, spec) for index, spec in enumerate(row_specs)]
            )
            for index, spec in enumerate(column_specs):
                header_tooltip = str(spec.display_name or spec.model_id)
                horizontal = table.horizontalHeaderItem(index)
                if horizontal is not None:
                    horizontal.setToolTip(header_tooltip)
            for index, spec in enumerate(row_specs):
                header_tooltip = str(spec.display_name or spec.model_id)
                vertical = table.verticalHeaderItem(index)
                if vertical is not None:
                    vertical.setToolTip(header_tooltip)
            for row, spec_a in enumerate(row_specs):
                for column, spec_b in enumerate(column_specs):
                    source_index = row
                    target_index = column + 1
                    if target_index < source_index:
                        item = QTableWidgetItem("")
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                        table.setItem(row, column, item)
                        continue
                    if target_index == source_index:
                        item = QTableWidgetItem("-")
                        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                        table.setItem(row, column, item)
                        continue
                    model_a = str(spec_a.model_id)
                    model_b = str(spec_b.model_id)
                    if self._selected_target_requires_pair_confidence() and not self._pair_has_output_confidence(
                        model_a, model_b
                    ):
                        item = QTableWidgetItem("N/A")
                        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                        item.setToolTip(self._t("hint.confidence_comparison_unavailable"))
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                        item.setForeground(QBrush(QColor("#6f7a86")))
                        table.setItem(row, column, item)
                        continue
                    operations = self._comparison_pair_operations.get((model_a, model_b), set())
                    cell = QWidget(table)
                    cell_layout = QHBoxLayout(cell)
                    cell_layout.setContentsMargins(1, 1, 1, 1)
                    cell_layout.setSpacing(1)
                    for operation in self._pair_operations_for_profile():
                        button = QPushButton(PAIR_OPERATION_SHORT_LABELS[operation], cell)
                        button.setCheckable(True)
                        button.setChecked(operation in operations)
                        button.setFixedSize(26, 22)
                        button.setToolTip(
                            f"{spec_a.display_name} -> {spec_b.display_name}: {PAIR_OPERATION_LABELS[operation]}"
                        )
                        button.toggled.connect(
                            lambda checked, a=model_a, b=model_b, op=operation: self._on_pair_operation_toggled(
                                a, b, op, bool(checked)
                            )
                        )
                        self._pair_operation_buttons[(model_a, model_b, operation)] = button
                        cell_layout.addWidget(button)
                    table.setCellWidget(row, column, cell)
            table.resizeRowsToContents()
            row_height = 28
            header_height = max(28, table.horizontalHeader().height())
            table.setMinimumHeight(min(520, max(100, header_height + row_height * max(1, len(row_specs)) + 34)))
        finally:
            self._pair_matrix_guard = False
        self._refresh_active_pair_list()

    @staticmethod
    def _pair_header_label(index: int, spec: ModelSpec) -> str:
        text = str(spec.display_name or spec.model_id)
        compact = text
        if len(compact) > 14:
            compact = f"{compact[:6]}...{compact[-5:]}"
        return f"{index + 1}. {compact}"

    def _pair_target_metric_label(self) -> str:
        target = self._selected_comparison_target()
        if target == ComparisonTarget.CONFIDENCE:
            return "MAE"
        if target == ComparisonTarget.BOTH:
            return "Combined Risk"
        return "Dice"

    def _refresh_grid_pair_table(self) -> None:
        """Defect search: a cell per two layers. Its tick puts the pair into the next run; once computed,
        the button shows the frames with findings and puts the pair on the matrix."""

        table = self.pair_matrix_table
        specs = self._active_pair_model_specs()
        state = self._current_tab_state() if hasattr(self, "matrix_tabs") else None
        if hasattr(self, "pair_matrix_group"):
            self.pair_matrix_group.setTitle(self._t("pairs.grid_title"))
        if hasattr(self, "active_pair_list"):
            self.active_pair_list.setVisible(False)
        pairs: dict[tuple[str, str], GridLayerPair] = {}
        for pair in self._grid_layer_pairs():
            pairs[(pair.first_id, pair.second_id)] = pair
        run_done = bool(state is not None and getattr(state, "grid_inspection_payloads_by_model", None))
        self._grid_pair_buttons = {}
        self._pair_matrix_guard = True
        try:
            self._pair_operation_buttons.clear()
            table.clear()
            row_specs = specs[:-1]
            column_specs = specs[1:]
            table.setRowCount(len(row_specs))
            table.setColumnCount(len(column_specs))
            table.setHorizontalHeaderLabels(
                [self._grid_pair_header_label(index + 1, spec) for index, spec in enumerate(column_specs)]
            )
            table.setVerticalHeaderLabels(
                [self._grid_pair_header_label(index, spec) for index, spec in enumerate(row_specs)]
            )
            for row, spec_a in enumerate(row_specs):
                for column, spec_b in enumerate(column_specs):
                    if column + 1 <= row:
                        item = QTableWidgetItem("" if column + 1 < row else "-")
                        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                        table.setItem(row, column, item)
                        continue
                    ids = (str(spec_a.model_id), str(spec_b.model_id))
                    pair = pairs.get(ids) or pairs.get((ids[1], ids[0]))
                    common = self._grid_pair_common_frame_count(state, pair) if pair is not None else 0
                    if pair is None or (state is not None and state.build_result.records and not common):
                        reason = (
                            self._grid_pair_unavailable_reason(spec_a, spec_b) if pair is None else "pairs.unavailable.no_common"
                        )
                        item = QTableWidgetItem("—")
                        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                        item.setToolTip(self._t(reason or "pairs.unavailable.classes"))
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                        item.setForeground(QBrush(QColor("#6f7a86")))
                        table.setItem(row, column, item)
                        continue
                    table.setCellWidget(row, column, self._grid_pair_cell(table, state, pair, common, run_done))
            for column in range(len(column_specs)):
                # Room for the class mark of the header and for the tick beside the button.
                table.setColumnWidth(column, 124)
            table.resizeRowsToContents()
            header_height = max(28, table.horizontalHeader().height())
            table.setMinimumHeight(min(520, max(100, header_height + 28 * max(1, len(row_specs)) + 34)))
        finally:
            self._pair_matrix_guard = False
        legend = getattr(self._view, "pair_matrix_legend", None)
        if legend is not None:
            # The kinds of pairs are told by the tooltip; on screen only what to do when there are none.
            legend.setText("" if pairs else self._t("pairs.legend_no_classes"))
            legend.setVisible(not pairs)
            table.setToolTip(self._t("pairs.legend"))
        self._sync_grid_pair_table_selection()

    def _grid_pair_header_label(self, index: int, spec: ModelSpec) -> str:
        """Header of a layer with its cell class: 1 for ones, 0 for zeros."""

        mark = {"ones": "[1] ", "zeros": "[0] "}.get(self._folder_cell_class(str(spec.model_id)), "")
        return f"{mark}{self._pair_header_label(index, spec)}"

    def _grid_pair_cell(
        self, table: QTableWidget, state: ExtendMatrixTabState | None, pair: GridLayerPair, common: int, run_done: bool
    ) -> QWidget:
        """Tick (compute this pair) and button (show it) of one pair."""

        ticked = pair.key not in self._pair_skipped
        count = self._grid_pair_conflict_frame_count(state, pair)
        kind = "agreement" if pair.is_agreement else "conflict"
        names = {"first": pair.first_name, "second": pair.second_name}
        cell = QWidget(table)
        layout = QHBoxLayout(cell)
        layout.setContentsMargins(4, 1, 1, 1)
        layout.setSpacing(3)
        check = QCheckBox(cell)
        check.setChecked(ticked)
        check.setToolTip(self._t("pairs.compute_tooltip"))
        check.toggled.connect(lambda checked, key=pair.key: self._on_grid_pair_compute_toggled(key, bool(checked)))
        layout.addWidget(check)
        if pair.key in self._pair_no_bank:
            text, tooltip = self._t(f"pairs.{kind}_cell_pending") + " !", self._t("pairs.no_bank", **names)
        elif count is None:
            text, tooltip = self._t(f"pairs.{kind}_cell_pending"), self._t(f"pairs.{kind}_pending_tooltip", **names)
        else:
            text = self._t(f"pairs.{kind}_cell", count=count)
            tooltip = self._t(f"pairs.{kind}_tooltip", count=count, total=common, **names)
        button = QPushButton(text, cell)
        button.setProperty("pairCell", True)
        button.setProperty("selected", False)
        button.setToolTip(tooltip)
        button.setEnabled(count is not None or (run_done and ticked))
        button.clicked.connect(lambda _checked=False, key=pair.key: self._select_grid_pair(key))
        layout.addWidget(button, stretch=1)
        self._grid_pair_buttons[pair.key] = button
        return cell

    def _pair_matrix_title(self) -> str:
        if self._analysis_profile == AnalysisProfileKind.GRID_DEFECTS:
            return self._t("pairs.grid_title")
        target = self._selected_comparison_target()
        target_label = {
            ComparisonTarget.OUTPUTS: self._t("comparison_target.outputs"),
            ComparisonTarget.CONFIDENCE: self._t("comparison_target.confidence"),
            ComparisonTarget.BOTH: self._t("comparison_target.both"),
        }.get(target, self._t("comparison_target.outputs"))
        pair_count = len(self._selected_comparison_pairs())
        return (
            f"{self._t('pairs.group')} - {target_label} / {self._pair_target_metric_label()}"
            f" · {self._t('pairs.summary', count=pair_count)}"
        )

    def _selected_comparison_pairs(self) -> tuple[ComparisonPairSelection, ...]:
        specs = self._active_pair_model_specs()
        self._ensure_default_pair_selection(specs)
        specs_by_id = {str(spec.model_id): spec for spec in specs}
        pairs: list[ComparisonPairSelection] = []
        for (model_a, model_b), operations in self._comparison_pair_operations.items():
            if model_a not in specs_by_id or model_b not in specs_by_id or model_a == model_b:
                continue
            ordered_operations = tuple(
                operation for operation in self._pair_operations_for_profile() if operation in operations
            )
            if not ordered_operations:
                ordered_operations = tuple(
                    operation for operation in PAIR_OPERATION_ORDER if operation in operations
                )
            if ordered_operations:
                pairs.append(ComparisonPairSelection(model_a, model_b, ordered_operations))
        return tuple(pairs)

    def _pair_display_name(self, model_id: str) -> str:
        for spec in self._active_pair_model_specs():
            if str(spec.model_id) == str(model_id):
                return str(spec.display_name or spec.model_id)
        state = self._current_tab_state()
        if state is not None:
            for spec in state.build_result.model_specs:
                if str(spec.model_id) == str(model_id):
                    return str(spec.display_name or spec.model_id)
        return str(model_id)

    def _pair_default_metric_key(self, pair: ComparisonPairSelection) -> str:
        target = self._selected_comparison_target()
        if target == ComparisonTarget.CONFIDENCE:
            return confidence_pair_metric_key(pair.model_a_id, pair.model_b_id, "mae")
        if target == ComparisonTarget.BOTH:
            return combined_pair_metric_key(pair.model_a_id, pair.model_b_id)
        operation = next(
            (candidate for candidate in ("dice", "iou", "xor") if candidate in pair.operations), str(pair.operations[0])
        )
        return pair_metric_key(pair.model_a_id, pair.model_b_id, operation)

    def _refresh_active_pair_list(self) -> None:
        if not hasattr(self, "active_pair_list"):
            return
        if hasattr(self, "pair_matrix_group"):
            self.pair_matrix_group.setTitle(self._pair_matrix_title())
        current_key = (
            str(self.active_pair_list.currentItem().data(Qt.ItemDataRole.UserRole))
            if self.active_pair_list.currentItem() is not None
            else ""
        )
        current_pair = (
            self.active_pair_list.currentItem().data(PAIR_ROLE_MODEL_IDS)
            if self.active_pair_list.currentItem() is not None
            else None
        )
        self.active_pair_list.blockSignals(True)
        try:
            self.active_pair_list.clear()
            pairs = self._selected_comparison_pairs()
            if not pairs:
                item = QListWidgetItem(self._t("pairs.none"))
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                self.active_pair_list.addItem(item)
                return
            for pair in pairs:
                operation_text = ", ".join(PAIR_OPERATION_LABELS[operation] for operation in pair.operations)
                target_metric = self._pair_target_metric_label()
                text = f"{self._pair_display_name(pair.model_a_id)} -> {self._pair_display_name(pair.model_b_id)}    {target_metric} ({operation_text})"
                item = QListWidgetItem(text)
                metric_key = self._pair_default_metric_key(pair)
                item.setData(Qt.ItemDataRole.UserRole, metric_key)
                item.setData(PAIR_ROLE_MODEL_IDS, (pair.model_a_id, pair.model_b_id))
                item.setToolTip(metric_key)
                if self._selected_target_requires_pair_confidence() and not self._pair_has_output_confidence(
                    pair.model_a_id, pair.model_b_id
                ):
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                    item.setToolTip(self._t("hint.confidence_comparison_unavailable"))
                    item.setForeground(QBrush(QColor("#6f7a86")))
                self.active_pair_list.addItem(item)
                if metric_key == current_key or current_pair == (pair.model_a_id, pair.model_b_id):
                    self.active_pair_list.setCurrentItem(item)
        finally:
            self.active_pair_list.blockSignals(False)

    def _apply_comparison_target_to_states(self) -> None:
        target = self._selected_comparison_target()
        for state in tuple(self._tab_states.values()):
            updated_options = replace(state.build_result.options, comparison_target=target)
            if updated_options != state.build_result.options:
                state.build_result = replace(state.build_result, options=updated_options)
                self._invalidate_state_runtime_caches(state, clear_metric_results=True)
                state.last_analytics_request_signature = None

    def _apply_pair_options_to_states(self) -> None:
        comparison_pairs = self._selected_comparison_pairs()
        target = self._selected_comparison_target()
        for state in tuple(self._tab_states.values()):
            updated_options = replace(
                state.build_result.options, comparison_pairs=comparison_pairs, comparison_target=target
            )
            if updated_options != state.build_result.options:
                state.build_result = replace(state.build_result, options=updated_options)
                self._invalidate_state_runtime_caches(state, clear_metric_results=True)
                state.last_analytics_request_signature = None

    def _on_active_pair_item_clicked(self, item: QListWidgetItem) -> None:
        if not bool(item.flags() & Qt.ItemFlag.ItemIsEnabled):
            return
        metric_key = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if not metric_key:
            return
        state = self._current_tab_state()
        if state is None:
            return
        if metric_key not in set(state.build_result.available_metric_keys or ()):
            self._apply_pair_options_to_states()
            state.metric_key = metric_key
            if self._worker is None and bool(getattr(state.build_result, "scores_computed", False)):
                self._start_compute_analytics(state=state, sync_context=False)
            return
        self._sync_metric_controls(state.build_result, preferred_metric_key=metric_key, context_state=state)
        state.metric_key = metric_key
        self._apply_metric_to_state(state, metric_key)
        self._sync_action_buttons()

    def _delete_comparison_pair(self, model_a: str, model_b: str) -> None:
        key = (str(model_a), str(model_b))
        if key not in self._comparison_pair_operations:
            return
        self._comparison_pair_operations.pop(key, None)
        self._refresh_pair_matrix()
        self._apply_pair_options_to_states()
        self._persist_state()
        self._sync_action_buttons()

    def _on_active_pair_context_menu(self, pos) -> None:
        if not hasattr(self, "active_pair_list"):
            return
        item = self.active_pair_list.itemAt(pos)
        if item is None:
            return
        self.active_pair_list.setCurrentItem(item)
        pair_data = item.data(PAIR_ROLE_MODEL_IDS)
        if not isinstance(pair_data, tuple) or len(pair_data) != 2:
            return
        menu = QMenu(self._view)
        delete_action = menu.addAction(self._t("pairs.delete"))
        selected_action = menu.exec(self.active_pair_list.mapToGlobal(pos))
        if selected_action is delete_action:
            self._delete_comparison_pair(str(pair_data[0]), str(pair_data[1]))

    def _model_spec_for_folder_item(
        self, item: QListWidgetItem, build_result: BuildResult | None = None
    ) -> ModelSpec | None:
        path_text = str(item.data(Qt.ItemDataRole.UserRole) or "").strip()
        label_text = str(item.data(FOLDER_LABEL_ROLE) or "").strip()
        item_path = Path(path_text) if path_text else None
        if build_result is not None:
            if item_path is not None:
                for spec in build_result.model_specs:
                    if str(getattr(spec, "mask_folder", "") or "") == path_text:
                        return spec
            for spec in build_result.model_specs:
                if label_text and str(getattr(spec, "display_name", "") or "") == label_text:
                    return spec
            if item_path is not None:
                item_name = item_path.name
                for spec in build_result.model_specs:
                    spec_name = Path(str(getattr(spec, "mask_folder", "") or "")).name
                    if item_name and spec_name == item_name:
                        return spec
        return None

    def _model_id_for_folder_item(self, item: QListWidgetItem, build_result: BuildResult | None = None) -> str | None:
        spec = self._model_spec_for_folder_item(item, build_result)
        if spec is not None:
            return str(spec.model_id)
        path_text = str(item.data(Qt.ItemDataRole.UserRole) or "").strip()
        confidence_path_text = str(item.data(FOLDER_CONFIDENCE_ROLE) or "").strip()
        model_id = self._stable_model_id_for_folders(
            Path(path_text) if path_text else None,
            Path(confidence_path_text) if confidence_path_text else None,
        )
        if model_id:
            return model_id
        label_value = item.data(FOLDER_LABEL_ROLE)
        label_text = str(label_value or (Path(path_text).name if path_text else "")).strip()
        if not label_text and path_text:
            label_text = Path(path_text).name
        model_id = re.sub(r"[^a-zA-Z0-9_]+", "_", label_text.strip().lower()).strip("_")
        return model_id or None

    def _folder_item_has_output_confidence(
        self, item: QListWidgetItem, build_result: BuildResult | None = None, model_id: str | None = None
    ) -> bool:
        confidence_path_text = str(item.data(FOLDER_CONFIDENCE_ROLE) or "").strip()
        if confidence_path_text:
            return True
        if build_result is None or not model_id:
            return False
        spec = self._model_spec_for_folder_item(item, build_result)
        if spec is None:
            spec = next(
                (candidate for candidate in build_result.model_specs if str(candidate.model_id) == str(model_id)), None
            )
        if spec is None or spec.prob_folder is None:
            return False
        return any(bool((record.model_prob_paths or {}).get(str(model_id))) for record in build_result.records)

    def _folder_item_has_model_confidence(
        self, item: QListWidgetItem, build_result: BuildResult | None = None, model_id: str | None = None
    ) -> bool:
        if build_result is None or not model_id:
            return False
        spec = self._model_spec_for_folder_item(item, build_result)
        if spec is None:
            spec = next(
                (candidate for candidate in build_result.model_specs if str(candidate.model_id) == str(model_id)), None
            )
        if spec is None:
            return False
        return True

    def _preferred_model_metric_key_for_folder_item(
        self, state: ExtendMatrixTabState, item: QListWidgetItem, model_id: str
    ) -> str:
        current_metric = str(state.metric_key or state.build_result.selected_metric_key or DEFAULT_MATRIX_METRIC_KEY)
        parsed = confidence_metric_family(current_metric)
        has_output_confidence = self._folder_item_has_output_confidence(item, state.build_result, model_id)
        has_model_confidence = self._folder_item_has_model_confidence(item, state.build_result, model_id)
        if parsed is not None:
            family, _current_model_id = parsed
            if family == "model_output_confidence":
                return (
                    f"model_output_confidence::{model_id}" if has_output_confidence else f"model_confidence::{model_id}"
                )
            return f"{family}::{model_id}"
        if has_output_confidence:
            return f"model_output_confidence::{model_id}"
        if has_model_confidence:
            return f"model_confidence::{model_id}"
        return current_metric

    def _analysis_mode_for_folder_item(self, state: ExtendMatrixTabState, item: QListWidgetItem, model_id: str) -> str:
        current_mode = str(state.analysis_mode or INTER_MODEL_ANALYSIS_MODE)
        has_output_confidence = self._folder_item_has_output_confidence(item, state.build_result, model_id)
        has_model_confidence = self._folder_item_has_model_confidence(item, state.build_result, model_id)
        if current_mode == MODEL_OUTPUT_CONFIDENCE_MODE:
            return MODEL_OUTPUT_CONFIDENCE_MODE if has_output_confidence else INTRA_MODEL_CONFIDENCE_MODE
        if current_mode == INTRA_MODEL_CONFIDENCE_MODE:
            return INTRA_MODEL_CONFIDENCE_MODE
        if has_output_confidence:
            return MODEL_OUTPUT_CONFIDENCE_MODE
        if has_model_confidence:
            return INTRA_MODEL_CONFIDENCE_MODE
        return current_mode

    def _preferred_metric_key_for_folder_item_in_current_mode(
        self, state: ExtendMatrixTabState, item: QListWidgetItem, model_id: str
    ) -> str:
        current_mode = self._selected_analysis_mode()
        current_metric = str(state.metric_key or state.build_result.selected_metric_key or DEFAULT_MATRIX_METRIC_KEY)
        if current_mode == MODEL_OUTPUT_CONFIDENCE_MODE:
            if self._folder_item_has_output_confidence(item, state.build_result, model_id):
                return f"model_output_confidence::{model_id}"
            return current_metric
        if current_mode == INTRA_MODEL_CONFIDENCE_MODE:
            return f"model_confidence::{model_id}"
        return current_metric

    def _on_folder_current_item_changed(self, current: QListWidgetItem | None, _previous=None) -> None:
        """Defect search: the matrix shows the layer under the list frame (not the checked ones).

        Every checked layer is computed; switching only re-projects stored results, so it
        also works while a run is going.
        """

        self._sync_folder_row_selection()
        if current is None or self._current_app_mode() != "grid_inspection":
            return
        combo = getattr(self._view, "grid_matrix_layer_combo", None)
        model_id = self._model_id_for_folder_item(current) or ""
        index = combo.findData(model_id) if combo is not None and model_id else -1
        if index >= 0 and combo.currentIndex() != index:
            combo.setCurrentIndex(index)

    def _on_folder_item_clicked(self, item: QListWidgetItem) -> None:
        if self._current_app_mode() == "grid_inspection":
            # The layer follows the list frame (_on_folder_current_item_changed); never recompute here.
            return
        state = self._current_tab_state()
        if state is None or self._worker_thread is not None:
            return
        build_result = state.build_result
        model_id = self._model_id_for_folder_item(item, build_result)
        if not model_id:
            return
        if item is not self.folder_list.currentItem():
            self.folder_list.setCurrentItem(item)
        self._apply_global_analysis_context_to_state(state)
        preferred_metric_key = self._preferred_metric_key_for_folder_item_in_current_mode(state, item, model_id)

        if self._selected_analysis_mode() in {INTRA_MODEL_CONFIDENCE_MODE, MODEL_OUTPUT_CONFIDENCE_MODE}:
            state.confidence_model_id = model_id
            state.metric_scope = model_id

        scope_blocker = QSignalBlocker(self.metric_scope_combo)
        scope_index = self.metric_scope_combo.findData(model_id)
        if scope_index >= 0:
            self.metric_scope_combo.setCurrentIndex(scope_index)
        del scope_blocker

        self._sync_metric_controls(
            build_result,
            preferred_metric_key=preferred_metric_key,
            preferred_scope_key=model_id,
            context_state=state,
        )
        state.confidence_model_id = self._selected_confidence_model_id(build_result)
        state.metric_scope = str(state.confidence_model_id or "")
        metric_key = str(
            self.metric_combo.currentData()
            or preferred_metric_key
            or self._default_metric_key_for_state(state, build_result)
        )
        state.metric_key = metric_key
        self.metric_combo.setToolTip(self._metric_hint_fallback(metric_key, build_result))
        self._apply_metric_to_state(state, metric_key)
        self._sync_action_buttons()
        self._set_details_preferred_model_id(state.metric_scope or state.confidence_model_id or model_id)

    def _effective_model_specs_for_build(self) -> tuple[ModelSpec, ...]:
        return self._checked_model_specs()

    def _selected_confidence_uncertainty_profile(self) -> str:
        return str(self.confidence_uncertainty_profile_combo.currentData() or DEFAULT_CONFIDENCE_UNCERTAINTY_PROFILE)

    def _selected_single_result_sensitivity(self) -> str:
        return str(self.single_result_sensitivity_combo.currentData() or DEFAULT_SINGLE_RESULT_SENSITIVITY)

    def _on_single_result_sensitivity_changed(self, *_args) -> None:
        state = self._current_tab_state()
        if state is not None:
            state.single_result_sensitivity = self._selected_single_result_sensitivity()
            self._sync_current_analysis_context(state, auto_recompute=True)
        self._sync_action_buttons()

    def _confidence_uncertainty_delta_for_profile(self, profile_key: str | None) -> float:
        profile = str(profile_key or DEFAULT_CONFIDENCE_UNCERTAINTY_PROFILE)
        value = CONFIDENCE_UNCERTAINTY_PROFILE_VALUES.get(profile, DEFAULT_CONFIDENCE_UNCERTAINTY_DELTA)
        return float(value)

    def _selected_confidence_uncertainty_delta(self) -> float:
        return self._confidence_uncertainty_delta_for_profile(self._selected_confidence_uncertainty_profile())

    def _confidence_uncertainty_profile_for_value(self, value: float | None) -> str:
        if value is None or not isfinite(float(value)):
            return DEFAULT_CONFIDENCE_UNCERTAINTY_PROFILE
        numeric = float(value)
        best_key = DEFAULT_CONFIDENCE_UNCERTAINTY_PROFILE
        best_distance = float("inf")
        for key, candidate in CONFIDENCE_UNCERTAINTY_PROFILE_VALUES.items():
            distance = abs(float(candidate) - numeric)
            if distance < best_distance:
                best_key = str(key)
                best_distance = float(distance)
        return best_key

    def _selected_polygon_compare_profile(self) -> str:
        return str(self.polygon_compare_profile_combo.currentData() or DEFAULT_POLYGON_COMPARE_PROFILE)

    def _polygon_compare_values_for_profile(self, profile_key: str | None) -> tuple[float, int] | None:
        profile = str(profile_key or DEFAULT_POLYGON_COMPARE_PROFILE)
        values = POLYGON_COMPARE_PROFILE_VALUES.get(profile)
        if values is None:
            return None
        mask_threshold, boundary_radius = values
        return float(mask_threshold), int(boundary_radius)

    def _polygon_compare_profile_for_values(self, mask_threshold: float | None, boundary_radius: int | None) -> str:
        if mask_threshold is None or boundary_radius is None or not isfinite(float(mask_threshold)):
            return DEFAULT_POLYGON_COMPARE_PROFILE
        numeric_threshold = float(mask_threshold)
        numeric_radius = int(boundary_radius)
        best_key = DEFAULT_POLYGON_COMPARE_PROFILE
        best_distance = float("inf")
        for key, (candidate_threshold, candidate_radius) in POLYGON_COMPARE_PROFILE_VALUES.items():
            distance = abs(float(candidate_threshold) - numeric_threshold) + abs(int(candidate_radius) - numeric_radius)
            if distance < best_distance:
                best_key = str(key)
                best_distance = float(distance)
        return best_key

    def _selected_polygon_compare_values(self) -> tuple[float, int]:
        values = self._polygon_compare_values_for_profile(self._selected_polygon_compare_profile())
        if values is None:
            values = self._polygon_compare_values_for_profile(DEFAULT_POLYGON_COMPARE_PROFILE)
        if values is None:
            return float(DEFAULT_MASK_THRESHOLD), int(DEFAULT_BOUNDARY_RADIUS)
        return values

    @staticmethod
    def _set_row_enabled(row: object | None, enabled: bool) -> None:
        if row is not None and hasattr(row, "setEnabled"):
            row.setEnabled(bool(enabled))

    def _apply_polygon_compare_profile(self, profile_key: str | None) -> None:
        profile = str(profile_key or DEFAULT_POLYGON_COMPARE_PROFILE)
        values = self._polygon_compare_values_for_profile(profile)
        if values is None:
            values = self._polygon_compare_values_for_profile(DEFAULT_POLYGON_COMPARE_PROFILE)
        if values is None:
            return
        mask_threshold, boundary_radius = values
        blockers = [
            QSignalBlocker(self.polygon_compare_profile_combo),
        ]
        _ = blockers
        self.mask_threshold_spin.setValue(float(mask_threshold))
        self.boundary_radius_spin.setValue(int(boundary_radius))
        profile_index = self.polygon_compare_profile_combo.findData(profile)
        if profile_index < 0:
            profile_index = self.polygon_compare_profile_combo.findData(DEFAULT_POLYGON_COMPARE_PROFILE)
        self.polygon_compare_profile_combo.setCurrentIndex(profile_index if profile_index >= 0 else 0)

    @staticmethod
    def _folder_layer_label(folder_path: Path, *, with_parent: bool) -> str:
        """Default layer name: the folder name, with its parent when names repeat (P1/result)."""

        folder_path = Path(folder_path)
        leaf = folder_path.name or str(folder_path)
        parent = folder_path.parent.name if folder_path.parent != folder_path else ""
        return f"{parent}/{leaf}" if with_parent and parent else leaf

    def _default_folder_label(self, folder_path: Path) -> str:
        leaf = Path(folder_path).name.casefold()
        repeated = any(
            Path(str(self.folder_list.item(row).data(Qt.ItemDataRole.UserRole) or "")).name.casefold() == leaf
            and str(self.folder_list.item(row).data(Qt.ItemDataRole.UserRole) or "") != str(folder_path)
            for row in range(self.folder_list.count())
        )
        return self._folder_layer_label(folder_path, with_parent=repeated)

    def _disambiguate_default_folder_labels(self) -> None:
        """Layers still named after a folder name that repeats get the parent folder in the name."""

        for row in range(self.folder_list.count()):
            item = self.folder_list.item(row)
            folder_path = Path(str(item.data(Qt.ItemDataRole.UserRole) or ""))
            if str(item.data(FOLDER_LABEL_ROLE) or "") == self._folder_layer_label(folder_path, with_parent=False):
                item.setData(FOLDER_LABEL_ROLE, self._default_folder_label(folder_path))

    def _append_folder_item(self, folder_path: Path, *, checked: bool) -> QListWidgetItem:
        folder_path = Path(folder_path)
        folder_path_text = str(folder_path)
        item_count = self.folder_list.count()
        for row in range(item_count):
            existing_item = self.folder_list.item(row)
            if str(existing_item.data(Qt.ItemDataRole.UserRole) or "") == folder_path_text:
                existing_item.setData(FOLDER_CHECKED_ROLE, bool(checked))
                if not existing_item.data(FOLDER_LABEL_ROLE):
                    existing_item.setData(FOLDER_LABEL_ROLE, self._default_folder_label(folder_path))
                return existing_item
        item = QListWidgetItem()
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)
        item.setData(Qt.ItemDataRole.UserRole, folder_path_text)
        item.setData(FOLDER_CHECKED_ROLE, bool(checked))
        item.setData(FOLDER_LABEL_ROLE, self._default_folder_label(folder_path))
        item.setData(FOLDER_CONFIDENCE_ROLE, "")
        item.setData(FOLDER_CONFIDENCE_EXPANDED_ROLE, False)
        item.setData(FOLDER_ORIGINAL_ROLE, "")
        item.setData(FOLDER_FRAMES_PER_ROW_ROLE, 0)
        item.setData(FOLDER_CELL_CLASS_ROLE, "")
        item.setData(FOLDER_MARKUP_ROLE, "")
        item.setData(FOLDER_MANUAL_CELLS_ROLE, [])
        item.setToolTip(folder_path_text)
        self.folder_list.addItem(item)
        self._disambiguate_default_folder_labels()
        return item

    @staticmethod
    def _folder_has_supported_images(folder_path: Path) -> bool:
        if not folder_path.exists() or not folder_path.is_dir():
            return False
        try:
            for image_path in folder_path.glob("*"):
                if image_path.is_file() and image_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSION_SET:
                    return True
        except OSError as error:
            _LOGGER.warning("Could not inspect image folder %s: %s", folder_path, error)
            return False
        return False

    def _refresh_folder_rows(self) -> None:
        item_count = self.folder_list.count()
        if hasattr(self, "folders_empty_hint"):
            # «Add a folder» only while there is none.
            self.folders_empty_hint.setVisible(item_count == 0)
        self.folder_list.setUpdatesEnabled(False)
        try:
            for row in range(item_count):
                item = self.folder_list.item(row)
                path_text = str(item.data(Qt.ItemDataRole.UserRole))
                display_text = str(item.data(FOLDER_LABEL_ROLE) or self._default_folder_label(Path(path_text)))
                confidence_path_text = str(item.data(FOLDER_CONFIDENCE_ROLE) or "")
                confidence_expanded = bool(item.data(FOLDER_CONFIDENCE_EXPANDED_ROLE))
                confidence_display_text = self._compact_path_text(confidence_path_text)
                original_path_text = str(item.data(FOLDER_ORIGINAL_ROLE) or "")
                markup_path_text = str(item.data(FOLDER_MARKUP_ROLE) or "")
                row_widget = FolderRowWidget(
                    self.folder_list,
                    path_text=path_text,
                    display_text=display_text,
                    checked=bool(item.data(FOLDER_CHECKED_ROLE)),
                    confidence_display_text=confidence_display_text,
                    confidence_path_text=confidence_path_text,
                    confidence_expanded=confidence_expanded,
                    on_checked_changed=lambda checked, item=item: self._set_folder_item_checked(item, checked),
                    on_label_changed=lambda text, item=item: self._set_folder_item_label(item, text),
                    on_confidence_folder=lambda _checked=False, item=item: self._set_folder_item_confidence_folder(
                        item
                    ),
                    on_clear_confidence_folder=lambda _checked=False, item=item: (
                        self._clear_folder_item_confidence_folder(item)
                    ),
                    on_confidence_toggle=lambda expanded, item=item: self._set_folder_item_confidence_expanded(
                        item, expanded
                    ),
                    on_remove=lambda _checked=False, item=item: self._remove_folder_item(item),
                    checkbox_tooltip="Use model in analytics",
                    name_tooltip=self._t("folders.layer_name_tooltip", path=path_text),
                    name_placeholder=self._t("folders.layer_name_placeholder"),
                    confidence_placeholder=self._t("folders.confidence_not_set"),
                    confidence_tooltip=confidence_path_text,
                    confidence_select_tooltip=self._t("folders.select_confidence"),
                    confidence_clear_tooltip=self._t("folders.clear_confidence"),
                    confidence_expand_tooltip=self._t("folders.show_confidence"),
                    confidence_collapse_tooltip=self._t("folders.hide_confidence"),
                    remove_tooltip=self._t("folders.remove_layer"),
                    grip_tooltip=self._t("folders.drag_hint"),
                    confidence_label=self._t("folders.confidence_label"),
                    original_label=self._t("folders.original_label"),
                    original_display_text=self._compact_path_text(original_path_text),
                    original_path_text=original_path_text,
                    on_original_folder=lambda _checked=False, item=item: self._set_folder_item_original_folder(item),
                    on_clear_original_folder=lambda _checked=False, item=item: (
                        self._clear_folder_item_original_folder(item)
                    ),
                    original_placeholder=self._t("folders.original_not_set"),
                    original_select_tooltip=self._t("folders.select_original"),
                    original_clear_tooltip=self._t("folders.clear_original"),
                    markup_label=self._t("folders.markup_label"),
                    markup_display_text=self._compact_path_text(markup_path_text),
                    markup_path_text=markup_path_text,
                    on_markup_folder=lambda _checked=False, item=item: self._set_folder_item_markup_folder(item),
                    on_clear_markup_folder=lambda _checked=False, item=item: self._clear_folder_item_markup_folder(item),
                    markup_placeholder=self._t("folders.markup_not_set"),
                    markup_tooltip=self._t("folders.markup_tooltip", path=markup_path_text),
                    markup_select_tooltip=self._t("folders.select_markup"),
                    markup_clear_tooltip=self._t("folders.clear_markup"),
                    frames_per_row=int(item.data(FOLDER_FRAMES_PER_ROW_ROLE) or 0),
                    on_frames_per_row_changed=lambda value, item=item: self._set_folder_item_frames_per_row(
                        item, value
                    ),
                    frames_per_row_label=self._t("folders.frames_per_row"),
                    frames_per_row_common_text=self._t("folders.frames_per_row_common"),
                    frames_per_row_tooltip=self._t("folders.frames_per_row_tooltip"),
                    frames_per_row_maximum=int(FRAMES_PER_ROW_RANGE[1]),
                    on_activated=lambda item=item: self._select_folder_item(item),
                    cell_class=str(item.data(FOLDER_CELL_CLASS_ROLE) or ""),
                    on_cell_class_changed=lambda value, item=item: self._set_folder_item_cell_class(item, value),
                    cell_class_label=self._t("folders.cell_class"),
                    cell_class_options=(
                        ("", self._t("folders.cell_class.none")),
                        ("ones", self._t("folders.cell_class.ones")),
                        ("zeros", self._t("folders.cell_class.zeros")),
                    ),
                    cell_class_tooltip=self._t("folders.cell_class_tooltip"),
                    cell_class_badge_tooltips={
                        value: self._t("folders.cell_class_badge_tooltip", name=self._t(f"folders.cell_class.{value}"))
                        for value in ("ones", "zeros")
                    },
                    cell_bank_label=self._t("folders.cell_bank"),
                    cell_bank_button_text=self._t("folders.open_cell_bank"),
                    cell_bank_tooltip=self._t("folders.open_cell_bank_tooltip"),
                    on_open_cell_bank=lambda _checked=False, item=item: self._open_cell_bank(
                        self._model_id_for_folder_item(item)
                    ),
                )
                row_widget.setMinimumHeight(FOLDER_ROW_MIN_HEIGHT)
                row_widget.set_selected(item is self.folder_list.currentItem())
                item.setSizeHint(row_widget.sizeHint())
                self.folder_list.setItemWidget(item, row_widget)
        finally:
            self.folder_list.setUpdatesEnabled(True)
        self._fit_folder_list_height()

    def _fit_folder_list_height(self) -> None:
        """The layer list is as tall as its rows: the side panel scrolls, not a small window inside it.

        A row with open settings is taller than the list used to be, and its lower fields could not be
        reached by any scrolling.
        """

        folder_list = self.folder_list
        spacing = folder_list.spacing()
        content = sum(
            folder_list.item(row).sizeHint().height() + 2 * spacing for row in range(folder_list.count())
        )
        folder_list.setMinimumHeight(content + 2 * folder_list.frameWidth() if content else 0)

    def _select_folder_item(self, item: QListWidgetItem) -> None:
        if item is not self.folder_list.currentItem():
            self.folder_list.setCurrentItem(item)

    def _sync_folder_row_selection(self) -> None:
        current = self.folder_list.currentItem()
        for row in range(self.folder_list.count()):
            item = self.folder_list.item(row)
            widget = self.folder_list.itemWidget(item)
            if isinstance(widget, FolderRowWidget):
                widget.set_selected(item is current)

    def _set_folder_item_checked(self, item: QListWidgetItem, checked: bool) -> None:
        self._folder_check_guard = True
        item.setData(FOLDER_CHECKED_ROLE, bool(checked))
        self._folder_check_guard = False
        self._refresh_folder_rows()
        self._refresh_pair_matrix()
        self._sync_grid_inspection_matrix_selector(self._current_tab_state())
        self._sync_action_buttons()

    def _set_folder_item_label(self, item: QListWidgetItem, text: str) -> None:
        folder_path = Path(item.data(Qt.ItemDataRole.UserRole))
        label = text or self._default_folder_label(folder_path)
        # Focus leaving the name field without a change must not rebuild the rows under the mouse.
        if text and label == str(item.data(FOLDER_LABEL_ROLE) or ""):
            return
        item.setData(FOLDER_LABEL_ROLE, label)
        self._refresh_folder_rows()
        self._refresh_pair_matrix()
        self._sync_grid_inspection_matrix_selector(self._current_tab_state())

    def _set_folder_item_confidence_folder(self, item: QListWidgetItem) -> None:
        if self._worker_thread is not None:
            return
        folder = QFileDialog.getExistingDirectory(self._view, self._t("dialog.select_model_confidence_folder"))
        if not folder:
            return
        folder_path = Path(folder)
        if not self._folder_has_supported_images(folder_path):
            QMessageBox.warning(
                self._view,
                self._t("dialog.warning_title"),
                f"Confidence folder has no supported images: {folder_path}",
            )
            return
        item.setData(FOLDER_CONFIDENCE_ROLE, str(folder_path))
        self._refresh_folder_rows()
        self._sync_action_buttons()

    def _clear_folder_item_confidence_folder(self, item: QListWidgetItem) -> None:
        item.setData(FOLDER_CONFIDENCE_ROLE, "")
        self._refresh_folder_rows()
        self._sync_action_buttons()

    def _set_folder_item_original_folder(self, item: QListWidgetItem) -> None:
        if self._worker_thread is not None:
            return
        folder = QFileDialog.getExistingDirectory(self._view, self._t("dialog.select_original_folder"))
        if not folder:
            return
        folder_path = Path(folder)
        if not self._folder_has_supported_images(folder_path):
            QMessageBox.warning(
                self._view,
                self._t("dialog.warning_title"),
                f"Source frames folder has no supported images: {folder_path}",
            )
            return
        item.setData(FOLDER_ORIGINAL_ROLE, str(folder_path))
        self._refresh_folder_rows()
        self._sync_action_buttons()

    def _clear_folder_item_original_folder(self, item: QListWidgetItem) -> None:
        item.setData(FOLDER_ORIGINAL_ROLE, "")
        self._refresh_folder_rows()
        self._sync_action_buttons()

    def _set_folder_item_markup_folder(self, item: QListWidgetItem) -> None:
        if self._worker_thread is not None:
            return
        folder = QFileDialog.getExistingDirectory(self._view, self._t("dialog.select_markup_folder"))
        if not folder:
            return
        folder_path = Path(folder)
        if not self._folder_has_supported_images(folder_path):
            QMessageBox.warning(
                self._view,
                self._t("dialog.warning_title"),
                self._t("folders.markup_empty", path=str(folder_path)),
            )
            return
        self._set_folder_item_markup(item, str(folder_path))

    def _clear_folder_item_markup_folder(self, item: QListWidgetItem) -> None:
        self._set_folder_item_markup(item, "")

    def _set_folder_item_markup(self, item: QListWidgetItem, folder: str) -> None:
        """Another bank of normal cells for the layer: its stored bank goes, the result is stale."""

        if folder == str(item.data(FOLDER_MARKUP_ROLE) or ""):
            return
        item.setData(FOLDER_MARKUP_ROLE, folder)
        state = self._current_tab_state()
        profiles = getattr(state, "grid_inspection_run_profiles", None) if state is not None else None
        if isinstance(profiles, dict):
            profiles.pop(self._model_id_for_folder_item(item), None)
        self._refresh_folder_rows()
        self._sync_action_buttons()
        self._persist_state()

    def _folder_markup_paths(self, model_id: str) -> tuple[str, ...]:
        """The layer's operator masks, file by file; empty when the layer has no markup folder."""

        item = self._folder_item_for_model_id(model_id)
        folder = str(item.data(FOLDER_MARKUP_ROLE) or "") if item is not None else ""
        if not folder:
            return ()
        try:
            return tuple(
                sorted(
                    str(path)
                    for path in Path(folder).iterdir()
                    if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSION_SET
                )
            )
        except OSError as error:
            _LOGGER.warning("Could not read markup folder %s: %s", folder, error)
            return ()

    # --- Bank of normal cells window -----------------------------------------------------------

    def _open_cell_bank(self, model_id: str, query=None) -> None:
        """Window with the layer's bank of normal cells; built in a thread when the run has none yet."""

        from ..core.cell_error_analysis import CellErrorConfig
        from ..ui.cell_bank_dialog import CellBankDialog

        model_id = str(model_id or "")
        if not model_id:
            return
        dialogs = getattr(self, "_cell_bank_dialogs", None)
        if dialogs is None:
            dialogs = self._cell_bank_dialogs = {}
        dialog = dialogs.get(model_id)
        if dialog is not None and dialog.isVisible():
            dialog.set_query(query)
            dialog.raise_()
            dialog.activateWindow()
            return
        item = self._folder_item_for_model_id(model_id)
        name = str(item.data(FOLDER_LABEL_ROLE) or model_id) if item is not None else model_id
        geometry = int(self._grid_tuning_values().get("geometry_sensitivity", 40))
        dialog = CellBankDialog(
            self._t,
            layer_name=name,
            geometry_sensitivity=geometry,
            shape_limit=CellErrorConfig(geometry_sensitivity=geometry).effective_shape_limit(),
            parent=None,
        )
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dialog.destroyed.connect(lambda _obj=None, key=model_id: dialogs.pop(key, None))
        dialog.addRequested.connect(
            lambda shown, size_normal, flagged, key=model_id: self._add_manual_cell(key, shown, size_normal, flagged)
        )
        bank_edits = self._bank_controller
        dialog.removeExamplesRequested.connect(lambda entries, key=model_id: bank_edits.remove_examples(key, entries))
        dialog.undoRequested.connect(lambda key=model_id: bank_edits.undo(key))
        dialog.saveFileRequested.connect(lambda key=model_id: bank_edits.save_file(key))
        dialog.attachFileRequested.connect(lambda key=model_id: bank_edits.attach_file(key))
        dialog.detachFileRequested.connect(lambda key=model_id: bank_edits.detach_file(key))
        dialogs[model_id] = dialog
        dialog.set_manual_cells(self._folder_manual_cells(model_id))
        dialog.set_query(query)
        self._fill_cell_bank_dialog(dialog, model_id)
        dialog.show()

    def _fill_cell_bank_dialog(self, dialog, model_id: str) -> None:
        """The layer's stored bank in the bank window; built in a thread when the run has none yet."""

        from ..core.grid_anomaly import resolve_reference_profile

        state = self._current_tab_state()
        profiles = getattr(state, "grid_inspection_run_profiles", None) if state is not None else None
        profile = profiles.get(model_id) if isinstance(profiles, dict) else None
        dialog.set_file_state(
            *self._bank_controller.file_info(model_id),
            self._bank_controller.can_undo(model_id),
            unavailable=self._bank_controller.is_file_unavailable(model_id),
        )
        if profile is not None:
            dialog.set_profile(profile)
            return
        records = tuple(getattr(getattr(state, "build_result", None), "records", ()) or ()) if state is not None else ()
        request = (
            self._estimate_run_cell_reference_profile_for_state(state, None, model_id=model_id, records=records)
            if state is not None and records
            else None
        )
        if request is None:
            dialog.set_profile(None)
            return

        def keep(built, key=model_id, store=profiles) -> None:
            # The same bank the run would build: the frame window and the next look reuse it.
            if isinstance(store, dict):
                store.setdefault(key, built)

        dialog.build(lambda request=request: resolve_reference_profile(request), on_built=keep)

    def _open_cell_bank_from_details(self, details) -> None:
        """Bank of the layer shown in a frame window; the selected defect's cell is put next to it."""

        state = self._current_tab_state()
        model_id = self._matrix_layer_model_id(state) if state is not None else ""
        if not model_id:
            model_id = str(self._grid_inspection_model_id_for_state(state) or "") if state is not None else ""
        record = getattr(details, "_record", None)
        query = None
        bbox = details.selected_grid_defect_bbox() if hasattr(details, "selected_grid_defect_bbox") else None
        if record is not None and bbox is not None and model_id:
            path = self._grid_inspection_layer_source_path_for_record(record, model_id, "binary")
            query = self._cell_bank_query(path, bbox)
            if query is None:
                QMessageBox.information(self._view, self._t("dialog.info_title"), self._t("cell_bank.query_none"))
        self._open_cell_bank(model_id, query)

    @staticmethod
    def _cell_bank_query(path: str, bbox: tuple[int, int, int, int]):
        from ..core.cell_components import extract_components
        from ..core.grid_anomaly import _load_cv2_grayscale_image
        from ..core.normal_bank import cell_at, exemplar_view, shape_descriptor
        from ..ui.cell_bank_dialog import CellQuery

        if not path or not Path(path).is_file():
            return None
        image = _load_cv2_grayscale_image(Path(path))
        if image is None:
            return None
        components = extract_components(image)
        item = cell_at(components, bbox)
        if item is None:
            return None
        frame = Path(path).name
        return CellQuery(
            frame=frame,
            view=exemplar_view(item, components.labels, frame),
            descriptor=shape_descriptor(item, components.labels),
        )

    def _grid_markup_signature(self) -> tuple[tuple, ...]:
        """What every layer's bank is made of besides the run: markup folder and hand-added cells, and
        (only for a layer that has them) the examples taken out and the connected bank file."""

        items = [self.folder_list.item(row) for row in range(self.folder_list.count())]
        return tuple(
            (
                self._model_id_for_folder_item(item),
                str(item.data(FOLDER_MARKUP_ROLE) or ""),
                tuple(str(cell.get("id") or "") for cell in (item.data(FOLDER_MANUAL_CELLS_ROLE) or [])),
                *self._bank_controller.layer_signature_part(item, self._model_id_for_folder_item(item)),
            )
            for item in items
        )

    def _folder_manual_cells(self, model_id: str) -> tuple:
        from ..core.normal_bank import ManualCell

        item = self._folder_item_for_model_id(model_id)
        payloads = list(item.data(FOLDER_MANUAL_CELLS_ROLE) or []) if item is not None else []
        cells = (ManualCell.from_payload(payload) for payload in payloads)
        return tuple(cell for cell in cells if cell is not None)

    def _add_manual_cell(self, model_id: str, query, size_normal: bool, flagged: str) -> None:
        """The operator says this cell is normal: it joins the layer's bank and stays with the layer."""

        import uuid
        from datetime import date

        from ..core.normal_bank import ManualCell

        item = self._folder_item_for_model_id(model_id)
        if item is None or query is None:
            return
        cell = ManualCell(
            cell_id=uuid.uuid4().hex[:12],
            view=query.view,
            descriptor=query.descriptor,
            size_normal=bool(size_normal),
            flagged=str(flagged or ""),
            added=date.today().isoformat(),
        )
        self._bank_controller.remember(model_id, "add")
        item.setData(FOLDER_MANUAL_CELLS_ROLE, [*list(item.data(FOLDER_MANUAL_CELLS_ROLE) or []), cell.to_payload()])
        self._on_manual_cells_changed(model_id)

    def _remove_manual_cell(self, model_id: str, cell_id: str) -> None:
        item = self._folder_item_for_model_id(model_id)
        if item is None:
            return
        cells = [cell for cell in list(item.data(FOLDER_MANUAL_CELLS_ROLE) or []) if str(cell.get("id")) != str(cell_id)]
        self._bank_controller.remember(model_id, "remove")
        item.setData(FOLDER_MANUAL_CELLS_ROLE, cells)
        self._on_manual_cells_changed(model_id)

    def _on_manual_cells_changed(self, model_id: str, *, rebuild_dialog: bool = False) -> None:
        """New hand-added cells (or other edits of the layer's bank: examples taken out, a bank file):
        the stored bank, the bank window and open frame windows follow at once; the matrix waits for
        «Recompute» (the button turns yellow) or for the quick recalculation of an addition."""

        cells = self._folder_manual_cells(model_id)
        state = self._current_tab_state()
        profiles = getattr(state, "grid_inspection_run_profiles", None) if state is not None else None
        profile = profiles.get(model_id) if isinstance(profiles, dict) else None
        if profile is not None:
            profile = self._bank_controller.refresh_profile(model_id)
        dialog = (getattr(self, "_cell_bank_dialogs", None) or {}).get(model_id)
        if dialog is not None:
            dialog.set_manual_cells(cells)
            dialog.set_file_state(
                *self._bank_controller.file_info(model_id),
                self._bank_controller.can_undo(model_id),
                unavailable=self._bank_controller.is_file_unavailable(model_id),
            )
            if profile is not None:
                dialog.set_profile(profile)
            elif rebuild_dialog:
                self._fill_cell_bank_dialog(dialog, model_id)
        if state is not None and self._current_app_mode() == "grid_inspection" and profile is not None:
            shown = self._matrix_layer_model_id(state) or str(self._grid_inspection_model_id_for_state(state) or "")
            if shown == model_id:
                for details in list(getattr(self, "_details_dialogs", ()) or ()):
                    record = getattr(details, "_record", None)
                    if record is not None:
                        self._start_grid_details_analyze(details, record, state)
        self._sync_action_buttons()
        self._persist_state()

    def _on_cell_bank_context(self, details, point: tuple[int, int], action: str) -> None:
        """Right click in a frame window: compare the cell under the mouse with the bank, or add it."""

        state = self._current_tab_state()
        if state is None:
            return
        model_id = self._matrix_layer_model_id(state) or str(self._grid_inspection_model_id_for_state(state) or "")
        record = getattr(details, "_record", None)
        if not model_id or record is None:
            return
        path = self._grid_inspection_layer_source_path_for_record(record, model_id, "binary")
        query = self._cell_bank_query(path, (int(point[0]), int(point[1]), 1, 1))
        if query is None:
            QMessageBox.information(self._view, self._t("dialog.info_title"), self._t("cell_bank.query_none"))
            return
        if action in ("add", "add_size"):
            from ..core.cell_error_analysis import CellErrorConfig, bank_verdict

            profile = self._grid_details_run_profile(state, model_id, record)
            bank = getattr(profile, "normal_bank", None)
            if bank is None or not bank.ready:
                QMessageBox.information(self._view, self._t("dialog.info_title"), self._t("cell_bank.add_no_bank"))
                return
            geometry = int(self._grid_tuning_values().get("geometry_sensitivity", 40))
            verdict = bank_verdict(
                bank, query.view.width, query.view.height, query.descriptor, CellErrorConfig(geometry_sensitivity=geometry)
            )
            self._add_manual_cell(model_id, query, action == "add_size", verdict)
        self._open_cell_bank(model_id, query)

    def _set_folder_item_frames_per_row(self, item: QListWidgetItem, value: int) -> None:
        """Matrix width of one layer; the shown matrix follows when it is this layer."""

        item.setData(FOLDER_FRAMES_PER_ROW_ROLE, max(0, int(value)))
        state = self._current_tab_state()
        if state is not None and self._matrix_layer_model_id(state) == self._model_id_for_folder_item(item):
            self._refresh_matrix_layer_layout(state)

    def _set_folder_item_cell_class(self, item: QListWidgetItem, value: str) -> None:
        """Which cells the layer's network paints; a ones and a zeros layer make a conflict pair."""

        normalized = str(value or "") if str(value or "") in {"ones", "zeros"} else ""
        if normalized == str(item.data(FOLDER_CELL_CLASS_ROLE) or ""):
            return
        item.setData(FOLDER_CELL_CLASS_ROLE, normalized)
        widget = self.folder_list.itemWidget(item)
        if isinstance(widget, FolderRowWidget):
            widget.set_cell_class(normalized)
        self._refresh_pair_matrix()
        state = self._current_tab_state()
        self._sync_grid_inspection_matrix_selector(state)
        if state is not None:
            # A shown pair that is no longer a pair falls back to a layer.
            self._refresh_matrix_layer_layout(state)
            if getattr(state, "grid_inspection_payloads_by_model", None):
                self._apply_grid_inspection_active_layer_view(state, streaming=False)
        self._persist_state()

    def _set_folder_item_confidence_expanded(self, item: QListWidgetItem, expanded: bool) -> None:
        item.setData(FOLDER_CONFIDENCE_EXPANDED_ROLE, bool(expanded))
        self._refresh_folder_rows()

    def _remove_folder_item(self, item: QListWidgetItem) -> None:
        row = self.folder_list.row(item)
        if row < 0:
            return
        self.folder_list.takeItem(row)
        self._refresh_folder_rows()
        self._refresh_pair_matrix()
        self._sync_action_buttons()

    def _on_folder_rows_moved(self, *_args) -> None:
        """A layer was dragged: rebuild the rows (dragging drops their widgets) once the drop is done."""

        def refresh() -> None:
            self._refresh_folder_rows()
            self._refresh_pair_matrix()
            self._sync_grid_inspection_matrix_selector(self._current_tab_state())
            self._sync_action_buttons()

        self._later(0, refresh)

    def _focused_folder_item(self) -> QListWidgetItem | None:
        focus = QApplication.focusWidget()
        for row in range(self.folder_list.count()):
            item = self.folder_list.item(row)
            widget = self.folder_list.itemWidget(item)
            if widget is not None and focus is not None and (widget is focus or widget.isAncestorOf(focus)):
                return item
        return self.folder_list.currentItem()

    def _move_focused_folder_item(self, delta: int) -> None:
        item = self._focused_folder_item()
        if item is None:
            return
        self._move_folder_item(item, delta)
        # The rows were rebuilt: keep the keyboard on the list, the moved row is the current one.
        self.folder_list.setFocus()

    def _move_folder_item(self, item: QListWidgetItem, delta: int) -> None:
        row = self.folder_list.row(item)
        target_row = row + int(delta)
        if row < 0 or target_row < 0 or target_row >= self.folder_list.count():
            return
        moved_item = self.folder_list.takeItem(row)
        self.folder_list.insertItem(target_row, moved_item)
        self.folder_list.setCurrentRow(target_row)
        self._refresh_folder_rows()
        self._refresh_pair_matrix()
        self._sync_grid_inspection_matrix_selector(self._current_tab_state())

    def _build_layout_config(self) -> MatrixLayoutConfig:
        return MatrixLayoutConfig(
            mode="indexed_grid",
            total_frames=int(DEFAULT_TOTAL_FRAMES),
            frames_per_row=int(self.frames_per_row_spin.value()),
            rows=int(DEFAULT_MATRIX_ROWS),
            columns=int(DEFAULT_MATRIX_COLUMNS),
        )

    def _percentile_bin_bounds(self, bin_index: int) -> tuple[float, float]:
        normalized = max(0, min(int(bin_index), len(PERCENTILE_BAND_BOUNDS) - 1))
        low_bound, high_bound = PERCENTILE_BAND_BOUNDS[normalized]
        return float(low_bound), float(high_bound)

    def _records_in_percentile_bin(
        self, records: tuple[FrameRecord, ...] | list[FrameRecord], percentile_map: dict[str, float], bin_index: int
    ) -> tuple[FrameRecord, ...]:
        low_bound, high_bound = self._percentile_bin_bounds(bin_index)
        selected: list[FrameRecord] = []
        for record in records:
            if record.key not in percentile_map:
                continue
            percentile = float(percentile_map.get(record.key, 0.0))
            if bin_index >= len(PERCENTILE_BAND_BOUNDS) - 1:
                matches = low_bound <= percentile <= high_bound
            else:
                matches = low_bound <= percentile < high_bound
            if matches:
                selected.append(record)
        return tuple(selected)

    def _records_for_percentile_bin(
        self, state: ExtendMatrixTabState, metric_key: str, bin_index: int
    ) -> tuple[FrameRecord, ...]:
        available_keys = set(self._percentile_basis_keys_for_state(state, state.build_result))
        if str(metric_key) not in available_keys:
            return tuple()
        percentile_map = self._percentile_map_for_metric(state, str(metric_key))
        return self._records_in_percentile_bin(self._base_records_for_state(state), percentile_map, int(bin_index))

    @staticmethod
    def _selected_percentile_bin_for_metric(state: ExtendMatrixTabState, metric_key: str) -> int | None:
        if state.selected_percentile_metric_key == metric_key and state.selected_percentile_bin_index is not None:
            return int(state.selected_percentile_bin_index)
        if state.percentile_filter_metric_key == metric_key and state.percentile_filter_bin_index is not None:
            return int(state.percentile_filter_bin_index)
        return None

    @staticmethod
    def _safe_export_fragment(value: object, *, fallback: str) -> str:
        text = str(value or "").strip()
        text = re.sub(r"[^\w.\-]+", "_", text, flags=re.UNICODE).strip("._-")
        return text[:80] or str(fallback)

    @staticmethod
    def _percentile_filter_active(state: ExtendMatrixTabState) -> bool:
        return bool(state.percentile_filter_metric_key is not None and state.percentile_filter_bin_index is not None)

    def _percentile_filter_uses_full_matrix(self, state: ExtendMatrixTabState) -> bool:
        return bool(getattr(state, "percentile_filter_full_matrix", True))

    @staticmethod
    def _correlation_filter_active(state: ExtendMatrixTabState) -> bool:
        return str(getattr(state, "correlation_filter_band", "") or "") in {"bad", "good"}

    @staticmethod
    def _selected_correlation_band_for_state(state: ExtendMatrixTabState) -> str | None:
        selected = str(getattr(state, "selected_correlation_band", "") or "")
        if selected in {"bad", "good"}:
            return selected
        active = str(getattr(state, "correlation_filter_band", "") or "")
        return active if active in {"bad", "good"} else None

    def _max_correlation_limit_for_state(self, state: ExtendMatrixTabState) -> int:
        try:
            frame_count = int(self._percentile_base_record_count(state))
        except (AttributeError, TypeError, ValueError) as error:
            _LOGGER.debug("Could not derive percentile record count; using build records: %s", error)
            frame_count = int(len(getattr(state.build_result, "records", ()) or ()))
        return max(1, frame_count // 2)

    def _correlation_limit_for_state(self, state: ExtendMatrixTabState) -> int:
        max_limit = self._max_correlation_limit_for_state(state)
        spinbox = getattr(state, "correlation_limit_spin", None)
        if spinbox is not None:
            try:
                return max(1, min(max_limit, int(spinbox.value())))
            except (AttributeError, RuntimeError, TypeError, ValueError) as error:
                _LOGGER.debug("Could not read correlation limit widget; using persisted value: %s", error)
        try:
            return max(1, min(max_limit, int(getattr(state, "correlation_limit", 25))))
        except (TypeError, ValueError):
            return min(max_limit, 25)

    def _sync_correlation_limit_bounds(self, state: ExtendMatrixTabState) -> int:
        max_limit = self._max_correlation_limit_for_state(state)
        value = self._correlation_limit_for_state(state)
        spinbox = getattr(state, "correlation_limit_spin", None)
        if spinbox is not None and sip.isdeleted(spinbox):
            # A deferred histogram update can outlive the window that owned the field.
            state.correlation_limit_spin = None
            spinbox = None
        if spinbox is not None:
            blocker = QSignalBlocker(spinbox)
            spinbox.setRange(1, max_limit)
            spinbox.setValue(value)
            spinbox.setToolTip(self._t("hist.correlation_limit_hint", count=max_limit))
            del blocker
        state.correlation_limit = value
        return value

    def _percentile_highlight_keys_for_state(self, state: ExtendMatrixTabState) -> set[str]:
        if not self._percentile_filter_active(state) or not self._percentile_filter_uses_full_matrix(state):
            return set()
        percentile_map = self._percentile_map_for_metric(state, str(state.percentile_filter_metric_key))
        records = self._records_in_percentile_bin(
            self._base_records_for_state(state),
            percentile_map,
            int(state.percentile_filter_bin_index),
        )
        return {str(record.key) for record in records if str(record.key)}

    def _correlation_records_for_state(self, state: ExtendMatrixTabState, band: str) -> tuple[FrameRecord, ...]:
        if str(band) not in {"bad", "good"}:
            return tuple()
        limit = self._correlation_limit_for_state(state)
        return tuple(
            record for record, _count, _avg, _labels in self._repeated_percentile_entries(state, band=str(band))[:limit]
        )

    def _matrix_highlight_keys_for_state(self, state: ExtendMatrixTabState) -> set[str]:
        percentile_keys = self._percentile_highlight_keys_for_state(state)
        if self._correlation_filter_active(state) and self._percentile_filter_uses_full_matrix(state):
            return {
                str(record.key)
                for record in self._correlation_records_for_state(state, str(state.correlation_filter_band))
                if str(record.key)
            }
        return percentile_keys

    def _base_records_for_state(self, state: ExtendMatrixTabState) -> tuple[FrameRecord, ...]:
        cache_key = (
            str(getattr(state, "object_type", POLYGON_OBJECT_TYPE) or POLYGON_OBJECT_TYPE),
            id(state.build_result.records),
            self._grid_inspection_matrix_selection(state),
        )
        cached = state.base_records_cache.get(cache_key)
        if cached is not None:
            return tuple(cached)
        records: tuple[FrameRecord, ...] | list[FrameRecord] = state.build_result.records
        layer_keys = self._matrix_layer_record_keys(state)
        if layer_keys is not None:
            records = tuple(record for record in records if record.key in layer_keys)
        object_type = str(getattr(state, "object_type", POLYGON_OBJECT_TYPE) or POLYGON_OBJECT_TYPE)
        if object_type in {POLYGON_OBJECT_TYPE, POINT_OBJECT_TYPE}:
            records = tuple(
                record
                for record in records
                if record.summary is None
                or str(getattr(record.summary, "frame_type", POLYGON_OBJECT_TYPE)) == object_type
            )
        resolved = tuple(records)
        state.base_records_cache[cache_key] = resolved
        return resolved

    def _display_records_for_state(self, state: ExtendMatrixTabState) -> tuple[FrameRecord, ...]:
        records: tuple[FrameRecord, ...] | list[FrameRecord] = self._base_records_for_state(state)
        available_keys = set(self._percentile_basis_keys_for_state(state, state.build_result))
        if state.percentile_filter_metric_key not in available_keys:
            state.percentile_filter_metric_key = None
            state.percentile_filter_bin_index = None
        if state.selected_percentile_metric_key not in available_keys:
            state.selected_percentile_metric_key = None
            state.selected_percentile_bin_index = None
        if self._percentile_filter_active(state) and not self._percentile_filter_uses_full_matrix(state):
            percentile_map = self._percentile_map_for_metric(state, state.percentile_filter_metric_key)
            records = self._records_in_percentile_bin(records, percentile_map, state.percentile_filter_bin_index)
        if self._correlation_filter_active(state) and not self._percentile_filter_uses_full_matrix(state):
            allowed_keys = {
                record.key for record in self._correlation_records_for_state(state, str(state.correlation_filter_band))
            }
            records = tuple(record for record in records if record.key in allowed_keys)
        return tuple(records)

    def _capture_view_snapshot(self) -> dict[str, object]:
        confidence_model_id = self._selected_confidence_model_id(None)
        mask_threshold, boundary_radius = self._selected_polygon_compare_values()
        current_state = self._current_tab_state()
        return {
            "cell_size": int(DEFAULT_CELL_SIZE),
            "layout_config": self._build_layout_config(),
            "matrix_score_view_mode": str(self.matrix_score_view_combo.currentData() or DEFAULT_MATRIX_SCORE_VIEW_MODE),
            "gradient_name": str(self.matrix_gradient_combo.currentData() or DEFAULT_GRADIENT_NAME),
            "analysis_mode": self._selected_analysis_mode(),
            "comparison_target": self._selected_comparison_target().value,
            "object_type": self._selected_object_type(),
            "geometry_mode": str(self.geometry_mode_combo.currentData() or DEFAULT_GEOMETRY_MODE),
            "polygon_compare_profile": self._selected_polygon_compare_profile(),
            "mask_threshold": float(mask_threshold),
            "boundary_radius": int(boundary_radius),
            "confidence_uncertainty_profile": self._selected_confidence_uncertainty_profile(),
            "confidence_uncertainty_delta": self._selected_confidence_uncertainty_delta(),
            "single_result_sensitivity": self._selected_single_result_sensitivity(),
            "point_match_radius": float(self.point_match_radius_spin.value()),
            "point_confidence_radius": int(self.point_confidence_radius_spin.value()),
            "point_extraction_mode": str(
                self.point_extraction_mode_combo.currentData() or DEFAULT_POINT_EXTRACTION_MODE
            ),
            "polygon_confidence_summary": str(
                self.polygon_confidence_summary_combo.currentData() or DEFAULT_POLYGON_CONFIDENCE_SUMMARY
            ),
            "metric_key": str(self.metric_combo.currentData() or DEFAULT_MATRIX_METRIC_KEY),
            "metric_scope": str(confidence_model_id or ""),
            "confidence_model_id": confidence_model_id,
            "frame_type_filter": str(self.frame_type_filter_combo.currentData() or "all"),
            "excluded_record_keys": tuple(sorted(self._excluded_record_keys_for_state(current_state))),
        }

    def _set_ui_context_from_state(self, state: ExtendMatrixTabState) -> None:
        score_view_blocker = QSignalBlocker(self.matrix_score_view_combo)
        score_view_index = self.matrix_score_view_combo.findData(
            str(state.matrix_score_view_mode or DEFAULT_MATRIX_SCORE_VIEW_MODE)
        )
        self.matrix_score_view_combo.setCurrentIndex(score_view_index if score_view_index >= 0 else 0)
        del score_view_blocker

        gradient_blocker = QSignalBlocker(self.matrix_gradient_combo)
        gradient_index = self.matrix_gradient_combo.findData(str(state.gradient_name or DEFAULT_GRADIENT_NAME))
        self.matrix_gradient_combo.setCurrentIndex(gradient_index if gradient_index >= 0 else 0)
        del gradient_blocker

        layout_blocker = QSignalBlocker(self.layout_mode_combo)
        layout_index = self.layout_mode_combo.findData(str(state.layout_config.mode or DEFAULT_MATRIX_LAYOUT_MODE))
        self.layout_mode_combo.setCurrentIndex(layout_index if layout_index >= 0 else 0)
        del layout_blocker

        total_frames_blocker = QSignalBlocker(self.total_frames_spin)
        self.total_frames_spin.setValue(int(state.layout_config.total_frames))
        del total_frames_blocker

        frames_per_row_blocker = QSignalBlocker(self.frames_per_row_spin)
        self.frames_per_row_spin.setValue(int(state.layout_config.frames_per_row))
        del frames_per_row_blocker

        rows_blocker = QSignalBlocker(self.matrix_rows_spin)
        self.matrix_rows_spin.setValue(int(state.layout_config.rows))
        del rows_blocker

        columns_blocker = QSignalBlocker(self.matrix_columns_spin)
        self.matrix_columns_spin.setValue(int(state.layout_config.columns))
        del columns_blocker

        frame_type_filter_blocker = QSignalBlocker(self.frame_type_filter_combo)
        frame_type_filter_index = self.frame_type_filter_combo.findData(str(state.frame_type_filter or "all"))
        self.frame_type_filter_combo.setCurrentIndex(frame_type_filter_index if frame_type_filter_index >= 0 else 0)
        del frame_type_filter_blocker

        sensitivity_blocker = QSignalBlocker(self.single_result_sensitivity_combo)
        sensitivity_index = self.single_result_sensitivity_combo.findData(
            str(state.single_result_sensitivity or DEFAULT_SINGLE_RESULT_SENSITIVITY)
        )
        self.single_result_sensitivity_combo.setCurrentIndex(sensitivity_index if sensitivity_index >= 0 else 1)
        del sensitivity_blocker

        self._set_grid_inspection_config_controls(
            getattr(state, "grid_inspection_config_payload", {}) or self._grid_inspection_config_payload()
        )

    def _apply_global_analysis_context_to_state(
        self, state: ExtendMatrixTabState, *, update_frame_filter: bool = False
    ) -> bool:
        selected_analysis_mode = self._selected_analysis_mode()
        selected_object_type = self._selected_object_type()
        updated_options = self._analysis_options_from_controls(state, object_type=selected_object_type)
        context_changed = str(state.analysis_mode or "") != str(selected_analysis_mode) or str(
            state.object_type or ""
        ) != str(selected_object_type)
        options_changed = updated_options != state.build_result.options
        if context_changed or options_changed:
            state.build_result = replace(state.build_result, options=updated_options)
            self._invalidate_state_runtime_caches(state, clear_metric_results=True)
            state.last_analytics_request_signature = None
        else:
            state.build_result = replace(state.build_result, options=updated_options)

        state.analysis_mode = selected_analysis_mode
        state.object_type = selected_object_type
        if update_frame_filter:
            state.frame_type_filter = str(
                self.frame_type_filter_combo.currentData() or state.frame_type_filter or "all"
            )

        preferred_scope = str(
            self.metric_scope_combo.currentData() or state.confidence_model_id or state.metric_scope or ""
        )
        context = resolve_analysis_context(
            state.build_result,
            selected_analysis_mode,
            selected_object_type,
            confidence_model_id=preferred_scope,
        )
        state.confidence_model_id = str(context.confidence_model_id or "") or None
        state.metric_scope = str(state.confidence_model_id or "")
        return bool(context_changed or options_changed)

    def _apply_global_analysis_context_to_all_states(self) -> None:
        for state in tuple(self._tab_states.values()):
            self._apply_global_analysis_context_to_state(state)

    def _analysis_options_from_controls(self, state: ExtendMatrixTabState, *, object_type: str) -> BuildOptions:
        return replace(
            state.build_result.options,
            geometry_mode=geometry_mode_for_object_type(object_type),
            mask_threshold=float(self.mask_threshold_spin.value()),
            boundary_radius=int(self.boundary_radius_spin.value()),
            confidence_uncertainty_delta=self._selected_confidence_uncertainty_delta(),
            point_match_radius=float(self.point_match_radius_spin.value()),
            point_confidence_radius=int(self.point_confidence_radius_spin.value()),
            point_extraction_mode=str(self.point_extraction_mode_combo.currentData() or DEFAULT_POINT_EXTRACTION_MODE),
            polygon_confidence_summary=str(
                self.polygon_confidence_summary_combo.currentData() or DEFAULT_POLYGON_CONFIDENCE_SUMMARY
            ),
            comparison_pairs=self._selected_comparison_pairs(),
            comparison_target=self._selected_comparison_target(),
            single_result_sensitivity=self._selected_single_result_sensitivity(),
        )

    def _invalidate_state_runtime_caches(
        self, state: ExtendMatrixTabState, *, clear_metric_results: bool = False
    ) -> None:
        state.percentile_cache.clear()
        state.base_records_cache.clear()
        state.repeated_percentile_cache.clear()
        if clear_metric_results:
            state.metric_result_cache.clear()

    def _begin_worker_request(self, *, state: ExtendMatrixTabState | None) -> int:
        self._request_generation += 1
        self._active_request_generation = self._request_generation
        self._active_processing_keys = set()
        self._active_progress_current = 0
        self._active_progress_total = 0
        self._active_progress_key = ""
        if state is not None:
            state.processing_state_by_key.clear()
            state.matrix_view.set_processing_keys(set())
        return self._request_generation

    def _is_active_request_generation(self, generation: int | None) -> bool:
        return generation is None or generation == self._active_request_generation

    def _analytics_request_signature(
        self, state: ExtendMatrixTabState, metric_key: str | None = None
    ) -> tuple[object, ...]:
        return (
            "analytics",
            id(state.widget),
            str(state.analysis_mode),
            str(state.object_type),
            str(metric_key or state.metric_key or DEFAULT_MATRIX_METRIC_KEY),
            str(state.confidence_model_id or ""),
            tuple(sorted(self._excluded_record_keys_for_state(state))),
            state.build_result.options,
        )

    def _update_processing_visuals(self, state: ExtendMatrixTabState | None) -> None:
        if state is None:
            return
        state.matrix_view.set_processing_keys(set(self._active_processing_keys))
        if self._worker_kind == "grid_inspection" and hasattr(self, "grid_inspection_matrix_view"):
            for view in self._grid_inspection_views().values():
                view.set_processing_keys(set(self._active_processing_keys))

    def _progress_format_text(self, current: int, total: int, key: str) -> str:
        frame_label = Path(key).name if key else ""
        stage_label = ""
        if key and ":" in str(key) and not Path(key).suffix:
            stage_label = str(key).split(":", 1)[0]
        elif key and str(key).startswith(("index:", "match:", "analytics:", "Waiting")):
            stage_label = str(key).split(":", 1)[0] if ":" in str(key) else str(key)
        running_count = len(self._active_processing_keys)
        parts: list[str] = []
        if stage_label:
            parts.append(stage_label)
        if total > 0:
            parts.append(f"{current}/{total}")
            started = float(getattr(self, "_active_progress_started_at", 0.0) or 0.0)
            if started > 0 and current > 0:
                from time import monotonic

                elapsed = max(0.001, monotonic() - started)
                rate = current / elapsed
                remaining = max(0, total - current)
                eta_s = int(remaining / rate) if rate > 0 else 0
                if eta_s > 0:
                    parts.append(f"ETA {eta_s // 60:d}:{eta_s % 60:02d}")
        else:
            parts.append("Working...")
        if running_count > 0:
            parts.append(f"workers {running_count}")
        if frame_label and frame_label != stage_label:
            parts.append(frame_label)
        return " | ".join(parts)

    def _on_frame_state_changed(self, key: str, status: str, *, generation: int | None = None) -> None:
        if not self._is_active_request_generation(generation):
            return
        state = self._active_compute_state
        if state is None or not key:
            return
        normalized_key = str(key)
        normalized_status = str(status or "running").lower()
        state.processing_state_by_key[normalized_key] = normalized_status
        if normalized_status == "running":
            self._active_processing_keys.add(normalized_key)
        else:
            self._active_processing_keys.discard(normalized_key)
        self._schedule_processing_visuals(state)

    PROCESSING_VISUALS_INTERVAL_MS = 100

    def _schedule_processing_visuals(self, state: ExtendMatrixTabState) -> None:
        """The frames being worked on, shown at most ten times a second: workers report every frame
        twice (started, done), and each showing walked the matrix (seconds on big runs)."""

        if self._defer_live_ui():
            # Progress text still carries worker counts; matrix highlighting waits for finish.
            return
        self._processing_visuals_state = state
        timer = self.__dict__.get("_processing_visuals_timer")
        if timer is None:
            timer = self._processing_visuals_timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(self.PROCESSING_VISUALS_INTERVAL_MS)
            timer.timeout.connect(self._flush_processing_visuals)
        if not timer.isActive():
            timer.start()

    def _flush_processing_visuals(self) -> None:
        state = getattr(self, "_processing_visuals_state", None)
        self._processing_visuals_state = None
        # A run that ended meanwhile has already shown its last state.
        if state is None or state is not self._active_compute_state:
            return
        self._update_processing_visuals(state)
        if self.build_progress.isVisible():
            self.build_progress.setFormat(
                self._progress_format_text(
                    self._active_progress_current, self._active_progress_total, self._active_progress_key
                )
            )

    def _on_frame_states_changed(self, keys: object, status: str, *, generation: int | None = None) -> None:
        if not self._is_active_request_generation(generation):
            return
        state = self._active_compute_state
        if state is None:
            return
        normalized_status = str(status or "running").lower()
        normalized_keys = (
            {str(key) for key in (keys or ()) if str(key)} if isinstance(keys, (list, tuple, set)) else set()
        )
        if not normalized_keys:
            return
        for key in normalized_keys:
            state.processing_state_by_key[key] = normalized_status
        if normalized_status == "running":
            self._active_processing_keys.update(normalized_keys)
        else:
            self._active_processing_keys.difference_update(normalized_keys)
        self._schedule_processing_visuals(state)

    def _sync_current_analysis_context(self, state: ExtendMatrixTabState, *, auto_recompute: bool) -> None:
        options_changed = self._apply_global_analysis_context_to_state(state, update_frame_filter=True)

        self._sync_metric_controls(
            state.build_result,
            preferred_metric_key=state.metric_key,
            preferred_scope_key=state.confidence_model_id or state.metric_scope,
            context_state=state,
        )
        metric_key = str(
            self.metric_combo.currentData() or self._default_metric_key_for_state(state, state.build_result)
        )
        state.metric_key = metric_key

        if self._worker_thread is not None:
            return
        requires_analytics = options_changed or self._metric_value_missing_for_build_result(
            state.build_result, metric_key
        )
        if requires_analytics:
            if auto_recompute and bool(getattr(state.build_result, "scores_computed", False)):
                self._start_compute_analytics(state=state, sync_context=False)
            return
        self._apply_metric_to_state(state, metric_key)

    def _metric_scope_for_metric_key(self, metric_key: str) -> str:
        family = confidence_metric_family(metric_key)
        if family is None:
            return ""
        _metric_family, model_id = family
        return str(model_id)

    def _sync_metric_controls(
        self,
        build_result: BuildResult | None,
        preferred_metric_key: str | None = None,
        preferred_group_key: str | None = None,
        preferred_scope_key: str | None = None,
        context_state: ExtendMatrixTabState | None = None,
    ) -> None:
        state = context_state if context_state is not None else self._current_tab_state()
        self._sync_mode_controls(state, build_result)
        metric_key = str(preferred_metric_key or self.metric_combo.currentData() or DEFAULT_MATRIX_METRIC_KEY)
        selected_confidence_model_id = str(
            preferred_scope_key
            or self.metric_scope_combo.currentData()
            or self._metric_scope_for_metric_key(metric_key)
            or ""
        )
        context = self._analysis_context_for_state(state, build_result)
        self._populate_metric_scope_combo(
            build_result,
            selected_confidence_model_id,
            output_only=context.analysis_mode == MODEL_OUTPUT_CONFIDENCE_MODE,
        )
        if build_result is not None and self._confidence_context_available(context, build_result):
            selected_confidence_model_id = str(
                self.metric_scope_combo.currentData()
                or default_confidence_model_id(
                    build_result, output_only=context.analysis_mode == MODEL_OUTPUT_CONFIDENCE_MODE
                )
                or ""
            )
            context = resolve_analysis_context(
                build_result,
                context.analysis_mode,
                context.object_type,
                confidence_model_id=selected_confidence_model_id,
            )
        available = set(getattr(build_result, "available_metric_keys", ()) or ())
        basis_keys = [str(key) for key in percentile_basis_keys(context) if build_result is None or key in available]
        if build_result is not None and self._is_dynamic_pair_metric_key(metric_key) and metric_key not in basis_keys:
            basis_keys.append(metric_key)
        if build_result is not None and not basis_keys:
            basis_keys = self._fallback_metric_keys_for_build_result(build_result)
        if metric_key not in basis_keys:
            metric_key = basis_keys[0] if basis_keys else default_metric_key(context)

        self.metric_combo.blockSignals(True)
        self.metric_combo.clear()
        for key in basis_keys:
            label = self._metric_label(str(key), build_result)
            self.metric_combo.addItem(label, key)
            combo_index = self.metric_combo.count() - 1
            self.metric_combo.setItemData(
                combo_index, self._metric_hint_fallback(key, build_result), Qt.ItemDataRole.ToolTipRole
            )
        metric_index = self.metric_combo.findData(metric_key)
        self.metric_combo.setCurrentIndex(metric_index if metric_index >= 0 else 0)
        self.metric_combo.setToolTip(self._metric_hint_fallback(metric_key, build_result))
        self.metric_combo.blockSignals(False)

    def _attach_matrix_coordinates(
        self, records: tuple[FrameRecord, ...] | list[FrameRecord], layout_config: MatrixLayoutConfig
    ) -> tuple[FrameRecord, ...]:
        records_tuple = tuple(records)
        placements, _columns, _rows = build_matrix_layout(list(records_tuple), layout_config)
        records_by_key: dict[str, FrameRecord] = {}
        changed = False
        for placement_index, (record, row, column) in enumerate(placements):
            identity = record.identity
            if identity is None:
                identity = FrameIdentity(
                    frame_id=placement_index, base_id=placement_index, tile_x=column, tile_y=row, source_key=record.key
                )
                records_by_key[record.key] = replace(record, identity=identity)
                changed = True
                continue
            if int(identity.tile_x if identity.tile_x is not None else -1) == int(column) and int(
                identity.tile_y if identity.tile_y is not None else -1
            ) == int(row):
                records_by_key[record.key] = record
                continue
            else:
                identity = replace(identity, tile_x=column, tile_y=row)
            records_by_key[record.key] = replace(record, identity=identity)
            changed = True
        if not changed:
            return records_tuple
        return tuple(records_by_key.get(record.key, record) for record in records_tuple)

    def _sync_state_record_coordinates(self, state: ExtendMatrixTabState) -> None:
        records = state.build_result.records
        layer_keys = self._matrix_layer_record_keys(state)
        shown = records if layer_keys is None else tuple(record for record in records if record.key in layer_keys)
        attached_records = self._attach_matrix_coordinates(shown, self._matrix_layout_config(state))
        if attached_records is shown:
            return
        if layer_keys is not None:
            by_key = {record.key: record for record in attached_records}
            attached_records = tuple(by_key.get(record.key, record) for record in records)
        state.build_result = replace(state.build_result, records=tuple(attached_records))

    def _apply_pending_display_controls(self, state: ExtendMatrixTabState) -> None:
        state.layout_config = self._build_layout_config()
        state.matrix_score_view_mode = str(self.matrix_score_view_combo.currentData() or DEFAULT_MATRIX_SCORE_VIEW_MODE)
        state.gradient_name = str(self.matrix_gradient_combo.currentData() or DEFAULT_GRADIENT_NAME)
        state.frame_type_filter = str(self.frame_type_filter_combo.currentData() or "all")

    def _apply_tab_visual_settings(
        self, state: ExtendMatrixTabState, *, reset_view: bool = False, update_histograms: bool = True
    ) -> bool:
        try:
            self._sync_state_record_coordinates(state)
            display_records = self._display_records_for_state(state)
            state.matrix_view.set_gradient_preset(state.gradient_name or DEFAULT_GRADIENT_NAME)
            state.matrix_view.set_cell_size(int(state.cell_size))
            state.matrix_view.set_layout_config(self._matrix_layout_config(state))
            state.matrix_view.set_score_view_mode(str(state.matrix_score_view_mode or DEFAULT_MATRIX_SCORE_VIEW_MODE))
            state.matrix_view.set_metric_context(
                state.metric_key,
                point_match_radius=float(getattr(state.build_result.options, "point_match_radius", 3.0)),
                bce_score_cap=float(BCE_SCORE_CAP),
            )
            state.matrix_view.set_reference_key(state.build_result.best_match_key)
            sort_mode = "input_order" if str(state.layout_config.mode or "indexed_grid") == "manual_grid" else "name"
            percentile_filters_records = self._percentile_filter_active(
                state
            ) and not self._percentile_filter_uses_full_matrix(state)
            correlation_filters_records = self._correlation_filter_active(
                state
            ) and not self._percentile_filter_uses_full_matrix(state)
            filtered_view = percentile_filters_records or correlation_filters_records
            state.matrix_view.set_highlighted_record_keys(self._matrix_highlight_keys_for_state(state))
            state.matrix_view.set_records(
                list(display_records),
                sort_mode=sort_mode,
                reset_view=reset_view,
                prefer_complete=filtered_view,
            )
            self._update_matrix_preview(state)
            if update_histograms:
                self._update_metric_histograms(state)
        except ValueError as error:
            QMessageBox.warning(self._view, self._t("errors.layout"), str(error))
            return False
        return True

    def _metric_value_missing_for_build_result(self, build_result: BuildResult | None, metric_key: str) -> bool:
        if build_result is None:
            return False
        if str(metric_key or "") in {*SINGLE_RESULT_RISK_DISPLAY_KEYS, *HEURISTIC_CHECK_DISPLAY_KEYS}:
            return not any(
                record.summary is not None and metric_key in getattr(record.summary, "metric_values", {})
                for record in build_result.records
            )
        if str(metric_key or "") in {
            "confidence_model_score",
            "confidence_difference_score",
            "confidence_bce_score",
            "confidence_threshold_crossing_score",
        }:
            for record in build_result.records:
                summary = record.summary
                if summary is None:
                    continue
                if metric_key in getattr(summary, "metric_values", {}):
                    return False
            return True
        if parse_pair_metric_key(metric_key) is not None:
            for record in build_result.records:
                summary = record.summary
                if summary is None:
                    continue
                if metric_key in getattr(summary, "metric_values", {}):
                    return False
            return True
        if (
            parse_confidence_pair_metric_key(metric_key) is not None
            or parse_combined_pair_metric_key(metric_key) is not None
        ):
            for record in build_result.records:
                summary = record.summary
                if summary is None:
                    continue
                if metric_key in getattr(summary, "metric_values", {}):
                    return False
            return True
        parsed = _parse_model_metric_key(metric_key)
        if parsed is None:
            return False
        family, model_id = parsed
        if family == "model_output_confidence" and not any(
            bool((record.model_prob_paths or {}).get(model_id)) for record in build_result.records
        ):
            return False
        if family == "model_uncertain_fraction":
            frame_type = next(
                (
                    str(record.summary.frame_type)
                    for record in build_result.records
                    if record.summary is not None and getattr(record.summary, "frame_type", None)
                ),
                None,
            )
            if frame_type == "point":
                return False
        if family == "model_point_contrast":
            frame_type = next(
                (
                    str(record.summary.frame_type)
                    for record in build_result.records
                    if record.summary is not None and getattr(record.summary, "frame_type", None)
                ),
                None,
            )
            if frame_type == "polygon":
                return False
        for record in build_result.records:
            summary = record.summary
            if summary is None:
                continue
            if metric_key in getattr(summary, "metric_values", {}):
                return False
        return True

    def _metric_higher_is_better(self, metric_key: str) -> bool:
        if str(metric_key) == GRID_INSPECTION_DAMAGE_METRIC_KEY:
            return False
        return metric_higher_is_better(metric_key)

    def _metric_score_style(self, value: float | None, metric_key: str) -> str:
        """The badge of a score: its colour comes from the one scale of all modes (core/score_scale)."""

        return metric_badge_style(
            metric_key,
            value,
            point_match_radius=float(self.point_match_radius_spin.value()),
            bce_score_cap=float(BCE_SCORE_CAP),
        )

    def _metric_score_text(self, value: float | None, metric_key: str) -> str:
        """The level word and the value, written the same way in every window (core/score_scale)."""

        if value is None:
            return "-"
        level_key = metric_level_key(
            metric_key,
            value,
            point_match_radius=float(self.point_match_radius_spin.value()),
            bce_score_cap=float(BCE_SCORE_CAP),
        )
        if level_key is None:
            return "-"
        return f"{self._t(level_key)} {format_metric_value(metric_key, value)}"

    def _metric_label(self, metric_key: str, build_result: BuildResult | None = None) -> str:
        metric_key_text = str(metric_key)
        if metric_key_text == GRID_INSPECTION_DAMAGE_METRIC_KEY:
            return self._t("metric.grid_inspection_damage_score")
        for label_key, key, _group in MATRIX_METRIC_OPTIONS:
            if str(key) == metric_key_text:
                return self._t(str(label_key))
        parsed_pair = parse_pair_metric_key(metric_key_text)
        if parsed_pair is not None:
            model_a, model_b, operation = parsed_pair
            display_names = {
                str(spec.model_id): str(spec.display_name or spec.model_id)
                for spec in tuple(getattr(build_result, "model_specs", ()) or ())
            }
            left = display_names.get(model_a, self._pair_display_name(model_a))
            right = display_names.get(model_b, self._pair_display_name(model_b))
            return f"{left} -> {right} [{PAIR_OPERATION_LABELS.get(operation, operation)}]"
        parsed_confidence_pair = parse_confidence_pair_metric_key(metric_key_text)
        if parsed_confidence_pair is not None:
            model_a, model_b, operation = parsed_confidence_pair
            display_names = {
                str(spec.model_id): str(spec.display_name or spec.model_id)
                for spec in tuple(getattr(build_result, "model_specs", ()) or ())
            }
            left = display_names.get(model_a, self._pair_display_name(model_a))
            right = display_names.get(model_b, self._pair_display_name(model_b))
            operation_label = {
                "mae": "MAE",
                "rmse": "RMSE",
                "mean_delta": "mean delta",
                "correlation": "correlation",
                "low_iou": "low-confidence IoU",
                "disagreement": "confidence disagreement",
            }.get(operation, operation)
            return f"{left} -> {right} [{operation_label}]"
        parsed_combined_pair = parse_combined_pair_metric_key(metric_key_text)
        if parsed_combined_pair is not None:
            model_a, model_b, _operation = parsed_combined_pair
            display_names = {
                str(spec.model_id): str(spec.display_name or spec.model_id)
                for spec in tuple(getattr(build_result, "model_specs", ()) or ())
            }
            left = display_names.get(model_a, self._pair_display_name(model_a))
            right = display_names.get(model_b, self._pair_display_name(model_b))
            return f"{left} -> {right} [combined risk]"
        translated = self._t(f"metric.{metric_key_text}")
        if translated != f"metric.{metric_key_text}":
            return translated
        if "::" in metric_key_text:
            family, model_id = metric_key_text.split("::", 1)
            model_name = model_id
            if build_result is not None:
                for spec in build_result.model_specs:
                    if spec.model_id == model_id:
                        model_name = spec.display_name
                        break
            if family == "model_confidence":
                return f"{self._t('metric.model_confidence')} [{model_name}]"
            if family == "model_output_confidence":
                return f"{self._t('metric.model_output_confidence')} [{model_name}]"
            if family == "model_uncertain_fraction":
                return f"{self._t('metric.model_uncertain_fraction')} [{model_name}]"
            if family == "model_point_contrast":
                return f"{self._t('metric.model_point_contrast')} [{model_name}]"
        return metric_key_text

    def _metric_hint(self, metric_key: str, summary) -> str | None:
        metric_key_text = str(metric_key)
        if metric_key_text in SINGLE_RESULT_RISK_DISPLAY_KEYS:
            return self._t("hint.single_result_risk")
        if metric_key_text in HEURISTIC_CHECK_DISPLAY_KEYS:
            return self._t("hint.heuristic_check")
        if metric_key_text == GRID_INSPECTION_DAMAGE_METRIC_KEY:
            return self._t("hint.grid_inspection_percentiles")
        if (
            parse_pair_metric_key(metric_key_text) is not None
            or parse_confidence_pair_metric_key(metric_key_text) is not None
            or parse_combined_pair_metric_key(metric_key_text) is not None
        ):
            return (
                self._t("hint.inter_model_polygon")
                if summary.frame_type != "point"
                else self._t("hint.inter_model_point")
            )
        if "::" in metric_key_text:
            family, _model_id = metric_key_text.split("::", 1)
            if family == "model_output_confidence":
                return self._t("hint.model_output_confidence")
            if family in {"model_confidence", "model_uncertain_fraction", "model_point_contrast"}:
                if summary.frame_type == "point":
                    return self._t("hint.intra_model_point")
                return self._t("hint.confidence_polygon")
        if metric_key_text == "overall_frame_score":
            return self._t("hint.overall")
        if metric_key_text in {"topology_risk", "topology_events"}:
            return self._t("hint.topology")
        if metric_key_text.split("::", 1)[0] in {
            "photo_mismatch_risk",
            "photo_quality_risk",
            "confidence_ece",
            "confident_error_share",
        }:
            return self._t("hint.photo_check")
        if metric_key_text in {
            "overall_polygon_score",
            "iou_score",
            "dice_score",
            "polygon_bce_score",
            "iou",
            "dice",
            "bce",
        }:
            return self._t("hint.inter_model_polygon")
        if metric_key_text in {
            "overall_point_score",
            "precision_score",
            "recall_score",
            "f1_score",
            "localization_score",
            "precision",
            "recall",
            "f1",
            "mean_localization_distance",
        }:
            return self._t("hint.inter_model_point")
        if metric_key_text in {
            "confidence_model_score",
            "confidence_difference_score",
            "confidence_bce_score",
            "confidence_threshold_crossing_score",
        }:
            return self._t("hint.confidence_comparison")
        if metric_key_text == "model_model_score":
            return (
                self._t("hint.model_model_point")
                if summary.frame_type == "point"
                else self._t("hint.model_model_polygon")
            )
        return None

    def _metric_hint_fallback(self, metric_key: str, build_result: BuildResult | None = None) -> str:
        metric_key_text = str(metric_key)
        sample_summary = None
        if build_result is not None:
            for record in build_result.records:
                if record.summary is not None:
                    sample_summary = record.summary
                    break
        if sample_summary is not None:
            hint = self._metric_hint(metric_key_text, sample_summary)
            if hint:
                return hint
        family = metric_key_text.split("::", 1)[0]
        if self._is_dynamic_pair_metric_key(metric_key_text):
            return self._metric_label(metric_key_text, build_result)
        defaults = {
            GRID_INSPECTION_DAMAGE_METRIC_KEY: self._t("hint.grid_inspection_percentiles"),
            "overall_frame_score": self._t("hint.overall"),
            "model_model_score": self._t("hint.model_model_polygon"),
            "model_confidence": self._t("hint.confidence_polygon"),
            "model_output_confidence": self._t("hint.model_output_confidence"),
            "model_uncertain_fraction": self._t("hint.confidence_polygon"),
            "model_point_contrast": self._t("hint.confidence_point"),
            "topology_risk": self._t("hint.topology"),
            "photo_mismatch_risk": self._t("hint.photo_check"),
            "photo_quality_risk": self._t("hint.photo_check"),
            "confidence_ece": self._t("hint.photo_check"),
            "confident_error_share": self._t("hint.photo_check"),
            "topology_events": self._t("hint.topology"),
            "overall_polygon_score": self._t("hint.inter_model_polygon"),
            "iou_score": self._t("hint.inter_model_polygon"),
            "dice_score": self._t("hint.inter_model_polygon"),
            "polygon_bce_score": self._t("hint.inter_model_polygon"),
            "iou": self._t("hint.inter_model_polygon"),
            "dice": self._t("hint.inter_model_polygon"),
            "bce": self._t("hint.inter_model_polygon"),
            "overall_point_score": self._t("hint.inter_model_point"),
            "precision_score": self._t("hint.inter_model_point"),
            "recall_score": self._t("hint.inter_model_point"),
            "f1_score": self._t("hint.inter_model_point"),
            "localization_score": self._t("hint.inter_model_point"),
            "precision": self._t("hint.inter_model_point"),
            "recall": self._t("hint.inter_model_point"),
            "f1": self._t("hint.inter_model_point"),
            "mean_localization_distance": self._t("hint.inter_model_point"),
            "confidence_model_score": self._t("hint.confidence_comparison"),
            "confidence_difference_score": self._t("hint.confidence_comparison"),
            "confidence_bce_score": self._t("hint.confidence_comparison"),
            "confidence_threshold_crossing_score": self._t("hint.confidence_comparison"),
            "single_result_risk_score": self._t("hint.single_result_risk"),
            "mask_structure_risk": self._t("hint.single_result_risk"),
            "batch_outlier_risk": self._t("hint.single_result_risk"),
            "source_alignment_risk": self._t("hint.single_result_risk"),
            "source_mask_agreement_risk": self._t("hint.single_result_risk"),
            "confidence_risk": self._t("hint.single_result_risk"),
            **{key: self._t("hint.heuristic_check") for key in HEURISTIC_CHECK_DISPLAY_KEYS},
        }
        return defaults.get(family, self._metric_label(metric_key_text, build_result))

    def _metric_component_summary(self, metric_key: str, summary) -> str:
        metric_key_text = str(metric_key)
        family = metric_key_text.split("::", 1)[0]
        is_ru = getattr(self._i18n, "language", "en") == "ru"
        if family in {
            "single_result_risk_score",
            "mask_structure_risk",
            "batch_outlier_risk",
            "source_alignment_risk",
            "source_mask_agreement_risk",
            "confidence_risk",
        }:
            risk = getattr(summary, "single_result_risk", None)
            if risk is None:
                return "-"
            parts = [f"{reason.code}: {float(reason.contribution) * 100.0:.1f}" for reason in risk.reasons[:4]]
            return "; ".join(parts) or ("причины не обнаружены" if is_ru else "no risk reasons detected")
        if family in HEURISTIC_CHECK_DISPLAY_KEYS:
            check = getattr(summary, "heuristic_check", None)
            if check is None:
                return "-"
            parts = [self._t(f"heuristic.verdict.{check.verdict}")]
            parts.extend(self._t(f"heuristic.reason.{reason.code.split('.', 1)[0]}") for reason in check.reasons[:3])
            return "; ".join(dict.fromkeys(parts))
        if family in {"photo_mismatch_risk", "photo_quality_risk", "confidence_ece", "confident_error_share"}:
            counts = summarize_findings(
                finding for finding in frame_findings(summary) if finding.detector == DETECTOR_PHOTO
            )
            parts = [f"{self._t(f'finding.kind.{kind}')}: {count}" for kind, count in counts.items()]
            return "; ".join(parts) or ("снимок и маски согласны" if is_ru else "photo and masks agree")
        if family in {"topology_risk", "topology_events"}:
            counts = summarize_findings(
                finding for finding in frame_findings(summary) if finding.detector == DETECTOR_TOPOLOGY
            )
            parts = [f"{self._t(f'finding.kind.{kind}')}: {count}" for kind, count in counts.items()]
            return "; ".join(parts) or ("расхождений в объектах нет" if is_ru else "no object disagreements")
        if family == "overall_frame_score":
            return self._t("metric.disagreement_score")
        if family in {"overall_polygon_score", "iou_score", "dice_score", "polygon_bce_score", "iou", "dice", "bce"}:
            return "iou + dice + bce score"
        if parse_pair_metric_key(metric_key_text) is not None:
            return "pair XOR + IoU + Dice"
        if parse_confidence_pair_metric_key(metric_key_text) is not None:
            return "confidence MAE + RMSE + correlation + low-confidence overlap"
        if parse_combined_pair_metric_key(metric_key_text) is not None:
            return "output disagreement + confidence disagreement"
        if family in {
            "confidence_model_score",
            "confidence_difference_score",
            "confidence_bce_score",
            "confidence_threshold_crossing_score",
        }:
            return "confidence difference + confidence BCE + threshold crossing"
        if family in {
            "overall_point_score",
            "precision_score",
            "recall_score",
            "f1_score",
            "localization_score",
            "precision",
            "recall",
            "f1",
            "mean_localization_distance",
        }:
            return "precision + recall + f1 + localization + tp/fp/fn"
        if family == "model_model_score":
            return (
                "dice + iou (soft for soft outputs) + object count + hausdorff + centroid"
                if summary.frame_type != "point"
                else (
                    "precision + recall + f1_at_r + локализация + количество"
                    if is_ru
                    else "precision + recall + f1_at_r + localization + count"
                )
            )
        if family == "model_confidence":
            return (
                "средняя уверенность внутри объекта"
                if (is_ru and summary.frame_type != "point")
                else (
                    "средняя уверенность по точкам"
                    if is_ru
                    else ("mean object confidence" if summary.frame_type != "point" else "mean point confidence")
                )
            )
        if family == "model_output_confidence":
            return "неуверенность confidence-выхода модели" if is_ru else "model confidence-output uncertainty"
        if family == "model_uncertain_fraction":
            return "доля сомнительных пикселей объекта" if is_ru else "uncertain object fraction"
        if family == "model_point_contrast":
            return "средний контраст точек" if is_ru else "mean point contrast"
        if family == "disagreement_score":
            return "1 - согласие моделей" if is_ru else "1 - model-to-model agreement"
        return "-"

    def _component_name_label(self, name: str) -> str:
        labels_en = {
            "source": "Source",
            "formula": "Formula",
            "definition": "Definition",
            "value": "Value",
            "model": "Model",
            "frame_uncertainty_score": "Frame uncertainty score",
            "mean_uncertainty": "Mean uncertainty",
            "low_conf_fraction": "Low-confidence fraction",
            "worst_tail_uncertainty": "Worst-tail uncertainty",
            "largest_low_conf_component": "Largest low-confidence component",
            "uncertain_support_fraction": "Uncertain support fraction",
            "top_uncertainty_mean": "Top uncertainty mean",
            "largest_uncertain_region_fraction": "Largest uncertain region fraction",
            "mean_object_confidence": "Mean object confidence",
            "mean_object_probability": "Mean object probability",
            "uncertain_fraction": "Uncertain fraction",
            "object_area_fraction": "Object area fraction",
            "mean_point_confidence": "Mean point confidence",
            "mean_point_probability": "Mean point probability",
            "mean_point_contrast": "Mean point contrast",
            "point_count": "Point count",
            "soft_dice": "Soft Dice",
            "soft_iou": "Soft IoU",
            "ssim": "SSIM",
            "dice": "Dice",
            "iou": "IoU",
            "hausdorff_distance": "Hausdorff distance",
            "centroid_distance": "Centroid distance",
            "mae": "MAE",
            "rmse": "RMSE",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "f1_at_r": "F1@r",
            "tp": "TP",
            "fp": "FP",
            "fn": "FN",
            "bce": "BCE",
            "iou_score": "IoU score",
            "dice_score": "Dice score",
            "polygon_bce_score": "BCE score",
            "topology_risk": "Topology risk",
            "photo_mismatch_risk": "Disagreement with the photo",
            "photo_quality_risk": "Poor photo",
            "topology_events": "Topology events",
            "overall_polygon_score": "Overall polygon score",
            "precision_score": "Precision score",
            "recall_score": "Recall score",
            "f1_score": "F1 score",
            "overall_point_score": "Overall point score",
            "mean_localization_distance": "Mean localization distance",
            "mean_localization_error": "Mean localization error",
            "localization_score": "Localization score",
            "localization_agreement": "Localization agreement",
            "count_error": "Count error",
            "count_agreement": "Count agreement",
            "connected_component_error": "Connected-component error",
            "cc_error": "Connected-component error",
            "chamfer_score": "Chamfer score",
            "hausdorff_score": "Hausdorff score",
        }
        labels_ru = {
            "source": "Источник",
            "formula": "Формула",
            "definition": "Определение",
            "value": "Значение",
            "model": "Модель",
            "hot_region_count": "Число горячих областей",
            "acquisition_score": "Приоритет на разметку",
            "mean_object_confidence": "Средняя уверенность внутри объекта",
            "mean_object_probability": "Среднее grayscale-значение внутри объекта",
            "uncertain_fraction": "Доля сомнительных пикселей",
            "object_area_fraction": "Доля площади объекта",
            "mean_point_confidence": "Средняя уверенность по точкам",
            "mean_point_probability": "Среднее grayscale-значение по точкам",
            "mean_point_contrast": "Средний контраст точек",
            "point_count": "Количество точек",
            "soft_dice": "Soft Dice",
            "soft_iou": "Soft IoU",
            "ssim": "SSIM",
            "dice": "Dice",
            "iou": "IoU",
            "hausdorff_distance": "Расстояние Хаусдорфа",
            "centroid_distance": "Расстояние между центроидами",
            "mae": "MAE",
            "rmse": "RMSE",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "f1_at_r": "F1@r",
            "tp": "TP",
            "fp": "FP",
            "fn": "FN",
            "bce": "BCE",
            "iou_score": "Score IoU",
            "dice_score": "Score Dice",
            "polygon_bce_score": "Score BCE",
            "overall_polygon_score": "Итоговый score полигонов",
            "precision_score": "Score Precision",
            "recall_score": "Score Recall",
            "f1_score": "Score F1",
            "overall_point_score": "Итоговый score точек",
            "mean_localization_distance": "Средняя ошибка локализации",
            "mean_localization_error": "Средняя ошибка локализации",
            "localization_score": "Оценка локализации",
            "localization_agreement": "Согласованность локализации",
            "count_error": "Ошибка количества",
            "count_agreement": "Согласованность количества",
            "connected_component_error": "Ошибка числа компонент",
            "cc_error": "Ошибка числа компонент",
            "chamfer_score": "Оценка Chamfer",
            "hausdorff_score": "Оценка Хаусдорфа",
        }
        labels = labels_ru if getattr(self._i18n, "language", "en") == "ru" else labels_en
        if name in labels:
            return labels[name]
        return name.replace("_", " ")

    def _component_value_text(self, value: str) -> str:
        values_en = {}
        values_ru = {
            "variance/entropy risk map": "карта риска по variance / entropy",
            "mean entropy of consensus probability": "средняя энтропия consensus probability",
            "mean variance over model probability maps": "средняя дисперсия probability maps моделей",
            "acquisition_score": "приоритет на разметку",
        }
        values = values_ru if getattr(self._i18n, "language", "en") == "ru" else values_en
        return values.get(
            value, value.replace(" vs ", " против ") if getattr(self._i18n, "language", "en") == "ru" else value
        )

    def _decorate_metric_lines(self, metric_key: str, summary, lines: list[str]) -> list[str]:
        decorated: list[str] = []
        hint = self._metric_hint(metric_key, summary)
        if hint:
            decorated.append(hint)
        for line in lines:
            stripped = line.lstrip()
            indent = line[: len(line) - len(stripped)]
            status_prefix = ""
            for status in ("active", "auxiliary", "legacy"):
                prefix = f"{status} "
                if stripped.startswith(prefix):
                    status_prefix = f"{self._t(f'status.{status}')} "
                    stripped = stripped[len(prefix) :]
                    break
            if ":" in stripped:
                name, value = stripped.split(":", 1)
                name = self._component_name_label(name.strip())
                value = self._component_value_text(value.strip())
                stripped = f"{status_prefix}{name}: {value}"
            else:
                stripped = status_prefix + self._component_value_text(stripped)
            decorated.append(indent + stripped)
        return decorated

    def _percentile_style(self, percentile: float | None, metric_key: str | None = None) -> str:
        """Percentiles are goodness percentiles (100 — the best frame) on the same colours as scores."""

        return score_badge_style(percentile_level_key(percentile))

    def _percentile_text(self, percentile: float | None) -> str:
        if percentile is None:
            return "-"
        return f"P{float(percentile):.1f}"

    def _grid_inspection_percentile_map_for_state(self, state: ExtendMatrixTabState) -> dict[str, float]:
        excluded_keys = self._excluded_record_keys_for_state(state)
        payloads = dict(getattr(state, "grid_inspection_payload_by_key", {}) or {})
        shown_keys = getattr(state, "frame_set_participating", None)
        cache_key = (
            GRID_INSPECTION_DAMAGE_METRIC_KEY,
            id(getattr(state, "grid_inspection_payload_by_key", None)),
            tuple(sorted(excluded_keys)),
            int(getattr(state, "frame_set_version", 0)) if shown_keys is not None else -1,
        )
        cached = state.percentile_cache.get(cache_key)
        if cached is not None:
            return cached
        scored: list[tuple[float, str]] = []
        for record in getattr(state.build_result, "records", ()) or ():
            key = str(record.key)
            if key in excluded_keys:
                continue
            if shown_keys is not None and key not in shown_keys:
                continue
            result = payloads.get(key)
            if result is None:
                continue
            try:
                score = float(getattr(result, "damage_score", getattr(result, "score", 0.0)) or 0.0)
            except (TypeError, ValueError) as error:
                _LOGGER.warning("Ignoring invalid grid damage score for %s: %s", key, error)
                continue
            if not isfinite(score):
                continue
            scored.append((max(0.0, min(1.0, score)), key))
        ranked_keys = [key for _score, key in sorted(scored, key=lambda item: (item[0], item[1]))]
        if not ranked_keys:
            percentile_map: dict[str, float] = {}
        elif len(ranked_keys) == 1:
            percentile_map = {ranked_keys[0]: 100.0}
        else:
            denominator = max(1, len(ranked_keys) - 1)
            percentile_map = {
                key: float(100.0 * (denominator - index) / denominator) for index, key in enumerate(ranked_keys)
            }
        state.percentile_cache[cache_key] = percentile_map
        return percentile_map

    def _percentile_map_for_metric(self, state: ExtendMatrixTabState, metric_key: str) -> dict[str, float]:
        if str(metric_key) == GRID_INSPECTION_DAMAGE_METRIC_KEY:
            return self._grid_inspection_percentile_map_for_state(state)
        base_records = self._base_records_for_state(state)
        cache_key = (str(metric_key), id(base_records))
        cached = state.percentile_cache.get(cache_key)
        if cached is not None:
            return cached
        percentile_map = compute_metric_percentiles(base_records, metric_key)
        state.percentile_cache[cache_key] = percentile_map
        return percentile_map

    def _percentile_histogram_counts(self, state: ExtendMatrixTabState, metric_key: str) -> list[int]:
        percentiles = self._percentile_map_for_metric(state, metric_key)
        counts = [0] * len(PERCENTILE_BAND_BOUNDS)
        upper_bounds = [float(high) for _low, high in PERCENTILE_BAND_BOUNDS[:-1]]
        last_index = len(counts) - 1
        for value in percentiles.values():
            clipped = max(0.0, min(float(value), 100.0))
            counts[min(last_index, bisect_right(upper_bounds, clipped))] += 1
        return counts

    def _repeated_percentile_entries(
        self, state: ExtendMatrixTabState, *, band: str
    ) -> list[tuple[FrameRecord, int, float, list[str]]]:
        available_keys = list(self._percentile_basis_keys_for_state(state, state.build_result))
        source_identity = (
            id(getattr(state, "grid_inspection_payload_by_key", None))
            if self._current_app_mode() == "grid_inspection"
            else id(state.build_result.records)
        )
        cache_key = (str(band), tuple(str(key) for key in available_keys), source_identity)
        cached = state.repeated_percentile_cache.get(cache_key)
        if cached is not None:
            return list(cached)
        metrics_by_record: dict[str, list[tuple[str, float]]] = {
            record.key: [] for record in state.build_result.records
        }
        for metric_key in available_keys:
            percentile_map = self._percentile_map_for_metric(state, metric_key)
            for record in state.build_result.records:
                percentile = percentile_map.get(record.key)
                if percentile is None:
                    continue
                if band == "bad" and float(percentile) < 15.0:
                    metrics_by_record[record.key].append(
                        (self._metric_label(metric_key, state.build_result), float(percentile))
                    )
                elif band == "good" and float(percentile) >= 60.0:
                    metrics_by_record[record.key].append(
                        (self._metric_label(metric_key, state.build_result), float(percentile))
                    )
        entries: list[tuple[FrameRecord, int, float, list[str]]] = []
        records_by_key = {record.key: record for record in state.build_result.records}
        for key, values in metrics_by_record.items():
            if not values:
                continue
            metric_labels = [label for label, _percentile in values]
            average_percentile = sum(percentile for _label, percentile in values) / float(len(values))
            record = records_by_key[key]
            entries.append((record, len(values), average_percentile, metric_labels))
        if band == "bad":
            entries.sort(key=lambda item: (-item[1], item[2], item[0].display_name.lower()))
        else:
            entries.sort(key=lambda item: (-item[1], -item[2], item[0].display_name.lower()))
        state.repeated_percentile_cache[cache_key] = tuple(entries)
        return entries

    def _percentile_widgets_for_state(
        self, state: ExtendMatrixTabState
    ) -> tuple[dict[str, object], object | None, object | None]:
        if self._current_app_mode() == "grid_inspection":
            return (
                dict(getattr(self, "grid_inspection_histogram_cards", {}) or {}),
                getattr(self, "grid_inspection_repeated_bad_column", None),
                getattr(self, "grid_inspection_repeated_good_column", None),
            )
        preview = state.preview
        if preview is None:
            return {}, None, None
        return dict(preview.histogram_cards), state.repeated_bad_column, state.repeated_good_column

    def _percentile_base_record_count(self, state: ExtendMatrixTabState) -> int:
        if self._current_app_mode() == "grid_inspection":
            return len(self._grid_inspection_percentile_map_for_state(state))
        return len(self._base_records_for_state(state))

    def _update_repeated_percentile_lists(self, state: ExtendMatrixTabState) -> None:
        self._sync_correlation_limit_bounds(state)

        def summary(entries: list[tuple[FrameRecord, int, float, list[str]]]) -> tuple[int, float, int]:
            visible_entries = entries[: self._correlation_limit_for_state(state)]
            if not visible_entries:
                return 0, 0.0, 0
            frame_count = len(visible_entries)
            mean_hits = sum(count for _record, count, _avg_percentile, _labels in visible_entries) / float(frame_count)
            max_hits = max(count for _record, count, _avg_percentile, _labels in visible_entries)
            return frame_count, mean_hits, max_hits

        bad_entries = self._repeated_percentile_entries(state, band="bad")
        good_entries = self._repeated_percentile_entries(state, band="good")
        _cards, repeated_bad_column, repeated_good_column = self._percentile_widgets_for_state(state)
        if repeated_bad_column is not None and hasattr(repeated_bad_column, "set_payload"):
            frame_count, mean_hits, max_hits = summary(bad_entries)
            repeated_bad_column.set_payload(
                frame_count, mean_hits, max_hits, active=self._selected_correlation_band_for_state(state) == "bad"
            )
        if repeated_good_column is not None and hasattr(repeated_good_column, "set_payload"):
            frame_count, mean_hits, max_hits = summary(good_entries)
            repeated_good_column.set_payload(
                frame_count, mean_hits, max_hits, active=self._selected_correlation_band_for_state(state) == "good"
            )

    def _update_metric_histograms(self, state: ExtendMatrixTabState) -> None:
        histogram_cards, _bad_column, _good_column = self._percentile_widgets_for_state(state)
        if not histogram_cards:
            return
        base_record_count = self._percentile_base_record_count(state)
        available_keys = set(self._percentile_basis_keys_for_state(state, state.build_result))
        if state.percentile_filter_metric_key not in available_keys:
            state.percentile_filter_metric_key = None
            state.percentile_filter_bin_index = None
        if state.selected_percentile_metric_key not in available_keys:
            state.selected_percentile_metric_key = None
            state.selected_percentile_bin_index = None
        for metric_key, card in histogram_cards.items():
            visible = metric_key in available_keys
            if not visible:
                card.setVisible(False)
                continue
            counts = self._percentile_histogram_counts(state, metric_key)
            active_bin = self._selected_percentile_bin_for_metric(state, metric_key)
            tooltip = self._metric_hint_fallback(metric_key, state.build_result)
            card.set_payload(
                self._metric_label(metric_key, state.build_result),
                counts,
                base_record_count,
                visible=True,
                active_bin=active_bin,
                tooltip=tooltip,
            )
        self._update_repeated_percentile_lists(state)

    def _schedule_metric_histogram_update(self, state: ExtendMatrixTabState) -> None:
        self._histogram_update_generation += 1
        generation = int(self._histogram_update_generation)
        self._later(0, lambda s=state, g=generation: self._update_metric_histograms_chunked(s, g, 0))

    def _update_metric_histograms_chunked(self, state: ExtendMatrixTabState, generation: int, index: int) -> None:
        if generation != self._histogram_update_generation or state.widget not in self._tab_states:
            return
        histogram_cards, _bad_column, _good_column = self._percentile_widgets_for_state(state)
        if not histogram_cards:
            return
        base_record_count = self._percentile_base_record_count(state)
        available_keys = set(self._percentile_basis_keys_for_state(state, state.build_result))
        if state.percentile_filter_metric_key not in available_keys:
            state.percentile_filter_metric_key = None
            state.percentile_filter_bin_index = None
        if state.selected_percentile_metric_key not in available_keys:
            state.selected_percentile_metric_key = None
            state.selected_percentile_bin_index = None
        histogram_items = list(histogram_cards.items())
        if index >= len(histogram_items):
            self._later(
                0,
                lambda s=state, g=generation: (
                    self._update_repeated_percentile_lists(s)
                    if g == self._histogram_update_generation and s.widget in self._tab_states
                    else None
                ),
            )
            return
        metric_key, card = histogram_items[index]
        if sip.isdeleted(card):
            # The tab was closed while the chunked update was still queued.
            return
        if metric_key not in available_keys:
            card.setVisible(False)
        else:
            counts = self._percentile_histogram_counts(state, metric_key)
            active_bin = self._selected_percentile_bin_for_metric(state, metric_key)
            tooltip = self._metric_hint_fallback(metric_key, state.build_result)
            card.set_payload(
                self._metric_label(metric_key, state.build_result),
                counts,
                base_record_count,
                visible=True,
                active_bin=active_bin,
                tooltip=tooltip,
            )
        self._later(0, lambda s=state, g=generation, i=index + 1: self._update_metric_histograms_chunked(s, g, i))

    def _connect_histogram_cards(self, state: ExtendMatrixTabState) -> None:
        preview = state.preview
        if preview is None:
            return
        for metric_key, card in preview.histogram_cards.items():
            if hasattr(card, "binClicked"):
                card.binClicked.connect(
                    lambda clicked_metric_key, bin_index, s=state: self._on_histogram_bin_selected(
                        s, str(clicked_metric_key), int(bin_index)
                    )
                )
            if hasattr(card, "binDoubleClicked"):
                card.binDoubleClicked.connect(
                    lambda clicked_metric_key, bin_index, s=state: self._on_histogram_bin_clicked(
                        s, str(clicked_metric_key), int(bin_index)
                    )
                )
            if hasattr(card, "binContextMenuRequested"):
                card.binContextMenuRequested.connect(
                    lambda clicked_metric_key, bin_index, global_pos, s=state: self._on_histogram_bin_context_menu(
                        s,
                        str(clicked_metric_key),
                        int(bin_index),
                        global_pos,
                    )
                )
        if state.percentile_full_matrix_check is not None:
            state.percentile_full_matrix_check.toggled.connect(
                lambda checked, s=state: self._on_percentile_display_mode_changed(s, bool(checked))
            )
        if state.correlation_limit_spin is not None:
            state.correlation_limit_spin.valueChanged.connect(
                lambda value, s=state: self._on_correlation_limit_changed(s, int(value))
            )
        if state.repeated_bad_column is not None:
            state.repeated_bad_column.columnClicked.connect(
                lambda band, s=state: self._on_correlation_column_selected(s, str(band))
            )
            if hasattr(state.repeated_bad_column, "columnDoubleClicked"):
                state.repeated_bad_column.columnDoubleClicked.connect(
                    lambda band, s=state: self._on_correlation_column_clicked(s, str(band))
                )
        if state.repeated_good_column is not None:
            state.repeated_good_column.columnClicked.connect(
                lambda band, s=state: self._on_correlation_column_selected(s, str(band))
            )
            if hasattr(state.repeated_good_column, "columnDoubleClicked"):
                state.repeated_good_column.columnDoubleClicked.connect(
                    lambda band, s=state: self._on_correlation_column_clicked(s, str(band))
                )

    def _on_correlation_column_selected(self, state: ExtendMatrixTabState, band: str) -> None:
        if str(band) not in {"bad", "good"}:
            return
        state.selected_percentile_metric_key = None
        state.selected_percentile_bin_index = None
        state.selected_correlation_band = str(band)
        self._update_repeated_percentile_lists(state)

    def _on_correlation_column_clicked(self, state: ExtendMatrixTabState, band: str) -> None:
        if str(band) not in {"bad", "good"}:
            return
        state.selected_percentile_metric_key = None
        state.selected_percentile_bin_index = None
        state.selected_correlation_band = str(band)
        state.percentile_filter_metric_key = None
        state.percentile_filter_bin_index = None
        state.correlation_filter_band = None if state.correlation_filter_band == band else str(band)
        self._apply_tab_visual_settings(state, reset_view=True)
        if state.content_tabs is not None:
            state.content_tabs.setCurrentIndex(0)

    def _on_correlation_limit_changed(self, state: ExtendMatrixTabState, value: int) -> None:
        state.correlation_limit = max(1, int(value))
        if self._correlation_filter_active(state):
            if self._current_app_mode() == "grid_inspection":
                self._refresh_grid_inspection_mode_view()
            else:
                self._apply_tab_visual_settings(state, reset_view=True)
        else:
            self._update_repeated_percentile_lists(state)

    def _on_histogram_bin_selected(self, state: ExtendMatrixTabState, metric_key: str, bin_index: int) -> None:
        state.selected_percentile_metric_key = str(metric_key)
        state.selected_percentile_bin_index = int(bin_index)
        state.selected_correlation_band = None
        histogram_cards, _bad_column, _good_column = self._percentile_widgets_for_state(state)
        base_record_count = self._percentile_base_record_count(state)
        available_keys = set(self._percentile_basis_keys_for_state(state, state.build_result))
        for card_metric_key, card in histogram_cards.items():
            if card_metric_key not in available_keys:
                card.setVisible(False)
                continue
            counts = self._percentile_histogram_counts(state, card_metric_key)
            active_bin = self._selected_percentile_bin_for_metric(state, card_metric_key)
            tooltip = self._metric_hint_fallback(card_metric_key, state.build_result)
            card.set_payload(
                self._metric_label(card_metric_key, state.build_result),
                counts,
                base_record_count,
                visible=True,
                active_bin=active_bin,
                tooltip=tooltip,
            )
        self._update_repeated_percentile_lists(state)

    def _on_histogram_bin_clicked(self, state: ExtendMatrixTabState, metric_key: str, bin_index: int) -> None:
        state.selected_percentile_metric_key = str(metric_key)
        state.selected_percentile_bin_index = int(bin_index)
        state.selected_correlation_band = None
        same_filter = state.percentile_filter_metric_key == metric_key and state.percentile_filter_bin_index == int(
            bin_index
        )
        state.correlation_filter_band = None
        if same_filter:
            state.percentile_filter_metric_key = None
            state.percentile_filter_bin_index = None
        else:
            state.percentile_filter_metric_key = str(metric_key)
            state.percentile_filter_bin_index = int(bin_index)
        self._apply_tab_visual_settings(state, reset_view=True)
        if state.content_tabs is not None:
            state.content_tabs.setCurrentIndex(0)

    def _on_histogram_bin_context_menu(
        self, state: ExtendMatrixTabState, metric_key: str, bin_index: int, global_pos
    ) -> None:
        records = self._records_for_percentile_bin(state, metric_key, bin_index)
        menu = QMenu(self._view)
        export_action = menu.addAction(self._t("context.export_percentile_frame_assets", count=len(records)))
        export_action.setEnabled(bool(records))
        selected_action = menu.exec(global_pos)
        if selected_action is export_action and records:
            self._export_percentile_records_assets(state, records, metric_key, bin_index)

    def _on_percentile_display_mode_changed(self, state: ExtendMatrixTabState, checked: bool) -> None:
        state.percentile_filter_full_matrix = bool(checked)
        self._apply_tab_visual_settings(state, reset_view=True)
        if state.content_tabs is not None:
            state.content_tabs.setCurrentIndex(0)

    def _on_grid_inspection_histogram_bin_clicked(self, metric_key: str, bin_index: int) -> None:
        state = self._current_tab_state()
        if state is None:
            return
        state.selected_percentile_metric_key = str(metric_key)
        state.selected_percentile_bin_index = int(bin_index)
        state.selected_correlation_band = None
        same_filter = state.percentile_filter_metric_key == metric_key and state.percentile_filter_bin_index == int(
            bin_index
        )
        state.correlation_filter_band = None
        if same_filter:
            state.percentile_filter_metric_key = None
            state.percentile_filter_bin_index = None
        else:
            state.percentile_filter_metric_key = str(metric_key)
            state.percentile_filter_bin_index = int(bin_index)
        self._refresh_grid_inspection_mode_view()
        if hasattr(self, "grid_inspection_content_tabs"):
            self.grid_inspection_content_tabs.setCurrentIndex(0)

    def _on_grid_inspection_histogram_bin_selected(self, metric_key: str, bin_index: int) -> None:
        state = self._current_tab_state()
        if state is None:
            return
        self._on_histogram_bin_selected(state, metric_key, bin_index)

    def _on_grid_inspection_histogram_bin_context_menu(self, metric_key: str, bin_index: int, global_pos) -> None:
        state = self._current_tab_state()
        if state is None:
            return
        self._on_histogram_bin_context_menu(state, metric_key, bin_index, global_pos)

    def _on_grid_inspection_percentile_display_mode_changed(self, checked: bool) -> None:
        state = self._current_tab_state()
        if state is None:
            return
        state.percentile_filter_full_matrix = bool(checked)
        self._refresh_grid_inspection_mode_view()
        if hasattr(self, "grid_inspection_content_tabs"):
            self.grid_inspection_content_tabs.setCurrentIndex(0)

    def _on_grid_inspection_correlation_column_clicked(self, band: str) -> None:
        state = self._current_tab_state()
        if state is None:
            return
        if str(band) not in {"bad", "good"}:
            return
        state.selected_percentile_metric_key = None
        state.selected_percentile_bin_index = None
        state.selected_correlation_band = str(band)
        state.percentile_filter_metric_key = None
        state.percentile_filter_bin_index = None
        state.correlation_filter_band = None if state.correlation_filter_band == band else str(band)
        self._refresh_grid_inspection_mode_view()
        if hasattr(self, "grid_inspection_content_tabs"):
            self.grid_inspection_content_tabs.setCurrentIndex(0)

    def _on_grid_inspection_correlation_column_selected(self, band: str) -> None:
        state = self._current_tab_state()
        if state is None or str(band) not in {"bad", "good"}:
            return
        state.selected_percentile_metric_key = None
        state.selected_percentile_bin_index = None
        state.selected_correlation_band = str(band)
        self._update_repeated_percentile_lists(state)

    def _on_grid_inspection_correlation_limit_changed(self, value: int) -> None:
        state = self._current_tab_state()
        if state is None:
            return
        state.correlation_limit_spin = getattr(self, "grid_inspection_correlation_limit_spin", None)
        self._on_correlation_limit_changed(state, int(value))

    def _model_display_name(self, state: ExtendMatrixTabState, model_id: str) -> str:
        for spec in state.build_result.model_specs:
            if spec.model_id == model_id:
                return spec.display_name
        return model_id

    def _format_component_value(self, value) -> str:
        if value is None:
            return "-"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)

    def _metric_component_lines(self, state: ExtendMatrixTabState, record: FrameRecord, metric_key: str) -> list[str]:
        summary = record.summary
        if summary is None:
            return []
        parsed_pair = parse_pair_metric_key(metric_key)
        if parsed_pair is not None:
            model_a, model_b, operation = parsed_pair
            left = self._model_display_name(state, model_a)
            right = self._model_display_name(state, model_b)
            pair_row = None
            for row in summary.pairwise_metrics:
                row_a = str(row.get("model_a", ""))
                row_b = str(row.get("model_b", ""))
                if {row_a, row_b} == {model_a, model_b}:
                    pair_row = row
                    break
            lines = [
                f"pair: {left} -> {right}",
                f"operation: {PAIR_OPERATION_LABELS.get(operation, operation)}",
                f"value: {self._format_component_value(summary.metric_values.get(metric_key))}",
            ]
            if pair_row is not None:
                for key in ("iou", "dice", "agreement_score", "soft_iou", "soft_dice"):
                    if key in pair_row:
                        lines.append(f"{key}: {self._format_component_value(pair_row.get(key))}")
            return lines
        if metric_key in {"overall_frame_score", "export_priority_score"}:
            return [
                "source: model comparison",
                "formula: disagreement_score",
                f"disagreement_score: {summary.disagreement_score:.4f}",
            ]
        if metric_key == "model_model_score":
            lines = []
            for row in summary.pairwise_metrics[:8]:
                left = self._model_display_name(state, str(row.get("model_a", "-")))
                right = self._model_display_name(state, str(row.get("model_b", "-")))
                agreement = float(row.get("agreement_score", 0.0))
                lines.append(f"{left} vs {right}: {agreement:.4f}")
                if summary.frame_type == "polygon":
                    lines.append(f"  active soft_dice: {float(row.get('soft_dice', 0.0)):.4f}")
                    lines.append(f"  active soft_iou: {float(row.get('soft_iou', 0.0)):.4f}")
                    lines.append(f"  active ssim: {float(row.get('ssim', 0.0)):.4f}")
                    lines.append(f"  active dice: {float(row.get('dice', 0.0)):.4f}")
                    lines.append(f"  active iou: {float(row.get('iou', 0.0)):.4f}")
                    lines.append(f"  active hausdorff_distance: {float(row.get('hausdorff_distance', 0.0)):.4f}")
                    lines.append(f"  active centroid_distance: {float(row.get('centroid_distance', 0.0)):.4f}")
                    lines.append(f"  auxiliary mae: {float(row.get('mae', 0.0)):.4f}")
                    lines.append(f"  auxiliary rmse: {float(row.get('rmse', 0.0)):.4f}")
                    lines.append(f"  auxiliary count_agreement: {float(row.get('count_agreement', 0.0)):.4f}")
                else:
                    lines.append(f"  active precision: {float(row.get('precision', 0.0)):.4f}")
                    lines.append(f"  active recall: {float(row.get('recall', 0.0)):.4f}")
                    lines.append(f"  active f1_at_r: {float(row.get('f1', 0.0)):.4f}")
                    lines.append(
                        f"  active mean_localization_error: {float(row.get('mean_localization_error', 0.0)):.4f}"
                    )
                    lines.append(
                        f"  active localization_agreement: {float(row.get('localization_agreement', 0.0)):.4f}"
                    )
                    lines.append(f"  active count_agreement: {float(row.get('count_agreement', 0.0)):.4f}")
            return lines or [f"disagreement_score: {summary.disagreement_score:.4f}"]
        if metric_key == "disagreement_score":
            return [
                "formula: 1 - model_model_score",
                f"model_model_score: {summary.metric_values.get('model_model_score', 0.0):.4f}",
            ]
        if metric_key in {
            "overall_polygon_score",
            "iou_score",
            "dice_score",
            "polygon_bce_score",
            "iou",
            "dice",
            "bce",
        }:
            return [
                f"iou: {self._format_component_value(summary.metric_values.get('iou'))}",
                f"dice: {self._format_component_value(summary.metric_values.get('dice'))}",
                f"bce: {self._format_component_value(summary.metric_values.get('bce'))}",
                f"iou_score: {self._format_component_value(summary.metric_values.get('iou_score'))}",
                f"dice_score: {self._format_component_value(summary.metric_values.get('dice_score'))}",
                f"polygon_bce_score: {self._format_component_value(summary.metric_values.get('polygon_bce_score'))}",
                f"overall_polygon_score: {self._format_component_value(summary.metric_values.get('overall_polygon_score'))}",
            ]
        if metric_key in {
            "overall_point_score",
            "precision_score",
            "recall_score",
            "f1_score",
            "localization_score",
            "precision",
            "recall",
            "f1",
            "mean_localization_distance",
        }:
            return [
                f"precision: {self._format_component_value(summary.metric_values.get('precision'))}",
                f"recall: {self._format_component_value(summary.metric_values.get('recall'))}",
                f"f1: {self._format_component_value(summary.metric_values.get('f1'))}",
                f"mean_localization_distance: {self._format_component_value(summary.metric_values.get('mean_localization_distance'))}",
                f"tp: {self._format_component_value(summary.metric_values.get('tp'))}",
                f"fp: {self._format_component_value(summary.metric_values.get('fp'))}",
                f"fn: {self._format_component_value(summary.metric_values.get('fn'))}",
                f"precision_score: {self._format_component_value(summary.metric_values.get('precision_score'))}",
                f"recall_score: {self._format_component_value(summary.metric_values.get('recall_score'))}",
                f"f1_score: {self._format_component_value(summary.metric_values.get('f1_score'))}",
                f"localization_score: {self._format_component_value(summary.metric_values.get('localization_score'))}",
                f"overall_point_score: {self._format_component_value(summary.metric_values.get('overall_point_score'))}",
            ]
        parsed_metric = metric_key.split("::", 1) if "::" in str(metric_key) else None
        if parsed_metric is not None:
            family, model_id = parsed_metric
            confidence_row = summary.model_confidence.get(model_id) if summary.model_confidence is not None else None
            confidence_output_row = (
                getattr(summary, "model_confidence_output", {}).get(model_id)
                if getattr(summary, "model_confidence_output", None) is not None
                else None
            )
            model_name = self._model_display_name(state, model_id)
            if family == "model_confidence" and confidence_row is not None:
                if hasattr(confidence_row, "mean_object_confidence"):
                    return [
                        f"model: {model_name}",
                        f"frame_uncertainty_score: {self._format_component_value(getattr(confidence_row, 'frame_uncertainty_score', None))}",
                        f"summary_metric: {self._format_component_value(getattr(confidence_row, 'summary_metric', None))}",
                        f"mean_uncertainty: {self._format_component_value(getattr(confidence_row, 'mean_uncertainty', None))}",
                        f"low_conf_fraction: {self._format_component_value(getattr(confidence_row, 'low_conf_fraction', None))}",
                        f"worst_tail_uncertainty: {self._format_component_value(getattr(confidence_row, 'worst_tail_uncertainty', None))}",
                        f"largest_low_conf_component: {self._format_component_value(getattr(confidence_row, 'largest_low_conf_component', None))}",
                        f"mean_object_confidence: {self._format_component_value(getattr(confidence_row, 'mean_object_confidence', None))}",
                        f"uncertain_support_fraction: {self._format_component_value(getattr(confidence_row, 'uncertain_support_fraction', None))}",
                        f"top_uncertainty_mean: {self._format_component_value(getattr(confidence_row, 'top_uncertainty_mean', None))}",
                        f"largest_uncertain_region_fraction: {self._format_component_value(getattr(confidence_row, 'largest_uncertain_region_fraction', None))}",
                        f"mean_core_confidence: {self._format_component_value(getattr(confidence_row, 'mean_core_confidence', None))}",
                        f"mean_boundary_uncertainty: {self._format_component_value(getattr(confidence_row, 'mean_boundary_uncertainty', None))}",
                        f"mean_weighted_confidence: {self._format_component_value(getattr(confidence_row, 'mean_weighted_confidence', None))}",
                        f"mean_object_probability: {self._format_component_value(getattr(confidence_row, 'mean_object_probability', None))}",
                        f"uncertain_fraction: {self._format_component_value(getattr(confidence_row, 'uncertain_fraction', None))}",
                        f"mean_transition_width: {self._format_component_value(getattr(confidence_row, 'mean_transition_width', None))}",
                        f"polygon_count: {self._format_component_value(getattr(confidence_row, 'polygon_count', None))}",
                    ]
                return [
                    f"model: {model_name}",
                    f"frame_uncertainty_score: {self._format_component_value(getattr(confidence_row, 'frame_uncertainty_score', None))}",
                    f"mean_uncertainty: {self._format_component_value(getattr(confidence_row, 'mean_uncertainty', None))}",
                    f"low_conf_fraction: {self._format_component_value(getattr(confidence_row, 'low_conf_fraction', None))}",
                    f"worst_tail_uncertainty: {self._format_component_value(getattr(confidence_row, 'worst_tail_uncertainty', None))}",
                    f"largest_low_conf_component: {self._format_component_value(getattr(confidence_row, 'largest_low_conf_component', None))}",
                    f"mean_point_confidence: {self._format_component_value(getattr(confidence_row, 'mean_point_confidence', None))}",
                    f"uncertain_support_fraction: {self._format_component_value(getattr(confidence_row, 'uncertain_support_fraction', None))}",
                    f"top_uncertainty_mean: {self._format_component_value(getattr(confidence_row, 'top_uncertainty_mean', None))}",
                    f"largest_uncertain_region_fraction: {self._format_component_value(getattr(confidence_row, 'largest_uncertain_region_fraction', None))}",
                    f"mean_center_confidence: {self._format_component_value(getattr(confidence_row, 'mean_center_confidence', None))}",
                    f"mean_local_confidence: {self._format_component_value(getattr(confidence_row, 'mean_local_confidence', None))}",
                    f"mean_point_probability: {self._format_component_value(getattr(confidence_row, 'mean_point_probability', None))}",
                    f"mean_point_contrast: {self._format_component_value(getattr(confidence_row, 'mean_point_contrast', None))}",
                    f"point_count: {self._format_component_value(getattr(confidence_row, 'point_count', None))}",
                ]
            if family == "model_output_confidence" and confidence_output_row is not None:
                return [
                    f"model: {model_name}",
                    f"frame_uncertainty_score: {self._format_component_value(getattr(confidence_output_row, 'frame_uncertainty_score', None))}",
                    f"mean_confidence: {self._format_component_value(getattr(confidence_output_row, 'mean_confidence', None))}",
                    f"mean_uncertainty: {self._format_component_value(getattr(confidence_output_row, 'mean_uncertainty', None))}",
                    f"uncertain_fraction: {self._format_component_value(getattr(confidence_output_row, 'uncertain_fraction', None))}",
                    f"top_uncertainty_mean: {self._format_component_value(getattr(confidence_output_row, 'top_uncertainty_mean', None))}",
                    f"largest_uncertain_region_fraction: {self._format_component_value(getattr(confidence_output_row, 'largest_uncertain_region_fraction', None))}",
                    f"min_confidence: {self._format_component_value(getattr(confidence_output_row, 'min_confidence', None))}",
                    f"max_confidence: {self._format_component_value(getattr(confidence_output_row, 'max_confidence', None))}",
                ]
            if family == "model_uncertain_fraction" and confidence_row is not None:
                return [
                    f"model: {model_name}",
                    f"uncertain_fraction: {self._format_component_value(getattr(confidence_row, 'uncertain_fraction', None))}",
                    f"mean_boundary_uncertainty: {self._format_component_value(getattr(confidence_row, 'mean_boundary_uncertainty', None))}",
                    f"mean_transition_width: {self._format_component_value(getattr(confidence_row, 'mean_transition_width', None))}",
                    f"mean_core_confidence: {self._format_component_value(getattr(confidence_row, 'mean_core_confidence', None))}",
                ]
            if family == "model_point_contrast" and confidence_row is not None:
                return [
                    f"model: {model_name}",
                    f"mean_point_contrast: {self._format_component_value(getattr(confidence_row, 'mean_point_contrast', None))}",
                    f"mean_local_confidence: {self._format_component_value(getattr(confidence_row, 'mean_local_confidence', None))}",
                    f"mean_center_confidence: {self._format_component_value(getattr(confidence_row, 'mean_center_confidence', None))}",
                    f"point_count: {self._format_component_value(getattr(confidence_row, 'point_count', None))}",
                ]
        return []

    def _overall_score_style(self, value: float | None) -> str:
        return self._metric_score_style(value, "overall_frame_score")

    def _overall_score_text(self, value: float | None) -> str:
        return self._metric_score_text(value, "overall_frame_score")

    def _show_progress_bar(
        self, *, visible: bool, current: int = 0, total: int = 0, key: str = "", format_text: str | None = None
    ) -> None:
        from time import monotonic

        if not visible:
            self._pending_progress = None
            timer = self.__dict__.get("_progress_bar_timer")
            if timer is not None:
                timer.stop()
            self.build_progress.hide()
            self.build_progress.setRange(0, 1)
            self.build_progress.setValue(0)
            self._active_progress_started_at = 0.0
            self._run_buttons_progress_mark = None
            return
        if not getattr(self, "_active_progress_started_at", 0.0):
            self._active_progress_started_at = monotonic()
        self._active_progress_current = int(current)
        self._active_progress_total = int(total)
        self._active_progress_key = str(key or "")
        if total > 0:
            self.build_progress.setRange(0, total)
            self.build_progress.setValue(min(current, total))
            self.build_progress.setFormat(
                format_text or self._progress_format_text(current, total, key)
            )
        else:
            self.build_progress.setRange(0, 0)
            self.build_progress.setFormat(format_text or self._progress_format_text(current, total, key) or "Working...")
        self.build_progress.setToolTip(key)
        self.build_progress.show()
        worker = getattr(self, "_worker", None)
        paused = worker is not None and bool(getattr(worker, "paused", False))
        if paused:
            self.build_progress.setFormat(self._t("run.paused_progress", progress=self.build_progress.text()))
        # The run buttons show only the percent of a running job: they are synced when it or the
        # job's state changes, or after a second, not on every progress tick of every worker
        # (thousands per run, each restyling the buttons).
        percent = int(round(100.0 * current / total)) if total > 0 else None
        mark = (percent, paused, id(worker))
        now = monotonic()
        if mark != getattr(self, "_run_buttons_progress_mark", None) or now - float(getattr(self, "_run_buttons_synced_at", 0.0)) >= 1.0:
            self._run_buttons_progress_mark = mark
            self._run_buttons_synced_at = now
            self._sync_run_buttons()

    def _compact_folder_label(self, folder: FolderSpec | None) -> tuple[str, str]:
        if folder is None:
            return "not set", ""
        path = folder.path
        tail = path.name
        parent = path.parent.name if path.parent != path else ""
        short = f"{parent}/{tail}" if parent else tail
        return short, str(path)

    @staticmethod
    def _compact_path_text(path_text: str | None) -> str:
        if not path_text:
            return ""
        path = Path(str(path_text))
        tail = path.name or str(path)
        parent = path.parent.name if path.parent != path else ""
        return f"{parent}/{tail}" if parent else tail

    def _add_folder(self) -> None:
        if self._worker_thread is not None:
            return
        folder = QFileDialog.getExistingDirectory(self._view, self._t("dialog.select_model_folder"))
        if not folder:
            return
        folder_path = Path(folder)
        if not self._folder_has_supported_images(folder_path):
            QMessageBox.warning(
                self._view,
                self._t("dialog.warning_title"),
                f"Folder has no supported images: {folder_path}",
            )
            return
        item = self._append_folder_item(folder_path, checked=True)
        self._fill_confidence_from_same_folder(item, folder_path)
        self.folder_list.setCurrentItem(item)
        self._refresh_folder_rows()
        self._refresh_pair_matrix()
        self._sync_action_buttons()

    def _frame_naming(self):
        from ..core.frame_naming import DEFAULT_FRAME_NAMING

        service = getattr(self, "_settings_service", None)
        if service is None or not hasattr(service, "load_frame_naming"):
            return DEFAULT_FRAME_NAMING
        return service.load_frame_naming()

    def _fill_confidence_from_same_folder(self, item: QListWidgetItem, folder_path: Path) -> None:
        """A folder that holds both masks and confidence maps is its own confidence folder."""

        if str(item.data(FOLDER_CONFIDENCE_ROLE) or "").strip():
            return
        naming = self._frame_naming()
        if not naming.confidence_suffix:
            return
        try:
            found = any(
                path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSION_SET and naming.is_confidence_file(path)
                for path in Path(folder_path).iterdir()
            )
        except OSError:
            return
        if not found:
            return
        item.setData(FOLDER_CONFIDENCE_ROLE, str(folder_path))
        # The confidence row opens, so the operator sees the folder it took.
        item.setData(FOLDER_CONFIDENCE_EXPANDED_ROLE, True)

    def _clear_folders(self) -> None:
        self.folder_list.clear()
        self._comparison_pair_operations.clear()
        self._pair_defaults_initialized = False
        self._refresh_folder_rows()
        self._refresh_pair_matrix()
        self._sync_action_buttons()

    def _current_app_mode(self) -> str:
        combo = getattr(self, "app_mode_combo", None)
        if combo is None:
            return "validation"
        try:
            return str(combo.currentData() or "validation")
        except RuntimeError:
            # Widget already deleted (tests closing the window while a QTimer is pending).
            return "validation"

    def _on_build_requested(self) -> None:
        state = self._current_tab_state()
        active_model_count = len(self._checked_model_specs())
        if state is None or active_model_count >= self._required_model_count_for_build():
            self._start_build()
            return
        self._apply_pending_display_controls(state)
        ok = self._apply_tab_visual_settings(state, reset_view=True, update_histograms=False)
        if not ok:
            return
        self._sync_action_buttons()

    def _on_app_mode_requested(self, mode: str) -> None:
        """The setup panel's switch: cell inspection has one analysis, validation picks it from the sources."""

        if str(mode) == "grid_inspection":
            profile = AnalysisProfileKind.GRID_DEFECTS
        else:
            profile = self._auto_validation_profile()
        self._on_analysis_profile_changed(profile.value)

    def _auto_validation_profile(self) -> AnalysisProfileKind:
        specs = self._checked_model_specs()
        confidence_count = sum(1 for spec in specs if spec.prob_folder is not None)
        # One folder of chip photos (not network masks) gets the heuristic check.
        photo_source = (
            len(specs) == 1
            and confidence_count == 0
            and folder_holds_photos(specs[0].mask_folder, self._frame_naming())
        )
        return auto_validation_profile(
            len(specs), confidence_count, self._analysis_profile, photo_source=photo_source
        )

    def _sync_auto_validation_profile(self, is_busy: bool) -> None:
        """Follow the checked sources while in validation; a running analysis keeps its profile."""

        if is_busy or self._auto_profile_syncing or self._current_app_mode() != "validation":
            return
        profile = self._auto_validation_profile()
        if profile == self._analysis_profile:
            return
        self._auto_profile_syncing = True
        try:
            self._on_analysis_profile_changed(profile.value)
        finally:
            self._auto_profile_syncing = False

    def _on_app_mode_changed(self) -> None:
        mode = self._current_app_mode()
        if analysis_profile_definition(self._analysis_profile).app_mode != mode:
            # The mode was set directly (restore, tests): bring the profile in line with it.
            self._on_app_mode_requested(mode)
            return
        self._app_mode_refresh_generation += 1
        refresh_generation = int(self._app_mode_refresh_generation)
        if hasattr(self._view, "_set_app_mode"):
            self._view._set_app_mode(mode)
        if mode == "grid_inspection":
            self._later(0, lambda g=refresh_generation: self._refresh_grid_inspection_mode_view_deferred(g))
        self._sync_action_buttons()

    def _refresh_grid_inspection_mode_view_deferred(self, generation: int) -> None:
        if generation != self._app_mode_refresh_generation:
            return
        try:
            if self._current_app_mode() != "grid_inspection":
                return
            self._refresh_grid_inspection_mode_view()
        except RuntimeError:
            # Parent window torn down before the deferred refresh runs.
            return
        except Exception as error:
            try:
                QMessageBox.critical(self._view, self._t("dialog.warning_title"), str(error))
            except RuntimeError:
                return

    def _refresh_grid_inspection_mode_view(self) -> None:
        if not hasattr(self, "grid_inspection_matrix_view"):
            return
        state = self._current_tab_state()
        if state is None or not getattr(state.build_result, "records", None):
            self._close_detached_matrix_windows()
            self._sync_grid_inspection_layer_tabs(None)
            for view in self._grid_inspection_views().values():
                view.set_grid_inspection_payloads({}, enabled=False)
                view.set_highlighted_record_keys(set())
                view.set_records([], sort_mode="name", reset_view=True)
            self._sync_grid_reference_controls(None)
            self._refresh_grid_inspection_errors_panel(None)
            self._sync_grid_inspection_matrix_selector(None)
            return
        views = self._grid_inspection_views()
        self._sync_grid_inspection_matrix_selector(state)
        # When we already have multi-model payloads stored, re-project them for the active selection.
        projected = bool(getattr(state, "grid_inspection_payloads_by_model", None))
        if projected:
            self._apply_grid_inspection_active_layer_view(state, streaming=False)
        self._sync_grid_inspection_layer_tabs(state)
        state.matrix_layer_signature = self._matrix_layer_signature(state)
        for view in views.values():
            view.set_layout_config(self._matrix_layout_config(state))
            view.set_excluded_record_keys(set(state.excluded_record_keys))
            view.set_grid_inspection_visual_mode(True)
            view.set_gradient_preset(state.gradient_name or DEFAULT_GRADIENT_NAME)
            view.set_score_view_mode(
                str(
                    state.matrix_score_view_mode
                    or self.matrix_score_view_combo.currentData()
                    or DEFAULT_MATRIX_SCORE_VIEW_MODE
                )
            )
            view.set_cell_size(int(getattr(state, "cell_size", DEFAULT_CELL_SIZE)))
        self._apply_grid_matrix_fill_mode(getattr(state, "grid_matrix_fill_mode", None))
        grid_full_matrix_check = getattr(self, "grid_inspection_percentile_full_matrix_check", None)
        if grid_full_matrix_check is not None:
            state.percentile_filter_full_matrix = bool(grid_full_matrix_check.isChecked())
        grid_correlation_limit_spin = getattr(self, "grid_inspection_correlation_limit_spin", None)
        if grid_correlation_limit_spin is not None:
            state.correlation_limit_spin = grid_correlation_limit_spin
            state.correlation_limit = self._correlation_limit_for_state(state)
        layer_payloads = getattr(state, "grid_inspection_payloads_by_layer", {}) or {}
        active_layer = str(getattr(state, "grid_inspection_layer", "confidence") or "confidence")
        if not layer_payloads and getattr(state, "grid_inspection_payload_by_key", None):
            layer_payloads = {active_layer: dict(state.grid_inspection_payload_by_key)}
        # Projected path already wrote the processed unified map; do not replace it with a raw layer.
        # When projection no-ops (empty matrix selection) or there is no by_model, fill from layers so
        # a batch project with payload_by_key={} still gets a list that matches the matrix.
        payload_empty = not (getattr(state, "grid_inspection_payload_by_key", None) or {})
        if (not projected) or payload_empty:
            if bool(getattr(state, "grid_inspection_results_ready", False)) and layer_payloads:
                keys = {key for layer in layer_payloads.values() if isinstance(layer, dict) for key in layer}
                state.grid_inspection_payload_by_key = (
                    self._unified_grid_payloads_for_keys(layer_payloads, keys) if keys else {}
                )
            elif not projected:
                # Results are not ready: keep the list empty rather than pointing at a raw layer.
                state.grid_inspection_payload_by_key = {}
        records = list(self._display_records_for_state(state))
        highlight_keys = self._matrix_highlight_keys_for_state(state)
        for layer_key, view in views.items():
            if not projected:
                payloads = (
                    dict(layer_payloads.get(layer_key, {}) or {})
                    if bool(getattr(state, "grid_inspection_results_ready", False))
                    else {}
                )
                view.set_grid_inspection_payloads(payloads, enabled=True)
            # Projected results stay: the «unified» matrix has no layer of its own to take them from
            # (it showed grey after a mode switch or an opened project).
            view.set_highlighted_record_keys(highlight_keys)
            view.set_records(records, sort_mode="name", reset_view=True)
            if projected:
                view.finalize_grid_inspection_payloads()
        self._sync_grid_reference_controls(state)
        self._update_grid_calibration_status()
        # When projected, apply_* already refreshed detached windows once — avoid a second pass.
        if not projected:
            self._refresh_all_detached_matrix_windows()
        self._later(50, lambda s=state: self._finish_grid_inspection_summary_refresh(s))

    def _grid_inspection_error_type(self, status: str, reasons: tuple[str, ...]) -> str:
        from ..ui.ui_constants import grid_display_error_type

        return grid_display_error_type(reasons) or str(status or "broken")

    def _grid_inspection_error_type_labels(self) -> dict[str, str]:
        labels = {str(value): self._t(label_key) for label_key, value in GRID_INSPECTION_ERROR_TYPE_OPTIONS}
        labels.update(
            {
                "broken": self._t("grid_status.broken"),
                "suspicious": self._t("grid_status.broken"),
                "artifact": self._t("grid_status.broken"),
            }
        )
        return labels

    def _grid_inspection_error_type_label(self, error_type: str, labels: dict[str, str] | None = None) -> str:
        """``labels``: _grid_inspection_error_type_labels() made once for a whole list (it translates
        every type, which per row of a list of hundreds was most of a refresh)."""

        labels = self._grid_inspection_error_type_labels() if labels is None else labels
        return labels.get(str(error_type), str(error_type or self._t("grid_error.defect")))

    def _grid_inspection_error_filter(self) -> str:
        combo = getattr(self, "grid_inspection_error_filter", None)
        if combo is None:
            return "all"
        value = str(combo.currentData() or "all")
        # Unknown / removed keys (e.g. conductor_zone after it left the list filter) act as All.
        if combo.findData(value) < 0:
            return "all"
        return value

    def _grid_inspection_error_filter_matches(self, payload: dict[str, object], filter_key: str) -> bool:
        if str(filter_key or "all") == "all":
            return True
        error_type = str(payload.get("error_type") or "")
        reasons = {str(reason) for reason in payload.get("reasons", ()) or ()}
        return error_type == filter_key or str(filter_key) in reasons

    def _hide_dirt_errors_enabled(self) -> bool:
        check = getattr(self, "grid_inspection_hide_dirt_errors_check", None)
        return bool(check.isChecked()) if check is not None else False

    def _set_hide_dirt_errors(self, enabled: bool) -> None:
        check = getattr(self, "grid_inspection_hide_dirt_errors_check", None)
        if check is None:
            return
        blocker = QSignalBlocker(check)
        check.setChecked(bool(enabled))
        del blocker

    def _dirt_regions_for_error_slot(self, state: ExtendMatrixTabState | None, source: int, record_key: str) -> tuple:
        dirt = getattr(self, "_dirt_controller", None)
        if dirt is None or not dirt.has_results():
            return ()
        pair_only = int(source) == 1
        ctx = getattr(self, "_dirt_filter_refresh_context", None)
        if isinstance(ctx, _DirtFilterRefreshContext):
            cache_key = ("slot", id(state), pair_only, str(record_key))
            cached = ctx.regions_cache.get(cache_key)
            if cached is not None:
                return cached
            regions = dirt.regions_for_frame(record_key, state=state, pair_only=pair_only)
            ctx.regions_cache[cache_key] = regions
            return regions
        return dirt.regions_for_frame(record_key, state=state, pair_only=pair_only)

    def _dirt_regions_for_matrix_selection(
        self,
        state: ExtendMatrixTabState | None,
        selection: str,
        record_key: str,
        *,
        pair_only: bool = False,
    ) -> tuple:
        """Dirty regions for hide-in-dirt / narrowing, keyed by the matrix selection (tab or window)."""

        dirt = getattr(self, "_dirt_controller", None)
        if dirt is None or not dirt.has_results() or not record_key:
            return ()
        from ..core.dirt_error_link import combine_dirt_regions

        ctx = getattr(self, "_dirt_filter_refresh_context", None)
        cache_key = ("sel", str(selection or ""), bool(pair_only), str(record_key))
        if isinstance(ctx, _DirtFilterRefreshContext):
            cached = ctx.regions_cache.get(cache_key)
            if cached is not None:
                return cached

        pair = self._grid_pair(selection) if selection else None
        if pair is not None:
            regions = dirt.regions_for_pair(pair.first_id, pair.second_id, record_key)
        else:
            model_id = self._model_id_for_matrix_selection(selection)
            if not model_id:
                regions = ()
            elif pair_only:
                seen: list[str] = []
                for candidate in self._grid_conflict_pairs():
                    if model_id in (candidate.first_id, candidate.second_id):
                        for mid in (candidate.first_id, candidate.second_id):
                            if mid not in seen:
                                seen.append(str(mid))
                regions = (
                    combine_dirt_regions(*(dirt.result_for(mid, record_key) for mid in seen)) if seen else ()
                )
            else:
                regions = combine_dirt_regions(dirt.result_for(model_id, record_key))
        if isinstance(ctx, _DirtFilterRefreshContext):
            ctx.regions_cache[cache_key] = regions
        return regions

    def _refresh_after_dirt_filter_change(self, *, refresh_detached: bool | None = None) -> None:
        cache = self.__dict__.get("_grid_error_cells_by_result")
        if isinstance(cache, dict):
            cache.clear()
        self._reset_grid_errors_stream()
        state = self._current_tab_state() if hasattr(self, "matrix_tabs") else None
        # Full window rebuild only when hide-in-dirt is on (payloads change) or the toggle asked for it.
        # With hide-dirt off, dirt chrome already reaches windows via refresh_views → _apply_dirt_to_detached….
        want_detached = bool(self._hide_dirt_errors_enabled()) if refresh_detached is None else bool(refresh_detached)
        self._begin_dirt_filter_refresh(state)
        try:
            if state is not None and bool(getattr(state, "grid_inspection_results_ready", False)):
                if self._shown_grid_pair(state) is not None:
                    self._apply_grid_pair_view(state, streaming=False, refresh_detached=False)
                    if want_detached:
                        self._refresh_detached_matrix_windows_for_dirt_filter()
                else:
                    self._rebuild_unified_grid_view(state)
                    self._refresh_grid_inspection_errors_panel(state, force_full=True)
                    self._schedule_metric_histogram_update(state)
                    if want_detached:
                        self._refresh_detached_matrix_windows_for_dirt_filter()
            elif want_detached:
                self._refresh_detached_matrix_windows_for_dirt_filter()
            dirt = getattr(self, "_dirt_controller", None)
            if dirt is not None:
                for dialog in list(getattr(self, "_details_dialogs", ()) or ()):
                    dirt.update_dialog(dialog)
        finally:
            self._end_dirt_filter_refresh()

    def _on_hide_dirt_errors_toggled(self, _checked: bool) -> None:
        # Toggle always rebuilds windows: turning hide-dirt off must restore hidden cells.
        self._refresh_after_dirt_filter_change(refresh_detached=True)
        self._persist_state()

    def _on_dirt_results_changed(self) -> None:
        self._refresh_after_dirt_filter_change()

    def _iter_grid_inspection_error_rows(self, state: ExtendMatrixTabState | None):
        """(record key, record name, cell row of _grid_error_cells) of every listed defect cell."""

        for _source, record_key, record_name, _result, rows in self._iter_grid_inspection_error_slots(state):
            for row in rows:
                yield record_key, record_name, row

    def _grid_error_frame_filter(self, state: ExtendMatrixTabState) -> tuple[set[str], set[str] | None]:
        """Frame filters of the error list: keys left out, and the keys shown (None: all)."""

        excluded_keys = {str(key) for key in self._excluded_record_keys_for_state(state)}
        visible_keys: set[str] | None = None
        if (
            state.percentile_filter_metric_key is not None and state.percentile_filter_bin_index is not None
        ) or state.correlation_filter_band in {"bad", "good"}:
            visible_keys = {str(record.key) for record in self._display_records_for_state(state)}
        shown_keys = getattr(state, "frame_set_participating", None)
        if shown_keys is not None:
            visible_keys = set(shown_keys) if visible_keys is None else visible_keys & set(shown_keys)
        return excluded_keys, visible_keys

    def _grid_error_listed_keys(self, state: ExtendMatrixTabState | None) -> set[str]:
        """Keys of the run's frames the frame filters of the error list keep."""

        if state is None:
            return set()
        excluded_keys, visible_keys = self._grid_error_frame_filter(state)
        return {
            str(record.key)
            for record in state.build_result.records
            if str(record.key) not in excluded_keys and (visible_keys is None or str(record.key) in visible_keys)
        }

    def _iter_grid_inspection_error_slots(self, state: ExtendMatrixTabState | None):
        """(source, record key, record name, result, rows of _grid_error_cells) of every listed frame."""

        if state is None or not bool(getattr(state, "grid_inspection_results_ready", False)):
            return
        excluded_keys, visible_keys = self._grid_error_frame_filter(state)
        records_by_key = {str(record.key): record for record in state.build_result.records}
        sources = [
            (0, key, result)
            for key, result in sorted(
                (getattr(state, "grid_inspection_payload_by_key", {}) or {}).items(), key=lambda item: str(item[0])
            )
        ]
        marks = (getattr(state, "grid_inspection_payloads_by_layer", {}) or {}).get(PAIR_MARKS_LAYER) or {}
        list_pair_marks = bool(marks) and self._class_conflict_selected()
        if list_pair_marks:
            # Conflicts with the other network of the shown layer's pairs.
            sources.extend((1, key, result) for key, result in sorted(marks.items(), key=lambda item: str(item[0])))
        self._prune_grid_error_cells_cache(len(sources))
        dirt = getattr(self, "_dirt_controller", None)
        dirt = dirt if dirt is not None and dirt.has_results() else None
        # The layers whose dirt applies are the same for every frame (looked up once, not per frame).
        dirt_layers = (
            {0: tuple(dirt.dirt_layers(state=state)), 1: tuple(dirt.dirt_layers(state=state, pair_only=True))}
            if dirt is not None
            else {}
        )
        from ..core.dirt_error_link import combine_dirt_regions

        for source, record_key, result in sources:
            if str(record_key) in excluded_keys:
                continue
            if visible_keys is not None and str(record_key) not in visible_keys:
                continue
            record = records_by_key.get(str(record_key))
            if record is None:
                continue
            record_name = str(getattr(record, "display_name", "") or record_key)
            dirt_regions = (
                combine_dirt_regions(*(dirt.result_for(layer, str(record_key)) for layer in dirt_layers[int(source)]))
                if dirt is not None and record_key
                else ()
            )
            rows = self._grid_error_cells(result, (source, str(record_key)), dirt_regions=dirt_regions)
            # Unified payloads also copy class_conflict for the matrix; keep each finding once in
            # the pair-marks branch (source 1), not again under the shown layer (source 0).
            if int(source) == 0 and list_pair_marks:
                rows = tuple(
                    row
                    for row in rows
                    if "class_conflict" not in (row[6] or ()) and str(row[7] or "") != "class_conflict"
                )
            yield int(source), str(record_key), record_name, result, rows

    @staticmethod
    def _grid_error_payload(record_key: str, record_name: str, row: tuple) -> dict[str, object]:
        index, cell_row, col, bbox, score, status, reasons, error_type, cluster_id, cluster_label, dirt_level = row
        return {
            "record_key": record_key,
            "record_name": record_name,
            "cell_index": index,
            "row": cell_row,
            "col": col,
            "bbox": bbox,
            "score": score,
            "status": status,
            "reasons": reasons,
            "error_type": error_type,
            "feature_cluster_id": cluster_id,
            "feature_cluster_label": cluster_label,
            "dirt_level": dirt_level,
        }

    def _iter_grid_inspection_error_payloads(self, state: ExtendMatrixTabState | None):
        for record_key, record_name, row in self._iter_grid_inspection_error_rows(state):
            yield self._grid_error_payload(record_key, record_name, row)

    def _grid_error_cells(self, result, slot: tuple | None = None, *, dirt_regions: tuple = (), keep: bool = True) -> tuple:
        """The cells of one frame result that are not normal, as the error list reads them.

        Results are not changed in place (a new result replaces an old one), so this is kept per
        result object: the list is rebuilt every second or two while a run streams in, and walking
        every cell of every frame (thousands of frames, hundreds of cells each) froze the window.
        ``slot`` (list, frame) is where the result is shown: a new result there replaces the old
        one in the cache, which then holds no result the window no longer has. ``keep`` False: a
        result read once (an export of a layer not shown) is not put in the cache.
        """

        refresh_ctx = getattr(self, "_dirt_filter_refresh_context", None)
        hide_in_dirt = (
            bool(refresh_ctx.hide_in_dirt)
            if isinstance(refresh_ctx, _DirtFilterRefreshContext)
            else self._hide_dirt_errors_enabled()
        )
        cache = self.__dict__.setdefault("_grid_error_cells_by_result", {})
        key = slot if slot is not None else ("id", id(result))
        entry = cache.get(key)
        if entry is not None and entry[0] is result and entry[1] == hide_in_dirt and entry[2] == dirt_regions:
            return entry[3]
        cell_dirt_level = None
        if dirt_regions:
            from ..core.dirt_error_link import cell_dirt_level as _cell_dirt_level

            cell_dirt_level = _cell_dirt_level
        items = []
        for index, cell in enumerate(getattr(result, "per_cell_results", getattr(result, "cells", ())) or ()):
            status = str(getattr(cell, "status", "") or "")
            reasons = tuple(str(reason) for reason in (getattr(cell, "reasons", ()) or ()))
            # Conductor zones are ignore regions, not defects: keep them out of the list/tree/export
            # even if a raw layer result is still stored in the payload map.
            if status in {"normal", "zone"} or reasons == ("conductor_zone",):
                continue
            # Cells without reasons are never in dirt, as in filter_frame_result_by_dirt
            # (matrix and frame window): they are never hidden.
            in_dirt_test = cell_dirt_level is not None and bool(reasons)
            dirt_level = cell_dirt_level(cell, dirt_regions) if in_dirt_test else ""
            if hide_in_dirt and dirt_level:
                continue
            feature_cluster_id = getattr(cell, "feature_cluster_id", None)
            items.append(
                (
                    int(index),
                    int(getattr(cell, "row", -1)),
                    int(getattr(cell, "col", getattr(cell, "column", -1))),
                    tuple(int(value) for value in (getattr(cell, "bbox", (0, 0, 1, 1)) or (0, 0, 1, 1))[:4]),
                    float(getattr(cell, "score", 0.0)),
                    status,
                    reasons,
                    self._grid_inspection_error_type(status, reasons),
                    None if feature_cluster_id is None else int(feature_cluster_id),
                    str(getattr(cell, "feature_cluster_label", "") or ""),
                    dirt_level,
                )
            )
        found = tuple(items)
        if keep:
            cache[key] = (result, hide_in_dirt, dirt_regions, found)
        return found

    def _prune_grid_error_cells_cache(self, live: int) -> None:
        """Drop the cache once it outgrows the results shown (frames of an earlier run)."""

        cache = self.__dict__.get("_grid_error_cells_by_result")
        if cache and len(cache) > 2 * int(live) + 4096:
            cache.clear()

    def _grid_inspection_error_payloads(self, state: ExtendMatrixTabState | None) -> list[dict[str, object]]:
        items = list(self._iter_grid_inspection_error_payloads(state))
        return sorted(
            items,
            key=lambda item: (
                -float(item.get("score", 0.0)),
                str(item.get("record_name", "")),
                int(item.get("cell_index", 0)),
            ),
        )

    def _reset_grid_errors_stream(self) -> None:
        """Forget the streaming top-N heap (new cell-check run or filter rebuild)."""

        # A tree being built for the old list is not shown.
        self._grid_error_tree_generation = int(self.__dict__.get("_grid_error_tree_generation", 0)) + 1

        self._grid_errors_stream = {
            "folded": {},  # (source, record_key) -> id(result)
            "heap": [],
            "total": 0,
            "filter": "all",
            "seq": 0,
        }

    def _rank_grid_inspection_error_rows(
        self,
        state: ExtendMatrixTabState | None,
        *,
        filter_key: str,
        only_slots: set[tuple[int, str]] | None = None,
        start_seq: int = 0,
    ) -> tuple[list[tuple[float, int, str, str, tuple]], int, dict[tuple[int, str], int]]:
        """Top defects for the errors panel: heap of ``GRID_INSPECTION_ERROR_LIST_LIMIT`` rows.

        ``only_slots`` limits the walk to new (source, key) pairs while a run streams; the caller
        merges into a kept heap. Returns (ranked heap entries, rows walked, slot->result id seen).
        """

        ranked: list[tuple[float, int, str, str, tuple]] = []
        total_count = 0
        seen: dict[tuple[int, str], int] = {}
        if state is None or not bool(getattr(state, "grid_inspection_results_ready", False)):
            return ranked, total_count, seen
        excluded_keys = self._excluded_record_keys_for_state(state)
        records_by_key = {str(record.key): record for record in state.build_result.records}
        visible_keys: set[str] | None = None
        if (
            state.percentile_filter_metric_key is not None and state.percentile_filter_bin_index is not None
        ) or state.correlation_filter_band in {"bad", "good"}:
            visible_keys = {str(record.key) for record in self._display_records_for_state(state)}
        shown_keys = getattr(state, "frame_set_participating", None)
        if shown_keys is not None:
            visible_keys = set(shown_keys) if visible_keys is None else visible_keys & set(shown_keys)
        sources = [
            (0, key, result)
            for key, result in sorted(
                (getattr(state, "grid_inspection_payload_by_key", {}) or {}).items(), key=lambda item: str(item[0])
            )
        ]
        marks = (getattr(state, "grid_inspection_payloads_by_layer", {}) or {}).get(PAIR_MARKS_LAYER) or {}
        list_pair_marks = bool(marks) and self._class_conflict_selected()
        if list_pair_marks:
            sources.extend((1, key, result) for key, result in sorted(marks.items(), key=lambda item: str(item[0])))
        self._prune_grid_error_cells_cache(len(sources))
        seq = int(start_seq)
        for source, record_key, result in sources:
            slot = (int(source), str(record_key))
            if only_slots is not None and slot not in only_slots:
                continue
            if str(record_key) in excluded_keys or (
                visible_keys is not None and str(record_key) not in visible_keys
            ):
                if only_slots is not None:
                    seen[slot] = id(result)
                continue
            record = records_by_key.get(str(record_key))
            if record is None:
                if only_slots is not None:
                    seen[slot] = id(result)
                continue
            seen[slot] = id(result)
            record_name = str(getattr(record, "display_name", "") or record_key)
            dirt_regions = self._dirt_regions_for_error_slot(state, source, str(record_key))
            for row in self._grid_error_cells(result, slot, dirt_regions=dirt_regions):
                # Same as _iter_grid_inspection_error_slots: pair marks own class_conflict once.
                if (
                    int(source) == 0
                    and list_pair_marks
                    and ("class_conflict" in (row[6] or ()) or str(row[7] or "") == "class_conflict")
                ):
                    continue
                total_count += 1
                if filter_key != "all" and row[7] != filter_key and filter_key not in row[6]:
                    continue
                entry = (row[4], -seq, str(record_key), record_name, row)
                seq += 1
                if len(ranked) < GRID_INSPECTION_ERROR_LIST_LIMIT:
                    heappush(ranked, entry)
                elif entry[:2] > ranked[0][:2]:
                    heapreplace(ranked, entry)
        return ranked, total_count, seen

    def _merge_grid_errors_stream_heap(
        self,
        heap: list[tuple[float, int, str, str, tuple]],
        additions: list[tuple[float, int, str, str, tuple]],
    ) -> list[tuple[float, int, str, str, tuple]]:
        for entry in additions:
            if len(heap) < GRID_INSPECTION_ERROR_LIST_LIMIT:
                heappush(heap, entry)
            elif entry[:2] > heap[0][:2]:
                heapreplace(heap, entry)
        return heap

    def _apply_grid_inspection_errors_panel(
        self,
        *,
        visible_items: list[dict[str, object]],
        total_count: int,
    ) -> None:
        error_list = getattr(self, "grid_inspection_error_list", None)
        counter = getattr(self, "grid_inspection_error_counter", None)
        if error_list is None or counter is None:
            return
        labels = self._grid_inspection_error_type_labels()
        error_list.blockSignals(True)
        error_list.setUpdatesEnabled(False)
        try:
            error_list.clear()
            for payload in visible_items:
                bbox = tuple(payload.get("bbox", (0, 0, 1, 1)) or (0, 0, 1, 1))
                label = self._grid_inspection_error_type_label(str(payload.get("error_type") or ""), labels)
                cluster_label = str(payload.get("feature_cluster_label") or "")
                cluster_text = f" | {cluster_label}" if cluster_label else ""
                dirt_level = str(payload.get("dirt_level") or "")
                dirt_tag = (
                    self._t("dirt.error_in_dirt", level=self._t(f"dirt.level.{dirt_level}"))
                    if dirt_level
                    else ""
                )
                dirt_text = f" | {dirt_tag}" if dirt_tag else ""
                text = (
                    f"{payload.get('record_name', '-')}\n"
                    f"{label} | score {float(payload.get('score', 0.0)):.2f} | "
                    f"r{int(payload.get('row', -1))} c{int(payload.get('col', -1))} | "
                    f"bbox {bbox}{cluster_text}{dirt_text}"
                )
                item = QListWidgetItem(text)
                item.setIcon(grid_inspection_error_type_icon(str(payload.get("error_type") or "")))
                item.setData(Qt.ItemDataRole.UserRole, dict(payload))
                # Explicit brushes: Win10 alternating-row palette can wash out stylesheet text.
                item.setForeground(QBrush(QColor("#edf3fb")))
                item.setBackground(QBrush(QColor("#11161d" if error_list.count() % 2 == 0 else "#18212b")))
                reason_text = ", ".join(str(reason) for reason in payload.get("reasons", ()) or ())
                tooltip_parts = [part for part in (reason_text, cluster_label, dirt_tag) if part]
                item.setToolTip(" | ".join(tooltip_parts) or label)
                error_list.addItem(item)
        finally:
            error_list.setUpdatesEnabled(True)
            error_list.blockSignals(False)
        counter.setText(self._t("grid_errors.counter", visible=len(visible_items), total=total_count))
        group = getattr(self, "grid_inspection_errors_group", None)
        if group is not None:
            # The count stays readable when the section is collapsed.
            title = self._t("grid_errors.group")
            group.setTitle(f"{title} · {total_count}" if total_count else title)
        self._schedule_grid_error_tree_refresh()

    def _refresh_grid_inspection_errors_panel(
        self, state: ExtendMatrixTabState | None = None, *, force_full: bool = False
    ) -> None:
        error_list = getattr(self, "grid_inspection_error_list", None)
        counter = getattr(self, "grid_inspection_error_counter", None)
        if error_list is None or counter is None or getattr(self, "_grid_errors_refresh_suppressed", False):
            return
        if state is None:
            state = self._current_tab_state()
        filter_key = str(self._grid_inspection_error_filter() or "all")
        streaming = bool(self._worker_thread is not None and self._active_compute_state is state)
        stream = getattr(self, "_grid_errors_stream", None)
        if stream is None:
            self._reset_grid_errors_stream()
            stream = self._grid_errors_stream

        use_incremental = (
            streaming
            and not force_full
            and filter_key == "all"
            and str(stream.get("filter") or "all") == "all"
        )
        if use_incremental:
            folded: dict = stream["folded"]
            stale = False
            pending: set[tuple[int, str]] = set()
            sources = [
                (0, key, result)
                for key, result in (getattr(state, "grid_inspection_payload_by_key", {}) or {}).items()
            ]
            marks = (getattr(state, "grid_inspection_payloads_by_layer", {}) or {}).get(PAIR_MARKS_LAYER) or {}
            if marks and self._class_conflict_selected():
                sources.extend((1, key, result) for key, result in marks.items())
            for source, record_key, result in sources:
                slot = (int(source), str(record_key))
                rid = id(result)
                previous = folded.get(slot)
                if previous is None:
                    pending.add(slot)
                elif previous != rid:
                    stale = True
                    break
            if not stale and pending:
                additions, added_total, seen = self._rank_grid_inspection_error_rows(
                    state,
                    filter_key="all",
                    only_slots=pending,
                    start_seq=int(stream.get("seq") or 0),
                )
                stream["heap"] = self._merge_grid_errors_stream_heap(list(stream.get("heap") or []), additions)
                stream["total"] = int(stream.get("total") or 0) + int(added_total)
                stream["seq"] = int(stream.get("seq") or 0) + max(1, int(added_total))
                folded.update(seen)
                ranked = list(stream["heap"])
                total_count = int(stream["total"])
                visible_items = [
                    self._grid_error_payload(entry[2], entry[3], entry[4])
                    for entry in sorted(ranked, key=lambda entry: (-entry[0], -entry[1]))
                ]
                self._apply_grid_inspection_errors_panel(visible_items=visible_items, total_count=total_count)
                return
            if not stale and folded and not pending:
                # Nothing new: keep the panel as is (counter already correct).
                return

        ranked, total_count, seen = self._rank_grid_inspection_error_rows(
            state, filter_key=filter_key, only_slots=None, start_seq=0
        )
        stream["folded"] = dict(seen)
        stream["heap"] = list(ranked)
        stream["total"] = int(total_count)
        stream["filter"] = filter_key
        stream["seq"] = int(total_count)
        visible_items = [
            self._grid_error_payload(entry[2], entry[3], entry[4])
            for entry in sorted(ranked, key=lambda entry: (-entry[0], -entry[1]))
        ]
        self._apply_grid_inspection_errors_panel(visible_items=visible_items, total_count=total_count)

    def _on_grid_inspection_error_filter_changed(self, *_args) -> None:
        self._reset_grid_errors_stream()
        self._refresh_grid_inspection_errors_panel(self._current_tab_state(), force_full=True)

    def _selected_grid_error_rows(self) -> list[dict]:
        """Rows of the error list the operator selected (Ctrl / Shift click select several)."""

        error_list = getattr(self, "grid_inspection_error_list", None)
        if error_list is None:
            return []
        rows = [item.data(Qt.ItemDataRole.UserRole) for item in error_list.selectedItems()]
        return [dict(row) for row in rows if isinstance(row, dict)]

    def _on_grid_inspection_error_context(self, point) -> None:
        """Right click in the error list: «Not an error → normal» for the selected objects."""

        error_list = self.grid_inspection_error_list
        under = error_list.itemAt(point)
        if under is not None and not under.isSelected():
            error_list.clearSelection()
            under.setSelected(True)
        rows = self._selected_grid_error_rows()
        if not rows:
            return
        menu = QMenu(error_list)
        norm = menu.addAction(self._t("bank_norm.menu", count=len(rows)))
        norm.setToolTip(self._t("bank_norm.menu_tooltip"))
        undo = menu.addAction(self._t("bank_norm.undo"))
        undo.setEnabled(self._bank_controller.can_undo())
        chosen = menu.exec(error_list.viewport().mapToGlobal(point))
        if chosen is norm:
            self._bank_controller.add_selection_to_norm(rows)
        elif chosen is undo:
            self._bank_controller.undo()

    def _on_grid_inspection_error_item_clicked(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        if QApplication.keyboardModifiers() & (
            Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
        ):
            # Ctrl / Shift click builds a selection of several objects; it opens no frame window.
            return
        self._open_grid_error_payload(item.data(Qt.ItemDataRole.UserRole))

    def _open_grid_error_payload(self, payload) -> None:
        if not isinstance(payload, dict):
            return
        state = self._current_tab_state()
        if state is None:
            return
        record_key = str(payload.get("record_key") or "")
        record = next((entry for entry in state.build_result.records if str(entry.key) == record_key), None)
        if record is None:
            return
        self.grid_inspection_matrix_view.select_record_by_key(record.key, ensure_visible=True)
        self._open_record_details(record, state, grid_focus=dict(payload))

    # «By dirt zones» view of the error list -----------------------------------------------------

    def _grid_error_view_mode(self) -> str:
        combo = getattr(self, "grid_inspection_error_view_combo", None)
        return str(combo.currentData() or "list") if combo is not None else "list"

    def _set_grid_error_view_mode(self, mode: str) -> None:
        """The view kept in a project (an unknown or missing one is «By type»); no rerun."""

        combo = getattr(self, "grid_inspection_error_view_combo", None)
        if combo is None:
            return
        index = combo.findData(str(mode or "list"))
        blocker = QSignalBlocker(combo)
        combo.setCurrentIndex(index if index >= 0 else combo.findData("list"))
        del blocker
        self._on_grid_error_view_changed()

    def _on_grid_error_view_changed(self, *_args) -> None:
        tree_mode = self._grid_error_view_mode() == "dirt_tree"
        error_list = getattr(self, "grid_inspection_error_list", None)
        tree = getattr(self, "grid_inspection_error_tree", None)
        if error_list is not None:
            error_list.setVisible(not tree_mode)
        if tree is not None:
            tree.setVisible(tree_mode)
        if tree_mode:
            self._refresh_grid_error_tree()

    def _schedule_grid_error_tree_refresh(self, delay_ms: int = 400) -> None:
        """The tree is rebuilt whole, so list refreshes that come in bursts (a filter change, a
        streaming run) are gathered into one rebuild."""

        if self._grid_error_view_mode() != "dirt_tree":
            return
        timer = self.__dict__.get("_grid_error_tree_timer")
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(lambda: self._refresh_grid_error_tree())
            self._grid_error_tree_timer = timer
        timer.start(int(delay_ms))

    def _grid_error_tree_streaming(self, state: ExtendMatrixTabState | None) -> bool:
        return bool(state is not None and self._worker_thread is not None and self._active_compute_state is state)

    def _grid_error_tree_snapshot(self, state: ExtendMatrixTabState | None):
        """What the tree is built from (dirt_error_tree.TreeSnapshot, None without a state) and the
        titles of every layer a node or a zone may name. Taken on the UI thread; results, list rows
        and dirt are never changed in place, so the snapshot only holds references."""

        from ..core.dirt_error_tree import TreeSlot, TreeSnapshot

        titles: dict[str, str] = {}
        if state is None:
            return None, titles
        for spec in tuple(getattr(state.build_result, "model_specs", ()) or ()):
            titles[str(spec.model_id)] = str(spec.display_name or spec.model_id)
        pair = self._shown_grid_pair(state)
        if pair is not None:
            shown_layer, shown_title = str(pair.key), self._grid_pair_label(pair)
        else:
            shown_layer = str(self._matrix_layer_model_id(state) or "")
            shown_title = titles.get(shown_layer, shown_layer) or self._t("grid_errors.group")
        titles[shown_layer] = shown_title
        titles[PAIR_MARKS_LAYER] = self._t("dirt.tree.pair_layer")
        dirt = getattr(self, "_dirt_controller", None)
        dirt = dirt if dirt is not None and dirt.has_results() else None
        dirt_layers = (
            {0: tuple(dirt.dirt_layers(state=state)), 1: tuple(dirt.dirt_layers(state=state, pair_only=True))}
            if dirt is not None
            else {}
        )
        slots = tuple(
            TreeSlot(
                int(source),
                str(record_key),
                str(record_name),
                result,
                tuple(rows),
                {name: dirt.result_for(name, record_key) for name in dirt_layers.get(int(source), ())},
            )
            for source, record_key, record_name, result, rows in self._iter_grid_inspection_error_slots(state)
        )
        snapshot = TreeSnapshot(
            shown_layer=shown_layer,
            shown_title=shown_title,
            pair_layer=PAIR_MARKS_LAYER,
            pair_title=titles[PAIR_MARKS_LAYER],
            filter_key=str(self._grid_inspection_error_filter() or "all"),
            dirt_known=dirt is not None,
            slots=slots,
        )
        return snapshot, titles

    def _grid_error_tree_inputs(self, state: ExtendMatrixTabState | None) -> dict[int, list]:
        """Frames of the error list with their errors (the list's filters applied) and dirt, by
        source (0: the shown layer or pair, 1: findings of the pairs the shown layer is in)."""

        from ..core.dirt_error_tree import tree_inputs

        snapshot, _titles = self._grid_error_tree_snapshot(state)
        return tree_inputs(snapshot) if snapshot is not None else {0: [], 1: []}

    @staticmethod
    def _grid_error_entries(record_key: str, result, rows, *, layer: str, source: int, filter_key: str) -> tuple:
        """Rows of _grid_error_cells passing the error type filter, as dirt_error_tree.ErrorEntry."""

        from ..core.dirt_error_tree import error_entries

        return error_entries(record_key, result, rows, layer=layer, source=source, filter_key=filter_key)

    def _grid_error_tree_layers(self, state: ExtendMatrixTabState | None) -> tuple[tuple, dict[str, str]]:
        """Layer nodes of the tree, built here and now, and the titles of the layers."""

        from ..core.dirt_error_tree import build_tree

        snapshot, titles = self._grid_error_tree_snapshot(state)
        return (build_tree(snapshot) if snapshot is not None else ()), titles

    # Lists with more rows are built off the UI thread (about 0.1 s of building on the UI thread).
    GRID_ERROR_TREE_SYNC_ROWS = 20000

    def _refresh_grid_error_tree(self, state: ExtendMatrixTabState | None = None, *, background: bool | None = None) -> None:
        """Rebuild the tree. While a run streams in it waits for the run's end (one rebuild then);
        a big list is built in a thread while the old tree stays on screen."""

        tree = getattr(self, "grid_inspection_error_tree", None)
        if tree is None or self._grid_error_view_mode() != "dirt_tree":
            return
        state = state if state is not None else self._current_tab_state()
        if self._grid_error_tree_streaming(state):
            tree.set_note(self._t("dirt.tree.after_run"))
            self._schedule_grid_error_tree_refresh(1000)
            return
        started = perf_counter()
        # A build still running is for an older request: its result is dropped when it comes.
        self._grid_error_tree_generation = int(self.__dict__.get("_grid_error_tree_generation", 0)) + 1
        snapshot, titles = self._grid_error_tree_snapshot(state)
        if background is None:
            background = snapshot is not None and snapshot.row_count > self.GRID_ERROR_TREE_SYNC_ROWS
        if background and snapshot is not None:
            tree.set_note(self._t("dirt.tree.updating"))
            self._start_grid_error_tree_build(snapshot, titles, state)
            return
        from ..core.dirt_error_tree import build_tree

        job = self.__dict__.get("_grid_error_tree_job")
        if job is not None:
            job["cancel"].set()
        layers = build_tree(snapshot) if snapshot is not None else ()
        self._show_grid_error_tree(layers, titles)
        _LOGGER.debug(
            "Dirt error tree: %d errors in %.0f ms",
            sum(layer.error_count for layer in layers),
            (perf_counter() - started) * 1000.0,
        )

    def _show_grid_error_tree(self, layers, titles: dict[str, str]) -> None:
        tree = getattr(self, "grid_inspection_error_tree", None)
        if tree is None:
            return
        labels = self._grid_inspection_error_type_labels()
        tree.set_layers(
            layers,
            layer_titles=titles,
            type_label=lambda error_type: self._grid_inspection_error_type_label(str(error_type or ""), labels),
        )

    def _start_grid_error_tree_build(self, snapshot, titles: dict[str, str], state) -> None:
        job = self.__dict__.get("_grid_error_tree_job")
        if job is not None:
            # One build at a time: the running one is stopped, the newest request follows it.
            job["cancel"].set()
            job["again"] = True
            return
        cancel = threading.Event()
        generation = int(self._grid_error_tree_generation)
        worker = _GridErrorTreeWorker(snapshot, generation, cancel)
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_grid_error_tree_built)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_grid_error_tree_thread_done)
        self._grid_error_tree_job = {
            "thread": thread, "worker": worker, "cancel": cancel, "titles": titles, "state": state,
            "generation": generation, "again": False, "started": perf_counter(),
        }
        # Tests wait for these threads to end (conftest), like for the other threads of the presenter.
        _PRESENTER_ORPHAN_THREADS.add((thread, worker))
        thread.start()

    @pyqtSlot(int, object)
    def _on_grid_error_tree_built(self, generation: int, layers) -> None:
        job = self.__dict__.get("_grid_error_tree_job")
        if job is None:
            return
        # Dropped when the filters changed again, a new run began or another tab or project is shown.
        if int(generation) != int(self.__dict__.get("_grid_error_tree_generation", 0)) or job["again"]:
            return
        if self._current_tab_state() is not job["state"] or self._grid_error_view_mode() != "dirt_tree":
            return
        if layers is None:
            # The build failed (logged): the old tree stays.
            tree = getattr(self, "grid_inspection_error_tree", None)
            if tree is not None:
                tree.set_note("")
            return
        self._show_grid_error_tree(layers, job["titles"])
        _LOGGER.debug(
            "Dirt error tree (thread): %d errors in %.0f ms",
            sum(layer.error_count for layer in layers),
            (perf_counter() - job["started"]) * 1000.0,
        )

    def _on_grid_error_tree_thread_done(self) -> None:
        job = self.__dict__.pop("_grid_error_tree_job", None)
        if job is None:
            return
        _PRESENTER_ORPHAN_THREADS.discard((job["thread"], job["worker"]))
        job["worker"].deleteLater()
        job["thread"].deleteLater()
        if job["again"]:
            self._refresh_grid_error_tree()

    def _stop_grid_error_tree_build(self) -> None:
        """The window closes: no rebuild is pending, a running one is stopped and waited for."""

        timer = self.__dict__.get("_grid_error_tree_timer")
        if timer is not None:
            timer.stop()
        self._grid_error_tree_generation = int(self.__dict__.get("_grid_error_tree_generation", 0)) + 1
        job = self.__dict__.get("_grid_error_tree_job")
        if job is None:
            return
        job["again"] = False
        job["cancel"].set()
        thread = job["thread"]
        if thread.isRunning():
            thread.wait(10000)
        if not thread.isRunning():
            self._on_grid_error_tree_thread_done()

    def _on_grid_error_tree_error_clicked(self, payload) -> None:
        if QApplication.keyboardModifiers() & (
            Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
        ):
            return
        self._open_grid_error_payload(payload)

    def _on_grid_error_tree_zone_clicked(self, record_key: str, _layer: str, region) -> None:
        state = self._current_tab_state()
        if state is None or region is None:
            return
        record = next((entry for entry in state.build_result.records if str(entry.key) == str(record_key)), None)
        if record is None:
            return
        self.grid_inspection_matrix_view.select_record_by_key(record.key, ensure_visible=True)
        dialogs = getattr(self, "_details_dialogs", None)
        before = len(dialogs) if dialogs is not None else 0
        self._open_record_details(record, state)
        dialogs = getattr(self, "_details_dialogs", None) or []
        if len(dialogs) > before:
            dialogs[-1].focus_dirt_zone(str(record_key), region)

    def _on_grid_inspection_record_selected(self, record: FrameRecord | None) -> None:
        state = self._current_tab_state()
        if state is not None:
            self._update_matrix_preview(state, record)

    def _on_grid_inspection_record_activated(self, record: FrameRecord | None) -> None:
        if record is None:
            return
        state = self._current_tab_state()
        if state is None:
            return
        self._open_record_details(record, state)

    def _grid_inspection_selected_records(self, fallback_record: FrameRecord | None = None) -> tuple[FrameRecord, ...]:
        if not hasattr(self, "grid_inspection_matrix_view"):
            return (fallback_record,) if fallback_record is not None else ()
        selected: tuple[FrameRecord, ...] = tuple()
        try:
            selected = tuple(self.grid_inspection_matrix_view.selected_records())
        except Exception:
            selected = tuple()
        if selected:
            return selected
        if fallback_record is not None:
            return (fallback_record,)
        return tuple()

    def _grid_inspection_export_selected_records(self, state: ExtendMatrixTabState) -> tuple[FrameRecord, ...]:
        selected_by_key: dict[str, FrameRecord] = {}
        state_selected_records: tuple[FrameRecord, ...] = tuple()
        try:
            state_selected_records = tuple(state.matrix_view.selected_records()) if state is not None else tuple()
        except Exception:
            state_selected_records = tuple()
        for source_records in (self._grid_inspection_selected_records(), state_selected_records):
            for record in source_records:
                key = str(getattr(record, "key", "") or "")
                if key and key not in selected_by_key:
                    selected_by_key[key] = record
        return tuple(selected_by_key.values())

    def _grid_inspection_record_by_key(self, state: ExtendMatrixTabState | None, key: str | None) -> FrameRecord | None:
        if state is None or not key:
            return None
        target_key = str(key)
        for record in getattr(state.build_result, "records", ()) or ():
            if str(getattr(record, "key", "") or "") == target_key:
                return record
        return None

    def _grid_inspection_reference_records(self, state: ExtendMatrixTabState | None) -> tuple[FrameRecord, ...]:
        if state is None:
            return ()
        keys = tuple(getattr(state, "grid_inspection_reference_record_keys", ()) or ())
        by_key = {str(getattr(record, "key", "") or ""): record for record in getattr(state.build_result, "records", ()) or ()}
        return tuple(by_key[key] for key in keys if key in by_key)

    def _grid_inspection_reference_display_name(self, record: FrameRecord | None) -> str:
        if record is None:
            return ""
        return str(getattr(record, "display_name", "") or getattr(record, "key", "") or "")

    def _sync_grid_reference_controls(self, state: ExtendMatrixTabState | None = None) -> None:
        keys = tuple(getattr(state, "grid_inspection_reference_record_keys", ()) or ()) if state is not None else ()
        records = self._grid_inspection_reference_records(state)
        label = getattr(self, "grid_reference_frame_label", None)
        if label is not None:
            if not keys:
                label.setText(self._t("grid_reference.none"))
            elif len(records) == len(keys):
                label.setText(self._t("grid_reference.selected_count", count=len(records)))
            else:
                label.setText(
                    self._t("grid_reference.selected_missing", count=len(records), missing=len(keys) - len(records))
                )
        clear_button = getattr(self, "grid_reference_frame_clear_button", None)
        if clear_button is not None:
            clear_button.setEnabled(bool(keys))
        single = str(getattr(records[0], "key", "") or "") if len(records) == 1 else None
        for view in self._grid_inspection_views().values():
            if hasattr(view, "set_reference_key"):
                view.set_reference_key(single)

    def _add_grid_reference_records(self, state: ExtendMatrixTabState, records) -> int:
        keys = list(getattr(state, "grid_inspection_reference_record_keys", ()) or ())
        added = 0
        for record in records:
            key = str(getattr(record, "key", "") or "")
            if key and key not in keys:
                keys.append(key)
                added += 1
        state.grid_inspection_reference_record_keys = tuple(keys)
        self._sync_grid_reference_controls(state)
        return added

    def _on_grid_reference_select_requested(self) -> None:
        state = self._current_tab_state()
        if state is None:
            return
        records = list(self._grid_inspection_export_selected_records(state))
        if not records:
            for view in (getattr(self, "grid_inspection_matrix_view", None), getattr(state, "matrix_view", None)):
                if view is None or not hasattr(view, "current_record"):
                    continue
                try:
                    record = view.current_record()
                except Exception:
                    record = None
                if record is not None:
                    records = [record]
                    break
        if not records:
            QMessageBox.information(self._view, self._t("dialog.info_title"), self._t("grid_reference.select_one"))
            return
        self._add_grid_reference_records(state, records)

    def _on_grid_reference_folder_requested(self) -> None:
        state = self._current_tab_state()
        if state is None:
            return
        folder = QFileDialog.getExistingDirectory(self._view, self._t("grid_reference.folder_title"))
        if not folder:
            return
        matched = self._grid_reference_records_from_folder(state, Path(folder))
        if not matched:
            QMessageBox.information(self._view, self._t("dialog.info_title"), self._t("grid_reference.folder_none"))
            return
        self._add_grid_reference_records(state, matched)

    def _grid_reference_records_from_folder(self, state: ExtendMatrixTabState, folder: Path) -> list[FrameRecord]:
        """Frames of the matrix whose file name matches an image in the folder (e.g. good source shots)."""

        try:
            stems = {
                item.stem.lower()
                for item in folder.iterdir()
                if item.is_file() and item.suffix.lower() in SUPPORTED_IMAGE_EXTENSION_SET
            }
        except OSError as error:
            _LOGGER.warning("Could not read reference folder %s: %s", folder, error)
            return []
        matched: list[FrameRecord] = []
        for record in getattr(state.build_result, "records", ()) or ():
            names = {
                Path(str(getattr(record, "display_name", "") or "")).stem.lower(),
                Path(str(getattr(record, "key", "") or "")).stem.lower(),
                Path(str(getattr(record, "first_path", "") or "")).stem.lower(),
            }
            if names & stems:
                matched.append(record)
        return matched

    def _on_grid_reference_clear_requested(self) -> None:
        state = self._current_tab_state()
        if state is None:
            return
        state.grid_inspection_reference_record_keys = ()
        self._sync_grid_reference_controls(state)

    def _estimate_run_cell_reference_profile_for_state(
        self,
        state: ExtendMatrixTabState,
        config: GridDamageAnalysisConfig,
        *,
        model_id: str,
        records: tuple[FrameRecord, ...],
    ) -> RunProfileRequest | None:
        """What the worker needs to build one model's bank of normal cells: the layer's operator masks,
        else reference frames, else the run. The run's paths go along with the markup: when the
        markup gives no bank, the worker falls back to them.

        Only paths are collected here; reading and splitting the masks happens in the worker thread.
        """

        _ = config
        markup_paths = self._folder_markup_paths(model_id)
        reference_records = self._grid_inspection_reference_records(state)
        source = reference_records or records
        paths: list[str] = []
        for record in source:
            path_text = self._grid_inspection_layer_source_path_for_record(record, model_id, "binary")
            if path_text and Path(path_text).is_file():
                paths.append(path_text)
        if not paths:
            return None
        if reference_records:
            # Every reference frame is used; one good frame can be enough.
            return RunProfileRequest(
                tuple(paths),
                sample_limit=0,
                frame_id=f"reference:{model_id}",
                min_frames=1,
                markup_paths=markup_paths,
                manual_cells=self._folder_manual_cells(model_id),
                **self._bank_controller.request_fields(model_id),
            )
        return RunProfileRequest(
            tuple(paths),
            sample_limit=32,
            frame_id=f"run:{model_id}",
            min_frames=1,
            markup_paths=markup_paths,
            manual_cells=self._folder_manual_cells(model_id),
            **self._bank_controller.request_fields(model_id),
        )

    def _on_grid_reference_profile_ready(
        self, model_id: str, profile: object, *, state: ExtendMatrixTabState | None = None, generation: int | None = None
    ) -> None:
        """Keep the run's bank of normal cells for the frame window; warn when reference frames gave none."""

        if not self._is_active_request_generation(generation) or state is None:
            return
        state.grid_inspection_run_profiles[str(model_id)] = profile
        self._bank_controller.refresh_run_signature(state, str(model_id))
        self._warn_about_markup(model_id, getattr(profile, "markup_report", None))
        bank = getattr(profile, "normal_bank", None)
        if self._grid_inspection_reference_records(state) and (bank is None or not bank.ready):
            QMessageBox.warning(
                self._view,
                self._t("dialog.warning_title"),
                self._t("grid_reference.profile_failed", name=str(model_id or "")),
            )

    def _warn_about_markup(self, model_id: str, report: dict | None) -> None:
        """The layer's markup gave no bank (the run's is used), or the analysis still marks drawn cells."""

        if not report:
            return
        item = self._folder_item_for_model_id(str(model_id))
        name = str(item.data(FOLDER_LABEL_ROLE) or model_id) if item is not None else str(model_id)
        if not report.get("used"):
            text = self._t(
                "markup.not_used", name=name, frames=int(report.get("frames", 0)), cells=int(report.get("cells", 0))
            )
        elif report.get("flagged"):
            flagged = list(report["flagged"])
            examples = "\n".join(
                self._t(
                    "markup.flagged_entry",
                    frame=entry["frame"],
                    kind=self._t(f"grid_error.{entry['reason']}"),
                    x=entry["bbox"][0],
                    y=entry["bbox"][1],
                )
                for entry in flagged[:8]
            )
            text = self._t("markup.flagged", name=name, count=len(flagged), examples=examples)
        else:
            return
        QMessageBox.warning(self._view, self._t("dialog.warning_title"), text)

    def _current_matrix_selected_records(self) -> tuple[FrameRecord, ...]:
        if self._current_app_mode() == "grid_inspection":
            return self._grid_inspection_selected_records()
        state = self._current_tab_state()
        if state is None:
            return tuple()
        try:
            return tuple(state.matrix_view.selected_records())
        except Exception:
            return tuple()

    def _grid_inspection_calculation_scope_records(self, state: ExtendMatrixTabState) -> tuple[FrameRecord, ...]:
        scope_keys = {str(key) for key in getattr(state, "grid_inspection_calculation_record_keys", set()) if str(key)}
        if not scope_keys:
            return tuple()
        return tuple(record for record in getattr(state.build_result, "records", ()) if str(record.key) in scope_keys)

    @staticmethod
    def _frame_search_number_groups(record: FrameRecord) -> tuple[int, ...]:
        values: list[int] = []
        identity = getattr(record, "identity", None)
        for value in (
            getattr(identity, "frame_id", None) if identity is not None else None,
            getattr(identity, "base_id", None) if identity is not None else None,
        ):
            try:
                if value is not None:
                    values.append(int(value))
            except (TypeError, ValueError) as error:
                _LOGGER.debug("Ignoring invalid frame identity value %r: %s", value, error)
        for text in (getattr(record, "key", ""), getattr(record, "display_name", "")):
            for group in re.findall(r"\d+", str(text or "")):
                try:
                    values.append(int(group))
                except (TypeError, ValueError):
                    continue
        return tuple(values)

    @staticmethod
    def _frame_search_match_rank(record: FrameRecord, query: str, query_number: int | None) -> int | None:
        query_text = str(query or "").strip().lower()
        if not query_text:
            return None
        identity = getattr(record, "identity", None)
        if query_number is not None:
            for value in (
                getattr(identity, "frame_id", None) if identity is not None else None,
                getattr(identity, "base_id", None) if identity is not None else None,
            ):
                try:
                    if value is not None and int(value) == int(query_number):
                        return 0
                except (TypeError, ValueError):
                    continue
            if int(query_number) in KarakalPresenter._frame_search_number_groups(record):
                return 1
        texts = (
            str(getattr(record, "key", "") or "").lower(),
            str(getattr(record, "display_name", "") or "").lower(),
        )
        if query_text in texts:
            return 2
        if any(query_text in text for text in texts):
            return 3
        return None

    def _frame_search_view_and_records(self, state: ExtendMatrixTabState):
        mode = self._current_app_mode()
        if mode == "grid_inspection" and hasattr(self, "grid_inspection_matrix_view"):
            return self.grid_inspection_matrix_view, tuple(self._display_records_for_state(state))
        return state.matrix_view, tuple(self._display_records_for_state(state))

    def _on_frame_search_requested(self) -> None:
        state = self._current_tab_state()
        if state is None:
            return
        query = str(
            getattr(self, "frame_search_input", None).text() if hasattr(self, "frame_search_input") else ""
        ).strip()
        if not query:
            QMessageBox.information(self._view, self._t("dialog.info_title"), self._t("frame_search.empty"))
            return
        query_number = None
        digits = re.sub(r"\D+", "", query)
        if digits:
            try:
                query_number = int(digits)
            except Exception:
                query_number = None
        view, records = self._frame_search_view_and_records(state)
        matches: list[tuple[int, int, FrameRecord]] = []
        for index, record in enumerate(records):
            rank = self._frame_search_match_rank(record, query, query_number)
            if rank is not None:
                matches.append((int(rank), int(index), record))
        if not matches:
            QMessageBox.information(
                self._view, self._t("dialog.info_title"), self._t("frame_search.not_found", query=query)
            )
            return
        _rank, _index, record = min(matches, key=lambda item: (item[0], item[1]))
        selected = None
        if hasattr(view, "select_record_by_key"):
            selected = view.select_record_by_key(str(record.key), ensure_visible=True)
        if selected is None and view is not state.matrix_view and hasattr(state.matrix_view, "select_record_by_key"):
            state.matrix_view.select_record_by_key(str(record.key), ensure_visible=True)

    def _set_grid_inspection_calculation_scope(
        self, state: ExtendMatrixTabState, records: tuple[FrameRecord, ...]
    ) -> None:
        state.grid_inspection_calculation_record_keys = {
            str(record.key) for record in records if record is not None and str(record.key)
        }
        self._sync_action_buttons()

    def _connect_worker_profiling(self, worker: WorkerBase) -> None:
        dialog = getattr(self._view, "profiling_dialog", None)
        if dialog is not None:
            worker.profilingUpdated.connect(dialog.set_snapshot)
            worker.profilingFinished.connect(dialog.set_snapshot)
        for state in tuple(self._tab_states.values()):
            state.matrix_view.set_profiler(worker.profiler)
        for matrix_view in self._grid_inspection_views().values():
            if matrix_view is not None and hasattr(matrix_view, "set_profiler"):
                matrix_view.set_profiler(worker.profiler)

    def _start_build(self) -> None:
        explicit_model_specs = self._checked_model_specs()
        if self._analysis_profile in SINGLE_SOURCE_PROFILES and len(explicit_model_specs) != 1:
            QMessageBox.warning(
                self._view,
                self._t("dialog.warning_title"),
                self._t(
                    "preflight.single_photo_source_required"
                    if self._analysis_profile == AnalysisProfileKind.HEURISTIC_CHECK
                    else "preflight.single_model_required"
                ),
            )
            return
        model_specs = self._effective_model_specs_for_build()
        required_model_count = self._required_model_count_for_build()
        if len(model_specs) < required_model_count:
            message_key = (
                "errors.inter_model_model_count_required"
                if required_model_count > 1
                else "errors.active_model_required"
            )
            QMessageBox.warning(self._view, self._t("dialog.warning_title"), self._t(message_key))
            return
        self._close_all_details_dialogs()
        self._close_detached_matrix_windows()
        geometry_mode = geometry_mode_for_object_type(self._selected_object_type())
        mask_threshold, boundary_radius = self._selected_polygon_compare_values()
        options = BuildOptions(
            thumbnail_size=int(DEFAULT_CELL_SIZE),
            recursive=False,
            geometry_mode=geometry_mode,
            mask_threshold=float(mask_threshold),
            boundary_radius=int(boundary_radius),
            confidence_uncertainty_delta=self._selected_confidence_uncertainty_delta(),
            point_match_radius=float(self.point_match_radius_spin.value()),
            point_confidence_radius=int(self.point_confidence_radius_spin.value()),
            point_extraction_mode=str(self.point_extraction_mode_combo.currentData() or DEFAULT_POINT_EXTRACTION_MODE),
            polygon_confidence_summary=str(
                self.polygon_confidence_summary_combo.currentData() or DEFAULT_POLYGON_CONFIDENCE_SUMMARY
            ),
            comparison_pairs=self._selected_comparison_pairs(),
            single_result_sensitivity=self._selected_single_result_sensitivity(),
            mask_suffix=self._frame_naming().mask_suffix,
            confidence_suffix=self._frame_naming().confidence_suffix,
            union_layer_frames=self._analysis_profile == AnalysisProfileKind.GRID_DEFECTS,
        )
        self._pending_build_snapshot = self._capture_view_snapshot()
        self._worker_kind = "build"
        self._worker_thread = QThread()
        self._worker = FrameIndexWorker(
            model_specs,
            options,
            None,
            performance_config=self._view.performance_config,
        )
        self._connect_worker_profiling(self._worker)
        generation = self._begin_worker_request(state=None)
        self._worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(self._worker.run)
        self._worker.progress.connect(
            lambda current, total, key, g=generation: self._on_build_progress(current, total, key, generation=g)
        )
        self._worker.finished.connect(lambda result, g=generation: self._on_build_finished(result, generation=g))
        self._worker.failed.connect(lambda message, g=generation: self._on_worker_failed(message, generation=g))
        if hasattr(self._worker, "cancelled"):
            self._worker.cancelled.connect(lambda g=generation: self._on_worker_failed("cancelled", generation=g))
            self._worker.cancelled.connect(self._worker_thread.quit)
        self._worker.finished.connect(self._worker_thread.quit)
        self._worker.failed.connect(self._worker_thread.quit)
        self._worker_thread.finished.connect(self._cleanup_worker)
        self._worker_thread.start()
        self._show_progress_bar(visible=True, format_text="Indexing frames...")
        self._sync_action_buttons()

    def _start_compute_analytics(
        self,
        *,
        state: ExtendMatrixTabState | None = None,
        sync_context: bool = True,
        apply_pending_controls: bool = False,
    ) -> None:
        state = state or self._current_tab_state()
        if state is None:
            return
        if sync_context:
            self._sync_current_analysis_context(state, auto_recompute=False)
        if apply_pending_controls:
            self._apply_pending_display_controls(state)
        metric_key = str(state.metric_key or self.metric_combo.currentData() or DEFAULT_MATRIX_METRIC_KEY)
        request_signature = self._analytics_request_signature(state, metric_key)
        self._worker_kind = "analytics"
        self._active_compute_state = state
        self._worker_thread = QThread()
        self._worker = AnalyticsWorker(
            state.build_result,
            metric_key,
            self._excluded_record_keys_for_state(state),
            performance_config=self._view.performance_config,
            include_attention_issues=self._should_compute_attention_issues_during_analytics(state),
        )
        self._connect_worker_profiling(self._worker)
        generation = self._begin_worker_request(state=state)
        self._worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(self._worker.run)
        self._worker.progress.connect(
            lambda current, total, key, g=generation: self._on_build_progress(current, total, key, generation=g)
        )
        if hasattr(self._worker, "frameStateChanged"):
            self._worker.frameStateChanged.connect(
                lambda key, status, g=generation: self._on_frame_state_changed(key, status, generation=g)
            )
        self._worker.finished.connect(
            lambda result, g=generation, s=request_signature: self._on_analytics_finished(
                result, generation=g, request_signature=s
            )
        )
        self._worker.failed.connect(lambda message, g=generation: self._on_worker_failed(message, generation=g))
        if hasattr(self._worker, "cancelled"):
            self._worker.cancelled.connect(lambda g=generation: self._on_worker_failed("cancelled", generation=g))
            self._worker.cancelled.connect(self._worker_thread.quit)
        # Quit only after the finished slot returns so apply cannot race cleanup.
        self._worker.failed.connect(self._worker_thread.quit)
        self._worker_thread.finished.connect(self._cleanup_worker)
        self._worker_thread.start()
        self._show_progress_bar(visible=True, format_text="Computing analytics...")
        self._sync_action_buttons()

    def _start_compute_after_build(self, state: ExtendMatrixTabState) -> None:
        """The full run: cell defects in the defect search, metrics otherwise."""

        if state.widget not in self._tab_states:
            return
        if self._current_app_mode() == "grid_inspection":
            self._start_compute_grid_inspection(state)
            return
        self._start_compute_analytics(state=state, sync_context=True)

    def _on_compute_requested(self) -> None:
        state = self._current_tab_state()
        if state is None:
            return
        if self._current_app_mode() == "grid_inspection":
            scope_records = self._grid_inspection_calculation_scope_records(state)
            self._start_compute_grid_inspection(state, selected_records=scope_records if scope_records else None)
            return
        if self._is_base_only_build_result(state.build_result):
            QMessageBox.information(
                self._view,
                self._t("dialog.info_title"),
                self._t("matrix.info.base_only_metrics_disabled"),
            )
            self._sync_action_buttons()
            return
        self._sync_current_analysis_context(state, auto_recompute=False)
        self._apply_pending_display_controls(state)
        self._start_compute_analytics(state=state, sync_context=False, apply_pending_controls=False)

    def _on_export_result_layer_requested(self) -> None:
        state = self._current_tab_state()
        if state is None:
            return
        if self._analysis_profile == AnalysisProfileKind.HEURISTIC_CHECK:
            self._export_heuristic_error_maps(state, records=self._current_matrix_selected_records() or None)
            return
        self._export_result_layer_jpgs(state, records=self._current_matrix_selected_records() or None)

    def _export_heuristic_error_maps(
        self, state: ExtendMatrixTabState, *, records: tuple[FrameRecord, ...] | None = None
    ) -> None:
        """Error maps of the heuristic check (selected frames, else all) into a new export folder."""

        from ..core.grid_error_export import unique_run_dir
        from ..core.heuristic_error_export import ERROR_MAPS_FOLDER, FINDINGS_FILE, export_heuristic_error_maps

        build_result = state.build_result
        if records is not None:
            keys = {str(record.key) for record in records if record is not None}
            chosen = tuple(record for record in build_result.records if str(record.key) in keys)
            if chosen:
                build_result = replace(build_result, records=chosen)
        if not any(
            record.summary is not None and getattr(record.summary, "heuristic_check", None) is not None
            for record in build_result.records
        ):
            QMessageBox.warning(self._view, self._t("dialog.warning_title"), self._t("heuristic.export.none"))
            return
        export_folder = self._ensure_export_folder()
        if export_folder is None:
            return
        formats = ["PNG", "JPG", "BMP", "TIFF"]
        image_format, accepted = QInputDialog.getItem(
            self._view, self._t("heuristic.export.title"), self._t("heuristic.export.format"), formats, 0, False
        )
        if not accepted or not image_format:
            return
        run_dir = unique_run_dir(export_folder)
        total = max(1, len(build_result.records))
        progress = QProgressDialog(self._t("heuristic.export.title"), self._t("common.cancel"), 0, total, self._view)
        progress.setWindowTitle(self._t("heuristic.export.title"))
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)

        def on_progress(current: int, total_count: int, frame_name: str) -> None:
            progress.setMaximum(max(1, int(total_count)))
            progress.setValue(int(current))
            progress.setLabelText(self._t("heuristic.export.title") + chr(10) + frame_name)
            QApplication.processEvents()

        try:
            report = export_heuristic_error_maps(
                build_result,
                run_dir,
                image_format=str(image_format).lower(),
                progress=on_progress,
                cancelled=progress.wasCanceled,
            )
        except Exception as error:
            progress.close()
            QMessageBox.warning(self._view, self._t("dialog.warning_title"), str(error))
            return
        progress.close()
        QMessageBox.information(
            self._view,
            self._t("heuristic.export.title"),
            self._t(
                "heuristic.export.done",
                written=len(report.written),
                empty=len(report.without_findings),
                unrated=len(report.unrated),
                folder=str(run_dir / ERROR_MAPS_FOLDER),
                table=FINDINGS_FILE,
            ),
        )

    def _grid_export_analysis_layer(self, state: ExtendMatrixTabState) -> str:
        from ..core.features import show_confidence_defects

        layer = str(getattr(state, "grid_inspection_layer", "") or "")
        if layer in {"binary", "confidence"}:
            return layer if (layer != "confidence" or show_confidence_defects()) else "binary"
        payloads = dict(getattr(state, "grid_inspection_payloads_by_layer", {}) or {})
        if payloads.get("binary"):
            return "binary"
        if show_confidence_defects() and payloads.get("confidence"):
            return "confidence"
        return "binary"

    def _request_cancel_build(self) -> None:
        if self._worker is None:
            return
        request_cancel = getattr(self._worker, "request_cancel", None)
        if callable(request_cancel):
            request_cancel()
        self._show_progress_bar(visible=True, format_text="Cancelling...")

    GRID_ERRORS_STREAM_REFRESH_MS = 1500

    # --- Multi-model gathering ---------------------------------------------

    def _grid_inspection_multi_model_ids(
        self, state: ExtendMatrixTabState, records: tuple[FrameRecord, ...]
    ) -> tuple[str, ...]:
        """Model ids whose current sources are reachable from at least one record."""

        checked_ids = tuple(str(spec.model_id) for spec in self._checked_model_specs() if str(spec.model_id))
        available: list[str] = []
        for model_id in checked_ids:
            has_source = any(
                bool((record.model_mask_paths or {}).get(model_id))
                or bool((record.model_prob_paths or {}).get(model_id))
                for record in records
            )
            if has_source:
                available.append(model_id)
        return tuple(available)

    def _start_compute_grid_inspection(
        self,
        state: ExtendMatrixTabState,
        *,
        selected_records: tuple[FrameRecord, ...] | None = None,
    ) -> None:
        projects = getattr(self, "_project_controller", None)
        if projects is not None and projects.is_opening():
            QMessageBox.information(self._view, self._t("project.title"), self._t("project.busy_opening"))
            return
        if not hasattr(self, "grid_inspection_matrix_view"):
            return
        excluded_keys = self._excluded_record_keys_for_state(state)
        partial_keys = {
            str(record.key) for record in (selected_records or ()) if record is not None and str(record.key)
        }
        source_records = (
            tuple(selected_records) if selected_records is not None else tuple(state.build_result.records or ())
        )
        records = tuple(
            record for record in source_records if str(getattr(record, "key", "") or "") not in excluded_keys
        )
        if selected_records is not None and not records:
            return
        state.matrix_score_view_mode = str(self.matrix_score_view_combo.currentData() or DEFAULT_MATRIX_SCORE_VIEW_MODE)
        next_config = self._grid_inspection_config_payload()
        grid_config = self._grid_damage_config_from_payload(next_config)
        model_id = self._grid_inspection_model_id_for_state(state)
        state.grid_inspection_model_id = model_id
        multi_model_ids = self._grid_inspection_multi_model_ids(state, records)
        has_selected_sources = bool(
            model_id
            and any(
                bool((record.model_mask_paths or {}).get(str(model_id)))
                or bool((record.model_prob_paths or {}).get(str(model_id)))
                for record in records
            )
        )
        reference_profile = None
        if model_id:
            reference_profile = self._estimate_run_cell_reference_profile_for_state(
                state,
                grid_config,
                model_id=model_id,
                records=records,
            )
        if self._grid_inspection_reference_records(state) and reference_profile is None:
            QMessageBox.warning(
                self._view,
                self._t("dialog.warning_title"),
                self._t("grid_reference.profile_failed", name=str(model_id or "")),
            )
            self._sync_action_buttons()
            return
        state.grid_inspection_config_payload = next_config
        state.grid_inspection_markup_signature = self._grid_markup_signature()
        # A full run replaces every result: a quick recalculation of the bank edits stops, their saved results go.
        self._bank_controller.on_full_run_started()
        state.grid_inspection_results_ready = False
        state.grid_inspection_payload_by_key = {}
        state.grid_inspection_payloads_by_layer = {key: {} for key in self._grid_inspection_layer_keys()}
        # Reset stored per-model results so a fresh run does not display stale layers.
        state.grid_inspection_payloads_by_model = {}
        state.grid_inspection_payloads_by_pair = {}
        state.grid_inspection_pair_filtered = {}
        self._grid_streaming_unified = None
        self._grid_errors_refresh_pending = False
        self._reset_grid_errors_stream()
        requested_layers = self._normalize_grid_layers(next_config.get("requested_layers"))
        display_layer = str(next_config.get("display_layer") or "")
        if display_layer not in requested_layers:
            display_layer = requested_layers[0]
        state.grid_inspection_layer = display_layer
        self._sync_grid_inspection_layer_tabs(state)
        for view in self._grid_inspection_views().values():
            view.set_grid_inspection_payloads({}, enabled=True)
        self._refresh_grid_inspection_errors_panel(state)
        self._worker_kind = "grid_inspection"
        self._active_compute_state = state
        self._active_processing_keys = set()
        self._active_grid_inspection_partial_keys = set(partial_keys) if selected_records is not None else None
        state.processing_state_by_key.clear()
        state.matrix_view.set_processing_keys(set())
        for view in self._grid_inspection_views().values():
            view.set_processing_keys(set())
        self._worker_thread = QThread()
        use_multi_model = len(multi_model_ids) >= 2
        self._active_multi_model_run_ids: tuple[str, ...] = (
            multi_model_ids if use_multi_model else ()
        )
        self._active_grid_pair_only = False
        # The pairs ticked in the pair matrix are computed in the same job, after the layers.
        self._pair_no_bank = set()
        conflict_pairs = tuple(
            (pair.key, pair.first_id, pair.second_id)
            for pair in self._grid_pairs_to_compute()
            if pair.first_id in multi_model_ids and pair.second_id in multi_model_ids
        )
        if use_multi_model:
            base_layers = tuple(requested_layers)
            reference_profiles = {}
            for extra_model_id in multi_model_ids:
                if extra_model_id == model_id and reference_profile is not None:
                    reference_profiles[extra_model_id] = reference_profile
                else:
                    reference_profiles[extra_model_id] = (
                        self._estimate_run_cell_reference_profile_for_state(
                            state,
                            grid_config,
                            model_id=extra_model_id,
                            records=records,
                        )
                    )
            self._worker = MultiModelGridInspectionWorker(
                records,
                multi_model_ids,
                grid_config,
                reference_profiles=reference_profiles,
                performance_config=self._view.performance_config,
                requested_layers=base_layers or ("confidence", "binary"),
                conflict_pairs=conflict_pairs,
                frames_per_row=self._grid_sparse_frames_per_row(state, multi_model_ids),
                sparse_reach_sites=self._grid_sparse_reach_effective(),
                sparse_free_sides=self._grid_sparse_free_sides,
            )
        elif has_selected_sources and model_id:
            base_layers = tuple(requested_layers)
            self._worker = PairedGridInspectionWorker(
                records,
                model_id,
                grid_config,
                reference_profile=reference_profile,
                performance_config=self._view.performance_config,
                requested_layers=base_layers or ("confidence", "binary"),
                frames_per_row=self._grid_sparse_frames_per_row(state, (model_id,)).get(str(model_id), 0),
                sparse_reach_sites=self._grid_sparse_reach_effective(),
                sparse_free_sides=self._grid_sparse_free_sides,
            )
        else:
            self._worker = GridInspectionWorker(
                records,
                replace(grid_config, cell_representation="binary"),
                model_id=model_id,
                reference_profile=reference_profile,
                performance_config=self._view.performance_config,
                frames_per_row=(
                    self._grid_sparse_frames_per_row(state, (model_id,)).get(str(model_id), 0)
                    if model_id
                    else int(getattr(state.layout_config, "frames_per_row", 0) or 0)
                ),
                sparse_reach_sites=self._grid_sparse_reach_effective(),
                sparse_free_sides=self._grid_sparse_free_sides,
            )
        self._launch_grid_inspection_worker(state)
        dirt = getattr(self, "_dirt_controller", None)
        if dirt is not None:
            # Dirt needs no cells: it is looked for while the cells are checked.
            dirt.analysis_started()

    def _start_grid_pair_conflict_pass(self, state: ExtendMatrixTabState, pairs: tuple[GridLayerPair, ...]) -> None:
        """Conflicts of pairs whose layers are already analysed: no layer is analysed again."""

        if self._worker_thread is not None or not pairs:
            return
        excluded_keys = self._excluded_record_keys_for_state(state)
        records = tuple(
            record
            for record in tuple(state.build_result.records or ())
            if str(getattr(record, "key", "") or "") not in excluded_keys
        )
        self._worker_kind = "grid_inspection"
        self._active_compute_state = state
        self._active_processing_keys = set()
        self._active_grid_inspection_partial_keys = None
        self._active_multi_model_run_ids = ()
        self._active_grid_pair_only = True
        self._worker_thread = QThread()
        # Every pair needs the banks of its layers to tell cells from dirt, and judges a piece as its
        # layer did: with the settings and the bank of the run, not the sliders moved since.
        from ..core.grid_anomaly import GRID_DAMAGE_ALGORITHM_VERSION

        run_payload = dict(getattr(state, "grid_inspection_config_payload", {}) or {})
        if not run_payload:
            _LOGGER.info("Pair pass: the run's settings are not stored; the current sliders are used")
        grid_config = self._grid_damage_config_from_payload(run_payload or self._grid_inspection_config_payload())
        run_profiles = getattr(state, "grid_inspection_run_profiles", None) or {}
        # The layers' results tell the pair their debris only when they were made with the settings
        # and the algorithm the pair judges with; otherwise the pair classifies the layers itself.
        same_algorithm = str(getattr(state, "grid_inspection_algorithm_version", "") or "") == GRID_DAMAGE_ALGORITHM_VERSION
        layer_payloads = (getattr(state, "grid_inspection_payloads_by_model", None) or {}) if run_payload and same_algorithm else {}
        if run_payload and not same_algorithm:
            _LOGGER.info("Pair pass: the layers' results come from another algorithm version; the layers are classified again")
        model_ids = {model_id for pair in pairs for model_id in (pair.first_id, pair.second_id)}
        reference_profiles: dict[str, object] = {}
        layer_results: dict[str, dict[str, object]] = {}
        for model_id in sorted(model_ids):
            profile = run_profiles.get(model_id)
            if profile is not None:
                reference_profiles[model_id] = profile
                layers = layer_payloads.get(model_id) or {}
                # With a bank both layers of a model hold the same result of its mask.
                results = dict(layers.get("binary") or layers.get("confidence") or {})
                if results:
                    layer_results[model_id] = results
                continue
            _LOGGER.info("Pair pass: layer %s has no bank of the run; a new one is built for the pair", model_id)
            reference_profiles[model_id] = self._estimate_run_cell_reference_profile_for_state(
                state, grid_config, model_id=model_id, records=records
            )
        self._worker = MultiModelGridInspectionWorker(
            records,
            (),
            grid_config,
            reference_profiles=reference_profiles,
            performance_config=self._view.performance_config,
            conflict_pairs=tuple((pair.key, pair.first_id, pair.second_id) for pair in pairs),
            layer_results=layer_results,
        )
        self._launch_grid_inspection_worker(state)

    def _on_grid_pair_errors(self, errors: object) -> None:
        """A pair of one class without a bank of normal cells says so in its cell of the pair matrix."""

        missing = {str(key) for key, value in dict(errors or {}).items() if value == "no_normal_bank"}
        if missing:
            self._pair_no_bank |= missing
            self._refresh_pair_matrix()

    def _launch_grid_inspection_worker(self, state: ExtendMatrixTabState) -> None:
        self._connect_worker_profiling(self._worker)
        generation = self._begin_worker_request(state=state)
        self._worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(self._worker.run)
        self._worker.progress.connect(
            lambda current, total, key, g=generation: self._on_build_progress(current, total, key, generation=g)
        )
        if hasattr(self._worker, "frameStateChanged"):
            self._worker.frameStateChanged.connect(
                lambda key, status, g=generation: self._on_frame_state_changed(key, status, generation=g)
            )
        if hasattr(self._worker, "frameStatesChanged"):
            self._worker.frameStatesChanged.connect(
                lambda keys, status, g=generation: self._on_frame_states_changed(keys, status, generation=g)
            )
        if hasattr(self._worker, "partialResultsReady"):
            self._worker.partialResultsReady.connect(
                lambda payloads, g=generation: self._on_grid_inspection_batch(payloads, generation=g)
            )
        if hasattr(self._worker, "analysisErrors"):
            self._worker.analysisErrors.connect(self._on_grid_pair_errors)
        if hasattr(self._worker, "referenceProfileReady"):
            self._worker.referenceProfileReady.connect(
                lambda model_id, profile, g=generation, s=state: self._on_grid_reference_profile_ready(
                    model_id, profile, state=s, generation=g
                )
            )
        if hasattr(self._worker, "multiModelResultsReady"):
            self._worker.multiModelResultsReady.connect(
                lambda payloads, g=generation: self._on_grid_inspection_multi_model_batch(payloads, generation=g)
            )
        self._worker.finished.connect(
            lambda payloads, g=generation: self._on_grid_inspection_finished(payloads, generation=g)
        )
        self._worker.failed.connect(lambda message, g=generation: self._on_worker_failed(message, generation=g))
        self._worker.cancelled.connect(lambda g=generation: self._on_grid_inspection_cancelled(generation=g))
        self._worker.finished.connect(self._worker_thread.quit)
        self._worker.failed.connect(self._worker_thread.quit)
        self._worker.cancelled.connect(self._worker_thread.quit)
        self._worker_thread.finished.connect(self._cleanup_worker)
        self._show_progress_bar(visible=True, format_text="Computing cell defects...")
        self._worker_thread.start()
        self._sync_action_buttons()

    def _cleanup_worker(self) -> None:
        active_state = self._active_compute_state
        if self._worker is not None:
            self._worker.deleteLater()
        if self._worker_thread is not None:
            self._worker_thread.deleteLater()
        if active_state is not None:
            active_state.matrix_view.set_processing_keys(set())
            active_state.processing_state_by_key.clear()
        for view in self._grid_inspection_views().values():
            view.set_processing_keys(set())
        self._worker = None
        self._worker_thread = None
        self._sync_run_buttons()
        self._worker_kind = None
        self._active_compute_state = None
        self._active_request_generation = None
        self._active_processing_keys = set()
        self._active_grid_inspection_partial_keys = None
        self._active_progress_current = 0
        self._active_progress_total = 0
        self._active_progress_key = ""
        self._pending_build_snapshot = None
        self._sync_action_buttons()
        deferred_restart = self._deferred_analytics_restart
        self._deferred_analytics_restart = None
        if deferred_restart is not None:
            restart_state, sync_context = deferred_restart
            if restart_state.widget in self._tab_states:
                self._start_compute_analytics(state=restart_state, sync_context=sync_context)
                return
        auto_compute_state = self._auto_compute_state_after_cleanup
        self._auto_compute_state_after_cleanup = None
        if auto_compute_state is not None and auto_compute_state.widget in self._tab_states:
            # Scenario A: start the analysis after the index worker is fully cleaned up.
            self._later(0, lambda s=auto_compute_state: self._start_compute_after_build(s))
            return
        self._sync_action_buttons()

    def _class_conflict_selected(self) -> bool:
        selector = getattr(self, "_selected_grid_error_types", None)
        if not callable(selector):
            return True
        try:
            return "class_conflict" in selector()
        except Exception:
            return True

    def _class_conflict_tooltip(self) -> str:
        return self._t("grid_error.class_conflict_unavailable")

    def _class_conflict_ready(self, state, frame_key: str) -> bool:
        """True when a ones/zeros pair has been computed on this frame."""

        if state is None or not frame_key:
            return False
        by_pair = getattr(state, "grid_inspection_payloads_by_pair", {}) or {}
        return any(
            str(frame_key) in (payloads or {}) for key, payloads in by_pair.items() if not is_agreement_key(key)
        )

    def _sync_class_conflict_checkbox(self, checkbox, *, available: bool) -> None:
        if checkbox is None:
            return
        apply_class_conflict_checkbox(
            checkbox,
            available=available,
            user_wants=bool(getattr(self, "_class_conflict_user_wants", True)),
            tooltip=self._class_conflict_tooltip(),
        )

    def _sync_class_conflict_for_dialog(self, dialog, state) -> None:
        setter = getattr(dialog, "set_class_conflict_available", None)
        if not callable(setter):
            return
        record = getattr(dialog, "_record", None)
        frame_key = str(getattr(record, "key", "") or "")
        setter(
            self._class_conflict_ready(state, frame_key),
            user_wants=bool(getattr(self, "_class_conflict_user_wants", True)),
            tooltip=self._class_conflict_tooltip(),
        )

    def _sync_class_conflict_controls(self, state) -> None:
        self._sync_pair_filter_checks()
        for dialog in list(getattr(self, "_details_dialogs", ()) or ()):
            self._sync_class_conflict_for_dialog(dialog, state)

    def _sync_pair_filter_checks(self) -> None:
        """«Conflict 1∩0» is switchable when a ones/zeros pair is ticked in the pair matrix, «Only one
        network found» when a pair of one cell class is; both with mixed layers, neither with one.
        Before a run too: the pairs are computed in the same run as their layers."""

        checks = getattr(self, "grid_error_type_checks", {}) or {}
        if not isinstance(checks, dict):
            return
        pairs = self._grid_pairs_to_compute() if hasattr(self, "_grid_pairs_to_compute") else ()
        available = {
            "class_conflict": any(not pair.is_agreement for pair in pairs),
            AGREEMENT_REASON: any(pair.is_agreement for pair in pairs),
        }
        tooltips = {
            "class_conflict": self._t("grid_error.class_conflict_unavailable"),
            AGREEMENT_REASON: self._t("grid_error.network_only_unavailable"),
        }
        for error_type, wish in PAIR_FILTER_WISHES.items():
            checkbox = checks.get(error_type)
            if checkbox is None:
                continue
            apply_class_conflict_checkbox(
                checkbox,
                available=available[error_type],
                user_wants=bool(getattr(self, wish, True)),
                tooltip=tooltips[error_type],
            )
        sync = getattr(self._view, "_sync_filter_sections", None)
        if callable(sync):
            # The settings under an unavailable filter fold away with it.
            sync()
    def _on_class_conflict_checkbox_toggled(self, checked: bool) -> None:
        checks = getattr(self, "grid_error_type_checks", {}) or {}
        checkbox = checks.get("class_conflict") if isinstance(checks, dict) else None
        if checkbox is None or not _own_enabled(checkbox):
            return
        self._class_conflict_user_wants = bool(checked)
        state = self._current_tab_state() if hasattr(self, "matrix_tabs") else None
        if self._shown_grid_pair(state) is not None:
            # A shown ones/zeros pair hides or shows its own conflicts.
            self._apply_grid_inspection_active_layer_view(state, streaming=False)
        self._rebuild_unified_grid_view(state)
        for dialog in list(getattr(self, "_details_dialogs", ()) or ()):
            self._sync_class_conflict_for_dialog(dialog, state)
            refresh = getattr(dialog, "_refresh_grid_cell_defects_layer", None)
            if callable(refresh):
                refresh()

    def _set_class_conflict_user_wants(self, wants: bool) -> None:
        self._class_conflict_user_wants = bool(wants)
        checks = getattr(self, "grid_error_type_checks", {}) or {}
        checkbox = checks.get("class_conflict") if isinstance(checks, dict) else None
        if checkbox is None or not checkbox.isEnabled():
            return
        self._sync_class_conflict_checkbox(checkbox, available=True)

    def _on_details_grid_frame_changed(self, dialog) -> None:
        state = self._current_tab_state() if hasattr(self, "matrix_tabs") else None
        self._sync_class_conflict_for_dialog(dialog, state)
        dirt = getattr(self, "_dirt_controller", None)
        if dirt is not None:
            dirt.update_dialog(dialog)
        record = getattr(dialog, "_record", None)
        if state is None or record is None:
            return
        stored = self._reusable_grid_matrix_result(state, record)
        if stored is not None:
            apply = getattr(dialog, "apply_grid_inspection_preview", None)
            if callable(apply):
                apply(stored, tuple(getattr(stored, "per_cell_results", ()) or ()))
                return
        if self._shown_grid_pair(state) is not None:
            dialog.show_grid_preview_message(self._t("pairs.frame_not_computed"))
            return
        self._start_grid_details_analyze(dialog, record, state)

    def _refresh_grid_pair_details(self, state) -> None:
        """Open frame windows of a shown pair follow its conflicts and thresholds."""

        pair = self._shown_grid_pair(state)
        for dialog in list(getattr(self, "_details_dialogs", ()) or ()):
            setter = getattr(dialog, "set_grid_pair_partner", None)
            if callable(setter):
                setter(pair.second_id if pair is not None else None, pair.second_name if pair is not None else "")
            if pair is None:
                continue
            record = getattr(dialog, "_record", None)
            if record is None:
                continue
            stored = self._reusable_grid_matrix_result(state, record)
            apply = getattr(dialog, "apply_grid_inspection_preview", None)
            if stored is not None and callable(apply):
                apply(stored, tuple(getattr(stored, "per_cell_results", ()) or ()))

    @staticmethod
    def _with_conflict_cells(result, conflicts):
        """A layer result with the conflict cells of its pairs added (once per box)."""

        cells = tuple(
            cell
            for cell in (getattr(result, "per_cell_results", ()) or ())
            if "class_conflict" not in tuple(getattr(cell, "reasons", ()) or ())
        )
        seen: set[tuple[int, int, int, int]] = set()
        extra = []
        for cell in getattr(conflicts, "per_cell_results", ()) or ():
            bbox = tuple(int(value) for value in getattr(cell, "bbox", (0, 0, 0, 0))[:4])
            if bbox not in seen:
                seen.add(bbox)
                extra.append(cell)
        merged = cells + tuple(extra)
        if merged == tuple(getattr(result, "per_cell_results", ()) or ()):
            return result
        broken = sum(1 for cell in merged if str(getattr(cell, "status", "")) != "normal")
        return replace(result, per_cell_results=merged, detected_cells=len(merged), broken_cells=broken)

    def _with_stored_class_conflict(self, result, state, frame_key: str, *, matrix_selection: str | None = None):
        """The shown layer's result with the conflicts of its pairs (the run marks them apart)."""

        if result is None:
            return None
        selection = str(
            matrix_selection
            if matrix_selection is not None
            else getattr(state, "grid_inspection_matrix_selection", "")
            or ""
        )
        if parse_pair_key(selection) is not None:
            # A pair's own result is its conflicts.
            return result
        conflict = None
        if selection:
            marks = self._layer_conflict_marks(state, selection, {str(frame_key)})
            conflict = marks.get(str(frame_key))
        if conflict is None and matrix_selection is None:
            # Tab path without an explicit selection: use the stored pair-marks layer.
            layers = getattr(state, "grid_inspection_payloads_by_layer", {}) or {}
            conflict = (layers.get(PAIR_MARKS_LAYER) or {}).get(str(frame_key))
        return KarakalPresenter._with_conflict_cells(result, conflict)

    def _rebuild_unified_grid_view(self, state) -> None:
        if state is None:
            return
        if self._shown_grid_pair(state) is not None:
            # A shown pair's findings are the matrix's own data (_apply_grid_pair_view).
            return
        layers = getattr(state, "grid_inspection_payloads_by_layer", {}) or {}
        if not layers:
            return
        unified = {
            str(record_key): merged
            for record_key in {key for layer in layers.values() if isinstance(layer, dict) for key in layer}
            if (
                merged := self._merge_grid_layer_results(
                    {layer_key: layers[layer_key].get(record_key) for layer_key in layers if isinstance(layers.get(layer_key), dict)},
                    record_key=str(record_key),
                )
            )
            is not None
        }
        state.grid_inspection_payload_by_key = unified
        view = self._grid_inspection_views().get("unified")
        if view is not None and hasattr(view, "set_grid_inspection_payloads"):
            view.set_grid_inspection_payloads(unified, enabled=True)

    def _refresh_open_details_class_conflict(self, state) -> None:
        self._sync_class_conflict_controls(state)
        for dialog in list(getattr(self, "_details_dialogs", ()) or ()):
            record = getattr(dialog, "_record", None)
            result = getattr(dialog, "_grid_inspection_result", None)
            if record is None or result is None:
                continue
            updated = self._with_stored_class_conflict(result, state, str(getattr(record, "key", "") or ""))
            if updated is result:
                continue
            apply = getattr(dialog, "apply_grid_inspection_preview", None)
            if callable(apply):
                apply(updated, getattr(updated, "per_cell_results", ()))

    def _grid_narrowing_for_state(self, state) -> GridNarrowing | None:
        """Live debris size and defect types the stored run can show without a new analysis."""

        ctx = getattr(self, "_dirt_filter_refresh_context", None)
        if isinstance(ctx, _DirtFilterRefreshContext):
            return ctx.narrowing  # type: ignore[return-value]
        stored = getattr(state, "grid_inspection_config_payload", None) if state is not None else None
        if not stored:
            return None
        run_size = default_run_debris_min_area(stored)
        live_size = int(getattr(self, "_grid_debris_min_area_px", DEBRIS_MIN_AREA_PX))
        # A smaller size than the run cannot bring back pieces the run dropped; that needs a new run.
        return GridNarrowing(
            debris_min_area_px=max(run_size, live_size),
            enabled_reason_types=frozenset(self._selected_grid_error_types()),
        )

    def _begin_dirt_filter_refresh(self, state) -> _DirtFilterRefreshContext:
        """Snapshot settings once per hide-in-dirt toggle; open the cell↔dirt intersection cache."""

        from ..core.dirt_error_link import begin_cell_dirt_level_cache

        # Build snapshot with context cleared so getters hit the real implementations once.
        previous = getattr(self, "_dirt_filter_refresh_context", None)
        self._dirt_filter_refresh_context = None
        try:
            selected_types = self._selected_grid_error_types()
            conflict_pairs = self._grid_conflict_pairs()
            narrowing = self._grid_narrowing_for_state(state)
            hide = bool(self._hide_dirt_errors_enabled())
        finally:
            self._dirt_filter_refresh_context = previous
        ctx = _DirtFilterRefreshContext(
            narrowing=narrowing,
            hide_in_dirt=hide,
            selected_error_types=selected_types,
            conflict_pairs=conflict_pairs,
        )
        self._dirt_filter_refresh_context = ctx
        begin_cell_dirt_level_cache()
        return ctx

    def _end_dirt_filter_refresh(self) -> None:
        from ..core.dirt_error_link import end_cell_dirt_level_cache

        end_cell_dirt_level_cache()
        self._dirt_filter_refresh_context = None

    def _grid_matrix_needs_rerun(self, state) -> bool:
        """Settings changed after the run in a way only a new analysis can show."""

        from ..core.grid_anomaly import GRID_DAMAGE_ALGORITHM_VERSION

        if state is None or not bool(getattr(state, "grid_inspection_results_ready", False)):
            return False
        if self._bank_controller.needs_full_rerun:
            return True
        stored = dict(getattr(state, "grid_inspection_config_payload", {}) or {})
        if not stored:
            return False
        if str(getattr(state, "grid_inspection_algorithm_version", "") or "") != GRID_DAMAGE_ALGORITHM_VERSION:
            return True
        live = self._grid_inspection_config_payload()
        for key in (*GRID_INSPECTION_TUNING_KEYS, "calibration_fingerprint"):
            if stored.get(key) != live.get(key):
                return True
        # Another markup folder means another bank of normal cells.
        if tuple(getattr(state, "grid_inspection_markup_signature", ()) or ()) != self._grid_markup_signature():
            return True
        # The zone decides what is checked at all: turning it off cannot be narrowed from a run with
        # it. Runs of older versions do not say; they stay as they are until recomputed.
        if "conductor_zone_enabled" in stored and bool(stored["conductor_zone_enabled"]) != bool(
            live.get("conductor_zone_enabled")
        ):
            return True
        # Sparse cells are marked over the whole layer: another search window needs the run again.
        if ("sparse_reach_auto" in stored or "sparse_reach_sites" in stored) and (
            self._sparse_reach_from_payload(stored) != self._sparse_reach_from_payload(live)
        ):
            return True
        # Runs before the free sides were a setting searched along the axes: they ask for a run too.
        if "sparse_reach_auto" in stored and normalize_free_sides(
            stored.get("sparse_free_sides", 4)
        ) != normalize_free_sides(live.get("sparse_free_sides", DEFAULT_SPARSE_FREE_SIDES)):
            return True
        run_types = stored.get("enabled_error_types")
        return not can_narrow(
            run_debris_min_area_px=default_run_debris_min_area(stored),
            run_reason_types=None if run_types is None else [str(item) for item in run_types],
            debris_min_area_px=int(live["debris_min_area_px"]),
            enabled_reason_types=[str(item) for item in (live.get("enabled_error_types") or ())],
        )

    def _grid_narrowing_context_state(self):
        running = getattr(self, "_active_compute_state", None)
        if running is not None and getattr(self, "_worker_kind", None) == "grid_inspection":
            return running
        return self._current_tab_state() if hasattr(self, "matrix_tabs") else None

    def _merge_grid_layer_results(
        self,
        layers: dict[str, object],
        *,
        record_key: str = "",
        state=None,
        matrix_selection: str | None = None,
    ) -> GridFrameAnalysisResult | None:
        """Unified matrix uses the mask layer. Confidence verdicts stay out of the defect score.

        The mask layer is narrowed to the live debris size and defect types, so the matrix
        follows those settings without a new run.
        ``matrix_selection`` / ``state`` make hide-in-dirt follow a detached window's layer.
        """

        mask_reasons = {
            "filled_cell",
            "partial_filled_cell",
            "small_artifact",
            "broken_geometry",
            "merged_contour",
            "split_cell",
            "unknown_anomaly",
            "sparse_cell",
            "edge_clipped_cell",
        }
        binary = layers.get("binary")
        ctx_state = (
            state
            if state is not None
            else (self._grid_narrowing_context_state() if isinstance(self, KarakalPresenter) else None)
        )
        refresh_ctx = getattr(self, "_dirt_filter_refresh_context", None) if isinstance(self, KarakalPresenter) else None
        if isinstance(refresh_ctx, _DirtFilterRefreshContext):
            narrowing = refresh_ctx.narrowing
            hide_in_dirt = bool(refresh_ctx.hide_in_dirt)
        else:
            narrowing = self._grid_narrowing_for_state(ctx_state) if isinstance(self, KarakalPresenter) else None
            hide_in_dirt = isinstance(self, KarakalPresenter) and self._hide_dirt_errors_enabled()
        if narrowing is not None and isinstance(binary, GridFrameAnalysisResult):
            binary = narrow_grid_frame_result(binary, narrowing)
        if hide_in_dirt and record_key and isinstance(binary, GridFrameAnalysisResult):
            if matrix_selection:
                regions_single = self._dirt_regions_for_matrix_selection(
                    ctx_state, matrix_selection, str(record_key), pair_only=False
                )
            else:
                regions_single = self._dirt_regions_for_error_slot(ctx_state, 0, str(record_key))
            if regions_single:
                from ..core.dirt_error_link import filter_frame_result_by_dirt

                binary = filter_frame_result_by_dirt(binary, regions_single, hide_in_dirt=True)
        base = binary if isinstance(binary, GridFrameAnalysisResult) else None
        if base is None:
            for item in layers.values():
                if isinstance(item, GridFrameAnalysisResult):
                    base = item
                    break
        if base is None:
            return None
        cells = []
        seen: set[tuple[int, int, int, int, str]] = set()

        def _take(result: GridFrameAnalysisResult, allowed: set[str]) -> None:
            for cell in getattr(result, "per_cell_results", ()) or ():
                reasons = tuple(reason for reason in (getattr(cell, "reasons", ()) or ()) if str(reason) in allowed)
                if not reasons or str(getattr(cell, "status", "")) == "normal":
                    continue
                bbox = tuple(int(value) for value in getattr(cell, "bbox", (0, 0, 0, 0))[:4])
                key = (*bbox, reasons[0])
                if key in seen:
                    continue
                seen.add(key)
                cells.append(cell if reasons == tuple(getattr(cell, "reasons", ()) or ()) else replace(cell, reasons=reasons))

        if isinstance(binary, GridFrameAnalysisResult):
            _take(binary, mask_reasons)
        conflict = layers.get(PAIR_MARKS_LAYER)
        include_conflict = not hasattr(self, "_class_conflict_user_wants") or self._class_conflict_selected()
        if isinstance(conflict, GridFrameAnalysisResult) and include_conflict:
            if hide_in_dirt and record_key:
                if matrix_selection:
                    regions_pair = self._dirt_regions_for_matrix_selection(
                        ctx_state, matrix_selection, str(record_key), pair_only=True
                    )
                else:
                    regions_pair = self._dirt_regions_for_error_slot(ctx_state, 1, str(record_key))
                if regions_pair:
                    from ..core.dirt_error_link import filter_frame_result_by_dirt

                    conflict = filter_frame_result_by_dirt(conflict, regions_pair, hide_in_dirt=True)
            _take(conflict, {"class_conflict"})
        damage_score = float(getattr(binary if isinstance(binary, GridFrameAnalysisResult) else base, "damage_score", 0.0) or 0.0)
        return replace(
            base,
            per_cell_results=tuple(cells),
            damage_score=damage_score,
            broken_cells=len(cells),
            detected_cells=len(cells),
        )

    def _begin_grid_calibration(self, state, records: tuple) -> None:
        keys = tuple(str(getattr(record, "key", "") or "") for record in records[:20] if getattr(record, "key", None))
        self._grid_calibration = replace(self._grid_calibration, calibration_frame_keys=keys)
        self._prepare_calibration_frames(state, records)
        if records:
            self._open_record_details(records[0], state)
        self._refresh_grid_calibration_summary()
        self._update_grid_calibration_status()

    def _begin_diverse_grid_calibration(self, state) -> None:
        from ..core.grid_calibration import select_diverse_calibration_keys

        records = tuple(getattr(getattr(state, "build_result", None), "records", ()) or ())
        keys = select_diverse_calibration_keys(records, limit=8)
        selected = tuple(record for record in records if str(getattr(record, "key", "")) in keys)
        if selected:
            self._begin_grid_calibration(state, selected)

    def _prepare_calibration_frames(self, state, records: tuple) -> None:
        if getattr(self, "_grid_prepared_frames", None) is None:
            self._grid_prepared_frames = {}
        for record in records:
            try:
                self._analyze_grid_record_for_details(record, state, self._grid_tuning_values())
            except Exception:
                continue

    def _update_grid_calibration_status(self) -> None:
        label = getattr(self, "grid_inspection_status_label", None)
        if label is None:
            return
        calibration = getattr(self, "_grid_calibration_confirmed", None) or getattr(self, "_grid_calibration", None)
        keys = tuple(getattr(calibration, "calibration_frame_keys", ()) or ())
        examples = tuple(getattr(calibration, "examples", ()) or ())
        marked = len(getattr(self, "_grid_markup_paths", ()) or ())
        fingerprint = ""
        if calibration is not None and hasattr(calibration, "fingerprint"):
            fingerprint = str(calibration.fingerprint())
        analyzed = str(getattr(self, "_grid_analyzed_fingerprint", "") or "")
        state = self._current_tab_state() if hasattr(self, "matrix_tabs") else None
        needs_rerun = self._grid_matrix_needs_rerun(state)
        label.setStyleSheet("color: #f59e0b; font-weight: 600;" if needs_rerun else "")
        if needs_rerun:
            label.setText(self._t("grid_tuning.status_needs_rerun") + self._bank_controller.status_suffix())
        elif not keys and not examples:
            label.setText(self._t("grid_tuning.status_preset"))
        elif analyzed and fingerprint and analyzed != fingerprint:
            label.setText(self._t("grid_tuning.status_stale"))
        else:
            label.setText(
                self._t(
                    "grid_tuning.status_confirmed",
                    frames=len(keys),
                    marked=marked,
                    examples=len(examples),
                )
            )

    def _choose_grid_markup(self) -> None:
        paths, _selected = QFileDialog.getOpenFileNames(self._view, self._t("grid_tuning.choose_markup"))
        if not paths:
            return
        self._grid_markup_paths = tuple(str(path) for path in paths)
        dialog = getattr(self, "_grid_tuning_dialog", None)
        if dialog is not None and hasattr(dialog, "set_markup_available"):
            dialog.set_markup_available(True, "")

    def _fit_grid_markup(self, details_dialog=None) -> None:
        from ..core.grid_ground_truth import fit_markup, match_masks

        frames = []
        missed = 0
        for network, truth in self._markup_mask_pairs():
            try:
                matched = match_masks(network, truth)
            except ValueError:
                continue
            frames.append(matched)
            missed += int(matched.get("missed", 0))
        if not frames:
            return
        fitted = fit_markup(frames)
        sliders = dict(fitted.get("sliders") or {})
        if sliders:
            values = dict(self._grid_tuning_values())
            values.update(sliders)
            self._grid_preview_tuning = values
            dialog = getattr(self, "_grid_tuning_dialog", None)
            if dialog is not None and hasattr(dialog, "set_values"):
                dialog.set_values(values)
            self._refresh_grid_details_preview(details_dialog, values)
        metrics = dict(fitted.get("metrics") or {})
        text = self._t(
            "grid_tuning.markup_metrics",
            found=int(metrics.get("found", 0)),
            errors=int(metrics.get("errors", 0)),
            false=int(metrics.get("false", 0)),
            normals=int(metrics.get("normals", 0)),
            missed=missed,
        )
        warning = str(fitted.get("warning") or "")
        if warning:
            text = f"{text} {self._t(warning)}"
        dialog = getattr(self, "_grid_tuning_dialog", None)
        if dialog is not None and hasattr(dialog, "set_summary"):
            dialog.set_summary(text)

    def _markup_mask_pairs(self):
        from ..core.image_io import load_grayscale_image

        paths = tuple(getattr(self, "_grid_markup_paths", ()) or ())
        state = self._current_tab_state()
        records = tuple(getattr(getattr(state, "build_result", None), "records", ()) or ())
        model_id = str(self._grid_inspection_model_id_for_state(state) or "") if state is not None else ""
        by_stem = {Path(path).stem: path for path in paths}
        pairs = []
        for record in records:
            key = str(getattr(record, "key", "") or "")
            mask_paths = getattr(record, "model_mask_paths", {}) or {}
            network_path = str(mask_paths.get(model_id) or "")
            markup_path = by_stem.get(Path(network_path).stem) or by_stem.get(key) or by_stem.get(Path(key).stem)
            if not network_path or not markup_path:
                continue
            # cv2.imread cannot open non-ASCII Windows paths; such pairs were silently skipped.
            try:
                network = load_grayscale_image(Path(network_path))
                truth = load_grayscale_image(Path(markup_path))
            except (OSError, ValueError):
                continue
            pairs.append((network, truth))
        return pairs

    def _fit_grid_thresholds(self, details_dialog=None) -> None:
        from ..core.grid_calibration import fit_sliders_from_examples

        fitted = fit_sliders_from_examples(self._grid_calibration.examples)
        if not fitted:
            return
        values = dict(self._grid_tuning_values())
        values.update(fitted)
        self._grid_preview_tuning = values
        dialog = getattr(self, "_grid_tuning_dialog", None)
        if dialog is not None and hasattr(dialog, "set_values"):
            dialog.set_values(values)
        self._refresh_grid_details_preview(details_dialog, values)

    def _refresh_grid_calibration_summary(self, dialog=None) -> None:
        from ..core.grid_calibration import calibration_summary

        target = dialog or getattr(self, "_grid_tuning_dialog", None)
        if target is None or not hasattr(target, "set_summary"):
            return
        frames = self._calibration_summary_frames()
        summary = calibration_summary(frames)
        target.set_summary(
            self._t(
                "grid_tuning.summary",
                before=summary["before"],
                after=summary["after"],
                ok=summary["examples_ok"],
                total=summary["examples_total"],
            )
        )

    def _sync_grid_examples(self, frame_key: str, examples: list, details_dialog=None) -> None:
        self._grid_frame_examples[str(frame_key)] = list(examples)
        collected: list[GridCellExample] = []
        samples: list[dict[str, object]] = []
        for key, rows in self._grid_frame_examples.items():
            for row in rows:
                features = row.get("features") if isinstance(row, dict) else None
                if not isinstance(features, dict) or not features:
                    continue
                label = str(row.get("label") or "normal")
                if label == "good":
                    label = "normal"
                bbox_raw = tuple(row.get("bbox") or (0, 0, 0, 0))
                bbox = tuple(int(value) for value in bbox_raw[:4])
                if len(bbox) < 4:
                    bbox = (0, 0, 0, 0)
                collected.append(
                    GridCellExample(
                        label=label,
                        features=tuple((str(name), float(value)) for name, value in features.items()),
                        frame_key=str(key),
                        bbox=bbox,  # type: ignore[arg-type]
                    )
                )
                samples.append({"label": label, "features": features})
        reference = reference_from_normal_examples(samples)
        self._grid_calibration = replace(
            self._grid_calibration,
            examples=tuple(collected[:500]),
            reference=reference,
        )
        # Matrix analysis reads the confirmed calibration. Keep its examples in step with the marks,
        # otherwise a later run still uses the pre-mark snapshot.
        confirmed = getattr(self, "_grid_calibration_confirmed", None)
        if confirmed is None:
            self._grid_calibration_confirmed = self._grid_calibration
        else:
            self._grid_calibration_confirmed = replace(
                confirmed,
                examples=self._grid_calibration.examples,
                reference=reference,
            )
        if details_dialog is not None:
            tuning = self._grid_preview_tuning or self._grid_tuning_values()
            self._refresh_grid_details_preview(details_dialog, tuning)
        self._refresh_grid_calibration_summary()

    def _clear_grid_tuning_dialog(self, dialog) -> None:
        if getattr(self, "_grid_tuning_dialog", None) is dialog:
            self._grid_tuning_dialog = None

    def _apply_grid_debris_min_area(self, value: int, *, source=None) -> None:
        """Store the minimum debris size and show it in the main window and every open frame."""

        self._grid_debris_min_area_px = max(0, int(value))
        controls = [getattr(self._view, "grid_debris_min_area_control", None)]
        controls.extend(getattr(dialog, "grid_debris_min_area_control", None) for dialog in self._details_dialogs)
        for control in controls:
            if control is not None and control is not source and control.value() != self._grid_debris_min_area_px:
                control.set_value(self._grid_debris_min_area_px)

    # Profiles (core.profiles) -----------------------------------------------------------------

    def _profile_settings(self) -> dict:
        """What a profile keeps: the analysis settings, the error picture format, the export's types."""

        settings = dict(self._grid_inspection_config_payload())
        for key in ("calibration_reference", "calibration_examples", "calibration_frame_keys", "calibration_fingerprint", "example_influence"):
            # Operator examples belong to a run, not to a profile.
            settings.pop(key, None)
        settings["tuning_values"] = dict(self._grid_tuning_values())
        batch = getattr(self, "_batch_controller", None)
        page = getattr(batch, "_page", None)
        if page is not None:
            settings["errors_format"] = page.errors_format()
        frame_sets = getattr(self, "_frame_sets_controller", None)
        chosen = getattr(frame_sets, "_export_error_types", None)
        settings["export_error_types"] = None if chosen is None else sorted(chosen)
        return settings

    def apply_profile_settings(self, settings: dict, name: str = "") -> None:
        values = dict(settings or {})
        preset = str(values.get("tuning_preset") or "balanced")
        combo = getattr(self, "grid_tuning_preset_combo", None)
        tuning = values.get("tuning_values")
        if preset == "custom" and isinstance(tuning, dict):
            self._grid_custom_tuning = {key: int(tuning.get(key, 0)) for key in GRID_INSPECTION_TUNING_KEYS}
        else:
            self._grid_custom_tuning = None
        self._grid_tuning_preset = preset
        self._grid_preview_tuning = None
        if combo is not None:
            index = combo.findData(preset)
            if index >= 0:
                blocker = QSignalBlocker(combo)
                combo.setCurrentIndex(index)
                del blocker
        self._set_grid_inspection_config_controls(values)
        batch = getattr(self, "_batch_controller", None)
        page = getattr(batch, "_page", None)
        if page is not None and values.get("errors_format"):
            page.set_errors_format(str(values["errors_format"]))
        frame_sets = getattr(self, "_frame_sets_controller", None)
        if frame_sets is not None:
            types = values.get("export_error_types")
            frame_sets._export_error_types = None if types is None else frozenset(str(item) for item in types)
        self._active_profile_name = str(name or "")
        self._persist_state()
        self._grid_types_refresh_timer.start()
        self.profilesChanged.emit()

    def load_profile(self, path) -> bool:
        from ..core.profiles import read_profile

        try:
            settings = read_profile(path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self._view, self._t("profiles.title"), self._t("profiles.read_failed", error=str(error)))
            return False
        self.apply_profile_settings(settings, Path(path).stem)
        return True

    def save_profile_dialog(self, parent=None) -> Path | None:
        from ..core.profiles import profile_path, save_profile

        name, accepted = QInputDialog.getText(
            parent or self._view,
            self._t("profiles.save_title"),
            self._t("profiles.save_prompt"),
            text=str(getattr(self, "_active_profile_name", "") or ""),
        )
        name = str(name or "").strip()
        if not accepted or not name:
            return None
        if profile_path(name).exists():
            answer = QMessageBox.question(
                parent or self._view, self._t("profiles.save_title"), self._t("profiles.replace", name=profile_path(name).stem)
            )
            if answer != QMessageBox.StandardButton.Yes:
                return None
        path = save_profile(name, self._profile_settings())
        self._active_profile_name = path.stem
        self.profilesChanged.emit()
        return path

    @staticmethod
    def _sparse_reach_from_payload(payload: dict | None) -> tuple[float, float]:
        """The (X, Y) search window, in pitches, a stored or live settings payload stands for."""

        values = dict(payload or {})
        if "sparse_reach_auto" in values:
            if bool(values["sparse_reach_auto"]):
                return normalize_reach(DEFAULT_SPARSE_REACH_SITES)
            return normalize_reach(
                (values.get("sparse_reach_x", DEFAULT_SPARSE_REACH_SITES), values.get("sparse_reach_y", DEFAULT_SPARSE_REACH_SITES))
            )
        return normalize_reach(values.get("sparse_reach_sites", DEFAULT_SPARSE_REACH_SITES))

    def _grid_sparse_reach_effective(self) -> tuple[float, float]:
        if bool(getattr(self, "_grid_sparse_reach_auto", True)):
            return normalize_reach(DEFAULT_SPARSE_REACH_SITES)
        return normalize_reach(getattr(self, "_grid_sparse_reach", DEFAULT_SPARSE_REACH_SITES))

    def _apply_grid_sparse_reach(self, auto: bool, reach=None) -> None:
        """«Auto» or the operator's X and Y (pitches) of the sparse cell search, shown on the panel."""

        self._grid_sparse_reach_auto = bool(auto)
        if reach is not None:
            self._grid_sparse_reach = normalize_reach(reach)
        view = self._view
        check = getattr(view, "grid_sparse_reach_auto_check", None)
        if check is not None and check.isChecked() != self._grid_sparse_reach_auto:
            blocker = QSignalBlocker(check)
            check.setChecked(self._grid_sparse_reach_auto)
            del blocker
        shown = self._grid_sparse_reach_effective()
        for name, value in (("grid_sparse_reach_x_spin", shown[0]), ("grid_sparse_reach_y_spin", shown[1])):
            spin = getattr(view, name, None)
            if spin is None:
                continue
            blocker = QSignalBlocker(spin)
            spin.setValue(float(value))
            del blocker
            spin.setEnabled(not self._grid_sparse_reach_auto)
        self._refresh_grid_sparse_reach_hint()

    def _apply_grid_sparse_free_sides(self, value: int) -> None:
        self._grid_sparse_free_sides = normalize_free_sides(value)
        spin = getattr(self._view, "grid_sparse_free_spin", None)
        if spin is not None and spin.value() != self._grid_sparse_free_sides:
            blocker = QSignalBlocker(spin)
            spin.setValue(self._grid_sparse_free_sides)
            del blocker

    def _on_grid_sparse_free_sides_changed(self, value: int) -> None:
        """Another number of free sides marks other cells: the run is recounted from the cache."""

        self._apply_grid_sparse_free_sides(int(value))
        self._persist_state()
        self._grid_types_refresh_timer.start()

    def _on_grid_sparse_reach_changed(self, *_args) -> None:
        """Another search window marks other cells: the run is recounted (frames come from the cache)."""

        view = self._view
        check = getattr(view, "grid_sparse_reach_auto_check", None)
        auto = bool(check.isChecked()) if check is not None else True
        x_spin = getattr(view, "grid_sparse_reach_x_spin", None)
        y_spin = getattr(view, "grid_sparse_reach_y_spin", None)
        reach = None
        if not auto and x_spin is not None and y_spin is not None and self._grid_sparse_reach_auto == auto:
            reach = (float(x_spin.value()), float(y_spin.value()))
        self._apply_grid_sparse_reach(auto, reach)
        self._persist_state()
        self._grid_types_refresh_timer.start()

    def _refresh_grid_sparse_reach_hint(self, state=None) -> None:
        """Under the X and Y: the shown run's lattice pitch and the window it makes, in pixels."""

        label = getattr(self._view, "grid_sparse_reach_hint", None)
        if label is None:
            return
        if state is None:
            state = self._current_tab_state() if hasattr(self, "matrix_tabs") else None
        pitch = None
        if state is not None:
            model_id = str(self._grid_inspection_model_id_for_state(state) or "")
            known = getattr(state, "grid_inspection_sparse_pitch", {}) or {}
            pitch = known.get(model_id) or next(iter(known.values()), None)
            if pitch is None and getattr(state, "grid_inspection_results_ready", False):
                pitch = run_pitch(getattr(state, "grid_inspection_payload_by_key", {}) or {})
                if pitch is not None:
                    known = dict(known)
                    known[model_id] = pitch
                    state.grid_inspection_sparse_pitch = known
        if pitch is None:
            # Nothing to tell before a run: the line appears with the run's lattice pitch.
            label.setText("")
            label.setVisible(False)
            return
        label.setVisible(True)
        reach = self._grid_sparse_reach_effective()
        label.setText(
            self._t(
                "grid_tuning.sparse_reach_pitch",
                px=f"{pitch[0]:.1f}",
                py=f"{pitch[1]:.1f}",
                wx=f"{reach[0] * pitch[0]:.0f}",
                wy=f"{reach[1] * pitch[1]:.0f}",
            )
        )

    def _grid_sparse_frames_per_row(self, state, model_ids) -> dict[str, int]:
        """Frames per row of each layer as its matrix lays them: the neighbour frames of sparse cells."""

        default = int(getattr(getattr(state, "layout_config", None), "frames_per_row", 0) or 0)
        return {str(model_id): self._layer_frames_per_row(str(model_id)) or default for model_id in model_ids if model_id}

    def _on_grid_debris_min_area_changed(self, value: int, source=None) -> None:
        self._apply_grid_debris_min_area(
            value, source=source or getattr(self._view, "grid_debris_min_area_control", None)
        )
        self._persist_state()
        self._grid_debris_refresh_timer.start()

    def _refresh_details_after_debris_change(self) -> None:
        self._apply_grid_view_settings(refresh_details=True)

    def _on_grid_error_types_changed(self, *_args) -> None:
        checks = getattr(self, "grid_error_type_checks", {}) or {}
        network_only = checks.get(AGREEMENT_REASON) if isinstance(checks, dict) else None
        if network_only is not None and _own_enabled(network_only):
            self._network_only_user_wants = bool(network_only.isChecked())
        self._grid_types_refresh_timer.start()

    def _apply_grid_view_settings(self, *, refresh_details: bool = False) -> None:
        """Re-narrow the matrix to the live debris size and defect types, then say if a run is needed."""

        if self._current_app_mode() != "grid_inspection":
            self._update_grid_calibration_status()
            return
        state = self._current_tab_state()
        if state is not None and self._shown_grid_pair(state) is not None:
            # A shown pair follows its filter (1∩0 or «Only one network found») at once.
            self._apply_grid_inspection_active_layer_view(state, streaming=False)
        if state is not None and bool(getattr(state, "grid_inspection_results_ready", False)):
            self._rebuild_unified_grid_view(state)
            self._refresh_grid_inspection_errors_panel(state)
            self._schedule_metric_histogram_update(state)
        self._update_grid_calibration_status()
        if not refresh_details:
            return
        tuning = self._grid_preview_tuning or self._grid_tuning_values()
        for details in list(self._details_dialogs):
            self._refresh_grid_details_preview(details, tuning)

    def _open_grid_tuning_dialog(self, details_dialog=None) -> None:
        if details_dialog is None:
            return
        existing = getattr(self, "_grid_tuning_dialog", None)
        if existing is not None:
            existing.close()
        dialog = GridTuningDialog(self._t, self._grid_tuning_values(), parent=details_dialog)
        record = getattr(details_dialog, "_record", None)
        model_id = ""
        state = self._current_tab_state()
        if state is not None:
            model_id = str(self._grid_inspection_model_id_for_state(state) or "")
        prob_paths = getattr(record, "model_prob_paths", {}) or {}
        has_confidence = bool(str(prob_paths.get(model_id) or "")) if model_id else False
        dialog.set_comparison_available(has_confidence, "" if has_confidence else self._t("grid_tuning.comparison_needs_confidence"))
        dialog.tuningChanged.connect(lambda values, details=details_dialog: self._on_grid_tuning_sliders_changed(values, details))
        dialog.tuningConfirmed.connect(lambda values, details=details_dialog: self._on_grid_tuning_confirmed(values, details))
        dialog.fitRequested.connect(lambda details=details_dialog: self._fit_grid_thresholds(details))
        dialog.chooseMarkupRequested.connect(self._choose_grid_markup)
        dialog.fitMarkupRequested.connect(lambda details=details_dialog: self._fit_grid_markup(details))
        dialog.set_markup_available(bool(getattr(self, "_grid_markup_paths", ())), self._t("grid_tuning.no_markup"))
        self._refresh_grid_calibration_summary(dialog)
        dialog.finished.connect(lambda *_args, dialog=dialog, details=details_dialog: self._on_grid_tuning_dialog_closed(dialog, details))
        self._grid_tuning_dialog = dialog
        dialog.show()
        dialog.raise_()

    def _on_grid_tuning_dialog_closed(self, dialog, details_dialog=None) -> None:
        self._clear_grid_tuning_dialog(dialog)
        self._grid_calibration = getattr(self, "_grid_calibration_confirmed", self._grid_calibration)
        if self._grid_preview_tuning is None:
            return
        self._grid_preview_tuning = None
        self._refresh_grid_details_preview(details_dialog, self._grid_tuning_values())

    def _on_grid_tuning_preset_changed(self, *_args) -> None:
        preset = str(self.grid_tuning_preset_combo.currentData() or "balanced")
        if preset == "custom":
            return
        self._grid_tuning_preset = preset
        self._grid_custom_tuning = None
        self._grid_preview_tuning = None
        values = self._grid_tuning_values()
        dialog = getattr(self, "_grid_tuning_dialog", None)
        if dialog is not None and hasattr(dialog, "set_values"):
            dialog.set_values(values)
        for details in list(self._details_dialogs):
            self._refresh_grid_details_preview(details, values)
        self._update_grid_calibration_status()

    def _on_grid_tuning_confirmed(self, values: dict, details_dialog=None) -> None:
        self._grid_custom_tuning = {key: int(values.get(key, 0)) for key in GRID_INSPECTION_TUNING_KEYS}
        self._grid_preview_tuning = None
        self._grid_tuning_preset = "custom"
        self._grid_calibration_confirmed = self._grid_calibration.confirmed_copy()
        self._grid_calibration = self._grid_calibration_confirmed
        service = getattr(self, "_settings_service", None)
        if service is not None and hasattr(service, "save_grid_calibration_payload"):
            service.save_grid_calibration_payload(self._grid_calibration_confirmed.to_payload())
        combo = getattr(self, "grid_tuning_preset_combo", None)
        if combo is not None and str(combo.currentData() or "") != "custom":
            index = combo.findData("custom")
            if index >= 0:
                blocker = QSignalBlocker(combo)
                combo.setCurrentIndex(index)
                del blocker
        self._refresh_grid_details_preview(details_dialog, self._grid_tuning_values())
        self._update_grid_calibration_status()

    def _on_grid_tuning_sliders_changed(self, values: dict, details_dialog=None) -> None:
        self._grid_preview_tuning = {key: int(values.get(key, 0)) for key in GRID_INSPECTION_TUNING_KEYS}
        self._refresh_grid_details_preview(details_dialog, self._grid_preview_tuning)

    def _refresh_grid_details_preview(self, details_dialog, tuning_values: dict[str, int]) -> None:
        if details_dialog is None or not hasattr(details_dialog, "apply_grid_inspection_preview"):
            return
        state = self._current_tab_state()
        record = getattr(details_dialog, "_record", None)
        if state is None or record is None:
            return
        try:
            result, cells = self._analyze_grid_record_for_details(record, state, tuning_values)
        except Exception as error:
            if hasattr(details_dialog, "show_grid_preview_message"):
                details_dialog.show_grid_preview_message(self._t("grid_tuning.preview_failed", message=error))
            return
        if result is None:
            if hasattr(details_dialog, "show_grid_preview_message"):
                details_dialog.show_grid_preview_message(self._t("grid_tuning.preview_no_mask"))
            return
        details_dialog.apply_grid_inspection_preview(result, cells)

    def _grid_score_thresholds(self, tuning_values: dict[str, int]) -> dict[str, float]:
        from ..core.grid_scoring import slider_threshold

        return {
            "fill": slider_threshold(int(tuning_values.get("fill_sensitivity", 0))),
            "geometry": slider_threshold(int(tuning_values.get("geometry_sensitivity", 0))),
            "merge": slider_threshold(int(tuning_values.get("merge_sensitivity", 0))),
            "debris": slider_threshold(int(tuning_values.get("debris_sensitivity", 0))),
        }

    # Which score each score-made reason comes from; other reasons come from rules only.
    _SCORE_OF_REASON = {
        "filled_cell": "fill",
        "partial_filled_cell": "fill",
        "broken_geometry": "geometry",
        "merged_contour": "merge",
        "small_artifact": "debris",
    }

    def _redecide_prepared_frame(
        self,
        result,
        tuning_values: dict[str, int],
        payload: dict,
        *,
        prepared_tuning: dict[str, int] | None = None,
        prepared_payload: dict | None = None,
    ):
        """Move the analyzed frame to new thresholds without analyzing it again.

        Only crossings change: a reason the new thresholds or operator examples add or
        drop by score, compared with the thresholds and examples of the analysis.
        Verdicts made by rules (fragment groups, holes, short cells, template, edge clips)
        and reasons the analysis gated off stay as analyzed, so a frame does not change
        when the sliders return to the values it was analyzed with.
        """

        from ..core.grid_anomaly import _status_for_reasons
        from ..core.grid_calibration import decide_reasons_batch

        source_cells = tuple(getattr(result, "per_cell_results", ()) or ())
        before_values = dict(prepared_tuning or tuning_values)
        before = self._grid_score_thresholds(before_values)
        after = self._grid_score_thresholds(tuning_values)
        before_payload = dict(prepared_payload if prepared_payload is not None else payload)
        examples = list(payload.get("calibration_examples") or ())
        influence = float(payload.get("example_influence", 0.5))
        before_examples = list(before_payload.get("calibration_examples") or ())
        before_influence = float(before_payload.get("example_influence", 0.5))
        if before == after and before_examples == examples and before_influence == influence:
            return result, source_cells
        feature_rows = [dict(cell.feature_snapshot or ()) for cell in source_cells]
        score_rows = [
            {
                "fill": float(features.get("fill_score", 0.0)),
                "geometry": float(features.get("geometry_score", 0.0)),
                "merge": float(features.get("merge_score", 0.0)),
                "debris": float(features.get("debris_score", 0.0)),
                "edge": float(features.get("edge_score", 0.0)),
            }
            for features in feature_rows
        ]
        decided_before = decide_reasons_batch(
            score_rows,
            before,
            feature_rows=feature_rows,
            examples=before_examples,
            example_influence=before_influence,
            edge_enabled=False,
        )
        decided_after = decide_reasons_batch(
            score_rows,
            after,
            feature_rows=feature_rows,
            examples=examples,
            example_influence=influence,
            edge_enabled=False,
        )
        cells = []
        for cell, features, scores, was, now in zip(source_cells, feature_rows, score_rows, decided_before, decided_after):
            if "geometry_score" not in features:
                # Fragment groups, zones: made by rules, no scores to move.
                cells.append(cell)
                continue
            reasons = [str(reason) for reason in (cell.reasons or ())]
            was_set, now_set = set(was), set(now)
            for reason in was_set - now_set:
                if reason in reasons:
                    reasons.remove(reason)
            for reason in now:
                # A reason the analysis gated off at the old thresholds stays off.
                if reason not in was_set and reason not in reasons:
                    reasons.append(reason)
            reasons_t = tuple(dict.fromkeys(reasons))
            if reasons_t == tuple(cell.reasons or ()):
                cells.append(cell)
                continue
            marked = bool(reasons_t)
            score = max(
                (scores[self._SCORE_OF_REASON[reason]] for reason in reasons_t if reason in self._SCORE_OF_REASON),
                default=float(cell.score),
            )
            cells.append(
                replace(
                    cell,
                    reasons=reasons_t,
                    status=_status_for_reasons(reasons_t) if marked else "normal",
                    score=float(score) if marked else 0.0,
                )
            )
        updated = replace(result, per_cell_results=tuple(cells))
        return updated, tuple(cells)

    def _calibration_summary_frames(self) -> list[dict[str, object]]:
        from ..core.grid_calibration import decide_reasons

        prepared = getattr(self, "_grid_prepared_frames", {}) or {}
        confirmed = getattr(self, "_grid_calibration_confirmed", None)
        working = getattr(self, "_grid_calibration", None)
        before_values = dict(getattr(confirmed, "sliders", None) or self._grid_tuning_values())
        after_values = dict(self._grid_preview_tuning or getattr(working, "sliders", None) or self._grid_tuning_values())
        before_thresholds = self._grid_score_thresholds(before_values)
        after_thresholds = self._grid_score_thresholds(after_values)
        examples = list(getattr(working, "examples", ()) or ())
        influence = float(getattr(working, "example_influence", 0.5))
        rows = []
        seen_keys = set()
        for token, result in prepared.items():
            frame_key = str(token[0])
            seen_keys.add(frame_key)
            before_count = 0
            after_count = 0
            for cell in tuple(getattr(result, "per_cell_results", ()) or ()):
                features = dict(cell.feature_snapshot or ())
                scores = {
                    "fill": float(features.get("fill_score", 0.0)),
                    "geometry": float(features.get("geometry_score", 0.0)),
                    "merge": float(features.get("merge_score", 0.0)),
                    "debris": float(features.get("debris_score", 0.0)),
                }
                if decide_reasons(scores, before_thresholds, features=features, example_influence=0.0):
                    before_count += 1
                if decide_reasons(scores, after_thresholds, features=features, examples=[{"label": item.label, "features": item.feature_map() or {}} for item in examples], example_influence=influence):
                    after_count += 1
            frame_examples = [item for item in examples if str(item.frame_key) == frame_key]
            ok = self._matching_examples(frame_examples, after_thresholds, examples, influence)
            rows.append(
                {
                    "key": frame_key,
                    "before": before_count,
                    "after": after_count,
                    "examples_ok": ok,
                    "examples_total": len(frame_examples),
                    "disputed": 0,
                }
            )
        leftover = [item for item in examples if str(item.frame_key) not in seen_keys]
        if leftover:
            ok = self._matching_examples(leftover, after_thresholds, examples, influence)
            rows.append(
                {
                    "key": "",
                    "before": 0,
                    "after": 0,
                    "examples_ok": ok,
                    "examples_total": len(leftover),
                    "disputed": 0,
                }
            )
        return rows

    @staticmethod
    def _matching_examples(frame_examples, thresholds, examples, influence) -> int:
        from ..core.grid_calibration import decide_reasons, example_detector_scores

        example_rows = [{"label": item.label, "features": item.feature_map() or {}} for item in examples]
        matched = 0
        for item in frame_examples:
            features = item.feature_map() or {}
            if not features:
                continue
            reasons = decide_reasons(
                example_detector_scores(features),
                thresholds,
                features=features,
                examples=example_rows,
                example_influence=influence,
            )
            label = "normal" if item.label == "good" else str(item.label)
            if label in {"normal", "ignore"}:
                if not reasons:
                    matched += 1
            elif label in reasons:
                matched += 1
        return matched

    def _analyze_grid_record_for_details(self, record, state, tuning_values: dict[str, int]):
        from ..core.grid_anomaly import analyze_grid_frame_path

        model_id = str(self._grid_inspection_model_id_for_state(state) or "")
        prob_paths = getattr(record, "model_prob_paths", {}) or {}
        mask_paths = getattr(record, "model_mask_paths", {}) or {}
        confidence_path = str(prob_paths.get(model_id) or "") if model_id else ""
        binary_path = str(mask_paths.get(model_id) or "") if model_id else ""
        if not binary_path:
            return None, ()
        payload = dict(self._grid_inspection_config_payload())
        payload.update({key: int(tuning_values.get(key, payload.get(key, 0))) for key in GRID_INSPECTION_TUNING_KEYS})
        self._put_calibration_in_payload(payload, getattr(self, "_grid_calibration", None))
        config = self._grid_damage_config_from_payload(payload)
        frame_id = str(getattr(record, "key", "") or "")
        run_profile = self._grid_details_run_profile(state, model_id, record)
        if uses_normal_bank(run_profile, config):
            # Grid-free analysis with the run's bank: the sliders change the result, so it is
            # analyzed again for every slider position instead of moving stored scores.
            result = analyze_grid_frame_path(
                binary_path,
                frame_id=frame_id,
                config=replace(config, cell_representation="binary"),
                reference_profile=run_profile,
                use_cache=False,
                confidence_path=confidence_path or None,
            )
            shown = KarakalPresenter._shown_details_result(self, result, state, frame_id)
            return shown, tuple(getattr(shown, "per_cell_results", ()) or ())
        reference_key = json.dumps(payload.get("calibration_reference") or {}, sort_keys=True, default=str)
        cache_token = (frame_id, binary_path, confidence_path, reference_key)
        prepared = getattr(self, "_grid_prepared_frames", {}).get(cache_token)
        if prepared is not None:
            prepared_state = (getattr(self, "_grid_prepared_tuning", {}) or {}).get(cache_token) or {}
            decided, _cells = self._redecide_prepared_frame(
                prepared,
                tuning_values,
                payload,
                prepared_tuning=prepared_state.get("tuning"),
                prepared_payload=prepared_state.get("payload"),
            )
            shown = KarakalPresenter._shown_details_result(self, decided, state, frame_id)
            return shown, tuple(getattr(shown, "per_cell_results", ()) or ())
        binary_result = None
        binary_error: Exception | None = None
        if binary_path:
            try:
                binary_result = analyze_grid_frame_path(
                    binary_path,
                    frame_id=frame_id,
                    config=replace(config, cell_representation="binary"),
                    use_cache=False,
                    confidence_path=confidence_path or None,
                )
            except Exception as error:
                binary_error = error
                binary_result = None
        if binary_result is None and binary_error is not None:
            raise binary_error
        cells = tuple(getattr(binary_result, "per_cell_results", ()) or ())
        cache = getattr(self, "_grid_prepared_frames", None)
        if cache is None:
            cache = {}
            self._grid_prepared_frames = cache
        cache[cache_token] = binary_result
        tuning_cache = getattr(self, "_grid_prepared_tuning", None)
        if tuning_cache is None:
            tuning_cache = {}
            self._grid_prepared_tuning = tuning_cache
        tuning_cache[cache_token] = {
            "tuning": dict(tuning_values),
            "payload": {
                "calibration_examples": list(payload.get("calibration_examples") or ()),
                "example_influence": float(payload.get("example_influence", 0.5)),
            },
        }
        self._refresh_grid_calibration_summary()
        shown = KarakalPresenter._shown_details_result(self, binary_result, state, frame_id)
        return shown, tuple(getattr(shown, "per_cell_results", ()) or ())

    def _grid_details_run_profile(self, state, model_id: str, record):
        """The bank of normal cells the frame window judges by: the last run's, else a small one.

        Before any run there is no bank; one is built from up to 8 frames of the tab (a few seconds,
        once) so the frame window shows what a run would.
        """

        profiles = getattr(state, "grid_inspection_run_profiles", None)
        if not isinstance(profiles, dict):
            return None
        profile = profiles.get(str(model_id))
        if profile is not None:
            return profile
        records = tuple(getattr(getattr(state, "build_result", None), "records", ()) or ()) or (record,)
        request = self._estimate_run_cell_reference_profile_for_state(
            state, GridDamageAnalysisConfig(), model_id=str(model_id), records=records
        )
        if request is None:
            return None
        if request.attached_bank is not None:
            profile = request.resolve()
        else:
            profile = estimate_run_normal_profile(
                request.mask_paths,
                sample_limit=min(8, len(request.mask_paths)) or 8,
                frame_id=f"details:{model_id}",
                markup_paths=request.markup_paths,
                manual_cells=request.manual_cells,
            )
            if profile is not None and request.excluded_keys:
                profile = with_bank_edits(profile, request.manual_cells, request.excluded_keys)
        if profile is not None:
            profiles[str(model_id)] = profile
        return profile

    def _shown_details_result(self, result, state, frame_id: str):
        """Frame-window result as shown: the operator's debris size hides small debris only."""

        if isinstance(result, GridFrameAnalysisResult):
            result = narrow_grid_frame_result(
                result, GridNarrowing(debris_min_area_px=int(getattr(self, "_grid_debris_min_area_px", DEBRIS_MIN_AREA_PX)))
            )
            selected = getattr(self, "_selected_grid_error_types", None)
            if callable(selected) and SPARSE_REASON in set(selected()):
                # One frame cannot tell its sparse cells (the neighbour frames take part): the run's marks.
                result = copy_sparse_marks(result, KarakalPresenter._stored_binary_result(self, state, frame_id))
        return KarakalPresenter._with_stored_class_conflict(self, result, state, frame_id)

    def _stored_binary_result(self, state, frame_id: str):
        if state is None:
            return None
        model_id = str(self._grid_inspection_model_id_for_state(state) or "")
        by_model = getattr(state, "grid_inspection_payloads_by_model", {}) or {}
        stored = ((by_model.get(model_id) or {}).get("binary") or {}).get(str(frame_id))
        if stored is None:
            stored = ((getattr(state, "grid_inspection_payloads_by_layer", {}) or {}).get("binary") or {}).get(str(frame_id))
        return stored

    def _unified_grid_payloads_for_keys(
        self,
        layers: dict[str, dict[str, object]],
        keys,
    ) -> dict[str, GridFrameAnalysisResult]:
        unified: dict[str, GridFrameAnalysisResult] = {}
        for record_key in keys:
            merged = self._merge_grid_layer_results(
                {layer_key: layers[layer_key].get(record_key) for layer_key in layers},
                record_key=str(record_key),
            )
            if merged is not None:
                unified[str(record_key)] = merged
        return unified

    def _streaming_unified_grid_payloads(
        self,
        layers: dict[str, dict[str, object]],
        changed_keys: set[str],
    ) -> dict[str, GridFrameAnalysisResult]:
        """Keep the unified map of the running job current by merging only changed frames."""

        cache = getattr(self, "_grid_streaming_unified", None)
        if cache is None:
            cache = self._unified_grid_payloads_for_keys(layers, {key for layer in layers.values() for key in layer})
            self._grid_streaming_unified = cache
            return cache
        merged = self._unified_grid_payloads_for_keys(layers, changed_keys)
        for key in changed_keys:
            if key in merged:
                cache[key] = merged[key]
            else:
                cache.pop(key, None)
        return cache

    def _apply_grid_inspection_worker_payloads(
        self,
        state: ExtendMatrixTabState,
        payloads: dict[str, object],
        *,
        replace_all: bool,
    ) -> None:
        layer_keys = self._grid_inspection_layer_keys()
        existing = getattr(state, "grid_inspection_payloads_by_layer", None)
        if replace_all:
            layers = {key: {} for key in layer_keys}
        elif isinstance(existing, dict) and all(key in layer_keys for key in existing):
            # A streamed batch adds to the maps of the run in place: copying every finished frame
            # per batch made long runs quadratic.
            layers = existing
        else:
            layers = {key: dict(value) for key, value in (existing or {}).items() if key in layer_keys}
        for layer_key in layer_keys:
            layers.setdefault(layer_key, {})
        changed = {key: {} for key in self._grid_inspection_layer_keys()}
        for record_key, payload in payloads.items():
            if isinstance(payload, dict):
                for layer_key in self._grid_inspection_layer_keys():
                    result = payload.get(layer_key)
                    if result is not None:
                        layers[layer_key][str(record_key)] = result
                        changed[layer_key][str(record_key)] = result
            else:
                layers["binary"][str(record_key)] = payload
                changed["binary"][str(record_key)] = payload
        state.grid_inspection_payloads_by_layer = layers
        model_id = str(getattr(state, "grid_inspection_model_id", "") or "")
        if model_id:
            by_model = dict(getattr(state, "grid_inspection_payloads_by_model", {}) or {})
            stored = by_model.get(model_id)
            if replace_all or not isinstance(stored, dict):
                stored = dict(stored or {})
                for layer_key, payload_map in layers.items():
                    stored[layer_key] = dict(payload_map)
            else:
                for layer_key, batch_map in changed.items():
                    if batch_map:
                        stored.setdefault(layer_key, {}).update(batch_map)
            by_model[model_id] = stored
            state.grid_inspection_payloads_by_model = by_model
        defer_batch = not replace_all and self._defer_live_ui()
        state.grid_inspection_layer = "unified"
        if defer_batch:
            # Deferred / off: nothing reads the unified map mid-run; the finished handler builds it
            # once from the layers instead of merging it per batch.
            state.grid_inspection_results_ready = any(bool(value) for value in layers.values())
            return
        if replace_all:
            self._grid_streaming_unified = None
            unified_payloads = self._unified_grid_payloads_for_keys(
                layers, {key for layer in layers.values() for key in layer}
            )
            state.grid_inspection_payload_by_key = dict(unified_payloads)
        else:
            # Streaming batches merge only their own frames; re-merging every
            # finished frame per batch made long runs quadratic.
            unified_payloads = self._streaming_unified_grid_payloads(layers, {str(key) for key in payloads})
            state.grid_inspection_payload_by_key = unified_payloads
            # The percentile caches are keyed by the identity of this map, which now stays the same.
            state.percentile_cache.clear()
            state.repeated_percentile_cache.clear()
        state.grid_inspection_results_ready = bool(unified_payloads) or any(bool(value) for value in layers.values())
        self._sync_grid_inspection_layer_tabs(state)
        views = self._grid_inspection_views()
        unified_view = views.get("unified")
        if unified_view is not None:
            if replace_all:
                unified_view.set_grid_inspection_payloads(unified_payloads, enabled=True)
            else:
                changed_unified = {key: unified_payloads[key] for key in payloads if key in unified_payloads}
                if changed_unified:
                    unified_view.update_grid_inspection_payloads(changed_unified)
        for layer_key, view in views.items():
            if layer_key == "unified":
                continue
            if replace_all:
                view.set_grid_inspection_payloads(layers.get(layer_key, {}), enabled=True)
            elif changed.get(layer_key):
                view.update_grid_inspection_payloads(changed[layer_key])
        self._refresh_open_details_class_conflict(state)

    def _on_grid_inspection_finished(self, payloads: object, *, generation: int | None = None) -> None:
        if not self._is_active_request_generation(generation):
            return
        self._show_progress_bar(visible=False)
        state = self._active_compute_state or self._current_tab_state()
        if state is None or not hasattr(self, "grid_inspection_matrix_view"):
            return
        multi_model_run = bool(getattr(self, "_active_multi_model_run_ids", ()) or ()) or bool(
            getattr(self, "_active_grid_pair_only", False)
        )
        pair_only = bool(getattr(self, "_active_grid_pair_only", False))
        # The summary refresh below fills the error list once; the apply steps must not fill it first.
        self._grid_errors_refresh_suppressed = not pair_only
        try:
            if multi_model_run and isinstance(payloads, dict):
                self._apply_multi_model_finished_payloads(state, payloads)
            else:
                payload_map = {str(key): value for key, value in payloads.items()} if isinstance(payloads, dict) else {}
                self._apply_grid_inspection_worker_payloads(state, payload_map, replace_all=True)
        finally:
            self._grid_errors_refresh_suppressed = False
        self._active_multi_model_run_ids = ()
        self._active_grid_pair_only = False
        self._refresh_pair_matrix()
        if pair_only:
            for view in self._grid_inspection_views().values():
                view.finalize_grid_inspection_payloads()
            self._sync_action_buttons()
            return
        sparse_info = dict(getattr(self._worker, "sparse_info", {}) or {}) if self._worker is not None else {}
        pitches = {str(key): tuple(info["pitch"]) for key, info in sparse_info.items() if info.get("pitch")}
        if pitches:
            state.grid_inspection_sparse_pitch = pitches
        self._refresh_grid_sparse_reach_hint(state)
        confirmed = getattr(self, "_grid_calibration_confirmed", None)
        if confirmed is not None and hasattr(confirmed, "fingerprint"):
            self._grid_analyzed_fingerprint = confirmed.fingerprint()
        from ..core.grid_anomaly import GRID_DAMAGE_ALGORITHM_VERSION

        state.grid_inspection_algorithm_version = GRID_DAMAGE_ALGORITHM_VERSION
        self._update_grid_calibration_status()
        state.percentile_cache.clear()
        state.repeated_percentile_cache.clear()
        self._active_processing_keys = set()
        state.processing_state_by_key.clear()
        state.matrix_view.set_processing_keys(set())
        for view in self._grid_inspection_views().values():
            view.set_processing_keys(set())
            view.finalize_grid_inspection_payloads()
        self._refresh_all_detached_matrix_windows()
        if self._current_app_mode() == "grid_inspection":
            self.grid_inspection_matrix_view.viewport().update()
            self._later(50, lambda s=state: self._finish_grid_inspection_summary_refresh(s))
        self._sync_action_buttons()
        dirt = getattr(self, "_dirt_controller", None)
        if dirt is not None:
            # Dirty regions are looked for after the cell check when the operator asked for it.
            self._later(0, dirt.analysis_finished)
        project = getattr(self, "_project_controller", None)
        if project is not None:
            # The run is saved as (or into) its project.
            self._later(0, project.results_changed)

    def _finish_grid_inspection_summary_refresh(self, state: ExtendMatrixTabState) -> None:
        try:
            if (
                state.widget not in self._tab_states
                or self._current_tab_state() is not state
                or self._current_app_mode() != "grid_inspection"
            ):
                return
        except RuntimeError:
            # The window was closed before this deferred refresh ran.
            return
        self._refresh_grid_inspection_errors_panel(state, force_full=True)
        self._schedule_metric_histogram_update(state)

    def _on_grid_inspection_batch(self, payloads: object, *, generation: int | None = None) -> None:
        if not self._is_active_request_generation(generation) or not isinstance(payloads, dict):
            return
        state = self._active_compute_state
        if state is None or not hasattr(self, "grid_inspection_matrix_view"):
            return
        batch = {str(key): value for key, value in payloads.items()}
        if not batch:
            return
        self._apply_grid_inspection_worker_payloads(state, batch, replace_all=False)

    def _on_grid_inspection_multi_model_batch(
        self, payloads: object, *, generation: int | None = None
    ) -> None:
        if not self._is_active_request_generation(generation) or not isinstance(payloads, dict):
            return
        state = self._active_compute_state
        if state is None or not hasattr(self, "grid_inspection_matrix_view"):
            return
        # payloads shape: {model_id: {frame_key: {layer_key: GridFrameAnalysisResult}}}
        by_model = dict(getattr(state, "grid_inspection_payloads_by_model", {}) or {})
        by_pair = getattr(state, "grid_inspection_payloads_by_pair", None)
        if by_pair is None:
            by_pair = state.grid_inspection_payloads_by_pair = {}
        changed_keys: set[str] = set()
        pair_changed: dict[str, set[str]] = {}
        for model_id, frame_map in payloads.items():
            if not isinstance(frame_map, dict):
                continue
            if parse_pair_key(model_id) is not None:
                stored_pair = by_pair.setdefault(str(model_id), {})
                for frame_key, layer_payload in frame_map.items():
                    result = layer_payload.get(PAIR_CONFLICT_LAYER) if isinstance(layer_payload, dict) else None
                    if result is not None:
                        stored_pair[str(frame_key)] = result
                        pair_changed.setdefault(str(model_id), set()).add(str(frame_key))
                continue
            stored = dict(by_model.get(str(model_id)) or {})
            for layer_key in self._grid_inspection_layer_keys():
                stored.setdefault(layer_key, {})
            for frame_key, layer_payload in frame_map.items():
                if not isinstance(layer_payload, dict):
                    continue
                for layer_key, result in layer_payload.items():
                    if result is None:
                        continue
                    stored.setdefault(str(layer_key), {})[str(frame_key)] = result
                    changed_keys.add(str(frame_key))
            by_model[str(model_id)] = stored
        state.grid_inspection_payloads_by_model = by_model
        if pair_changed:
            self._stream_grid_pair_keys(state, pair_changed)
        if not changed_keys:
            return
        layers = getattr(state, "grid_inspection_payloads_by_layer", {}) or {}
        if not any(layers.get(key) for key in self._grid_inspection_layer_keys()):
            # First batch of the run sets up layers, tabs and views once.
            self._apply_grid_inspection_active_layer_view(state, streaming=True)
            return
        self._stream_grid_inspection_active_layer_keys(state, changed_keys)

    def _stream_grid_inspection_active_layer_keys(self, state: ExtendMatrixTabState, changed_keys: set[str]) -> None:
        """Project only the frames of one streamed batch onto the displayed layers.

        Re-projecting every finished frame per batch rebuilt the whole scene
        thousands of times on big runs. The finished handler still does one full pass.
        """

        selection = self._grid_inspection_matrix_selection(state)
        if not selection or parse_pair_key(selection) is not None:
            # A shown pair takes its own batches (_stream_grid_pair_keys).
            return
        by_model = getattr(state, "grid_inspection_payloads_by_model", {}) or {}
        layer_keys = self._grid_inspection_layer_keys()
        existing = state.grid_inspection_payloads_by_layer
        if isinstance(existing, dict) and all(key in layer_keys or key == PAIR_MARKS_LAYER for key in existing):
            # The maps of the run grow in place: copying every finished frame per batch was quadratic.
            layers = existing
            for key in (*layer_keys, PAIR_MARKS_LAYER):
                layers.setdefault(key, {})
        else:
            layers = {key: dict((existing or {}).get(key) or {}) for key in layer_keys}
            layers[PAIR_MARKS_LAYER] = dict((existing or {}).get(PAIR_MARKS_LAYER) or {})
        changed: dict[str, dict[str, object]] = {key: {} for key in layer_keys}
        stored = by_model.get(selection) or {}
        for frame_key in changed_keys:
            values = {key: (stored.get(key) or {}).get(frame_key) for key in layer_keys}
            for layer_key, value in values.items():
                if value is None:
                    continue
                layers[layer_key][frame_key] = value
                changed[layer_key][frame_key] = value
        state.grid_inspection_payloads_by_layer = layers
        state.grid_inspection_results_ready = True
        if self._defer_live_ui():
            # The finished handler shows the layer once; no per-batch copy of it meanwhile.
            return
        # Live UI: update only this batch's frames (full remap would be quadratic on long runs).
        unified_changed = self._unified_grid_payloads_for_keys(layers, changed_keys)
        payload_by_key = getattr(state, "grid_inspection_payload_by_key", None)
        if not isinstance(payload_by_key, dict):
            payload_by_key = {}
            state.grid_inspection_payload_by_key = payload_by_key
        for frame_key in changed_keys:
            if frame_key in unified_changed:
                payload_by_key[frame_key] = unified_changed[frame_key]
            else:
                payload_by_key.pop(frame_key, None)
        if unified_changed or changed_keys:
            state.percentile_cache.clear()
            state.repeated_percentile_cache.clear()
        views = self._grid_inspection_views()
        unified_view = views.get("unified")
        if unified_view is not None and unified_changed:
            unified_view.update_grid_inspection_payloads(unified_changed)
        for layer_key, view in views.items():
            if layer_key != "unified" and changed.get(layer_key):
                view.update_grid_inspection_payloads(changed[layer_key])
        if self._current_app_mode() == "grid_inspection" and hasattr(self, "grid_inspection_matrix_view"):
            self.grid_inspection_matrix_view.viewport().update()
        self._schedule_grid_inspection_errors_panel_refresh(state)
        self._refresh_open_details_class_conflict(state)

    def _schedule_grid_inspection_errors_panel_refresh(self, state: ExtendMatrixTabState) -> None:
        """Coalesce error-list rebuilds while results stream in; each rebuild walks every frame."""

        if self._defer_live_ui():
            # Full rebuild runs once from _finish_grid_inspection_summary_refresh.
            return
        if getattr(self, "_grid_errors_refresh_pending", False):
            return
        self._grid_errors_refresh_pending = True

        def _refresh(s=state) -> None:
            from time import perf_counter

            self._grid_errors_refresh_pending = False
            started = perf_counter()
            try:
                if s.widget in self._tab_states:
                    self._refresh_grid_inspection_errors_panel(s)
            except RuntimeError:
                # The window was closed before this deferred refresh ran.
                return
            self._grid_errors_refresh_cost_ms = 1000.0 * (perf_counter() - started)

        # The list walks every finished frame: on a big run one rebuild takes a while, and the next
        # waits ten times as long, so streaming keeps the window free (the run's end rebuilds it).
        delay = max(self.GRID_ERRORS_STREAM_REFRESH_MS, int(10.0 * float(getattr(self, "_grid_errors_refresh_cost_ms", 0.0))))
        self._later(delay, _refresh)

    def _apply_multi_model_finished_payloads(
        self,
        state: ExtendMatrixTabState,
        payloads: dict[object, object],
    ) -> None:
        """Store finished multi-model results and refresh the active view."""

        by_model: dict[str, dict[str, dict[str, object]]] = {}
        by_pair = dict(getattr(state, "grid_inspection_payloads_by_pair", {}) or {})
        for model_id, frame_map in payloads.items():
            if not isinstance(frame_map, dict):
                continue
            if parse_pair_key(model_id) is not None:
                by_pair[str(model_id)] = {
                    str(frame_key): layer_payload.get(PAIR_CONFLICT_LAYER)
                    for frame_key, layer_payload in frame_map.items()
                    if isinstance(layer_payload, dict) and layer_payload.get(PAIR_CONFLICT_LAYER) is not None
                }
                state.grid_inspection_pair_filtered.pop(str(model_id), None)
                continue
            layers: dict[str, dict[str, object]] = {key: {} for key in self._grid_inspection_layer_keys()}
            for frame_key, layer_payload in frame_map.items():
                if not isinstance(layer_payload, dict):
                    continue
                for layer_key, result in layer_payload.items():
                    if result is None:
                        continue
                    layers.setdefault(str(layer_key), {})[str(frame_key)] = result
            by_model[str(model_id)] = layers
        state.grid_inspection_payloads_by_pair = by_pair
        if by_model or not getattr(self, "_active_grid_pair_only", False):
            state.grid_inspection_payloads_by_model = by_model
        by_model = state.grid_inspection_payloads_by_model
        state.grid_inspection_results_ready = any(
            bool(layers.get(layer_key))
            for layers in by_model.values()
            for layer_key in layers
        )
        # Refresh the selector so the model entries reflect the completed run.
        self._sync_grid_inspection_matrix_selector(state)
        self._apply_grid_inspection_active_layer_view(state, streaming=False)

    def _on_grid_inspection_cancelled(self, *, generation: int | None = None) -> None:
        if not self._is_active_request_generation(generation):
            return
        self._active_grid_pair_only = False
        self._show_progress_bar(visible=False)
        self._grid_streaming_unified = None
        state = self._active_compute_state
        if state is not None:
            layers = getattr(state, "grid_inspection_payloads_by_layer", None) or {}
            if self._shown_grid_pair(state) is not None:
                # Keep pair findings (class_conflict) instead of merging raw model layers.
                self._apply_grid_pair_view(state, streaming=False)
            elif any(layers.get(key) for key in self._grid_inspection_layer_keys()):
                # Always rebuild (not only when payload is empty): a deferred multi-model run
                # writes the first batch into payload_by_key, then skips later batches, so the
                # list stayed stuck on that first batch after cancel.
                layer_keys = self._grid_inspection_layer_keys()
                merge_layers = {key: dict(layers.get(key) or {}) for key in layer_keys}
                merge_layers[PAIR_MARKS_LAYER] = dict(layers.get(PAIR_MARKS_LAYER) or {})
                frame_keys = {
                    frame
                    for value in merge_layers.values()
                    if isinstance(value, dict)
                    for frame in value
                }
                unified = self._unified_grid_payloads_for_keys(merge_layers, frame_keys)
                state.grid_inspection_payload_by_key = unified
                state.grid_inspection_results_ready = bool(unified)
                # Incremental view update (full set_grid_inspection_payloads rebuilds the scene).
                views = self._grid_inspection_views()
                unified_view = views.get("unified")
                if unified_view is not None and unified:
                    unified_view.update_grid_inspection_payloads(unified)
                for layer_key, view in views.items():
                    if layer_key == "unified":
                        continue
                    layer_map = layers.get(layer_key) or {}
                    if layer_map:
                        view.update_grid_inspection_payloads(layer_map)
                self._refresh_grid_inspection_errors_panel(state, force_full=True)
            else:
                state.grid_inspection_payload_by_key = {}
                state.grid_inspection_results_ready = False
            state.processing_state_by_key.clear()
            state.matrix_view.set_processing_keys(set())
        self._active_processing_keys = set()
        for view in self._grid_inspection_views().values():
            view.set_processing_keys(set())
        self._sync_action_buttons()

    def _on_build_progress(self, current: int, total: int, key: str, *, generation: int | None = None) -> None:
        if not self._is_active_request_generation(generation):
            return
        self._active_progress_current = int(current)
        self._active_progress_total = int(total)
        self._active_progress_key = str(key or "")
        if self._active_compute_state is not None and not self._active_processing_keys and not self._defer_live_ui():
            fallback_keys = {str(key)} if key else set()
            self._active_compute_state.matrix_view.set_processing_keys(fallback_keys)
            if self._worker_kind == "grid_inspection":
                for view in self._grid_inspection_views().values():
                    view.set_processing_keys(fallback_keys)
        format_text = self._progress_format_text(current, total, str(key or ""))
        self._queue_progress_bar(current, total, str(key or ""), format_text)

    PROGRESS_BAR_INTERVAL_MS = 100

    def _queue_progress_bar(self, current: int, total: int, key: str, format_text: str) -> None:
        """Progress shown at most ten times a second, the latest value always.

        QProgressBar.setValue repaints at once; workers report every frame (and several workers
        at a time), which kept the window busy repainting the bar for seconds on a big run."""

        from time import monotonic

        self._pending_progress = (int(current), int(total), str(key), str(format_text))
        timer = self.__dict__.get("_progress_bar_timer")
        if timer is None:
            timer = self._progress_bar_timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(self.PROGRESS_BAR_INTERVAL_MS)
            timer.timeout.connect(self._apply_pending_progress)
        if timer.isActive():
            return
        if monotonic() - float(getattr(self, "_progress_bar_applied_at", 0.0)) >= self.PROGRESS_BAR_INTERVAL_MS / 1000.0:
            self._apply_pending_progress()
        else:
            timer.start()

    def _apply_pending_progress(self) -> None:
        from time import monotonic

        pending = getattr(self, "_pending_progress", None)
        self._pending_progress = None
        # A run that finished meanwhile hid the bar: a late value does not show it again.
        if pending is None or self.build_progress.isHidden():
            return
        self._progress_bar_applied_at = monotonic()
        current, total, key, format_text = pending
        self._show_progress_bar(visible=True, current=current, total=total, key=key, format_text=format_text)

    def _on_build_finished(self, result: BuildResult, *, generation: int | None = None) -> None:
        if not self._is_active_request_generation(generation):
            return
        snapshot = self._pending_build_snapshot or self._capture_view_snapshot()
        # Drop the busy bar before heavy UI materialization so prepare no longer looks hung.
        self._show_progress_bar(visible=False)
        snapshot["confidence_model_id"] = (
            snapshot.get("confidence_model_id") or snapshot.get("metric_scope") or default_confidence_model_id(result)
        )
        self._sync_metric_controls(
            result,
            preferred_metric_key=str(snapshot.get("metric_key") or DEFAULT_MATRIX_METRIC_KEY),
            preferred_scope_key=str(snapshot.get("confidence_model_id") or ""),
        )
        snapshot["metric_scope"] = str(self.metric_scope_combo.currentData() or "")
        snapshot["confidence_model_id"] = str(self.metric_scope_combo.currentData() or "")
        snapshot["metric_key"] = str(
            self.metric_combo.currentData() or self._default_metric_key_for_state(None, result)
        )
        state = self._create_matrix_tab(result, snapshot)
        self._last_active_tab_state = state
        self._connect_histogram_cards(state)
        ok = self._apply_tab_visual_settings(state, reset_view=True, update_histograms=False)
        if not ok:
            self._auto_compute_after_build = False
            self._auto_compute_state_after_cleanup = None
            state.widget.deleteLater()
            return
        profile_title = self._t(analysis_profile_definition(self._analysis_profile).title_key)
        run_time = datetime.now().strftime("%H:%M:%S")
        title = f"{profile_title} [{run_time}]"
        self._tab_states[state.widget] = state
        tab_index = self.matrix_tabs.addTab(state.widget, title)
        self.matrix_tabs.setCurrentIndex(tab_index)
        if hasattr(self, "run_history_list"):
            history_item = QListWidgetItem(f"{run_time} · {profile_title} · {len(result.model_specs)} models")
            history_item.setData(Qt.ItemDataRole.UserRole, state.widget)
            history_item.setToolTip(title)
            self.run_history_list.addItem(history_item)
            self.run_history_list.setCurrentItem(history_item)
            self.run_history_group.show()
        if result.records:
            state.matrix_view.select_record_by_key(result.records[0].key, ensure_visible=False)
            self._update_matrix_preview(state, result.records[0])
        if self._current_app_mode() == "grid_inspection":
            self._refresh_grid_inspection_mode_view()
        self._schedule_metric_histogram_update(state)
        self._sync_action_buttons()
        if self._auto_compute_after_build:
            self._auto_compute_after_build = False
            self._auto_compute_state_after_cleanup = state

    def _on_analytics_finished(
        self, result: BuildResult, *, generation: int | None = None, request_signature: tuple[object, ...] | None = None
    ) -> None:
        from ..core.diagnostics import log_event

        thread = self._worker_thread
        try:
            if not self._is_active_request_generation(generation):
                log_event(
                    "analytics.apply.dropped",
                    reason="stale_generation",
                    generation=generation,
                    active=self._active_request_generation,
                    records=len(getattr(result, "records", ()) or ()),
                )
                return
            state = self._active_compute_state or self._current_tab_state()
            self._show_progress_bar(visible=False)
            if state is None:
                log_event("analytics.apply.dropped", reason="no_state")
                return
            current_signature = self._analytics_request_signature(state)
            signature_mismatch = (
                request_signature is not None and request_signature != current_signature
            )
            if signature_mismatch:
                # Still apply the completed result — discarding a long run leaves a gray matrix.
                log_event(
                    "analytics.apply.signature_mismatch",
                    apply_anyway=True,
                    records=len(getattr(result, "records", ()) or ()),
                )
                self._deferred_analytics_restart = None
            state.matrix_view.set_processing_keys(set())
            state.processing_state_by_key.clear()
            state.build_result = result
            state.last_analytics_request_signature = request_signature or current_signature
            # The cell check of the same frames stays: validation and cell inspection live in one
            # project (validation used to wipe the cell results, and the project saved without them).
            self._invalidate_state_runtime_caches(state, clear_metric_results=True)
            self._sync_metric_controls(
                result,
                preferred_metric_key=result.selected_metric_key,
                preferred_scope_key=state.confidence_model_id or state.metric_scope,
                context_state=state,
            )
            state.confidence_model_id = self._selected_confidence_model_id(result)
            state.metric_scope = str(state.confidence_model_id or "")
            state.metric_key = str(
                self.metric_combo.currentData()
                or result.selected_metric_key
                or self._default_metric_key_for_state(state, result)
            )
            ready_before = sum(
                1 for record in getattr(result, "records", ()) or () if bool(getattr(record, "score_ready", False))
            )
            log_event(
                "analytics.apply.received",
                records=len(getattr(result, "records", ()) or ()),
                score_ready=int(ready_before),
                metric=str(state.metric_key),
                selected_metric=str(getattr(result, "selected_metric_key", "") or ""),
            )
            self._apply_metric_to_state(state, state.metric_key, allow_recompute=False)
            ready_after = sum(
                1
                for record in getattr(state.build_result, "records", ()) or ()
                if bool(getattr(record, "score_ready", False))
            )
            percentile_ready = sum(
                1
                for record in getattr(state.build_result, "records", ()) or ()
                if getattr(record, "score_percentile", None) is not None
            )
            log_event(
                "analytics.apply.done",
                metric=str(state.metric_key),
                score_ready=int(ready_after),
                percentiles=int(percentile_ready),
            )
            if ready_after <= 0:
                log_event(
                    "analytics.apply.empty",
                    metric=str(state.metric_key),
                    reason="no_score_ready_after_apply",
                )
                QMessageBox.information(
                    self._view,
                    self._t("dialog.info_title"),
                    self._t(
                        "matrix.info.analytics_empty",
                        metric=str(state.metric_key or result.selected_metric_key or ""),
                    ),
                )
            if self._current_app_mode() == "grid_inspection":
                self._refresh_grid_inspection_mode_view()
            self._sync_action_buttons()
        except Exception as error:
            log_event("analytics.apply.failed", error=str(error))
            from ..core.diagnostics import log_exception

            log_exception("presenter._on_analytics_finished", error)
        finally:
            if thread is not None:
                thread.quit()

    def _on_worker_failed(self, message: str, *, generation: int | None = None) -> None:
        if not self._is_active_request_generation(generation):
            return
        self._show_progress_bar(visible=False)
        self._auto_compute_after_build = False
        self._auto_compute_state_after_cleanup = None
        if self._active_compute_state is not None:
            self._active_compute_state.matrix_view.set_processing_keys(set())
            self._active_compute_state.processing_state_by_key.clear()
        if message and "cancel" in message.lower():
            self._sync_action_buttons()
            return
        QMessageBox.critical(
            self._view, self._t("dialog.warning_title"), message or self._t("errors.background_failed")
        )

    def _apply_metric_to_state(
        self, state: ExtendMatrixTabState, metric_key: str, *, allow_recompute: bool = True
    ) -> None:
        available = set(state.build_result.available_metric_keys or ())
        can_request_dynamic_metric = self._is_dynamic_pair_metric_key(metric_key) and bool(
            getattr(state.build_result, "scores_computed", False)
        )
        if available and metric_key not in available and not can_request_dynamic_metric:
            metric_key = self._default_metric_key_for_state(state, state.build_result)
        state.metric_key = metric_key
        self._invalidate_state_runtime_caches(state, clear_metric_results=False)
        self.metric_combo.setToolTip(self._metric_hint_fallback(metric_key, state.build_result))
        cached_build_result = state.metric_result_cache.get(metric_key)
        if cached_build_result is not None:
            state.build_result = cached_build_result
            self._apply_tab_visual_settings(state, reset_view=False)
            return
        if self._metric_value_missing_for_build_result(state.build_result, metric_key):
            if (
                allow_recompute
                and self._worker is None
                and bool(getattr(state.build_result, "scores_computed", False))
            ):
                self._start_compute_analytics(state=state, sync_context=False)
                return
            # Keep worker-computed score_ready flags (do not block on live worker).
            self._apply_tab_visual_settings(state, reset_view=False)
            return
        updated_records: list[FrameRecord] = []
        higher_is_better = self._metric_higher_is_better(metric_key)
        # A frame without the value is not scored (a missing risk used to count as zero: perfect).
        values_by_key: dict[str, float] = {}
        for record in state.build_result.records:
            value = metric_value_for_record(record, metric_key)
            if value is not None and isfinite(float(value)):
                values_by_key[str(record.key)] = float(value)
        absolute_scores = list(values_by_key.values())
        min_absolute = min(absolute_scores) if absolute_scores else 0.0
        max_absolute = max(absolute_scores) if absolute_scores else 0.0
        display_by_key = relative_goodness(
            values_by_key,
            metric_key,
            point_match_radius=float(self.point_match_radius_spin.value()),
            bce_score_cap=float(BCE_SCORE_CAP),
        )
        for record in state.build_result.records:
            absolute = values_by_key.get(str(record.key))
            if absolute is None:
                updated_records.append(
                    replace(record, score=0.0, absolute_score=None, relative_score=None, score_percentile=None, score_ready=False)
                )
                continue
            display = float(display_by_key.get(str(record.key), 0.0))
            relative = display if higher_is_better else 1.0 - display
            updated_records.append(
                replace(
                    record,
                    score=float(display),
                    absolute_score=float(absolute),
                    relative_score=float(relative),
                    score_ready=True,
                )
            )
        percentile_map = compute_metric_percentiles(updated_records, metric_key)
        updated_records = [
            replace(record, score_percentile=percentile_map.get(record.key)) if record.score_ready else record
            for record in updated_records
        ]
        state.build_result = replace(
            state.build_result,
            records=tuple(updated_records),
            min_score=min((record.score for record in updated_records), default=0.0),
            max_score=max((record.score for record in updated_records), default=0.0),
            min_absolute_score=min_absolute,
            max_absolute_score=max_absolute,
            selected_metric_key=metric_key,
        )
        state.metric_result_cache[metric_key] = state.build_result
        self._apply_tab_visual_settings(state, reset_view=False)

    def _on_metric_scope_changed(self, *_args) -> None:
        state = self._current_tab_state()
        preferred_scope = str(self.metric_scope_combo.currentData() or "")
        build_result = None if state is None else state.build_result
        self._sync_metric_controls(build_result, preferred_scope_key=preferred_scope, context_state=state)
        if state is None:
            return
        self.metric_combo.setToolTip(
            self._metric_hint_fallback(
                str(self.metric_combo.currentData() or DEFAULT_MATRIX_METRIC_KEY), state.build_result
            )
        )
        self._sync_action_buttons()

    def _on_analysis_mode_changed(self, *_args) -> None:
        state = self._current_tab_state()
        self._apply_global_analysis_context_to_all_states()
        self._sync_mode_controls(state, None if state is None else state.build_result)
        if state is not None:
            self._sync_metric_controls(
                state.build_result,
                preferred_metric_key=state.metric_key,
                preferred_scope_key=state.confidence_model_id or state.metric_scope,
                context_state=state,
            )
        self._sync_action_buttons()

    def _on_comparison_target_changed(self, *_args) -> None:
        state = self._current_tab_state()
        self._sync_mode_controls(state, None if state is None else state.build_result)
        self._refresh_pair_matrix()
        if state is None:
            self._sync_action_buttons()
            return
        self._apply_comparison_target_to_states()
        preferred_metric = self._default_metric_key_for_comparison_target(state.build_result) or state.metric_key
        self._sync_metric_controls(
            state.build_result,
            preferred_metric_key=preferred_metric,
            preferred_scope_key=state.confidence_model_id or state.metric_scope,
            context_state=state,
        )
        metric_key = str(self.metric_combo.currentData() or preferred_metric or DEFAULT_MATRIX_METRIC_KEY)
        self._apply_metric_to_state(state, metric_key)
        self._sync_action_buttons()

    def _on_object_type_changed(self, *_args) -> None:
        state = self._current_tab_state()
        self._apply_global_analysis_context_to_all_states()
        self._sync_mode_controls(state, None if state is None else state.build_result)
        if state is not None:
            self._sync_metric_controls(
                state.build_result,
                preferred_metric_key=state.metric_key,
                preferred_scope_key=state.confidence_model_id or state.metric_scope,
                context_state=state,
            )
        self._sync_action_buttons()

    def _on_polygon_compare_profile_changed(self, *_args) -> None:
        self._apply_polygon_compare_profile(self._selected_polygon_compare_profile())
        self._sync_action_buttons()

    def _on_metric_changed(self, *_args) -> None:
        state = self._current_tab_state()
        if state is None:
            return
        metric_key = str(self.metric_combo.currentData() or DEFAULT_MATRIX_METRIC_KEY)
        self.metric_combo.setToolTip(self._metric_hint_fallback(metric_key, state.build_result))
        self._sync_action_buttons()

    def _on_frame_type_filter_changed(self, *_args) -> None:
        self._sync_action_buttons()

    def _on_matrix_score_view_changed(self, *_args) -> None:
        state = self._current_tab_state()
        if state is not None:
            state.matrix_score_view_mode = str(
                self.matrix_score_view_combo.currentData() or DEFAULT_MATRIX_SCORE_VIEW_MODE
            )
            if self._current_app_mode() == "grid_inspection":
                self._refresh_grid_inspection_mode_view()
        self._sync_action_buttons()

    def _on_matrix_gradient_changed(self, *_args) -> None:
        gradient_name = str(self.matrix_gradient_combo.currentData() or DEFAULT_GRADIENT_NAME)
        state = self._current_tab_state()
        if state is not None:
            state.gradient_name = gradient_name
            state.matrix_view.set_gradient_preset(gradient_name)
        for view in self._grid_inspection_views().values():
            view.set_gradient_preset(gradient_name)
        self._sync_action_buttons()

    def _on_grid_inspection_tuning_changed(self, *_args) -> None:
        # Tuning controls are staged values. They are applied only when the user starts
        # the next grid-inspection calculation.
        self._sync_action_buttons()

    def _on_matrix_visual_parameter_changed(self, *_args) -> None:
        state = self._current_tab_state()
        self._sync_mode_controls(state, None if state is None else state.build_result)
        self._sync_action_buttons()

    def _on_current_tab_changed(self, _index: int) -> None:
        state = self._current_tab_state()
        if state is None:
            self._sync_action_buttons()
            if self._current_app_mode() == "grid_inspection":
                self._refresh_grid_inspection_mode_view()
            return
        self._last_active_tab_state = state
        if hasattr(self, "run_history_list"):
            for row in range(self.run_history_list.count()):
                item = self.run_history_list.item(row)
                if item.data(Qt.ItemDataRole.UserRole) is state.widget:
                    self.run_history_list.setCurrentItem(item)
                    break
        self._set_ui_context_from_state(state)
        self._apply_global_analysis_context_to_state(state)
        scope_blocker = QSignalBlocker(self.metric_scope_combo)
        self._populate_metric_scope_combo(state.build_result, state.confidence_model_id or state.metric_scope)
        scope_index = self.metric_scope_combo.findData(str(state.confidence_model_id or state.metric_scope or ""))
        self.metric_scope_combo.setCurrentIndex(scope_index if scope_index >= 0 else 0)
        del scope_blocker
        self._sync_metric_controls(
            state.build_result,
            preferred_metric_key=state.metric_key,
            preferred_scope_key=state.confidence_model_id or state.metric_scope,
            context_state=state,
        )
        state.metric_key = str(
            self.metric_combo.currentData()
            or state.metric_key
            or self._default_metric_key_for_state(state, state.build_result)
        )
        self.metric_combo.setToolTip(self._metric_hint_fallback(state.metric_key, state.build_result))
        if self._metric_value_missing_for_build_result(state.build_result, state.metric_key):
            self._update_matrix_preview(state)
            if self._worker is None and bool(getattr(state.build_result, "scores_computed", False)):
                self._start_compute_analytics(state=state, sync_context=False)
            elif self._worker is not None and bool(getattr(state.build_result, "scores_computed", False)):
                self._deferred_analytics_restart = (state, False)
            self._sync_action_buttons()
            return
        if (
            not bool(getattr(state.build_result, "scores_computed", False))
            or str(getattr(state.build_result, "selected_metric_key", "")) != state.metric_key
        ):
            self._apply_metric_to_state(state, state.metric_key)
            self._sync_action_buttons()
            return
        self._update_matrix_preview(state)
        if self._current_app_mode() == "grid_inspection":
            self._refresh_grid_inspection_mode_view()
        self._sync_action_buttons()

    def _close_matrix_tab(self, index: int) -> None:
        projects = getattr(self, "_project_controller", None)
        if projects is not None and projects.is_opening():
            QMessageBox.information(self._view, self._t("project.title"), self._t("project.busy_opening"))
            return
        widget = self.matrix_tabs.widget(index)
        if widget is None:
            return
        self._close_detached_matrix_windows(tab_widget=widget)
        removed_state = self._tab_states.pop(widget, None)
        if removed_state is not None and self._last_active_tab_state is removed_state:
            self._last_active_tab_state = next(iter(self._tab_states.values()), None)
        self.matrix_tabs.removeTab(index)
        if hasattr(self, "run_history_list"):
            for row in range(self.run_history_list.count() - 1, -1, -1):
                item = self.run_history_list.item(row)
                if item.data(Qt.ItemDataRole.UserRole) is widget:
                    self.run_history_list.takeItem(row)
            self.run_history_group.setVisible(self.run_history_list.count() > 0)
        widget.deleteLater()
        if not self._tab_states and hasattr(self._view, "show_empty_matrix_state"):
            self._view.show_empty_matrix_state()
        self._sync_action_buttons()

    def _on_run_history_selected(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        widget = item.data(Qt.ItemDataRole.UserRole)
        index = self.matrix_tabs.indexOf(widget)
        if index >= 0:
            self.matrix_tabs.setCurrentIndex(index)

    def _on_matrix_overview_changed(
        self,
        state: ExtendMatrixTabState,
        image,
        visible_rect,
        selected_position,
        selected_blink_on,
        processing_positions,
        reference_position,
    ) -> None:
        state.mini_map.set_overview(
            image, visible_rect, selected_position, selected_blink_on, processing_positions, reference_position
        )

    def _on_record_selected(self, state: ExtendMatrixTabState, record: FrameRecord | None) -> None:
        if self._current_tab_state() is state:
            self._update_matrix_preview(state, record)
            self._sync_action_buttons()

    def _forget_details_dialog(self, dialog: ExtendFrameDetailsDialog) -> None:
        self._details_dialogs = [opened for opened in self._details_dialogs if opened is not dialog]

    def _close_all_details_dialogs(self) -> None:
        for dialog in list(self._details_dialogs):
            dialog.close()
        self._details_dialogs.clear()

    @staticmethod
    def _grid_inspection_source_path_for_record(record: FrameRecord) -> str:
        model_masks = getattr(record, "model_mask_paths", {}) or {}
        if model_masks:
            return str(next(iter(model_masks.values())) or "")
        return str(
            getattr(record, "first_path", "")
            or getattr(record, "base_path", "")
            or getattr(record, "original_path", "")
            or ""
        )

    @staticmethod
    def _grid_inspection_layer_source_path_for_record(
        record: FrameRecord,
        model_id: str | None,
        layer_key: str,
    ) -> str:
        model_key = str(model_id or "")
        if str(layer_key) == "confidence" and model_key:
            path_text = str((getattr(record, "model_prob_paths", {}) or {}).get(model_key) or "")
            if path_text:
                return path_text
        if model_key:
            path_text = str((getattr(record, "model_mask_paths", {}) or {}).get(model_key) or "")
            if path_text:
                return path_text
        return ""

    @staticmethod
    def _grid_inspection_display_source_path_for_record(record: FrameRecord) -> str:
        source_path = str(getattr(record, "original_path", "") or getattr(record, "base_path", "") or "")
        if source_path:
            return source_path
        return KarakalPresenter._grid_inspection_source_path_for_record(record)

    def _reusable_grid_matrix_result(self, state, record, *, matrix_selection: str | None = None):
        """Return the matrix result when config, calibration, and algorithm version still match."""

        from ..core.grid_anomaly import GRID_DAMAGE_ALGORITHM_VERSION

        if state is None or record is None:
            return None
        selection = str(
            matrix_selection
            if matrix_selection is not None
            else getattr(state, "grid_inspection_matrix_selection", "")
            or ""
        )
        pair = parse_pair_key(selection)
        if pair is not None:
            # Conflicts depend on the two masks only, not on the cell analysis settings.
            stored = self._shown_pair_findings(state, selection)
            return stored.get(str(getattr(record, "key", "") or ""))
        if str(getattr(state, "grid_inspection_algorithm_version", "") or "") != GRID_DAMAGE_ALGORITHM_VERSION:
            return None
        stored_config = dict(getattr(state, "grid_inspection_config_payload", {}) or {})
        live = self._grid_inspection_config_payload()
        for key in (*GRID_INSPECTION_TUNING_KEYS, "calibration_fingerprint"):
            if stored_config.get(key) != live.get(key):
                return None
        # A larger debris size or fewer defect types only hide defects of the run: reuse it, narrowed.
        if self._grid_matrix_needs_rerun(state):
            return None
        frame_key = str(getattr(record, "key", "") or "")
        # Prefer the raw binary layer: unified drops normal cells and conductor zones that the
        # frame window still needs when those checkboxes are on. Narrowing and pair marks apply below.
        if matrix_selection is not None and selection and selection != self._grid_inspection_matrix_selection(state):
            by_model = getattr(state, "grid_inspection_payloads_by_model", {}) or {}
            stored = by_model.get(selection) or {}
            binary = (stored.get("binary") or {}).get(frame_key) if isinstance(stored, dict) else None
            unified = self._unified_payloads_for_matrix_selection(state, selection).get(frame_key)
            result = binary if isinstance(binary, GridFrameAnalysisResult) else unified
        else:
            unified = (getattr(state, "grid_inspection_payload_by_key", {}) or {}).get(frame_key)
            binary = ((getattr(state, "grid_inspection_payloads_by_layer", {}) or {}).get("binary") or {}).get(frame_key)
            result = binary if isinstance(binary, GridFrameAnalysisResult) else unified
        if not isinstance(result, GridFrameAnalysisResult):
            return None
        narrowing = self._grid_narrowing_for_state(state)
        if narrowing is not None:
            result = narrow_grid_frame_result(result, narrowing)
        return self._with_stored_class_conflict(
            result,
            state,
            frame_key,
            matrix_selection=selection if matrix_selection is not None else None,
        )

    def _open_record_details(
        self,
        record: FrameRecord,
        state: ExtendMatrixTabState,
        grid_focus: dict[str, object] | None = None,
        *,
        matrix_selection: str | None = None,
    ) -> None:
        session_view_state = dict(self._details_view_payload)
        is_grid_inspection_details = self._current_app_mode() == "grid_inspection"
        is_single_result_risk_details = self._analysis_profile == AnalysisProfileKind.SINGLE_RESULT_RISK
        is_heuristic_check_details = self._analysis_profile == AnalysisProfileKind.HEURISTIC_CHECK
        selection = str(
            matrix_selection
            if matrix_selection is not None
            else self._grid_inspection_matrix_selection(state)
            or ""
        )
        preferred_model_id = self._model_id_for_matrix_selection(selection) if selection else None
        if not preferred_model_id:
            preferred_model_id = self._preferred_details_model_id_for_state(
                state, session_view_state=session_view_state
            )
        session_view_state["preferred_model_id"] = preferred_model_id
        session_view_state["analysis_mode"] = str(state.analysis_mode or INTER_MODEL_ANALYSIS_MODE)
        session_view_state["result_kind"] = (
            "grid_cell_defects"
            if is_grid_inspection_details
            else "risk_structure"
            if is_single_result_risk_details
            else "heuristic_all"
            if is_heuristic_check_details
            else self._default_details_result_kind_for_state(state)
        )
        session_view_state["layer_view"] = self._default_details_layer_view_for_state(state)
        session_view_state["comparison_mode"] = self._default_details_comparison_mode_for_state(state)
        session_view_state["grayscale_diff"] = self._default_details_grayscale_diff_for_state(state)
        if is_grid_inspection_details:
            session_view_state["grid_damage_config"] = dict(
                getattr(state, "grid_inspection_config_payload", {}) or self._grid_inspection_config_payload()
            )
        grid_inspection_result = None
        grid_example_cells = ()
        grid_inspection_source_path = None
        grid_detail_message = None
        pending_grid_analyze = False
        layer_model = self._model_id_for_matrix_selection(selection) if selection else self._matrix_layer_model_id(state)
        layer_original = (record.model_original_paths or {}).get(layer_model)
        if layer_original and layer_original != record.original_path:
            record = replace(record, original_path=layer_original, base_path=layer_original)
        shown_pair = self._grid_pair(selection) if is_grid_inspection_details else None
        if is_grid_inspection_details:
            grid_inspection_source_path = self._grid_inspection_display_source_path_for_record(record)
            grid_inspection_result = self._reusable_grid_matrix_result(
                state, record, matrix_selection=selection or None
            )
            from ..core.project_store import is_slim

            if grid_inspection_result is not None and shown_pair is None and is_slim(grid_inspection_result):
                # A frame of an opened project keeps only its defects: the window analyses it again
                # (from the cache when the masks are there) to show every cell.
                grid_inspection_result = None
            if grid_inspection_result is None and shown_pair is not None:
                grid_detail_message = self._t("pairs.frame_not_computed")
            elif grid_inspection_result is None:
                pending_grid_analyze = True
                grid_detail_message = self._t("grid_tuning.preview_loading")
        allowed_result_kinds = None
        if is_grid_inspection_details:
            allowed_result_kinds = ("grid_cell_defects",)
        elif is_single_result_risk_details:
            risk_summary = None if record.summary is None else getattr(record.summary, "single_result_risk", None)
            risk_kinds = ["risk_structure"]
            if risk_summary is not None and getattr(risk_summary, "source_alignment_risk", None) is not None:
                risk_kinds.append("risk_source")
            if risk_summary is not None and getattr(risk_summary, "source_mask_agreement_risk", None) is not None:
                if "risk_source" not in risk_kinds:
                    risk_kinds.append("risk_source")
            if risk_summary is not None and getattr(risk_summary, "confidence_risk", None) is not None:
                risk_kinds.append("risk_confidence")
            allowed_result_kinds = tuple(risk_kinds)
        elif is_heuristic_check_details:
            from ..ui.details_dialog import HEURISTIC_RESULT_KINDS

            allowed_result_kinds = HEURISTIC_RESULT_KINDS
        dialog = ExtendFrameDetailsDialog(
            record=record,
            build_result=state.build_result,
            preferred_metric_key=state.metric_key,
            session_view_state=session_view_state,
            on_view_state_changed=self._store_details_view_payload,
            export_folder=self._export_folder,
            allowed_result_kinds=allowed_result_kinds,
            grid_inspection_result=grid_inspection_result,
            grid_inspection_source_path=grid_inspection_source_path,
            performance_config=self._view.performance_config,
            parent=None,
        )
        dialog.setModal(False)
        dialog.setWindowModality(Qt.WindowModality.NonModal)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dialog._on_grid_tuning_requested = lambda details=dialog: self._open_grid_tuning_dialog(details)
        dialog._on_cell_bank_requested = lambda details=dialog: self._open_cell_bank_from_details(details)
        dialog._on_cell_bank_context = self._on_cell_bank_context
        dialog._on_norm_requested = lambda details, cells: self._bank_controller.add_cells_from_frame(details, cells)
        # Details filter stays local. Main-window filter is the only export source.
        dialog._on_class_conflict_user_wants_changed = None
        dialog._on_grid_frame_changed = lambda details=dialog: self._on_details_grid_frame_changed(details)
        debris_control = getattr(dialog, "grid_debris_min_area_control", None)
        if debris_control is not None:
            debris_control.set_value(self._grid_debris_min_area_px)
            debris_control.valueChanged.connect(
                lambda value, control=debris_control: self._on_grid_debris_min_area_changed(value, control)
            )
        if self._frame_sets_controller is not None and self._current_app_mode() == "grid_inspection":
            self._frame_sets_controller.install_card_actions(dialog)
        self._sync_class_conflict_for_dialog(dialog, state)
        if shown_pair is not None:
            dialog.set_grid_pair_partner(shown_pair.second_id, shown_pair.second_name)
        if grid_detail_message:
            dialog.show_grid_preview_message(grid_detail_message)
        record_key = str(getattr(record, "key", "") or "")
        dialog.set_grid_examples(list(self._grid_frame_examples.get(record_key, [])))
        keys = tuple(getattr(self._grid_calibration, "calibration_frame_keys", ()) or ())
        if keys and record_key in set(keys):
            marked_keys = tuple(
                Path(path).stem for path in tuple(getattr(self, "_grid_markup_paths", ()) or ())
            )
            dialog.set_calibration_frame_keys(keys, marked_keys=marked_keys)
        dialog.set_grid_example_candidates(grid_example_cells)
        dialog._on_grid_examples_changed = lambda examples, key=record_key, details=dialog: self._sync_grid_examples(key, examples, details)
        dialog.destroyed.connect(lambda *_args, dialog=dialog: self._forget_details_dialog(dialog))
        self._details_dialogs.append(dialog)
        dirt = getattr(self, "_dirt_controller", None)
        if dirt is not None and is_grid_inspection_details:
            dirt.update_dialog(dialog)
        dialog.show()
        if pending_grid_analyze:
            self._start_grid_details_analyze(dialog, record, state, grid_focus=grid_focus)
        elif grid_focus:
            focus = getattr(dialog, "focus_grid_cell_defect", None)
            if callable(focus):
                focus(grid_focus)
        dialog.raise_()
        dialog.activateWindow()

    def _start_grid_details_analyze(
        self,
        dialog,
        record: FrameRecord,
        state: ExtendMatrixTabState,
        *,
        grid_focus: dict[str, object] | None = None,
    ) -> None:
        tuning_values = self._grid_tuning_values()
        worker = _GridDetailsAnalyzeWorker(
            lambda: self._analyze_grid_record_for_details(record, state, tuning_values)
        )
        thread = QThread()
        worker.moveToThread(thread)
        holders = getattr(self, "_grid_details_threads", None)
        if holders is None:
            holders = []
            self._grid_details_threads = holders
        holders.append((thread, worker))

        def _on_done(result, cells, error, details=dialog, focus=grid_focus) -> None:
            if details not in self._details_dialogs:
                thread.quit()
                return
            if error is not None:
                details.show_grid_preview_message(
                    self._t("grid_tuning.preview_failed", message=error)
                )
            elif result is None:
                details.show_grid_preview_message(self._t("grid_tuning.preview_no_mask"))
            else:
                apply_preview = getattr(details, "apply_grid_inspection_preview", None)
                if callable(apply_preview):
                    apply_preview(result, cells or ())
                else:
                    details.set_grid_example_candidates(cells or ())
                if focus:
                    focus_fn = getattr(details, "focus_grid_cell_defect", None)
                    if callable(focus_fn):
                        focus_fn(focus)
            thread.quit()

        def _cleanup(*_args) -> None:
            try:
                holders.remove((thread, worker))
            except ValueError:
                pass
            worker.deleteLater()
            thread.deleteLater()
            if not holders and self._worker_thread is None:
                try:
                    self._show_progress_bar(visible=False)
                except RuntimeError:
                    pass  # the main window closed while the preview was being worked out

        worker.finished.connect(_on_done)
        thread.started.connect(worker.run)
        thread.finished.connect(_cleanup)
        if self._worker_thread is None:
            self._show_progress_bar(visible=True, format_text="Loading frame details...")
        thread.start()

    def _on_matrix_context_menu(
        self, state: ExtendMatrixTabState, record: FrameRecord | None, global_pos, matrix_view=None
    ) -> None:
        source_view = matrix_view or state.matrix_view
        selected_records = tuple()
        if hasattr(source_view, "selected_records"):
            try:
                selected_records = tuple(source_view.selected_records())
            except Exception:
                selected_records = tuple()
        menu = QMenu(self._view)
        single_selected_record = selected_records[0] if len(selected_records) == 1 else None
        open_action = None
        if single_selected_record is not None:
            open_action = menu.addAction(self._t("context.open_details"))
        exclude_source = tuple(selected_records) if selected_records else ((record,) if record is not None else tuple())
        saved_validation_mask = self._saved_validation_mask_record_keys()
        is_grid_inspection_context = source_view is getattr(self, "grid_inspection_matrix_view", None) or any(
            source_view is getattr(window, "matrix_view", None)
            for window in list(getattr(self, "_detached_matrix_windows", ()) or ())
        )
        detach_action = None
        if is_grid_inspection_context and self._current_app_mode() == "grid_inspection":
            detach_action = menu.addAction(self._t("matrix_window.open"))
        export_menu = menu.addMenu(self._t("context.export_menu"))
        export_action = export_menu.addAction(self._t("context.export_frame_assets"))
        export_action.setEnabled(record is not None)
        export_selected_action = export_menu.addAction(
            self._t("context.export_selected_frame_assets", count=len(selected_records))
        )
        export_selected_action.setEnabled(bool(selected_records))
        export_layer_action = None
        if show_other_mode_export():
            export_layer_action = export_menu.addAction(self._t("context.export_result_layer_jpgs"))
            export_layer_action.setEnabled(bool(getattr(state.build_result, "records", ())))
        calibrate_action = None
        diverse_action = None
        if is_grid_inspection_context:
            if show_grid_examples():
                calibrate_action = menu.addAction(self._t("context.calibrate_selected", count=len(selected_records)))
                calibrate_action.setEnabled(1 <= len(selected_records) <= 20)
                diverse_action = menu.addAction(self._t("context.calibrate_diverse"))
                diverse_action.setEnabled(bool(getattr(getattr(state, "build_result", None), "records", ())))
        validation_menu = menu.addMenu(
            self._t("context.grid_inspection_menu")
            if is_grid_inspection_context
            else self._t("context.validation_menu")
        )
        exclude_action = validation_menu.addAction(
            self._t("context.exclude_selected_from_grid_inspection", count=len(exclude_source))
            if is_grid_inspection_context
            else self._t("context.exclude_selected_from_validation", count=len(exclude_source))
        )
        exclude_action.setEnabled(bool(exclude_source))
        restore_action = validation_menu.addAction(
            self._t("context.restore_selected_grid_inspection", count=len(exclude_source))
            if is_grid_inspection_context
            else self._t("context.restore_selected_validation", count=len(exclude_source))
        )
        restore_action.setEnabled(bool(exclude_source))
        compute_selected_action = None
        clear_calculation_scope_action = None
        if is_grid_inspection_context:
            compute_selected_action = validation_menu.addAction(
                self._t("context.compute_selected_grid_inspection", count=len(exclude_source))
            )
            compute_selected_action.setEnabled(bool(exclude_source))
            clear_calculation_scope_action = validation_menu.addAction(self._t("context.compute_all_grid_inspection"))
            clear_calculation_scope_action.setEnabled(
                bool(getattr(state, "grid_inspection_calculation_record_keys", set()))
            )
        validation_menu.addSeparator()
        save_mask_action = validation_menu.addAction(self._t("context.save_validation_mask"))
        save_mask_action.setEnabled(bool(state.excluded_record_keys))
        apply_mask_action = validation_menu.addAction(self._t("context.apply_validation_mask"))
        apply_mask_action.setEnabled(bool(saved_validation_mask))
        clear_all_exclusions_action = validation_menu.addAction(
            self._t("context.clear_all_grid_inspection_exclusions")
            if is_grid_inspection_context
            else self._t("context.clear_all_validation_exclusions")
        )
        clear_all_exclusions_action.setEnabled(bool(state.excluded_record_keys))
        selected_action = menu.exec(global_pos)
        if selected_action is None:
            return
        if detach_action is not None and selected_action is detach_action:
            self._open_detached_matrix_window()
            return
        if calibrate_action is not None and selected_action is calibrate_action and selected_records:
            self._begin_grid_calibration(state, tuple(selected_records))
            return
        if diverse_action is not None and selected_action is diverse_action:
            self._begin_diverse_grid_calibration(state)
            return
        if open_action is not None and selected_action is open_action and single_selected_record is not None:
            selection = None
            for window in list(getattr(self, "_detached_matrix_windows", ()) or ()):
                if source_view is getattr(window, "matrix_view", None):
                    selection = window.selection()
                    break
            self._open_record_details(single_selected_record, state, matrix_selection=selection)
            return
        if selected_action is export_action and record is not None:
            self._export_record_assets(state, record)
            return
        if selected_action is export_selected_action and selected_records:
            self._export_records_assets(state, selected_records)
            return
        if selected_action is export_layer_action:
            self._export_result_layer_jpgs(state)
            return
        if selected_action is exclude_action and exclude_source:
            self._set_validation_exclusions(state, exclude_source, exclude=True)
            return
        if selected_action is restore_action and exclude_source:
            self._set_validation_exclusions(state, exclude_source, exclude=False)
            return
        if compute_selected_action is not None and selected_action is compute_selected_action and exclude_source:
            self._set_grid_inspection_calculation_scope(state, tuple(exclude_source))
            return
        if clear_calculation_scope_action is not None and selected_action is clear_calculation_scope_action:
            self._set_grid_inspection_calculation_scope(state, tuple())
            return
        if selected_action is save_mask_action:
            self._save_validation_mask(state)
            return
        if selected_action is apply_mask_action:
            self._apply_validation_mask(state)
            return
        if selected_action is clear_all_exclusions_action:
            self._set_validation_exclusions(state, tuple(), clear_all=True)

    def _on_grid_inspection_context_menu(self, record: FrameRecord | None, global_pos) -> None:
        # Prefer the view that emitted the menu (sender), so detached matrices keep their own actions.
        source = self.sender() if callable(getattr(self, "sender", None)) else None
        window = None
        for opened in list(getattr(self, "_detached_matrix_windows", ()) or ()):
            if source is getattr(opened, "matrix_view", None):
                window = opened
                break
        if window is not None:
            state = self._state_for_detached_window(window)
        else:
            state = self._current_tab_state()
        if state is None:
            return
        matrix_view = source if source is not None else getattr(self, "grid_inspection_matrix_view", None)
        self._on_matrix_context_menu(state, record, global_pos, matrix_view=matrix_view)

    def _set_validation_exclusions(
        self,
        state: ExtendMatrixTabState,
        records: tuple[FrameRecord, ...],
        *,
        exclude: bool = False,
        clear_all: bool = False,
        replace_current: bool = False,
    ) -> None:
        previous = set(self._excluded_record_keys_for_state(state))
        current = set(previous)
        if clear_all or replace_current:
            current.clear()
        else:
            keys = {str(record.key) for record in records if record is not None}
            if exclude:
                current.update(keys)
            else:
                current.difference_update(keys)
        state.excluded_record_keys = current
        state.matrix_view.set_excluded_record_keys(set(current))
        if hasattr(self, "grid_inspection_matrix_view"):
            self.grid_inspection_matrix_view.set_excluded_record_keys(set(current))
        for opened in list(getattr(self, "_detached_matrix_windows", ()) or ()):
            if opened.tab_widget() is getattr(state, "widget", None) and getattr(opened, "matrix_view", None) is not None:
                opened.matrix_view.set_excluded_record_keys(set(current))
        if current != previous:
            self._invalidate_state_runtime_caches(state, clear_metric_results=True)
            state.last_analytics_request_signature = None
            state.build_result = replace(state.build_result, scores_computed=False)
            state.grid_inspection_results_ready = False
            state.grid_inspection_payload_by_key = {}
            state.grid_inspection_payloads_by_layer = {}
            if hasattr(self, "grid_inspection_matrix_view"):
                self.grid_inspection_matrix_view.set_grid_inspection_payloads({}, enabled=True)
            self._refresh_grid_inspection_errors_panel(state)
        self._update_matrix_preview(state, state.matrix_view.current_record())
        self._sync_action_buttons()

    def _saved_validation_mask_record_keys(self) -> set[str]:
        payload = self._saved_validation_mask_payload if isinstance(self._saved_validation_mask_payload, dict) else {}
        keys = payload.get("excluded_record_keys") if isinstance(payload, dict) else None
        return {str(key) for key in (keys or ()) if str(key)}

    def _save_validation_mask(self, state: ExtendMatrixTabState) -> None:
        keys = {str(key) for key in self._excluded_record_keys_for_state(state) if str(key)}
        if not keys:
            return
        self._saved_validation_mask_payload = {
            "excluded_record_keys": tuple(sorted(keys)),
            "saved_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "source_build": str(getattr(state.build_result, "name", "") or ""),
        }
        self._settings_service.save_validation_mask_payload(self._saved_validation_mask_payload)
        self._settings_service.sync()
        QMessageBox.information(
            self._view,
            self._t("dialog.info_title"),
            self._t("message.validation_mask_saved", count=len(keys)),
        )

    def _apply_validation_mask(self, state: ExtendMatrixTabState) -> None:
        saved_keys = self._saved_validation_mask_record_keys()
        if not saved_keys:
            return
        current_keys = {str(record.key) for record in getattr(state.build_result, "records", ()) if str(record.key)}
        keys = saved_keys & current_keys if current_keys else saved_keys
        records = tuple(record for record in getattr(state.build_result, "records", ()) if str(record.key) in keys)
        self._set_validation_exclusions(state, records, exclude=True, replace_current=True)
        QMessageBox.information(
            self._view,
            self._t("dialog.info_title"),
            self._t("message.validation_mask_applied", count=len(keys)),
        )

    def _ensure_export_folder(self) -> Path | None:
        if self._export_folder is None:
            folder = QFileDialog.getExistingDirectory(self._view, self._t("dialog.select_export_folder"))
            if not folder:
                return None
            self._export_folder = Path(folder)
            self._sync_action_buttons()
        return self._export_folder

    def _export_record_assets(self, state: ExtendMatrixTabState, record: FrameRecord) -> None:
        export_folder = self._ensure_export_folder()
        if export_folder is None:
            return
        try:
            result = export_record_assets(state.build_result, record, export_folder, write_manifest=False)
        except Exception as error:
            QMessageBox.warning(self._view, self._t("dialog.warning_title"), str(error))
            return
        count = int(result.get("exported_count", 0))
        QMessageBox.information(
            self._view,
            self._t("dialog.info_title"),
            self._t("message.export_frame_done", count=count, folder=str(export_folder)),
        )

    def _export_records_assets(self, state: ExtendMatrixTabState, records: tuple[FrameRecord, ...]) -> None:
        export_folder = self._ensure_export_folder()
        if export_folder is None:
            return
        exported_files = 0
        exported_records = 0
        errors: list[str] = []
        for record in records:
            try:
                result = export_record_assets(state.build_result, record, export_folder, write_manifest=False)
            except Exception as error:
                errors.append(f"{record.display_name}: {error}")
                continue
            exported_files += int(result.get("exported_count", 0))
            exported_records += 1
        if errors:
            QMessageBox.warning(
                self._view,
                self._t("dialog.warning_title"),
                "\n".join(errors[:10]),
            )
            return
        QMessageBox.information(
            self._view,
            self._t("dialog.info_title"),
            self._t(
                "message.export_frames_done",
                frame_count=exported_records,
                file_count=exported_files,
                folder=str(export_folder),
            ),
        )

    @staticmethod
    def _record_source_asset_path(record: FrameRecord) -> Path | None:
        for value in (
            getattr(record, "original_path", ""),
            getattr(record, "base_path", ""),
            getattr(record, "first_path", ""),
        ):
            if not value:
                continue
            path = Path(str(value))
            if path.is_file():
                return path
        return None

    def _copy_percentile_source_asset(
        self,
        record: FrameRecord,
        sources_dir: Path,
        used_names: set[str],
    ) -> dict[str, str] | None:
        source_path = self._record_source_asset_path(record)
        if source_path is None:
            return None
        sources_dir.mkdir(parents=True, exist_ok=True)
        candidate_name = source_path.name
        if candidate_name in used_names:
            key_fragment = self._safe_export_fragment(getattr(record, "key", ""), fallback="frame")
            candidate_name = f"{source_path.stem}_{key_fragment}{source_path.suffix}"
        base_name = candidate_name
        counter = 2
        while candidate_name in used_names:
            candidate_name = f"{Path(base_name).stem}_{counter}{source_path.suffix}"
            counter += 1
        used_names.add(candidate_name)
        target_path = sources_dir / candidate_name
        shutil.copy2(source_path, target_path)
        return {
            "record_key": str(getattr(record, "key", "")),
            "source": str(source_path),
            "destination": str(target_path),
        }

    def _percentile_export_folder(
        self, state: ExtendMatrixTabState, metric_key: str, bin_index: int, export_root: Path
    ) -> Path:
        labels = PERCENTILE_BAND_TITLES
        band_label = labels[int(bin_index)] if 0 <= int(bin_index) < len(labels) else f"P{int(bin_index)}"
        metric_label = self._metric_label(str(metric_key), state.build_result)
        metric_fragment = self._safe_export_fragment(metric_label, fallback="metric")
        band_fragment = self._safe_export_fragment(band_label, fallback="percentile")
        return export_root / f"percentile_{metric_fragment}_{band_fragment}"

    def _export_percentile_records_assets(
        self,
        state: ExtendMatrixTabState,
        records: tuple[FrameRecord, ...],
        metric_key: str,
        bin_index: int,
    ) -> None:
        export_root = self._ensure_export_folder()
        if export_root is None:
            return
        destination = self._percentile_export_folder(state, metric_key, bin_index, export_root)
        destination.mkdir(parents=True, exist_ok=True)
        sources_dir = destination / "sources"
        used_source_names: set[str] = set()
        exported_files = 0
        exported_records = 0
        asset_exports: list[dict[str, str]] = []
        source_exports: list[dict[str, str]] = []
        errors: list[str] = []
        total = len(records)
        progress = QProgressDialog(
            self._t("message.export_percentile_progress", current=0, total=total, frame=""),
            self._t("common.cancel"),
            0,
            max(1, total),
            self._view,
        )
        progress.setWindowTitle(self._t("dialog.info_title"))
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(300)
        progress.setValue(0)
        QApplication.processEvents()
        for index, record in enumerate(records, start=1):
            progress.setLabelText(
                self._t(
                    "message.export_percentile_progress",
                    current=index,
                    total=total,
                    frame=str(getattr(record, "display_name", "") or getattr(record, "key", "")),
                )
            )
            QApplication.processEvents()
            if progress.wasCanceled():
                break
            try:
                result = export_record_assets(state.build_result, record, destination, write_manifest=False)
                source_result = self._copy_percentile_source_asset(record, sources_dir, used_source_names)
            except Exception as error:
                errors.append(f"{getattr(record, 'display_name', record.key)}: {error}")
                continue
            exported_files += int(result.get("exported_count", 0))
            exported_records += 1
            for file_entry in result.get("files", ()) or ():
                if isinstance(file_entry, dict):
                    normalized_entry = {str(key): str(value) for key, value in file_entry.items()}
                    normalized_entry.setdefault("record_key", str(getattr(record, "key", "")))
                    asset_exports.append(normalized_entry)
            if source_result is not None:
                source_exports.append(source_result)
            progress.setValue(index)
        progress.close()
        low_bound, high_bound = self._percentile_bin_bounds(int(bin_index))
        manifest = {
            "metric_key": str(metric_key),
            "metric_label": self._metric_label(str(metric_key), state.build_result),
            "percentile_bin_index": int(bin_index),
            "percentile_range": [float(low_bound), float(high_bound)],
            "record_count": int(exported_records),
            "records": [str(getattr(record, "key", "")) for record in records],
            "exported_files": int(exported_files),
            "files": asset_exports,
            "sources": source_exports,
        }
        manifest_path = destination / "percentile_export_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        if errors:
            QMessageBox.warning(
                self._view,
                self._t("dialog.warning_title"),
                "\n".join(errors[:10]),
            )
            return
        QMessageBox.information(
            self._view,
            self._t("dialog.info_title"),
            self._t(
                "message.export_percentile_done",
                frame_count=exported_records,
                file_count=exported_files,
                folder=str(destination),
            ),
        )

    def _select_result_layer_exports(self, choices: tuple[dict[str, str], ...]) -> tuple[dict[str, str], ...]:
        dialog = QDialog(self._view)
        dialog.setWindowTitle(self._t("dialog.select_result_layers"))
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(self._t("dialog.result_layers_prompt"), dialog))
        layer_list = QListWidget(dialog)
        layer_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        for choice in choices:
            title_key = str(choice.get("title_key") or "")
            title = self._t(title_key) if title_key else str(choice.get("title") or choice.get("key") or "")
            group = str(choice.get("group") or "")
            label = title if group == "detail" else (f"{title} [{group}]" if group else title)
            item = QListWidgetItem(label, layer_list)
            item.setData(Qt.ItemDataRole.UserRole, dict(choice))
        if layer_list.count() > 0:
            layer_list.item(0).setSelected(True)
        layout.addWidget(layer_list)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != int(QDialog.DialogCode.Accepted):
            return tuple()
        selected: list[dict[str, str]] = []
        for item in layer_list.selectedItems():
            data = item.data(Qt.ItemDataRole.UserRole)
            if isinstance(data, dict):
                selected.append(dict(data))
        return tuple(selected)

    def _export_result_layer_jpgs(
        self, state: ExtendMatrixTabState, *, records: tuple[FrameRecord, ...] | None = None
    ) -> None:
        export_folder = self._ensure_export_folder()
        if export_folder is None:
            return
        export_build_result = state.build_result
        if records is not None:
            selected_keys = {str(getattr(record, "key", "") or "") for record in records if record is not None}
            selected_records = tuple(
                record
                for record in (getattr(state.build_result, "records", ()) or ())
                if str(getattr(record, "key", "") or "") in selected_keys
            )
            if selected_records:
                export_build_result = replace(state.build_result, records=selected_records)
        try:
            choices = available_result_layer_exports(export_build_result)
        except Exception as error:
            QMessageBox.warning(self._view, self._t("dialog.warning_title"), str(error))
            return
        if not choices:
            QMessageBox.warning(
                self._view,
                self._t("dialog.warning_title"),
                self._t("message.no_result_layers"),
            )
            return
        selected_choices = self._select_result_layer_exports(tuple(choices))
        if not selected_choices:
            return
        color_presets: list[tuple[str, tuple[int, int, int] | None]] = [
            (self._t("layer_color_preset.red"), (255, 64, 64)),
            (self._t("layer_color_preset.cyan"), (0, 229, 255)),
            (self._t("layer_color_preset.white"), (255, 255, 255)),
            (self._t("layer_color_preset.custom"), None),
        ]
        preset_labels = [label for label, _rgb in color_presets]
        preset_label, preset_accepted = QInputDialog.getItem(
            self._view,
            self._t("dialog.select_layer_color_preset"),
            self._t("dialog.layer_color_preset_prompt"),
            preset_labels,
            0,
            False,
        )
        if not preset_accepted or not preset_label:
            return
        selected_rgb = next((rgb for label, rgb in color_presets if label == preset_label), None)
        if selected_rgb is None:
            color = QColorDialog.getColor(
                QColor(255, 64, 64),
                self._view,
                self._t("dialog.select_layer_color"),
            )
            if not color.isValid():
                return
            selected_rgb = (int(color.red()), int(color.green()), int(color.blue()))
        records_count = len(tuple(getattr(export_build_result, "records", ()) or ()))
        total_units = max(1, records_count * len(selected_choices))
        progress = QProgressDialog(
            self._t("message.export_result_layer_progress", current=0, total=total_units, frame=""),
            self._t("common.cancel"),
            0,
            total_units,
            self._view,
        )
        progress.setWindowTitle(self._t("context.export_result_layer_jpgs"))
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        last_progress_update = 0.0

        def on_progress(current: int, total: int, frame_name: str) -> None:
            nonlocal last_progress_update
            now = perf_counter()
            if int(current) < int(total) and now - last_progress_update < 0.15:
                return
            last_progress_update = now
            progress.setMaximum(max(1, int(total)))
            progress.setValue(max(0, min(int(current), max(1, int(total)))))
            progress.setLabelText(
                self._t(
                    "message.export_result_layer_progress",
                    current=int(current),
                    total=int(total),
                    frame=str(frame_name or ""),
                )
            )
            QApplication.processEvents()

        try:
            result = (
                export_result_layer_jpgs(
                    export_build_result,
                    export_folder,
                    layer_key=str(selected_choices[0].get("key") or ""),
                    map_color=selected_rgb,
                    max_workers=int(getattr(export_build_result.options, "max_workers", 0) or 0) or None,
                    progress_callback=on_progress,
                    cancel_check=progress.wasCanceled,
                )
                if len(selected_choices) == 1
                else export_result_layers_jpgs(
                    export_build_result,
                    export_folder,
                    layer_keys=tuple(str(choice.get("key") or "") for choice in selected_choices),
                    map_color=selected_rgb,
                    max_workers=int(getattr(export_build_result.options, "max_workers", 0) or 0) or None,
                    progress_callback=on_progress,
                    cancel_check=progress.wasCanceled,
                )
            )
        except Exception as error:
            progress.close()
            QMessageBox.warning(self._view, self._t("dialog.warning_title"), str(error))
            return
        progress.close()
        count = int(result.get("exported_count", 0))
        skipped = int(result.get("skipped_count", 0))
        destination = str(result.get("destination") or export_folder)
        if count <= 0:
            errors = tuple(result.get("errors", ()) or ())
            message = "\n".join(str(item) for item in errors[:10]) if errors else self._t("message.no_result_layers")
            QMessageBox.warning(self._view, self._t("dialog.warning_title"), message)
            return
        QMessageBox.information(
            self._view,
            self._t("dialog.info_title"),
            self._t(
                "message.export_result_layer_done",
                count=count,
                skipped=skipped,
                layer=str(
                    result.get("layer_title")
                    or self._t("message.export_result_layers_count", count=len(selected_choices))
                ),
                folder=destination,
            ),
        )

    def _store_details_view_payload(self, payload: dict[str, object]) -> None:
        self._details_view_payload = dict(payload or {})
        self._settings_service.save_details_view_payload(self._details_view_payload)

    def _set_details_preferred_model_id(self, model_id: str | None) -> None:
        normalized = str(model_id or "") or None
        self._details_view_payload["preferred_model_id"] = normalized
        self._settings_service.save_details_view_payload(self._details_view_payload)
        for dialog in list(self._details_dialogs):
            setter = getattr(dialog, "set_preferred_model_id", None)
            if callable(setter):
                setter(normalized)

    def _preferred_details_model_id_for_state(
        self, state: ExtendMatrixTabState, *, session_view_state: dict[str, object] | None = None
    ) -> str | None:
        current_item = self.folder_list.currentItem() if hasattr(self, "folder_list") else None
        if current_item is not None:
            current_item_model_id = self._model_id_for_folder_item(current_item, state.build_result)
            if current_item_model_id:
                return current_item_model_id
        if state.metric_scope:
            return str(state.metric_scope)
        if state.confidence_model_id:
            return str(state.confidence_model_id)
        if session_view_state is not None:
            preferred_model_id = session_view_state.get("preferred_model_id")
            if isinstance(preferred_model_id, str) and preferred_model_id:
                return preferred_model_id
        return None

    def _default_details_result_kind_for_state(self, state: ExtendMatrixTabState) -> str:
        metric_key = str(
            getattr(state, "metric_key", "") or getattr(state.build_result, "selected_metric_key", "") or ""
        )
        analysis_mode = str(getattr(state, "analysis_mode", "") or INTER_MODEL_ANALYSIS_MODE)
        if analysis_mode in {INTRA_MODEL_CONFIDENCE_MODE, MODEL_OUTPUT_CONFIDENCE_MODE}:
            return "attention_issues"
        if confidence_metric_family(metric_key) is not None:
            return "confidence"
        if analysis_mode == CONFIDENCE_COMPARISON_MODE:
            return "diff"
        if str(getattr(state, "object_type", "") or POLYGON_OBJECT_TYPE) == POINT_OBJECT_TYPE:
            return "point_matches"
        return "diff"

    def _should_compute_attention_issues_during_analytics(self, state: ExtendMatrixTabState) -> bool:
        from ..core.attention_issues import ATTENTION_COMPUTE_STANDARD, normalize_attention_compute_mode

        mode = normalize_attention_compute_mode(self._settings_service.load_attention_compute_mode())
        if mode != ATTENTION_COMPUTE_STANDARD:
            return False
        analysis_mode = str(getattr(state, "analysis_mode", "") or self._selected_analysis_mode())
        return analysis_mode in {INTRA_MODEL_CONFIDENCE_MODE, MODEL_OUTPUT_CONFIDENCE_MODE}

    @staticmethod
    def _default_details_layer_view_for_state(_state: ExtendMatrixTabState) -> str:
        return "source"

    def _default_details_comparison_mode_for_state(self, state: ExtendMatrixTabState) -> str:
        comparison_mode = getattr(state.build_result.options, "comparison_mode", "")
        return str(getattr(comparison_mode, "value", comparison_mode) or "disagreement")

    def _default_details_grayscale_diff_for_state(self, state: ExtendMatrixTabState) -> bool:
        if self._default_details_result_kind_for_state(state) != "diff":
            return False
        if str(getattr(state, "analysis_mode", "") or INTER_MODEL_ANALYSIS_MODE) == CONFIDENCE_COMPARISON_MODE:
            return True
        comparison_mode = getattr(state.build_result.options, "comparison_mode", "")
        return str(getattr(comparison_mode, "value", comparison_mode) or "") == "grayscale_diff"

    def _update_matrix_preview(self, state: ExtendMatrixTabState, record: FrameRecord | None = None) -> None:
        selected = record or state.matrix_view.current_record()
        preview = state.preview
        if preview is None:
            return
        if selected is None:
            preview.frame_value.setText("-")
            for card in preview.score_cards.values():
                card.set_payload(
                    "-",
                    self._metric_score_style(None, state.metric_key),
                    "",
                    visible=False,
                    percentile_text="",
                    percentile_style=self._percentile_style(None),
                )
            if preview.overall_group is not None:
                preview.overall_group.hide()
            if preview.component_group is not None:
                preview.component_group.hide()
            return
        if self._record_is_excluded(state, selected):
            excluded_text = self._t("matrix.validation_na_excluded")
            preview.frame_value.setText(selected.display_name)
            if excluded_text:
                preview.frame_value.setText(f"{preview.frame_value.text()}\n{excluded_text}")
            for card in preview.score_cards.values():
                card.set_payload(
                    "-",
                    self._metric_score_style(None, state.metric_key),
                    "",
                    visible=False,
                    percentile_text="",
                    percentile_style=self._percentile_style(None),
                )
            if preview.overall_group is not None:
                preview.overall_group.hide()
            if preview.component_group is not None:
                preview.component_group.hide()
            return
        preview.frame_value.setText(selected.display_name)
        summary = selected.summary
        percentile_cache: dict[str, dict[str, float]] = {}
        visible_metric_keys = set(self._display_metric_keys_for_state(state, state.build_result))
        overall_visible = False
        component_visible = False
        for metric_key, card in preview.score_cards.items():
            value = metric_value_for_record(selected, metric_key) if summary is not None else None
            visible = metric_key in visible_metric_keys and value is not None
            details = (
                "\n".join(
                    self._decorate_metric_lines(
                        metric_key, summary, self._metric_component_lines(state, selected, metric_key)
                    )
                )
                if visible
                else ""
            )
            percentile_map = (
                percentile_cache.setdefault(metric_key, self._percentile_map_for_metric(state, metric_key))
                if visible
                else {}
            )
            percentile_value = percentile_map.get(selected.key) if visible else None
            tooltip = (
                self._metric_hint(metric_key, summary)
                if summary is not None
                else self._metric_hint_fallback(metric_key, state.build_result)
            )
            card.set_payload(
                self._metric_score_text(value, metric_key),
                self._metric_score_style(value, metric_key),
                details,
                visible=visible,
                percentile_text=self._percentile_text(percentile_value) if visible else "",
                percentile_style=self._percentile_style(percentile_value),
                tooltip=tooltip or "",
            )
            if visible:
                if str(metric_key).startswith("overall_"):
                    overall_visible = True
                else:
                    component_visible = True
        if preview.overall_group is not None:
            preview.overall_group.setVisible(overall_visible)
        if preview.component_group is not None:
            preview.component_group.setVisible(component_visible)

    def _sync_action_buttons(self) -> None:
        current_state = self._current_tab_state()
        is_busy = self._worker_thread is not None
        self._sync_confidence_map_function_state(
            None if current_state is None else current_state.build_result,
            allow_fallback=not is_busy,
        )
        self.btn_clear_folders.setEnabled(self.folder_list.count() > 0 and not is_busy)
        self.btn_add_folder.setEnabled(not is_busy)
        if hasattr(self, "folders_empty_hint"):
            self.folders_empty_hint.setVisible(self.folder_list.count() == 0)
        if hasattr(self, "frame_search_input"):
            self.frame_search_input.setEnabled(current_state is not None and not is_busy)
        if hasattr(self, "btn_frame_search"):
            self.btn_frame_search.setEnabled(current_state is not None and not is_busy)
        if hasattr(self, "btn_export_layer"):
            self.btn_export_layer.setEnabled(
                current_state is not None and bool(getattr(current_state.build_result, "records", ())) and not is_busy
            )
            self.btn_export_layer.setToolTip(
                self._t("heuristic.export.tooltip")
                if self._analysis_profile == AnalysisProfileKind.HEURISTIC_CHECK
                else self._t("context.export_result_layer_jpgs_auto")
            )
        self._sync_auto_validation_profile(is_busy)
        report = self._refresh_analysis_preflight()
        if hasattr(self._view, "set_analysis_profile_availability"):
            self._view.set_analysis_profile_availability(self._analysis_profile_availability())
        if hasattr(self._view, "set_analysis_profile"):
            self._view.set_analysis_profile(self._analysis_profile)
        if hasattr(self._view, "analysis_setup_panel"):
            self._view.analysis_setup_panel.set_preflight(report)
            self._view.analysis_setup_panel.set_busy(is_busy)
        if hasattr(self, "pair_matrix_table"):
            self.pair_matrix_table.setEnabled(not is_busy)
        if hasattr(self, "active_pair_list"):
            self.active_pair_list.setEnabled(not is_busy)
        self._sync_run_buttons()

    # --- Main run button and pause ------------------------------------------------

    RUN_ACTION_RUN = "run"
    RUN_ACTION_COMPUTE = "compute"
    RUN_ACTION_STALE = "stale"
    RUN_ACTION_RECOMPUTE = "recompute"
    RUN_ACTION_STOP = "stop"

    def _sources_signature(self, specs) -> tuple[object, ...]:
        return tuple(
            (
                str(spec.model_id),
                str(spec.mask_folder),
                str(spec.prob_folder or ""),
                str(getattr(spec, "original_folder", None) or ""),
            )
            for spec in specs
        )

    def _sources_changed_since_run(self, state: ExtendMatrixTabState) -> bool:
        """Other folders than the shown run: only a new run can show them."""

        checked = self._checked_model_specs()
        if not checked:
            return False
        return self._sources_signature(checked) != self._sources_signature(state.build_result.model_specs or ())

    def _run_action(self) -> tuple[str, bool, str]:
        """(action, enabled, reason) of the main button."""

        if self._worker_thread is not None:
            return self.RUN_ACTION_STOP, True, ""
        state = self._current_tab_state()
        panel = getattr(self._view, "analysis_setup_panel", None)
        reason = panel.blocking_reason() if panel is not None else ""
        if state is None or self._sources_changed_since_run(state):
            return self.RUN_ACTION_RUN, not reason, reason
        if self._current_app_mode() == "grid_inspection":
            if not bool(getattr(state, "grid_inspection_results_ready", False)):
                return self.RUN_ACTION_COMPUTE, True, ""
            if self._grid_matrix_needs_rerun(state):
                return self.RUN_ACTION_STALE, True, ""
            return self.RUN_ACTION_RECOMPUTE, True, ""
        if not bool(getattr(state.build_result, "scores_computed", False)):
            return self.RUN_ACTION_COMPUTE, True, ""
        signature = self._analytics_request_signature(state)
        if state.last_analytics_request_signature not in (None, signature):
            return self.RUN_ACTION_STALE, True, ""
        return self.RUN_ACTION_RECOMPUTE, True, ""

    def _sync_run_buttons(self) -> None:
        run_button = getattr(self, "btn_run", None)
        pause_button = getattr(self, "btn_pause", None)
        if run_button is None:
            return
        action, enabled, reason = self._run_action()
        shift_hint = self._t("run.shift_hint")
        if action == self.RUN_ACTION_RUN and not enabled:
            # Not ready: muted but still clickable, a click says why.
            text, icon, state_name = self._t("run.run"), "play", "blocked"
            tooltip = reason
        elif action == self.RUN_ACTION_STOP:
            total = int(getattr(self, "_active_progress_total", 0) or 0)
            current = int(getattr(self, "_active_progress_current", 0) or 0)
            percent = int(round(100.0 * current / total)) if total > 0 else None
            text = self._t("run.stop") if percent is None else self._t("run.stop_percent", percent=percent)
            icon, state_name, tooltip = "stop", "stop", self._t("run.stop_tooltip")
        elif action == self.RUN_ACTION_RUN:
            text, icon, state_name = self._t("run.run"), "play", "go"
            tooltip = f"{self._t('run.run_tooltip')}\n{shift_hint}"
        elif action == self.RUN_ACTION_COMPUTE:
            text, icon, state_name = self._t("run.compute"), "play", "go"
            tooltip = f"{self._t('run.compute_tooltip')}\n{shift_hint}"
        elif action == self.RUN_ACTION_STALE:
            text, icon, state_name = self._t("run.recompute"), "refresh", "stale"
            tooltip = f"{self._t('run.stale_tooltip')}\n{shift_hint}"
        else:
            text, icon, state_name = self._t("run.recompute"), "refresh", "idle"
            tooltip = f"{self._t('run.recompute_tooltip')}\n{shift_hint}"
        run_button.setText(text)
        run_button.setIcon(toolbar_icon(icon))
        run_button.setToolTip(tooltip)
        if run_button.property("runState") != state_name:
            run_button.setProperty("runState", state_name)
            run_button.style().unpolish(run_button)
            run_button.style().polish(run_button)
        rail_run = getattr(self, "rail_run_button", None)
        if rail_run is not None:
            rail_run.setIcon(toolbar_icon(icon))
            rail_run.setToolTip(f"{text}\n{tooltip}")
            if rail_run.property("runState") != state_name:
                rail_run.setProperty("runState", state_name)
                rail_run.style().unpolish(rail_run)
                rail_run.style().polish(rail_run)
        if pause_button is None:
            return
        busy = action == self.RUN_ACTION_STOP
        can_pause = busy and callable(getattr(self._worker, "request_pause", None))
        pause_button.setVisible(can_pause)
        if can_pause:
            paused = bool(getattr(self._worker, "paused", False))
            pause_button.setText(self._t("run.resume") if paused else self._t("run.pause"))
            pause_button.setIcon(toolbar_icon("play" if paused else "pause"))
            pause_button.setToolTip(self._t("run.resume_tooltip") if paused else self._t("run.pause_tooltip"))
            state_name = "paused" if paused else "pause"
            if pause_button.property("runState") != state_name:
                pause_button.setProperty("runState", state_name)
                pause_button.style().unpolish(pause_button)
                pause_button.style().polish(pause_button)
        rail_pause = getattr(self, "rail_pause_button", None)
        if rail_pause is not None:
            rail_pause.setVisible(can_pause)
            if can_pause:
                paused = bool(getattr(self._worker, "paused", False))
                rail_pause.setIcon(toolbar_icon("play" if paused else "pause"))
                rail_pause.setToolTip(pause_button.toolTip())
                rail_state = "paused" if paused else ""
                if rail_pause.property("runState") != rail_state:
                    rail_pause.setProperty("runState", rail_state)
                    rail_pause.style().unpolish(rail_pause)
                    rail_pause.style().polish(rail_pause)

    def _on_run_button_clicked(self, _checked: bool = False) -> None:
        action, enabled, reason = self._run_action()
        if action == self.RUN_ACTION_STOP:
            self._request_cancel_build()
            return
        if not enabled:
            if reason:
                QMessageBox.information(self._view, self._t("dialog.info_title"), reason)
            return
        shift = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)
        if shift:
            # Shift: only gather the frames into a matrix, no analysis.
            self._on_build_requested()
        elif action == self.RUN_ACTION_RUN:
            self._on_primary_run_requested()
        else:
            self._on_compute_requested()
        self._sync_run_buttons()

    def _on_pause_button_clicked(self, _checked: bool = False) -> None:
        worker = self._worker
        if worker is None or not callable(getattr(worker, "request_pause", None)):
            return
        if bool(getattr(worker, "paused", False)):
            worker.request_resume()
            self._show_progress_bar(
                visible=True,
                current=int(getattr(self, "_active_progress_current", 0) or 0),
                total=int(getattr(self, "_active_progress_total", 0) or 0),
                key=str(getattr(self, "_active_progress_key", "") or ""),
            )
        else:
            worker.request_pause()
            self.build_progress.setFormat(self._t("run.paused_progress", progress=self.build_progress.text()))
        self._sync_run_buttons()

    def _build_folder_manager_payload(self) -> dict:
        return {
            "folders": [
                {
                    "path": str(self.folder_list.item(row).data(Qt.ItemDataRole.UserRole)),
                    "checked": bool(self.folder_list.item(row).data(FOLDER_CHECKED_ROLE)),
                    "label": str(self.folder_list.item(row).data(FOLDER_LABEL_ROLE) or ""),
                    "confidence_path": str(self.folder_list.item(row).data(FOLDER_CONFIDENCE_ROLE) or ""),
                    "confidence_expanded": bool(self.folder_list.item(row).data(FOLDER_CONFIDENCE_EXPANDED_ROLE)),
                    "original_path": str(self.folder_list.item(row).data(FOLDER_ORIGINAL_ROLE) or ""),
                    "frames_per_row": int(self.folder_list.item(row).data(FOLDER_FRAMES_PER_ROW_ROLE) or 0),
                    "cell_class": str(self.folder_list.item(row).data(FOLDER_CELL_CLASS_ROLE) or ""),
                    "markup_path": str(self.folder_list.item(row).data(FOLDER_MARKUP_ROLE) or ""),
                    "manual_cells": list(self.folder_list.item(row).data(FOLDER_MANUAL_CELLS_ROLE) or []),
                    "bank_excluded": list(self.folder_list.item(row).data(FOLDER_BANK_EXCLUDED_ROLE) or []),
                    "bank_file_path": str((self.folder_list.item(row).data(FOLDER_BANK_FILE_ROLE) or {}).get("path") or ""),
                    "bank_file_id": str((self.folder_list.item(row).data(FOLDER_BANK_FILE_ROLE) or {}).get("bank_id") or ""),
                }
                for row in range(self.folder_list.count())
            ],
            "export_folder": str(self._export_folder) if self._export_folder is not None else None,
            "comparison_pairs": [
                {
                    "model_a_id": pair.model_a_id,
                    "model_b_id": pair.model_b_id,
                    "operations": list(pair.operations),
                }
                for pair in self._selected_comparison_pairs()
            ],
            "comparison_pair_defaults_initialized": bool(self._pair_defaults_initialized),
        }

    def _restore_persisted_state(self) -> None:
        self._restore_folder_manager_state()
        self._restore_build_settings()
        self._refresh_pair_matrix()
        # The saved profile carries its mode: reopen where the user left off.
        mode_index = self.app_mode_combo.findData(analysis_profile_definition(self._analysis_profile).app_mode)
        if mode_index >= 0:
            blocker = QSignalBlocker(self.app_mode_combo)
            self.app_mode_combo.setCurrentIndex(mode_index)
            del blocker
        self._on_app_mode_changed()

    def _restore_folder_manager_state(self) -> None:
        payload = self._settings_service.load_folder_manager_payload()
        if not payload:
            return
        self._apply_folder_manager_payload(payload)

    def _apply_folder_manager_payload(self, payload: dict, *, keep_missing: bool = False) -> None:
        """Layers of the folder list from a saved payload. A project keeps layers whose folders are not
        reachable on this machine (``keep_missing``): its results still show."""

        self.folder_list.blockSignals(True)
        try:
            for folder_entry in payload.get("folders", []):
                path = folder_entry.get("path")
                if not path:
                    continue
                folder_path = Path(path)
                if not folder_path.exists() and not keep_missing:
                    continue
                item = self._append_folder_item(folder_path, checked=bool(folder_entry.get("checked", False)))
                item.setData(FOLDER_LABEL_ROLE, str(folder_entry.get("label") or folder_path.name))
                confidence_path = folder_entry.get("confidence_path")
                if confidence_path and (keep_missing or Path(confidence_path).exists()):
                    item.setData(FOLDER_CONFIDENCE_ROLE, str(confidence_path))
                item.setData(FOLDER_CONFIDENCE_EXPANDED_ROLE, bool(folder_entry.get("confidence_expanded", False)))
                original_path = folder_entry.get("original_path")
                if original_path and (keep_missing or Path(original_path).exists()):
                    item.setData(FOLDER_ORIGINAL_ROLE, str(original_path))
                item.setData(FOLDER_FRAMES_PER_ROW_ROLE, max(0, int(folder_entry.get("frames_per_row") or 0)))
                cell_class = str(folder_entry.get("cell_class") or "")
                item.setData(FOLDER_CELL_CLASS_ROLE, cell_class if cell_class in {"ones", "zeros"} else "")
                markup_path = folder_entry.get("markup_path")
                if markup_path and (keep_missing or Path(markup_path).exists()):
                    item.setData(FOLDER_MARKUP_ROLE, str(markup_path))
                manual_cells = folder_entry.get("manual_cells")
                item.setData(
                    FOLDER_MANUAL_CELLS_ROLE,
                    [dict(cell) for cell in manual_cells if isinstance(cell, dict)] if isinstance(manual_cells, list) else [],
                )
                excluded = folder_entry.get("bank_excluded")
                item.setData(
                    FOLDER_BANK_EXCLUDED_ROLE,
                    [str(key) for key in excluded if str(key)] if isinstance(excluded, list) else [],
                )
                # The file itself is looked at when a run or a project needs the bank (a missing or
                # changed file says so then and the layer's own bank is used).
                bank_file = str(folder_entry.get("bank_file_path") or "")
                item.setData(
                    FOLDER_BANK_FILE_ROLE,
                    {"path": bank_file, "bank_id": str(folder_entry.get("bank_file_id") or "")} if bank_file else None,
                )
            # Older settings kept one source folder for every layer.
            legacy_original = payload.get("original_folder")
            if legacy_original and Path(legacy_original).exists():
                for row in range(self.folder_list.count()):
                    item = self.folder_list.item(row)
                    if not str(item.data(FOLDER_ORIGINAL_ROLE) or ""):
                        item.setData(FOLDER_ORIGINAL_ROLE, str(legacy_original))
            export_folder = payload.get("export_folder")
            if export_folder and Path(export_folder).exists():
                self._export_folder = Path(export_folder)
            self._pair_defaults_initialized = bool(payload.get("comparison_pair_defaults_initialized", False))
            self._comparison_pair_operations.clear()
            for pair_entry in payload.get("comparison_pairs", []) or []:
                model_a = str(pair_entry.get("model_a_id") or "").strip()
                model_b = str(pair_entry.get("model_b_id") or "").strip()
                operations = {
                    str(operation).strip().lower()
                    for operation in pair_entry.get("operations", []) or []
                    if str(operation).strip().lower() in PAIR_OPERATION_ORDER
                }
                if model_a and model_b and operations:
                    self._comparison_pair_operations[(model_a, model_b)] = operations
        finally:
            self.folder_list.blockSignals(False)
        self._refresh_pair_matrix()

    def _build_build_settings_payload(self) -> dict:
        mask_threshold, boundary_radius = self._selected_polygon_compare_values()
        return {
            "thumbnail_size": int(DEFAULT_CELL_SIZE),
            "matrix_score_view_mode": str(self.matrix_score_view_combo.currentData() or DEFAULT_MATRIX_SCORE_VIEW_MODE),
            "gradient_name": str(self.matrix_gradient_combo.currentData() or DEFAULT_GRADIENT_NAME),
            "analysis_profile": self._analysis_profile.value,
            "analysis_mode": self._selected_analysis_mode(),
            "comparison_target": self._selected_comparison_target().value,
            "object_type": self._selected_object_type(),
            "geometry_mode": str(self.geometry_mode_combo.currentData() or DEFAULT_GEOMETRY_MODE),
            "polygon_compare_profile": self._selected_polygon_compare_profile(),
            "mask_threshold": float(mask_threshold),
            "boundary_radius": int(boundary_radius),
            "confidence_uncertainty_profile": self._selected_confidence_uncertainty_profile(),
            "confidence_uncertainty_delta": self._selected_confidence_uncertainty_delta(),
            "single_result_sensitivity": self._selected_single_result_sensitivity(),
            "point_match_radius": float(self.point_match_radius_spin.value()),
            "point_confidence_radius": int(self.point_confidence_radius_spin.value()),
            "point_extraction_mode": str(
                self.point_extraction_mode_combo.currentData() or DEFAULT_POINT_EXTRACTION_MODE
            ),
            "polygon_confidence_summary": str(
                self.polygon_confidence_summary_combo.currentData() or DEFAULT_POLYGON_CONFIDENCE_SUMMARY
            ),
            "grid_inspection_config": self._grid_inspection_config_payload(),
            "dirt_settings": (
                self._dirt_controller.settings_payload() if getattr(self, "_dirt_controller", None) is not None else {}
            ),
            "layout_mode": "indexed_grid",
            "total_frames": int(DEFAULT_TOTAL_FRAMES),
            "frames_per_row": int(self.frames_per_row_spin.value()),
            "rows": int(DEFAULT_MATRIX_ROWS),
            "columns": int(DEFAULT_MATRIX_COLUMNS),
            "metric_key": str(self.metric_combo.currentData() or DEFAULT_MATRIX_METRIC_KEY),
            "metric_scope": str(self.metric_scope_combo.currentData() or ""),
            "confidence_model_id": str(self.metric_scope_combo.currentData() or ""),
            "frame_type_filter": str(self.frame_type_filter_combo.currentData() or "all"),
            "pair_panel_expanded": bool(self.pair_matrix_group.isChecked())
            if hasattr(self, "pair_matrix_group")
            else False,
            "analysis_panel_expanded": bool(self.analysis_settings_group.isChecked())
            if hasattr(self, "analysis_settings_group")
            else True,
            "grid_errors_expanded": bool(self.grid_inspection_errors_group.isChecked())
            if hasattr(self, "grid_inspection_errors_group")
            else True,
        }

    def _build_analysis_profile_payload(self) -> dict[str, object]:
        bindings: list[AnalysisSourceBinding] = []
        for spec in self._checked_model_specs():
            bindings.append(
                AnalysisSourceBinding(
                    binding_key=f"model:{spec.model_id}",
                    role=AnalysisSourceRole.MODEL_OUTPUT,
                    kind=SourceBindingKind.FILESYSTEM,
                    source_id=str(spec.mask_folder),
                    display_name=spec.display_name,
                )
            )
            if spec.prob_folder is not None:
                bindings.append(
                    AnalysisSourceBinding(
                        binding_key=f"confidence:{spec.model_id}",
                        role=AnalysisSourceRole.CONFIDENCE,
                        kind=SourceBindingKind.FILESYSTEM,
                        source_id=str(spec.prob_folder),
                        display_name=spec.display_name,
                    )
                )
            if spec.original_folder is not None:
                bindings.append(
                    AnalysisSourceBinding(
                        binding_key=f"original:{spec.model_id}",
                        role=AnalysisSourceRole.ORIGINAL,
                        kind=SourceBindingKind.FILESYSTEM,
                        source_id=str(spec.original_folder),
                        display_name=spec.display_name,
                    )
                )
        score_view = str(self.matrix_score_view_combo.currentData() or DEFAULT_MATRIX_SCORE_VIEW_MODE)
        profile = KarakalAnalysisProfileV1(
            profile=self._analysis_profile,
            bindings=tuple(bindings),
            object_type=self._selected_object_type(),
            metric_key=str(self.metric_combo.currentData() or DEFAULT_MATRIX_METRIC_KEY),
            scale_mode=(
                AnalysisScaleMode.ABSOLUTE
                if score_view == "absolute"
                else AnalysisScaleMode.PERCENTILE
                if score_view == "percentile"
                else AnalysisScaleMode.WITHIN_RUN
            ),
            gradient_name=str(self.matrix_gradient_combo.currentData() or DEFAULT_GRADIENT_NAME),
            visible_layers=("quality", "status", "reference", "anomalies"),
            parameters=(
                AnalysisParameter("analysis_mode", self._selected_analysis_mode()),
                AnalysisParameter("comparison_target", self._selected_comparison_target().value),
                AnalysisParameter("frames_per_row", int(self.frames_per_row_spin.value())),
                AnalysisParameter("single_result_sensitivity", self._selected_single_result_sensitivity()),
            ),
        )
        return profile.to_payload()

    def _restore_build_settings(self) -> None:
        payload = self._settings_service.load_build_settings_payload() or {}
        versioned_profile_payload = self._settings_service.load_analysis_profile_payload()
        if versioned_profile_payload:
            try:
                versioned_profile = KarakalAnalysisProfileV1.from_payload(versioned_profile_payload)
            except (TypeError, ValueError):
                versioned_profile = None
            if versioned_profile is not None:
                payload.setdefault("analysis_profile", versioned_profile.profile.value)
                payload.setdefault("gradient_name", versioned_profile.gradient_name)
                payload.setdefault("metric_key", versioned_profile.metric_key)
                payload.setdefault(
                    "matrix_score_view_mode",
                    {
                        AnalysisScaleMode.ABSOLUTE: "absolute",
                        AnalysisScaleMode.PERCENTILE: "percentile",
                    }.get(versioned_profile.scale_mode, "relative"),
                )
                profile_parameters = {parameter.key: parameter.value for parameter in versioned_profile.parameters}
                payload.setdefault(
                    "single_result_sensitivity",
                    profile_parameters.get("single_result_sensitivity", DEFAULT_SINGLE_RESULT_SENSITIVITY),
                )
        self._apply_build_settings_payload(payload)

    def _apply_build_settings_payload(self, payload: dict) -> None:
        """Settings of the panels from a saved payload (the app's settings or a project)."""

        blockers = [
            QSignalBlocker(self.thumbnail_size_spin),
            QSignalBlocker(self.matrix_score_view_combo),
            QSignalBlocker(self.matrix_gradient_combo),
            QSignalBlocker(self.analysis_mode_combo),
            QSignalBlocker(self.comparison_target_combo),
            QSignalBlocker(self.geometry_mode_combo),
            QSignalBlocker(self.polygon_compare_profile_combo),
            QSignalBlocker(self.mask_threshold_spin),
            QSignalBlocker(self.boundary_radius_spin),
            QSignalBlocker(self.confidence_uncertainty_profile_combo),
            QSignalBlocker(self.single_result_sensitivity_combo),
            QSignalBlocker(self.point_match_radius_spin),
            QSignalBlocker(self.point_confidence_radius_spin),
            QSignalBlocker(self.point_extraction_mode_combo),
            QSignalBlocker(self.polygon_confidence_summary_combo),
            QSignalBlocker(self.layout_mode_combo),
            QSignalBlocker(self.total_frames_spin),
            QSignalBlocker(self.frames_per_row_spin),
            QSignalBlocker(self.matrix_rows_spin),
            QSignalBlocker(self.matrix_columns_spin),
            QSignalBlocker(self.metric_group_combo),
            QSignalBlocker(self.metric_scope_combo),
            QSignalBlocker(self.metric_combo),
            QSignalBlocker(self.frame_type_filter_combo),
        ]
        _ = blockers
        self.thumbnail_size_spin.setValue(int(DEFAULT_CELL_SIZE))
        score_view_mode = str(payload.get("matrix_score_view_mode") or DEFAULT_MATRIX_SCORE_VIEW_MODE)
        score_view_index = self.matrix_score_view_combo.findData(score_view_mode)
        self.matrix_score_view_combo.setCurrentIndex(score_view_index if score_view_index >= 0 else 0)
        gradient_name = str(payload.get("gradient_name") or DEFAULT_GRADIENT_NAME)
        gradient_index = self.matrix_gradient_combo.findData(gradient_name)
        self.matrix_gradient_combo.setCurrentIndex(gradient_index if gradient_index >= 0 else 0)
        saved_profile = str(payload.get("analysis_profile") or DEFAULT_ANALYSIS_PROFILE)
        if tester_build():
            saved_profile = AnalysisProfileKind.GRID_DEFECTS.value
        self._analysis_profile = analysis_profile_definition(saved_profile).key
        if hasattr(self._view, "set_analysis_profile"):
            self._view.set_analysis_profile(self._analysis_profile)
        if tester_build():
            grid_mode_index = self.app_mode_combo.findData("grid_inspection")
            if grid_mode_index >= 0:
                self.app_mode_combo.setCurrentIndex(grid_mode_index)
        analysis_mode = str(payload.get("analysis_mode") or self._selected_analysis_mode())
        comparison_target = str(payload.get("comparison_target") or DEFAULT_COMPARISON_TARGET)
        if tester_build():
            grid_profile = analysis_profile_definition(AnalysisProfileKind.GRID_DEFECTS.value)
            analysis_mode = str(grid_profile.analysis_mode)
            comparison_target = str(grid_profile.comparison_target)
        analysis_index = self.analysis_mode_combo.findData(analysis_mode)
        self.analysis_mode_combo.setCurrentIndex(analysis_index if analysis_index >= 0 else 0)
        comparison_target_index = self.comparison_target_combo.findData(comparison_target)
        self.comparison_target_combo.setCurrentIndex(comparison_target_index if comparison_target_index >= 0 else 0)
        geometry_mode = str(
            payload.get("geometry_mode")
            or geometry_mode_for_object_type(payload.get("object_type")).value
            or DEFAULT_GEOMETRY_MODE
        )
        geometry_index = self.geometry_mode_combo.findData(geometry_mode)
        self.geometry_mode_combo.setCurrentIndex(geometry_index if geometry_index >= 0 else 0)
        compare_profile = str(payload.get("polygon_compare_profile") or "")
        self.mask_threshold_spin.setValue(float(payload.get("mask_threshold", self.mask_threshold_spin.value())))
        self.boundary_radius_spin.setValue(int(payload.get("boundary_radius", self.boundary_radius_spin.value())))
        if not compare_profile:
            compare_profile = self._polygon_compare_profile_for_values(
                self.mask_threshold_spin.value(), self.boundary_radius_spin.value()
            )
        compare_index = self.polygon_compare_profile_combo.findData(compare_profile)
        self.polygon_compare_profile_combo.setCurrentIndex(compare_index if compare_index >= 0 else 0)
        uncertainty_profile = str(payload.get("confidence_uncertainty_profile") or "")
        if not uncertainty_profile:
            uncertainty_profile = self._confidence_uncertainty_profile_for_value(
                payload.get("confidence_uncertainty_delta")
            )
        uncertainty_index = self.confidence_uncertainty_profile_combo.findData(uncertainty_profile)
        self.confidence_uncertainty_profile_combo.setCurrentIndex(uncertainty_index if uncertainty_index >= 0 else 0)
        risk_sensitivity = str(
            payload.get("single_result_sensitivity") or DEFAULT_SINGLE_RESULT_SENSITIVITY
        )
        risk_sensitivity_index = self.single_result_sensitivity_combo.findData(risk_sensitivity)
        self.single_result_sensitivity_combo.setCurrentIndex(
            risk_sensitivity_index if risk_sensitivity_index >= 0 else 1
        )
        self.point_match_radius_spin.setValue(
            float(payload.get("point_match_radius", self.point_match_radius_spin.value()))
        )
        self.point_confidence_radius_spin.setValue(
            int(payload.get("point_confidence_radius", DEFAULT_POINT_CONFIDENCE_RADIUS))
        )
        point_extraction_mode = str(payload.get("point_extraction_mode") or DEFAULT_POINT_EXTRACTION_MODE)
        point_mode_index = self.point_extraction_mode_combo.findData(point_extraction_mode)
        self.point_extraction_mode_combo.setCurrentIndex(point_mode_index if point_mode_index >= 0 else 0)
        polygon_confidence_summary = str(
            payload.get("polygon_confidence_summary") or DEFAULT_POLYGON_CONFIDENCE_SUMMARY
        )
        polygon_summary_index = self.polygon_confidence_summary_combo.findData(polygon_confidence_summary)
        self.polygon_confidence_summary_combo.setCurrentIndex(
            polygon_summary_index if polygon_summary_index >= 0 else 0
        )
        self._set_grid_inspection_config_controls(dict(payload.get("grid_inspection_config") or {}))
        if getattr(self, "_dirt_controller", None) is not None:
            self._dirt_controller.apply_settings(dict(payload.get("dirt_settings") or {}))
        layout_index = self.layout_mode_combo.findData("indexed_grid")
        self.layout_mode_combo.setCurrentIndex(layout_index if layout_index >= 0 else 0)
        self.total_frames_spin.setValue(int(DEFAULT_TOTAL_FRAMES))
        self.frames_per_row_spin.setValue(int(payload.get("frames_per_row", DEFAULT_FRAMES_PER_ROW)))
        self.matrix_rows_spin.setValue(int(DEFAULT_MATRIX_ROWS))
        self.matrix_columns_spin.setValue(int(DEFAULT_MATRIX_COLUMNS))
        metric_key = str(payload.get("metric_key") or DEFAULT_MATRIX_METRIC_KEY)
        metric_scope = str(
            payload.get("confidence_model_id")
            or payload.get("metric_scope")
            or self._metric_scope_for_metric_key(metric_key)
            or ""
        )
        frame_type_filter = str(payload.get("frame_type_filter") or self._selected_object_type())
        self._sync_metric_controls(None, preferred_metric_key=metric_key, preferred_scope_key=metric_scope)
        index = self.frame_type_filter_combo.findData(frame_type_filter)
        self.frame_type_filter_combo.setCurrentIndex(index if index >= 0 else 0)
        pair_panel_expanded = bool(payload.get("pair_panel_expanded", False))
        if hasattr(self, "pair_matrix_group"):
            blocker = QSignalBlocker(self.pair_matrix_group)
            self.pair_matrix_group.setChecked(pair_panel_expanded)
            del blocker
        if self._analysis_profile in SINGLE_SOURCE_PROFILES:
            geometry_blocker = QSignalBlocker(self.geometry_mode_combo)
            geometry_index = self.geometry_mode_combo.findData("mask")
            self.geometry_mode_combo.setCurrentIndex(geometry_index if geometry_index >= 0 else 0)
            del geometry_blocker
            score_blocker = QSignalBlocker(self.matrix_score_view_combo)
            score_index = self.matrix_score_view_combo.findData("absolute")
            self.matrix_score_view_combo.setCurrentIndex(score_index if score_index >= 0 else 0)
            del score_blocker
            metric_blocker = QSignalBlocker(self.metric_combo)
            self._sync_metric_controls(None, preferred_metric_key=self._risk_profile_metric_key())
            del metric_blocker
        if hasattr(self, "pair_matrix_body"):
            self.pair_matrix_body.setVisible(pair_panel_expanded)
        analysis_panel_expanded = bool(payload.get("analysis_panel_expanded", False))
        if hasattr(self, "analysis_settings_group"):
            blocker = QSignalBlocker(self.analysis_settings_group)
            self.analysis_settings_group.setChecked(analysis_panel_expanded)
            del blocker
        if hasattr(self, "analysis_settings_body"):
            self.analysis_settings_body.setVisible(analysis_panel_expanded)
        if hasattr(self._view, "set_grid_errors_expanded"):
            self._view.set_grid_errors_expanded(bool(payload.get("grid_errors_expanded", True)))
        self._sync_mode_controls(None, None)

    def _persist_state(self) -> None:
        self._settings_service.save_folder_manager_payload(self._build_folder_manager_payload())
        self._settings_service.save_build_settings_payload(self._build_build_settings_payload())
        self._settings_service.save_analysis_profile_payload(self._build_analysis_profile_payload())
        self._settings_service.sync()

    def shutdown(self) -> None:
        self._bank_controller.shutdown()
        if getattr(self, "_dirt_controller", None) is not None:
            self._dirt_controller.shutdown()
        if getattr(self, "_batch_controller", None) is not None:
            self._batch_controller.shutdown()
        if getattr(self, "_project_controller", None) is not None:
            self._project_controller.shutdown()
        # Pending setting refreshes must not reach a closed window.
        self._grid_debris_refresh_timer.stop()
        self._grid_types_refresh_timer.stop()
        self._stop_grid_error_tree_build()
        worker = self._worker
        thread = self._worker_thread
        if worker is not None:
            request_cancel = getattr(worker, "request_cancel", None)
            if callable(request_cancel):
                request_cancel()
            worker.blockSignals(True)
        if thread is not None:
            try:
                thread.finished.disconnect(self._cleanup_worker)
            except TypeError:
                pass
            thread.quit()
            if thread.isRunning():
                thread.wait(30000)
            if thread.isRunning():
                _PRESENTER_ORPHAN_THREADS.add((thread, worker))
                thread.finished.connect(lambda w=worker, t=thread: _release_presenter_orphan(w, t))
                self._worker = None
                self._worker_thread = None
            else:
                self._cleanup_worker()
        self._close_all_details_dialogs()
        self._close_detached_matrix_windows()
        self._persist_state()

    # Preferred analytics entrypoint.
    def _start_compute_metrics(self) -> None:
        self._start_compute_analytics()

    # Legacy lite compatibility alias.
    def _start_compute_mismatches(self) -> None:
        self._start_compute_metrics()


