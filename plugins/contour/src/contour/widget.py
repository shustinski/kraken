from __future__ import annotations

import tempfile
import threading
import time as time
from collections import OrderedDict
from pathlib import Path

import cv2 as cv2
import numpy as np
from PyQt6.QtCore import QEvent as QEvent
from PyQt6.QtCore import QObject, QSize, QThreadPool, QTimer, pyqtSignal
from PyQt6.QtCore import QPointF as QPointF
from PyQt6.QtCore import QRectF as QRectF
from PyQt6.QtCore import QSignalBlocker as QSignalBlocker
from PyQt6.QtCore import Qt as Qt
from PyQt6.QtGui import QBrush as QBrush
from PyQt6.QtGui import QCloseEvent, QIcon, QPixmap
from PyQt6.QtGui import QColor as QColor
from PyQt6.QtGui import QKeySequence as QKeySequence
from PyQt6.QtGui import QPainter as QPainter
from PyQt6.QtGui import QPen as QPen
from PyQt6.QtGui import QPolygonF as QPolygonF
from PyQt6.QtWidgets import QAbstractItemView as QAbstractItemView
from PyQt6.QtWidgets import QAbstractSpinBox as QAbstractSpinBox
from PyQt6.QtWidgets import QApplication as QApplication
from PyQt6.QtWidgets import QCheckBox, QListView, QMenu, QWidget
from PyQt6.QtWidgets import QColorDialog as QColorDialog
from PyQt6.QtWidgets import QComboBox as QComboBox
from PyQt6.QtWidgets import QDialog as QDialog
from PyQt6.QtWidgets import QDoubleSpinBox as QDoubleSpinBox
from PyQt6.QtWidgets import QFileDialog as QFileDialog
from PyQt6.QtWidgets import QFormLayout as QFormLayout
from PyQt6.QtWidgets import QFrame as QFrame
from PyQt6.QtWidgets import QGroupBox as QGroupBox
from PyQt6.QtWidgets import QHBoxLayout as QHBoxLayout
from PyQt6.QtWidgets import QInputDialog as QInputDialog
from PyQt6.QtWidgets import QLabel as QLabel
from PyQt6.QtWidgets import QListWidget as QListWidget
from PyQt6.QtWidgets import QListWidgetItem as QListWidgetItem
from PyQt6.QtWidgets import QMessageBox as QMessageBox
from PyQt6.QtWidgets import QPushButton as QPushButton
from PyQt6.QtWidgets import QScrollArea as QScrollArea
from PyQt6.QtWidgets import QSpinBox as QSpinBox
from PyQt6.QtWidgets import QTabWidget as QTabWidget
from PyQt6.QtWidgets import QTextEdit as QTextEdit
from PyQt6.QtWidgets import QToolButton as QToolButton
from PyQt6.QtWidgets import QTreeWidgetItem as QTreeWidgetItem
from PyQt6.QtWidgets import QVBoxLayout as QVBoxLayout

from .adapters.qt.antialias_cif import AntialiasCifSignals
from .adapters.qt.image_conversion import cv_to_qimage as cv_to_qimage
from .adapters.qt.preview import AutoTuneRunnable as AutoTuneRunnable
from .adapters.qt.preview import PreparedImageRunnable as PreparedImageRunnable
from .adapters.qt.preview import PreviewProcessingRunnable as PreviewProcessingRunnable
from .adapters.qt.thumbnails import ThumbnailLoadRunnable as ThumbnailLoadRunnable
from .application.dto import PersistedPaths as PersistedPaths
from .application.extraction_profiles import default_contour_settings_profiles
from .application.frame_asset_sync import build_frame_asset_sets as build_frame_asset_sets
from .application.frame_asset_sync import build_image_cif_matching_report as build_image_cif_matching_report
from .application.frame_asset_sync import classify_vector_side_status as classify_vector_side_status
from .application.frame_asset_sync import index_cif_file_paths as index_cif_file_paths
from .application.frame_layers import build_additional_layer_frame_map as build_additional_layer_frame_map
from .application.frame_layers import build_base_frame_number_map as build_base_frame_number_map
from .application.frame_layers import build_base_frame_records as build_base_frame_records
from .application.processing import VIA_SEARCH_MODE_BRIGHT_TOPHAT_DOG as VIA_SEARCH_MODE_BRIGHT_TOPHAT_DOG
from .application.processing import VIA_SEARCH_MODE_HEURISTIC as VIA_SEARCH_MODE_HEURISTIC
from .application.processing import VIA_SEARCH_MODE_TEMPLATE as VIA_SEARCH_MODE_TEMPLATE
from .application.processing import VIA_SIZE_MODE_FIXED as VIA_SIZE_MODE_FIXED
from .application.processing import ContourExtractionSettings as ContourExtractionSettings
from .application.processing import DisplaySettings
from .application.processing import ImageProcessingState as ImageProcessingState
from .application.processing import SaveOptions as SaveOptions
from .application.processing import (
    _normalize_bright_via_metal_constraint_mode as _normalize_bright_via_metal_constraint_mode,
)
from .application.processing import normalize_algorithm_backend as normalize_algorithm_backend
from .application.processing import normalize_recognition_mode as normalize_recognition_mode
from .application.processing import normalize_via_search_mode as normalize_via_search_mode
from .application.processing import normalize_via_size_mode as normalize_via_size_mode
from .application.services import (
    BatchController,
    DirectoryScanController,
    PathSettingsController,
    VectorIndexController,
    WorkspaceSession,
)
from .application.services import BatchStartRequest as BatchStartRequest
from .application.services import export_frame_to_dataset as export_frame_to_dataset
from .application.services import load_pipeline_config_from_path as load_pipeline_config_from_path
from .application.services import save_pipeline_config_to_path as save_pipeline_config_to_path
from .application.transition_save_guard import TransitionPromptChoice as TransitionPromptChoice
from .application.transition_save_guard import (
    navigation_allowed_after_autosave_attempt as navigation_allowed_after_autosave_attempt,
)
from .application.transition_save_guard import navigation_allowed_after_prompt as navigation_allowed_after_prompt
from .application.use_cases import AutoTuneResult as AutoTuneResult
from .application.use_cases import PreparedImageRequest, PreviewProcessingRequest
from .application.use_cases import build_prepared_image_signature as build_prepared_image_signature
from .application.use_cases import build_preview_request_signature as build_preview_request_signature
from .application.use_cases import index_cif_directory as index_cif_directory
from .application.vector_geometry_postprocess import VectorGeometrySettings as VectorGeometrySettings
from .batch_processor import BatchProcessor
from .domain import PolygonData
from .gamification import GamificationProfileService, GamificationService
from .graphics.editor_hotkeys import append_shortcut_to_tooltip as append_shortcut_to_tooltip
from .graphics.editor_hotkeys import build_editor_hotkeys_plain_text as build_editor_hotkeys_plain_text
from .graphics.editor_hotkeys import tool_shortcut_native_text as tool_shortcut_native_text
from .graphics_view import EditorTool as EditorTool
from .graphics_view import PolygonCreateMode as PolygonCreateMode
from .i18n import active_language
from .i18n import tr as tr
from .infrastructure import (
    WidgetDisplaySettingsStore,
    WidgetGamificationProfileStore,
    WidgetMetalPresetSettingsStore,
    WidgetPathSettingsStore,
    WidgetSessionSettingsStore,
    WidgetViaPresetSettingsStore,
)
from .pipeline import PreprocessingPipeline
from .pipeline import available_operations as available_operations
from .pipeline import get_choice_display_label as get_choice_display_label
from .pipeline import get_operation_descriptor as get_operation_descriptor
from .pipeline import get_operation_display_name as get_operation_display_name
from .pipeline import get_parameter_display_label as get_parameter_display_label
from .serializers import load_polygons_vector as load_polygons_vector
from .serializers import save_polygons_vector as save_polygons_vector
from .serializers import save_result_bundle as save_result_bundle
from .ui.builders import build_display_tab as build_display_tab
from .ui.builders import build_editor_toolbar as build_editor_toolbar
from .ui.builders import build_extraction_tab as build_extraction_tab
from .ui.builders import build_files_tab as build_files_tab
from .ui.builders import build_help_tab as build_help_tab
from .ui.builders import build_path_panel as build_path_panel
from .ui.builders import build_paths_tab as build_paths_tab
from .ui.builders import build_pipeline_tab as build_pipeline_tab
from .ui.builders import build_tabs as build_tabs
from .ui.builders import build_ui as build_ui
from .ui.builders import build_visual_panel as build_visual_panel
from .ui.editor_icons import TOOLBAR_BUTTON_SIZE_PX as TOOLBAR_BUTTON_SIZE_PX
from .ui.editor_icons import TOOLBAR_ICON_CANVAS_SIZE_PX as TOOLBAR_ICON_CANVAS_SIZE_PX
from .ui.editor_icons import TOOLBAR_ICON_SIZE_PX as TOOLBAR_ICON_SIZE_PX
from .ui.editor_icons import create_editor_action_icon as create_editor_action_icon
from .ui.editor_icons import create_editor_tool_icon as create_editor_tool_icon
from .ui.frame_path_list_model import FramePathFilterProxyModel, FramePathListModel
from .ui.i18n_content import (
    EDITOR_ACTION_TOOLTIPS,
    EDITOR_TOOL_TOOLTIPS,
    EXTRACTION_HELP_TEXTS,
    GENERAL_CONTROL_TOOLTIPS,
    PIPELINE_CONTROL_TOOLTIPS,
    PIPELINE_OPERATION_GROUPS,
    PIPELINE_OPERATION_HELP_TEXTS,
    PIPELINE_PARAMETER_HELP_TEXTS,
    LocalizedTextMap,
    _localized_text,
)
from .ui.item_status_painting import FRAME_STATUS_ROLE as FRAME_STATUS_ROLE
from .ui.item_status_painting import paint_image_row_item as paint_image_row_item
from .ui.item_status_painting import paint_vector_row_item as paint_vector_row_item
from .ui.large_dataset import LARGE_FRAME_COUNT_THRESHOLD as LARGE_FRAME_COUNT_THRESHOLD
from .ui.retranslate import retranslate_ui as retranslate_ui
from .ui.styles import COMPACT_UI_STYLE as COMPACT_UI_STYLE
from .ui.via_presets import blurred_via_preset_payload as blurred_via_preset_payload
from .ui.via_presets import built_in_via_presets as built_in_via_presets
from .ui.via_presets import noisy_traces_via_preset_payload as noisy_traces_via_preset_payload
from .utils import is_image_path as is_image_path
from .utils import is_visible_image_path as is_visible_image_path
from .utils import load_image_color as load_image_color
from .utils import scan_image_files as scan_image_files
from .widget_parts import (
    DatasetCompositionPanelMixin,
    WidgetDebugMixin,
    WidgetExtractionControlsMixin,
    WidgetExtractionSettingsMixin,
    WidgetHelpMixin,
    WidgetNavigationMixin,
    WidgetPipelineActionsMixin,
    WidgetPipelineMixin,
    WidgetProcessingMixin,
    WidgetSettingsMixin,
    WidgetUiHelpersMixin,
)

__all__ = [
    "EDITOR_ACTION_TOOLTIPS",
    "EDITOR_TOOL_TOOLTIPS",
    "EXTRACTION_HELP_TEXTS",
    "GENERAL_CONTROL_TOOLTIPS",
    "PIPELINE_CONTROL_TOOLTIPS",
    "PIPELINE_OPERATION_GROUPS",
    "PIPELINE_OPERATION_HELP_TEXTS",
    "PIPELINE_PARAMETER_HELP_TEXTS",
    "LocalizedTextMap",
    "PolygonExtractionWidget",
    "_localized_text",
]


class PolygonExtractionWidget(
    WidgetSettingsMixin,
    WidgetHelpMixin,
    WidgetExtractionControlsMixin,
    WidgetUiHelpersMixin,
    WidgetPipelineMixin,
    WidgetDebugMixin,
    WidgetPipelineActionsMixin,
    WidgetNavigationMixin,
    WidgetExtractionSettingsMixin,
    WidgetProcessingMixin,
    DatasetCompositionPanelMixin,
    QWidget,
):
    _ui_theme: str
    show_frame_matrix_checkbox: QCheckBox
    show_neighbor_vectors_checkbox: QCheckBox
    image_list: QListView

    imageProcessed = pyqtSignal(str, list)
    batchProgress = pyqtSignal(int, int)
    batchFinished = pyqtSignal()
    polygonsEdited = pyqtSignal()
    logMessage = pyqtSignal(str)
    selectionStatusChanged = pyqtSignal(str)
    workSimulationActiveChanged = pyqtSignal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._apply_contour_application_icon()
        self.setObjectName("polygonExtractionWidget")
        self._ui_language = active_language()
        self._ui_theme = "dark"
        self._path_settings = PathSettingsController(WidgetPathSettingsStore())
        self._display_settings_store = WidgetDisplaySettingsStore()
        self._session_settings_store = WidgetSessionSettingsStore()
        self._image_list_mode = self._session_settings_store.load_image_list_mode()
        self._via_preset_settings_store = WidgetViaPresetSettingsStore()
        self._metal_preset_settings_store = WidgetMetalPresetSettingsStore()
        self._gamification_profile_service = GamificationProfileService(WidgetGamificationProfileStore())
        self._gamification_service = GamificationService(self._gamification_profile_service)
        self._workspace = WorkspaceSession()
        from .application.recognition_display import RecognitionResultCatalog

        self._produced_recognition = RecognitionResultCatalog()
        self._pipeline = PreprocessingPipeline()
        self._display_settings = DisplaySettings()
        self._contour_settings_profiles = default_contour_settings_profiles()
        self._active_extraction_profile = "conductors"
        self._ignore_extraction_profile_change = False
        self._ignore_pipeline_item_change = False
        self._suspend_fixed_via_updates = False
        self._restoring_display_settings = False
        self._fixed_via_rows: list[dict[str, QWidget]] = []
        self._parameter_widgets: dict[str, QWidget] = {}
        self._updating_views = False
        self._batch_progress_enabled = False
        self._antialias_running = False
        self._antialias_run_id = 0
        self._antialias_cancel: threading.Event | None = None
        self._antialias_thread_pool = QThreadPool(self)
        self._antialias_thread_pool.setMaxThreadCount(1)
        self._antialias_thread_pool.setExpiryTimeout(-1)
        self._antialias_signals = AntialiasCifSignals(self)
        self._antialias_signals.progress.connect(self._on_antialias_progress)
        self._antialias_signals.item_finished.connect(self._on_antialias_item_finished)
        self._antialias_signals.finished.connect(self._on_antialias_finished)
        self._fix_internal_contours_run_id = 0
        self._fix_internal_contours_cancel: threading.Event | None = None
        self._fix_internal_contours_running = False
        self._fix_internal_contours_thread_pool = QThreadPool(self)
        self._fix_internal_contours_thread_pool.setMaxThreadCount(1)
        self._fix_internal_contours_thread_pool.setExpiryTimeout(-1)
        from .adapters.qt.fix_internal_contours_cif import FixInternalContoursCifSignals

        self._fix_internal_contours_signals = FixInternalContoursCifSignals(self)
        self._fix_internal_contours_signals.progress.connect(self._on_fix_internal_contours_progress)
        self._fix_internal_contours_signals.item_finished.connect(self._on_fix_internal_contours_item_finished)
        self._fix_internal_contours_signals.finished.connect(self._on_fix_internal_contours_finished)
        self._progress_status_key = "idle_status"
        self._progress_status_kwargs: dict[str, object] = {}
        self._preview_thread_pool = QThreadPool(self)
        self._preview_thread_pool.setMaxThreadCount(1)
        self._preview_thread_pool.setExpiryTimeout(-1)
        self._preview_update_timer = QTimer(self)
        self._preview_update_timer.setSingleShot(True)
        self._preview_update_timer.setInterval(50)
        self._preview_update_timer.timeout.connect(self._start_pending_preview_processing)
        self._preview_request_serial = 0
        self._preview_running_request_id: int | None = None
        self._preview_pending_request: PreviewProcessingRequest | None = None
        self._preview_running_signature: tuple[str, str, str] | None = None
        self._preview_pending_signature: tuple[str, str, str] | None = None
        self._preview_pending_save_result = False
        self._preview_running_save_result = False
        self._preview_run_cancel: threading.Event | None = None
        self._preview_running_request_for_progress: PreviewProcessingRequest | None = None
        self._busy_progress_timer = QTimer(self)
        self._busy_progress_timer.setInterval(250)
        self._busy_progress_timer.timeout.connect(self._advance_busy_progress)
        self._busy_progress_value = 0
        self._busy_progress_stage = ""
        self._help_menu: QMenu | None = None
        self._color_pick_pipeline_row: int | None = None
        self._via_template_images: list[np.ndarray] = []
        self._via_template_min_scores: list[float] = []
        self._via_template_diameters: list[int] = []
        self._viewed_image_paths: set[str] = {
            str(Path(path)) for path in self._session_settings_store.load_viewed_image_paths()
        }
        self._restored_modified_image_paths: set[str] = {
            str(Path(path)) for path in self._session_settings_store.load_modified_image_paths()
        }
        self._user_via_presets: dict[str, dict[str, object]] = self._load_user_via_presets()
        self._user_metal_presets: dict[str, dict[str, object]] = self._load_user_metal_presets()
        self._extra_layers: list[dict[str, object]] = []
        self._next_extra_layer_id = 1
        self._base_frame_numbers: set[int] = set()
        self._base_frame_number_by_path: dict[str, int] = {}
        self._prepared_image_thread_pool = QThreadPool(self)
        self._prepared_image_thread_pool.setMaxThreadCount(1)
        self._prepared_image_thread_pool.setExpiryTimeout(-1)
        self._prepared_image_request_serial = 0
        self._prepared_image_running_request_id: int | None = None
        self._prepared_image_pending_request: PreparedImageRequest | None = None
        self._prepared_image_running_signature: tuple[str, str] | None = None
        self._prepared_image_pending_signature: tuple[str, str] | None = None
        self._prepared_image_run_cancel: threading.Event | None = None
        self._auto_tune_thread_pool = QThreadPool(self)
        self._auto_tune_thread_pool.setMaxThreadCount(1)
        self._auto_tune_thread_pool.setExpiryTimeout(-1)
        self._auto_tune_request_serial = 0
        self._auto_tune_running_request_id: int | None = None
        self._neighbor_image_cache: OrderedDict[str, object] = OrderedDict()
        self._neighbor_image_cache_limit = 96
        self._scene_source_image_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._scene_source_image_cache_bytes = 0
        self._scene_source_image_cache_max_bytes = 512 * 1024 * 1024
        self._scene_source_image_cache_lock = threading.RLock()
        self._neighbor_image_dimensions: dict[str, tuple[int, int]] = {}
        self._neighbor_vector_cache: dict[str, tuple[list[PolygonData], tuple[int, int] | None]] = {}
        # Managed jobs replace these with a server stream + streamed flag.
        self._source_cif_loader = None
        self._cif_sources_are_streamed = False
        self._neighbor_thread_pool = QThreadPool(self)
        self._neighbor_thread_pool.setMaxThreadCount(2)
        self._neighbor_thread_pool.setExpiryTimeout(30000)
        self._neighbor_sync_image_path: str | None = None
        self._neighbor_frame_specs: list[tuple[int, int, str]] = []
        self._neighbor_queued_paths: set[str] = set()
        self._neighbor_sync_timer = QTimer(self)
        self._neighbor_sync_timer.setSingleShot(True)
        self._neighbor_sync_timer.timeout.connect(self._sync_neighbor_frames)
        self._neighbor_apply_timer = QTimer(self)
        self._neighbor_apply_timer.setSingleShot(True)
        self._neighbor_apply_timer.timeout.connect(self._apply_cached_neighbor_frames)
        self._thumbnail_thread_pool = QThreadPool(self)
        self._thumbnail_thread_pool.setMaxThreadCount(3)
        self._thumbnail_thread_pool.setExpiryTimeout(30000)
        self._frame_load_thread_pool = QThreadPool(self)
        self._frame_load_thread_pool.setMaxThreadCount(2)
        self._frame_load_thread_pool.setExpiryTimeout(30000)
        self._prefetch_thread_pool = QThreadPool(self)
        self._prefetch_thread_pool.setMaxThreadCount(1)
        self._prefetch_thread_pool.setExpiryTimeout(30000)
        self._prefetch_request_serial = 0
        self._prefetch_generation = 0
        self._prefetch_queued_paths: set[str] = set()
        self._prefetch_neighborhood_set: frozenset[str] = frozenset()
        self._prefetch_timer = QTimer(self)
        self._prefetch_timer.setSingleShot(True)
        self._prefetch_timer.timeout.connect(self._prefetch_frame_neighborhood)
        self._frame_load_request_serial = 0
        self._frame_load_running_path: str | None = None
        self._frame_load_pending: tuple[str, bool, bool] | None = None
        self._preserve_editor_view_position_path: str | None = None
        self._desired_image_path: str | None = None
        # Путь кадра follow-переключения для которого идёт атомарный коммит визуала; выставляется
        # в активации следования (preserve_view) до load_image и читается в _finish_frame_load_ui.
        self._follow_commit_in_flight: str | None = None
        # Путь кадра follow-переключения, у которого подмена main асинхронна и финализация
        # (in-place ре-анкер поля + якорь вьюпорта) отложена на display-ready main
        # (_flush_pending_editor_frame_apply). Ставится в _apply_follow_commit_visual, снимается
        # там же при финализации или любым не-follow load.
        self._follow_pending_finalize: str | None = None
        self._image_selection_request_serial = 0
        self._deferred_image_load_timers: list[QTimer] = []
        self._defer_vector_load_until_cif_index = False
        self._pending_thumbnail_rebuild_after_vectors = False
        self._thumbnail_flush_retry_count = 0
        self._editor_display_thread_pool = QThreadPool(self)
        self._editor_display_thread_pool.setMaxThreadCount(1)
        self._editor_display_request_serial = 0
        self._editor_pixmap_cache: dict[tuple[str, str, str], QPixmap] = {}
        self._editor_polygons_signature: tuple[str, int, int] | None = None
        self._pending_editor_frame_apply: tuple[str, list, bool] | None = None
        self._editor_frame_pending_pixmap = None
        self._frame_switch_profile = None
        self._frame_switch_profile_generation = 0
        self._prefetch_deferred_for_profile = False
        self._pending_geometry_validation_path: str | None = None
        self._thumbnail_path_to_row: dict[str, int] = {}
        self._pending_frame_chrome_path: str | None = None
        self._thumbnail_generation = 0
        self._thumbnail_grid_build_generation = 0
        self._thumbnail_icon_size = QSize(64, 48)
        self._thumbnail_placeholder_icon = QIcon()
        self._thumbnail_loaded_generation: dict[str, int] = {}
        self._thumbnail_loaded_sizes: dict[str, tuple[int, int]] = {}
        self._thumbnail_queued_paths: set[str] = set()
        self._thumbnail_queued_sizes: dict[str, tuple[int, int]] = {}
        self._thumbnail_rebuild_in_progress = False
        self._thumbnail_selected_path: str | None = None
        self._thumbnail_build_chunk_size = 50
        self._thumbnail_build_interval_ms = 25
        self._thumbnail_pending_apply: dict[str, object] = {}
        self._thumbnail_icon_cache: dict[object, QIcon] = {}
        self._thumbnail_icon_cache_limit = 2048
        self._thumbnail_disk_cache_dir = Path(tempfile.gettempdir()) / "contour-frame-thumbnails"
        self._thumbnail_disk_cache_key: str | None = None
        self._thumbnail_disk_cache_dir.mkdir(parents=True, exist_ok=True)
        self._thumbnail_apply_timer = QTimer(self)
        self._thumbnail_apply_timer.setSingleShot(True)
        self._thumbnail_apply_timer.timeout.connect(self._flush_thumbnail_icon_batch)
        self._thumbnail_visible_load_timer = QTimer(self)
        self._thumbnail_visible_load_timer.setSingleShot(True)
        self._thumbnail_visible_load_timer.timeout.connect(self._schedule_visible_thumbnail_loads)
        self._thumbnail_scroll_settle_timer = QTimer(self)
        self._thumbnail_scroll_settle_timer.setSingleShot(True)
        self._thumbnail_scroll_settle_timer.timeout.connect(self._on_thumbnail_scroll_settled)
        self._thumbnail_radial_paths: list[str] = []
        self._thumbnail_radial_cursor = 0
        self._thumbnail_radial_center_path: str | None = None
        self._pyramid_frame_store = None
        self._thumbnail_radial_pump_timer = QTimer(self)
        self._thumbnail_radial_pump_timer.setSingleShot(True)
        self._thumbnail_radial_pump_timer.timeout.connect(self._pump_thumbnail_radial_loads)
        self._persisted_highlight_paths: set[str] = {
            str(Path(path)) for path in self._session_settings_store.load_persisted_image_paths()
        }
        self._last_vector_persist_error: str | None = None
        self._cif_load_failure_stems: set[str] = set()
        self._closing = False
        self._loading_image_path: str | None = None
        self._pending_restore_current_image_path = self._session_settings_store.load_current_image_path()
        self._pending_restore_vector_paths: list[str] = []
        self._directory_scan_append_mode = False
        self._directory_scanner = DirectoryScanController(self)
        self._directory_scanner.started.connect(self._on_input_directory_scan_started)
        self._directory_scanner.idle.connect(self._on_input_directory_scan_idle)
        self._directory_scanner.finished.connect(self._on_input_directory_scan_finished)
        self._directory_scanner.failed.connect(self._on_input_directory_scan_failed)
        self._vector_indexer = VectorIndexController(self)
        self._vector_indexer.started.connect(self._on_cif_directory_index_started)
        self._vector_indexer.idle.connect(self._on_cif_directory_index_idle)
        self._vector_indexer.finished.connect(self._on_cif_directory_index_finished)
        self._vector_indexer.failed.connect(self._on_cif_directory_index_failed)
        self._vectors_list_ignore_navigate_until: float = 0.0
        self._image_list_build_generation = 0
        self._image_list_build_chunk_size = 250
        self._image_list_rebuild_in_progress = False
        self._pending_image_list_post_build: dict[str, object] | None = None
        self._asset_list_build_generation = 0
        self._pending_cif_directory_state: object | None = None
        self._pending_cif_directory_path_after_images: str | None = None
        self._indexed_cif_directory: str | None = None
        self._asset_filter_match_only = False
        self._image_path_to_index: dict[str, int] = {}
        self._image_paths_ordered: list[str] | None = None
        self._image_path_stem_lower: dict[str, str] = {}
        self._image_path_by_stem_lower: dict[str, str] = {}
        self._work_simulation_interval_ms = 200
        self._work_simulation_timer = QTimer(self)
        self._work_simulation_timer.setSingleShot(False)
        self._work_simulation_timer.timeout.connect(self._advance_work_simulation)
        self._work_simulation_running = False
        self._work_simulation_paths: list[str] = []
        self._work_simulation_path_index = -1
        self._work_simulation_target_polygons: list[PolygonData] = []
        self._work_simulation_visible_points = 0
        self._work_simulation_total_points = 0
        self._work_simulation_original_dirty: bool | None = None
        self._work_simulation_original_reference_polygons: list[PolygonData] = []
        self._show_source_while_filter_hotkey_held = False

        self._batch_processor = BatchProcessor(self)
        self._batch_processor.set_ui_language(self._ui_language)
        self._batch_processor.resultReady.connect(self._on_batch_result)
        self._batch_processor.progressChanged.connect(self._on_batch_progress)
        self._batch_processor.finished.connect(self._on_batch_finished)
        self._batch_processor.errorOccurred.connect(self._on_batch_error)
        self._batch_processor.logMessage.connect(self._append_log)
        self._batch_controller = BatchController(self._batch_processor)

        self._build_ui()
        self._image_list_model = FramePathListModel(self)
        self._image_list_proxy = FramePathFilterProxyModel(self)
        self._image_list_proxy.setSourceModel(self._image_list_model)
        self.image_list.setModel(self._image_list_proxy)
        image_list_selection = self.image_list.selectionModel()
        if image_list_selection is not None:
            image_list_selection.currentChanged.connect(self._on_image_list_current_changed)
        self.image_list.clicked.connect(self._on_image_list_clicked)
        self._apply_compact_ui_style()
        self._disable_spinbox_wheel_changes()
        self._restore_persisted_paths()
        self._restore_persisted_display_settings()
        self._populate_pipeline_operations()
        self._populate_pipeline_list()
        self._apply_display_settings()
        self._set_extraction_settings(self._contour_settings_profiles[self._active_extraction_profile])
        self._set_default_extraction_disabled()
        self.set_ui_language(self._ui_language)
        self._update_extra_layers_enabled_state()

    def closeEvent(self, event: QCloseEvent | None) -> None:
        if event is None:
            return
        self._closing = True
        self._preview_update_timer.stop()
        self._preview_pending_request = None
        self._prepared_image_pending_request = None
        for cancel_name in (
            "_preview_run_cancel", "_prepared_image_run_cancel",
            "_antialias_cancel", "_fix_internal_contours_cancel",
        ):
            cancel = getattr(self, cancel_name, None)
            if cancel is not None:
                cancel.set()
        try:
            self._batch_processor.stop()
        except Exception:
            # A failed stop request must not abort closing halfway: the window
            # would hide while the process stays alive behind an error dialog.
            import logging

            logging.getLogger(__name__).exception("Batch stop failed while closing Contour")
        frame_switch_profile = getattr(self, "_frame_switch_profile", None)
        if frame_switch_profile is not None:
            frame_switch_profile.disable_main_profiler()
            self._frame_switch_profile = None
        if getattr(self, "_image_recognition_profile", None) is not None:
            self._finish_image_recognition_profile("closed")
        for timer in list(getattr(self, "_deferred_image_load_timers", [])):
            try:
                timer.stop()
            except RuntimeError:
                pass
        self._deferred_image_load_timers = []
        for timer in list(getattr(self, "_deferred_thumbnail_load_timers", [])):
            try:
                timer.stop()
            except RuntimeError:
                pass
        self._deferred_thumbnail_load_timers = []
        self._frame_load_request_serial = int(getattr(self, "_frame_load_request_serial", 0)) + 1
        self._prefetch_generation = int(getattr(self, "_prefetch_generation", 0)) + 1
        self._prefetch_queued_paths = set()
        prefetch_timer = getattr(self, "_prefetch_timer", None)
        if prefetch_timer is not None:
            prefetch_timer.stop()
        self._frame_load_pending = None
        self._frame_load_running_path = None
        self._loading_image_path = None
        self._desired_image_path = None
        if hasattr(self, "_cancel_thumbnail_loading"):
            self._cancel_thumbnail_loading()
        if hasattr(self, "thumbnail_grid") and hasattr(self.thumbnail_grid, "shutdownPyramidLoading"):
            self.thumbnail_grid.shutdownPyramidLoading()
        if hasattr(self, "_cancel_antialias_job"):
            self._cancel_antialias_job()
        # Workers retain Qt signal objects and image buffers owned by this
        # widget. Keep their owners alive until every pool has finished,
        # including preview, preparation, indexing and editor pyramid pools.
        if not _background_pools_are_idle(self):
            event.ignore()
            QTimer.singleShot(50, self.close)
            return
        with self._scene_source_image_cache_lock:
            self._scene_source_image_cache.clear()
            self._scene_source_image_cache_bytes = 0
        self._persist_session_state()
        if hasattr(self, "_remove_wheel_value_app_filter"):
            self._remove_wheel_value_app_filter()
        super().closeEvent(event)


def _background_pools_are_idle(owner: QObject) -> bool:
    pools = owner.findChildren(QThreadPool)
    for pool in pools:
        pool.clear()
    return all(pool.waitForDone(0) for pool in pools)
