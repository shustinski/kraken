"""Details dialog for the extended validation gradient widget."""

from __future__ import annotations

import logging
import numpy as np
from pathlib import Path
from PyQt6.QtCore import QPoint, QPointF, QRectF, Qt, QThread, QTimer, QSignalBlocker, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QImage, QKeySequence, QPainter, QPen, QPixmap, QPolygonF, QShortcut, QTransform
from PyQt6.QtWidgets import (
    QToolButton,
    QAbstractItemView,
    QToolTip,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QGraphicsScene,
    QGraphicsPixmapItem,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..core.score_scale import format_metric_value, metric_badge_style
from ..core.analysis_modes import CONFIDENCE_COMPARISON_MODE, metric_level_key
from .smooth_zoom import SmoothZoom, wheel_zoom_factor
from ..core.attention_issues import (
    AttentionIssue,
    DEFAULT_ATTENTION_COMPUTE_MODE,
    attention_issues_from_payload,
    normalize_attention_compute_mode,
)
from ..core.backend_constants import (
    BCE_SCORE_CAP,
    MODEL_CONFIDENCE_UNCERTAIN_DELTA,
    POINT_SUPPORT_THRESHOLD,
    POLYGON_SUPPORT_THRESHOLD,
)
from ..core.domain import BuildResult, ComparisonMode, FrameRecord
from ..core.grid_anomaly import CONTOUR_AREA_FEATURE, GridFrameAnalysisResult
from ..core.heuristic_check import CONTAMINATION_REASONS, GEOMETRY_REASONS, GROSS_REASONS, TOPOLOGY_REASONS
from ..core.performance import PerformanceConfig
from ..core.confidence_analysis import (
    _confidence_display_map_from_probability,
    _confidence_map_from_probability,
    _frame_uncertainty_components_from_probability,
    _support_weights_from_probability,
)
from ..core.image_io import load_grayscale_image, resize_grayscale_image
from ..core.mask_metrics import _point_map_from_view, compute_comparison
from ..core.mask_primitives import _boundary_mask, _distance_transform
from ..core.confidence_maps import (
    DEFAULT_CONFIDENCE_BAD_AREA_THRESHOLD,
    build_algorithmic_uncertainty,
    build_model_uncertainty,
    combine_uncertainty_maps,
    confidence_bad_area_intensity,
)
from ..core.workers import AttentionIssuesWorker, DetailConfidenceWorker, DetailFindingsWorker, DetailPayloadWorker
from .finding_marks import (
    add_finding_items,
    add_label_stack,
    color_of,
    finding_heat,
    kind_icon,
    kind_sort_key,
    label_places,
    label_stack_size,
    merge_findings,
    place_labels,
    scene_rect,
)
from ..ui.debris_min_area_control import DebrisMinAreaControl
from ..ui.dirt_overlay import DirtOverlay
from ..ui.i18n import Translator
from ..ui.ui_constants import (
    GRID_INSPECTION_DEFAULT_ERROR_TYPES,
    GRID_INSPECTION_DAMAGE_METRIC_KEY,
    GRID_ERROR_TYPE_HINTS,
    GRID_INSPECTION_ERROR_TYPE_OPTIONS,
    SETTINGS_ATTENTION_COMPUTE_MODE_KEY,
    attention_issue_type_color,
    attention_issue_type_icon,
    grid_inspection_error_type_color,
    sparse_frame_width,
    grid_inspection_error_type_icon,
)

DETAIL_PIXEL_VIEW_THRESHOLD = 32.0
# Layers of the heuristic check: every finding, then by group.
# Layers of the findings of the validation checks (core/findings.py): the marks, their heat, and the
# maps of the photo check behind them.
FINDINGS_MARKS_KIND = "findings"
FINDINGS_HEAT_KIND = "findings_heat"
PHOTO_MAP_KINDS = ("photo_quality", "photo_conflict", "photo_metal")
FINDINGS_RESULT_KINDS = (FINDINGS_MARKS_KIND, FINDINGS_HEAT_KIND, *PHOTO_MAP_KINDS)

HEURISTIC_RESULT_KINDS = (
    "heuristic_all",
    "heuristic_gross",
    "heuristic_topology",
    "heuristic_contamination",
    "heuristic_geometry",
)
_HEURISTIC_KIND_CODES = {
    "heuristic_all": GROSS_REASONS + TOPOLOGY_REASONS + CONTAMINATION_REASONS + GEOMETRY_REASONS,
    "heuristic_gross": GROSS_REASONS,
    "heuristic_topology": TOPOLOGY_REASONS,
    "heuristic_contamination": CONTAMINATION_REASONS,
    "heuristic_geometry": GEOMETRY_REASONS,
}
# A debris mark of a few pixels is hard to hit; the hover finds it within this many screen pixels.
DEBRIS_HOVER_SLACK_SCREEN_PX = 4.0
_LOGGER = logging.getLogger(__name__)


def _cell_outline_polygon(cell, scale_x: float = 1.0, scale_y: float = 1.0) -> QPolygonF | None:
    outline = tuple(getattr(cell, "outline", ()) or ())
    if len(outline) < 3:
        return None
    polygon = QPolygonF()
    for point in outline:
        polygon.append(QPointF(float(point[0]) * scale_x, float(point[1]) * scale_y))
    return polygon


# From this zoom on the frame shows its pixels as squares instead of blurring them.
CRISP_PIXELS_SCALE = 2.0


class _OverlayGraphicsView(QGraphicsView):
    """Provide zoom, middle-button preview toggling, and panning for the overlay preview."""

    middlePressed = pyqtSignal()
    middleReleased = pyqtSignal()
    leftClicked = pyqtSignal(QPointF, object)
    # Right click: scene position and global screen position (for a menu).
    contextRequested = pyqtSignal(QPointF, QPoint)
    viewTransformChanged = pyqtSignal()
    # Mouse over the frame with no button held: scene position and global screen position.
    hoverMoved = pyqtSignal(QPointF, QPoint)
    hoverLeft = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor(92, 96, 102))
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.SmartViewportUpdate)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.setMinimumSize(320, 320)
        self._middle_pan_active = False
        self._middle_pan_last_pos: QPointF | None = None
        self.viewport().setMouseTracking(True)
        self._smooth_zoom = SmoothZoom(self, min_scale=0.05, max_scale=60.0)
        self._smooth_zoom.stepped.connect(self.viewTransformChanged.emit)

    def wheelEvent(self, event) -> None:
        self._smooth_zoom.zoom_by(wheel_zoom_factor(event, 1.15), event.position())
        event.accept()

    def paintEvent(self, event) -> None:
        self._sync_pixmap_quality()
        super().paintEvent(event)

    def _sync_pixmap_quality(self) -> None:
        """Smooth frames; from 2x, crisp pixels (Qt draws smooth faster, so no «fast while moving»)."""

        crisp = abs(float(self.transform().m11())) >= CRISP_PIXELS_SCALE
        mode = Qt.TransformationMode.FastTransformation if crisp else Qt.TransformationMode.SmoothTransformation
        scene = self.scene()
        if scene is None:
            return
        for item in scene.items():
            if isinstance(item, QGraphicsPixmapItem) and item.transformationMode() != mode:
                item.setTransformationMode(mode)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._middle_pan_active = True
            self._middle_pan_last_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.middlePressed.emit()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self.leftClicked.emit(self.mapToScene(event.position().toPoint()), event.modifiers())
        super().mousePressEvent(event)

    def contextMenuEvent(self, event) -> None:  # noqa: N802 - Qt name
        self.contextRequested.emit(self.mapToScene(event.pos()), event.globalPos())
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if (
            self._middle_pan_active
            and (event.buttons() & Qt.MouseButton.MiddleButton)
            and self._middle_pan_last_pos is not None
        ):
            delta = event.position() - self._middle_pan_last_pos
            self._middle_pan_last_pos = event.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(delta.y()))
            self.viewTransformChanged.emit()
            event.accept()
            return
        if event.buttons() == Qt.MouseButton.NoButton:
            point = event.position().toPoint()
            self.hoverMoved.emit(self.mapToScene(point), event.globalPosition().toPoint())
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self.hoverLeft.emit()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._middle_pan_active = False
            self._middle_pan_last_pos = None
            self.unsetCursor()
            self.middleReleased.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def fit_to_scene(self) -> None:
        self._smooth_zoom.stop()
        scene = self.scene()
        if scene is None:
            return
        fit_rect = scene.itemsBoundingRect()
        if fit_rect.isNull():
            fit_rect = scene.sceneRect()
        if fit_rect.isNull() or self.viewport().width() <= 4 or self.viewport().height() <= 4:
            return
        fit_rect = fit_rect.adjusted(-2.0, -2.0, 2.0, 2.0)
        self.fitInView(fit_rect, Qt.AspectRatioMode.KeepAspectRatio)
        self.centerOn(fit_rect.center())

    def reset_view(self) -> None:
        self.resetTransform()
        self.fit_to_scene()
        self.viewTransformChanged.emit()


class _ExpandableDetailScoreCard(QWidget):
    """Show the current frame score with click-to-expand details."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.title_label = QLabel(title, self)
        self.title_label.setWordWrap(True)
        self.value_button = QPushButton("-", self)
        self.value_button.setCheckable(True)
        self.value_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.value_button.setMinimumHeight(40)
        self.value_button.setStyleSheet(
            "padding: 8px 12px; border-radius: 10px; "
            "background-color: #2f3844; color: #edf3fb; font-weight: 700; "
            "border: none; text-align: center;"
        )
        self.details_label = QLabel("", self)
        self.details_label.setWordWrap(True)
        self.details_label.setStyleSheet(
            "padding: 6px 8px; color: #c9d3df; background-color: #11161d; border-radius: 8px;"
        )
        self.details_label.hide()
        self.value_button.toggled.connect(self._on_toggled)
        layout.addWidget(self.title_label)
        layout.addWidget(self.value_button)
        layout.addWidget(self.details_label)

    def _on_toggled(self, checked: bool) -> None:
        self.details_label.setVisible(bool(checked) and bool(self.details_label.text().strip()))

    def set_payload(self, title: str, value_text: str, value_style: str, details: str, tooltip: str = "") -> None:
        self.title_label.setText(str(title))
        self.value_button.setText(str(value_text))
        self.value_button.setStyleSheet(str(value_style) + "; border: none; text-align: center;")
        self.details_label.setText(str(details))
        self.details_label.setVisible(bool(self.value_button.isChecked()) and bool(str(details).strip()))
        self.setToolTip(str(tooltip or ""))
        self.title_label.setToolTip(str(tooltip or ""))
        self.value_button.setToolTip(str(tooltip or ""))
        self.details_label.setToolTip(str(tooltip or ""))


_ORPHAN_THREADS: set[tuple[QThread, object]] = set()


def _release_orphan(worker: object, thread: QThread) -> None:
    _ORPHAN_THREADS.discard((thread, worker))
    if worker is not None:
        worker.deleteLater()
    thread.deleteLater()


def _detach_running_thread(worker: object, thread: QThread | None) -> None:
    """Cancel callbacks into a closing window and let a running thread finish alone."""

    if worker is not None:
        request_cancel = getattr(worker, "request_cancel", None)
        if callable(request_cancel):
            request_cancel()
        block = getattr(worker, "blockSignals", None)
        if callable(block):
            block(True)
    if thread is None:
        if worker is not None and hasattr(worker, "deleteLater"):
            worker.deleteLater()
        return
    try:
        thread.finished.disconnect()
    except TypeError:
        pass
    if thread.isRunning():
        _ORPHAN_THREADS.add((thread, worker))
        thread.finished.connect(lambda w=worker, t=thread: _release_orphan(w, t))
        thread.quit()
        return
    if worker is not None and hasattr(worker, "deleteLater"):
        worker.deleteLater()
    thread.deleteLater()


class ExtendFrameDetailsDialog(QDialog):
    """Show standard frame comparisons for two selected models."""

    @staticmethod
    def _normalize_grid_error_types(value: object) -> tuple[str, ...]:
        allowed = tuple(str(error_type) for _label_key, error_type in GRID_INSPECTION_ERROR_TYPE_OPTIONS)
        if value is None:
            return tuple(GRID_INSPECTION_DEFAULT_ERROR_TYPES)
        if isinstance(value, str):
            raw_values = (value,)
        else:
            try:
                raw_values = tuple(value)  # type: ignore[arg-type]
            except Exception:
                return tuple(GRID_INSPECTION_DEFAULT_ERROR_TYPES)
        raw_set = {str(item) for item in raw_values}
        selected = tuple(error_type for error_type in allowed if error_type in raw_set)
        if selected and "conductor_zone" not in selected:
            selected = (*selected, "conductor_zone")
        if selected and "network_only" not in selected:
            # Stored settings do not name it: it is no type of the cell analysis.
            selected = (*selected, "network_only")
        return selected

    def __init__(
        self,
        record: FrameRecord,
        build_result: BuildResult,
        preferred_metric_key: str | None = None,
        *,
        session_view_state: dict[str, object] | None = None,
        on_view_state_changed=None,
        export_folder: Path | str | None = None,
        allowed_result_kinds: tuple[str, ...] | None = None,
        grid_inspection_result: GridFrameAnalysisResult | None = None,
        grid_inspection_source_path: Path | str | None = None,
        performance_config: PerformanceConfig | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setModal(False)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._record = record
        self._build_result = build_result
        self._performance_config = performance_config
        self._translator = Translator()
        self._t = self._translator.tr
        self._payload: dict[str, object] = {}
        self._overlay_cache: dict[tuple[object, ...], QPixmap] = {}
        self._derived_cache: dict[tuple[object, ...], object] = {}
        self._comparison_score: float | None = None
        self._preferred_metric_key = str(
            preferred_metric_key or build_result.selected_metric_key or "overall_frame_score"
        )
        self._preferred_model_id = str((session_view_state or {}).get("preferred_model_id") or "") or None
        self._pending_initial_fit = True
        self._detail_thread: QThread | None = None
        self._detail_worker: DetailPayloadWorker | None = None
        self._retired_detail_workers: list[tuple[DetailPayloadWorker, QThread]] = []
        self._confidence_thread: QThread | None = None
        self._confidence_worker: DetailConfidenceWorker | None = None
        self._retired_confidence_workers: list[tuple[DetailConfidenceWorker, QThread]] = []
        self._attention_thread: QThread | None = None
        self._attention_worker = None
        self._retired_attention_workers: list[tuple[object, QThread]] = []
        self._attention_request_generation = 0
        self._loading_attention_model_id: str | None = None
        self._loading_confidence_model_id: str | None = None
        self._detail_request_generation = 0
        self._confidence_request_generation = 0
        self._attention_issue_list_ids: tuple[str, ...] | None = None
        self._findings_thread: QThread | None = None
        self._findings_worker = None
        self._retired_findings_workers: list[tuple[object, QThread]] = []
        self._findings_payload: dict[str, object] | None = None
        self._findings_loading = False
        self._finding_items: list = []
        self._finding_solo_kind: str | None = None
        self._finding_index = -1
        self._finding_hot = None
        self._finding_list_keys: tuple | None = None
        self._payload_loading = False
        self._legacy_base_hold_active = False
        self._hold_preview_mode: str | None = None
        self._hold_preview_pixmap = QPixmap()
        self._session_view_state = session_view_state if session_view_state is not None else {}
        self._on_view_state_changed = on_view_state_changed
        self._export_folder = None if export_folder is None else Path(export_folder)
        self._allowed_result_kinds = tuple(str(kind) for kind in (allowed_result_kinds or ()) if str(kind))
        self._grid_inspection_result = grid_inspection_result
        self._grid_inspection_source_path = str(grid_inspection_source_path or "")
        self._grid_detail_enabled_error_types = self._normalize_grid_error_types(
            (self._session_view_state.get("grid_damage_config") or {}).get("enabled_error_types")
            if isinstance(self._session_view_state.get("grid_damage_config"), dict)
            else None
        )
        self._restored_result_kind: str | None = None
        self._sticky_result_kind: str | None = None
        self._pending_grid_defect_focus: dict[str, object] | None = None
        self._grid_examples: list[dict[str, object]] = []
        self._grid_example_candidates: tuple = ()
        self._grid_example_mode = False
        self._grid_mark_items: list = []
        self._selection_overlay_items: list = []
        self.frame_id_value = QLabel("-", self)
        self.frame_id_value.hide()
        self.resize(1560, 1000)
        self.setWindowTitle(self._t("details.window_title", name=record.display_name))
        self._build_ui()
        scene = self.overlay_view.scene()
        assert scene is not None
        self.original_item = scene.addPixmap(QPixmap())
        self.first_source_item = scene.addPixmap(QPixmap())
        self.second_source_item = scene.addPixmap(QPixmap())
        # Mask of the second network of a ones/zeros pair, above the first one.
        self.partner_item = scene.addPixmap(QPixmap())
        self.partner_item.setVisible(False)
        self.result_item = scene.addPixmap(QPixmap())
        self.hold_preview_item = scene.addPixmap(QPixmap())
        # Legacy lite aliases retained for backward compatibility.
        self.base_item = self.original_item
        self.first_item = self.first_source_item
        self.second_item = self.second_source_item
        self.base_visible = self.original_visible
        self.first_visible = self.first_source_visible
        self.second_visible = self.second_source_visible
        self.first_color = QComboBox(self)
        self.second_color = QComboBox(self)
        self.first_color.hide()
        self.second_color.hide()
        self.original_item.setZValue(0.0)
        self.first_source_item.setZValue(1.0)
        self.second_source_item.setZValue(2.0)
        self.result_item.setZValue(3.0)
        self.hold_preview_item.setZValue(4.0)
        for pixmap_item in (
            self.original_item,
            self.first_source_item,
            self.second_source_item,
            self.result_item,
            self.hold_preview_item,
        ):
            pixmap_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        # Dirty regions of the frame (cell check), above the cell marks; the presenter hands the result.
        self.dirt_overlay = DirtOverlay(scene, self._t, self)
        dirt_form = self.grid_normal_visible.parentWidget().layout() if self.grid_normal_visible.parentWidget() else None
        if isinstance(dirt_form, QFormLayout):
            dirt_form.addRow(self.dirt_overlay.widget)
        grid_now = self._selected_result_kind() == "grid_cell_defects"
        self.dirt_overlay.widget.setVisible(grid_now)
        self.dirt_overlay.set_active(grid_now)
        self._connect_signals()
        self._create_navigation_shortcuts()
        self._restore_view_settings()
        self._populate_model_combos()
        self._load_current_payload(reset_view=True, preserve_selection=False)
        self._legacy_update_frame_id_value()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root.addWidget(splitter)

        viewer_widget = QWidget(splitter)
        viewer_layout = QVBoxLayout(viewer_widget)
        viewer_layout.setContentsMargins(0, 0, 0, 0)
        viewer_toolbar = QHBoxLayout()
        viewer_toolbar.setContentsMargins(0, 0, 0, 0)
        self.zoom_hint_label = QLabel(self._t("details.zoom_hint"), viewer_widget)
        self.zoom_hint_label.setWordWrap(True)
        self.zoom_hint_label.setMinimumWidth(0)
        self.zoom_hint_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.zoom_hint_label.hide()
        self.confidence_loading_label = QLabel("Loading confidence...", viewer_widget)
        self.confidence_loading_label.setVisible(False)
        self.confidence_loading_bar = QProgressBar(viewer_widget)
        self.confidence_loading_bar.setRange(0, 0)
        self.confidence_loading_bar.setFixedWidth(180)
        self.confidence_loading_bar.setTextVisible(False)
        self.confidence_loading_bar.setVisible(False)
        viewer_toolbar.addWidget(self.zoom_hint_label, stretch=1)
        viewer_toolbar.addWidget(self.confidence_loading_label)
        viewer_toolbar.addWidget(self.confidence_loading_bar)
        viewer_layout.addLayout(viewer_toolbar)
        # Defects of the frame by type (a click singles a type out) and the way through them.
        self.grid_legend_bar = QWidget(viewer_widget)
        self._grid_legend_layout = QHBoxLayout(self.grid_legend_bar)
        self._grid_legend_layout.setContentsMargins(0, 2, 0, 2)
        self._grid_legend_layout.setSpacing(4)
        self._grid_legend_buttons: dict[str, QToolButton] = {}
        self._grid_legend_layout.addStretch(1)
        self.grid_prev_defect_button = QToolButton(self.grid_legend_bar)
        self.grid_prev_defect_button.setText("◀")
        self.grid_prev_defect_button.clicked.connect(lambda: self._step_grid_defect(-1))
        self.grid_defect_position_label = QLabel(self.grid_legend_bar)
        self.grid_next_defect_button = QToolButton(self.grid_legend_bar)
        self.grid_next_defect_button.setText("▶")
        self.grid_next_defect_button.clicked.connect(lambda: self._step_grid_defect(+1))
        for widget in (self.grid_prev_defect_button, self.grid_defect_position_label, self.grid_next_defect_button):
            self._grid_legend_layout.addWidget(widget)
        self.grid_legend_bar.setVisible(False)
        viewer_layout.addWidget(self.grid_legend_bar)
        self._grid_solo_type: str | None = None
        self._grid_hot_cell = None
        self._grid_marked_cells: list = []
        self._grid_defect_index = -1
        self._grid_type_counts: dict[str, int] = {}
        self.findings_legend_bar = QWidget(viewer_widget)
        self._findings_legend_layout = QHBoxLayout(self.findings_legend_bar)
        self._findings_legend_layout.setContentsMargins(0, 2, 0, 2)
        self._findings_legend_layout.setSpacing(4)
        self.findings_model_combo = QComboBox(self.findings_legend_bar)
        self.findings_model_combo.setToolTip(self._t("details.findings_model_hint"))
        self.findings_model_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.findings_model_combo.setMinimumContentsLength(12)
        self.findings_model_combo.currentIndexChanged.connect(self._on_findings_filter_changed)
        self._findings_legend_layout.addWidget(self.findings_model_combo)
        self._findings_legend_buttons: dict[str, QToolButton] = {}
        self._findings_chip_anchor = QLabel("", self.findings_legend_bar)
        self._findings_legend_layout.addWidget(self._findings_chip_anchor)
        self._findings_legend_layout.addStretch(1)
        self.findings_labels_check = QCheckBox(self._t("details.findings_labels"), self.findings_legend_bar)
        self.findings_labels_check.setChecked(True)
        self.findings_labels_check.toggled.connect(lambda _checked: self._rebuild_finding_items())
        self._findings_legend_layout.addWidget(self.findings_labels_check)
        self.findings_prev_button = QToolButton(self.findings_legend_bar)
        self.findings_prev_button.setText("◀")
        self.findings_prev_button.clicked.connect(lambda: self._step_finding(-1))
        self.findings_position_label = QLabel(self.findings_legend_bar)
        self.findings_next_button = QToolButton(self.findings_legend_bar)
        self.findings_next_button.setText("▶")
        self.findings_next_button.clicked.connect(lambda: self._step_finding(+1))
        for widget in (self.findings_prev_button, self.findings_position_label, self.findings_next_button):
            self._findings_legend_layout.addWidget(widget)
        self.findings_legend_bar.setVisible(False)
        viewer_layout.addWidget(self.findings_legend_bar)
        self.overlay_view = _OverlayGraphicsView(viewer_widget)
        self.overlay_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        viewer_layout.addWidget(self.overlay_view, stretch=1)

        controls_scroll = QScrollArea(splitter)
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setMinimumWidth(360)
        controls_scroll.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        controls_host = QWidget(controls_scroll)
        controls_host.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.MinimumExpanding)
        controls_layout = QVBoxLayout(controls_host)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(8)
        controls_scroll.setWidget(controls_host)

        self.details_control_tabs = QTabWidget(controls_host)
        overview_page = QWidget(self.details_control_tabs)
        overview_layout = QVBoxLayout(overview_page)
        overview_layout.setContentsMargins(8, 8, 8, 8)
        overview_layout.setSpacing(8)
        layers_page = QWidget(self.details_control_tabs)
        layers_layout = QVBoxLayout(layers_page)
        layers_layout.setContentsMargins(8, 8, 8, 8)
        layers_layout.setSpacing(8)
        self.details_control_tabs.addTab(overview_page, self._t("details.tab.overview"))
        self.details_control_tabs.addTab(layers_page, self._t("details.tab.layers"))
        controls_layout.addWidget(self.details_control_tabs)

        frame_summary_group = QGroupBox(self._t("details.frame_info"), controls_host)
        frame_summary_form = QFormLayout(frame_summary_group)
        frame_summary_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.frame_name_value = QLabel(self._record.display_name, frame_summary_group)
        self.frame_name_value.setWordWrap(True)
        self.frame_id_value.show()
        frame_summary_form.addRow(self._t("matrix.preview.frame"), self.frame_name_value)
        frame_summary_form.addRow(self._t("details.frame_id"), self.frame_id_value)
        self._frame_summary_group = frame_summary_group
        self._frame_summary_form = frame_summary_form
        self._frame_set_actions = None
        self._frame_set_add_button: QPushButton | None = None
        self._frame_set_drop_button: QPushButton | None = None
        overview_layout.addWidget(frame_summary_group)

        config_group = QGroupBox(self._t("details.display"), controls_host)
        config_form = QFormLayout(config_group)
        config_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.comparison_preset_combo = QComboBox(config_group)
        self.comparison_preset_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.comparison_preset_combo.hide()
        self.comparison_group_combo = QComboBox(config_group)
        self.comparison_group_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.comparison_group_combo.hide()
        self.result_kind_combo = QComboBox(config_group)
        self.result_kind_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.layer_view_combo = QComboBox(config_group)
        self.layer_view_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.layer_view_combo.addItem(self._t("details.layer_view.binary"), "binary")
        self.layer_view_combo.addItem(self._t("details.layer_view.source"), "source")
        self.layer_view_combo.setCurrentIndex(self.layer_view_combo.findData("source"))
        self.operation_combo = QComboBox(config_group)
        self.operation_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.operation_combo.addItem(self._t("details.difference"), ComparisonMode.DISAGREEMENT)
        self.operation_combo.addItem(self._t("details.grayscale_difference"), ComparisonMode.GRAYSCALE_DIFF)
        self.operation_combo.addItem(ComparisonMode.FIRST_MINUS_SECOND.label, ComparisonMode.FIRST_MINUS_SECOND)
        self.operation_combo.addItem(ComparisonMode.SECOND_MINUS_FIRST.label, ComparisonMode.SECOND_MINUS_FIRST)
        self.operation_combo.setCurrentIndex(self.operation_combo.findData(ComparisonMode.DISAGREEMENT))
        self.operation_combo.hide()
        self.operation_label = QLabel(self._t("details.grayscale_difference"), config_group)
        self.grayscale_diff_checkbox = QCheckBox(config_group)
        config_form.addRow(self._t("details.layer_view"), self.layer_view_combo)
        config_form.addRow(self._t("details.result_overlay"), self.result_kind_combo)
        config_form.addRow(self.operation_label, self.grayscale_diff_checkbox)
        overview_layout.addWidget(config_group)

        layers_group = QGroupBox(self._t("details.layers"), controls_host)
        layers_form = QFormLayout(layers_group)
        layers_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.grid_network_visible = QCheckBox(layers_group)
        self.grid_network_visible.setChecked(True)
        self.grid_network_opacity = self._opacity_slider(50)
        self.grid_network_mode = self._layer_mode_combo(("original", "binary"))
        self.grid_network_threshold = self._threshold_slider()
        self.grid_network_color_button = self._color_button()
        self.grid_confidence_visible = QCheckBox(layers_group)
        self.grid_confidence_visible.setChecked(True)
        self.grid_confidence_opacity = self._opacity_slider(60)
        self.grid_confidence_mode = self._layer_mode_combo(("heatmap", "binary", "original"))
        self.grid_confidence_threshold = self._threshold_slider()
        self.grid_confidence_invert = QCheckBox(self._t("details.layer_invert"), layers_group)
        self.grid_confidence_invert.setToolTip(self._t("details.layer_invert_hint"))
        self.grid_confidence_color_button = self._color_button()
        self.grid_confidence_legend = QLabel("", layers_group)
        self.grid_confidence_legend.setWordWrap(True)
        self.grid_partner_visible = QCheckBox(layers_group)
        self.grid_partner_visible.setChecked(True)
        self.grid_partner_opacity = self._opacity_slider(55)
        self.grid_partner_color_button = self._color_button()
        self.grid_source_visible = QCheckBox(layers_group)
        self.grid_source_visible.setChecked(True)
        self.grid_source_opacity = self._opacity_slider(100)
        self.grid_source_mode = self._layer_mode_combo(("original",))
        self.grid_network_layer_title = QLabel(self._t("details.grid_network_layer"), layers_group)
        self.grid_confidence_layer_title = QLabel(self._t("details.grid_confidence_layer"), layers_group)
        self.grid_source_layer_title = QLabel(self._t("details.grid_source_layer"), layers_group)
        self.grid_partner_layer_title = QLabel(self._t("details.grid_partner_layer"), layers_group)
        self.grid_marks_title = QLabel(self._t("details.grid_marks"), layers_group)
        self.grid_network_layer_row = self._layer_row(
            self.grid_network_visible,
            self.grid_network_opacity,
            self.grid_network_color_button,
            extras=(self.grid_network_mode, self.grid_network_threshold),
        )
        self.grid_confidence_layer_row = self._layer_row(
            self.grid_confidence_visible,
            self.grid_confidence_opacity,
            self.grid_confidence_color_button,
            extras=(
                self.grid_confidence_mode,
                self.grid_confidence_threshold,
                self.grid_confidence_invert,
            ),
        )
        self.grid_source_layer_row = self._layer_row(
            self.grid_source_visible,
            self.grid_source_opacity,
            extras=(self.grid_source_mode,),
        )
        self.grid_partner_layer_row = self._layer_row(
            self.grid_partner_visible,
            self.grid_partner_opacity,
            self.grid_partner_color_button,
        )
        self._grid_partner_model_id: str | None = None
        self._grid_confidence_scale = None
        layers_form.addRow(self.grid_network_layer_title, self.grid_network_layer_row)
        layers_form.addRow(self.grid_partner_layer_title, self.grid_partner_layer_row)
        layers_form.addRow(self.grid_confidence_layer_title, self.grid_confidence_layer_row)
        layers_form.addRow("", self.grid_confidence_legend)
        layers_form.addRow(self.grid_source_layer_title, self.grid_source_layer_row)
        layers_form.addRow(self.grid_marks_title)
        for grid_layer_widget in (
            self.grid_network_layer_title,
            self.grid_network_layer_row,
            self.grid_confidence_layer_title,
            self.grid_confidence_layer_row,
            self.grid_confidence_legend,
            self.grid_source_layer_title,
            self.grid_source_layer_row,
            self.grid_marks_title,
        ):
            grid_layer_widget.hide()
        self.original_visible = QCheckBox(layers_group)
        self.original_visible.setChecked(True)
        self.original_opacity = self._opacity_slider(100)
        self.first_source_visible = QCheckBox(layers_group)
        self.first_source_visible.setChecked(True)
        self.first_source_opacity = self._opacity_slider(42)
        self.second_source_visible = QCheckBox(layers_group)
        self.second_source_visible.setChecked(True)
        self.second_source_opacity = self._opacity_slider(48)
        self.result_visible = QCheckBox(layers_group)
        self.result_visible.setChecked(True)
        self.result_opacity = self._opacity_slider(78)
        self.original_layer_title = QLabel(self._t("details.original"), layers_group)
        self.first_source_layer_title = QLabel(self._t("details.selected_source"), layers_group)
        self.second_source_layer_title = QLabel(self._t("details.comparison_source"), layers_group)
        self.result_layer_title = QLabel(self._t("details.result_overlay"), layers_group)
        self.first_mask_color_button = self._color_button()
        self.second_mask_color_button = self._color_button()
        self.result_mask_color_button = self._color_button()
        self.original_layer_row = self._layer_row(self.original_visible, self.original_opacity)
        self.first_source_layer_row = self._layer_row(
            self.first_source_visible, self.first_source_opacity, self.first_mask_color_button
        )
        self.second_source_layer_row = self._layer_row(
            self.second_source_visible, self.second_source_opacity, self.second_mask_color_button
        )
        self.result_layer_row = self._layer_row(self.result_visible, self.result_opacity, self.result_mask_color_button)
        layers_form.addRow(self.original_layer_title, self.original_layer_row)
        layers_form.addRow(self.first_source_layer_title, self.first_source_layer_row)
        layers_form.addRow(self.second_source_layer_title, self.second_source_layer_row)
        layers_form.addRow(self.result_layer_title, self.result_layer_row)
        self.grid_normal_visible = QCheckBox(layers_group)
        self.grid_normal_visible.setChecked(False)
        self.grid_suspicious_visible = QCheckBox(layers_group)
        self.grid_suspicious_visible.setChecked(True)
        self.grid_broken_visible = QCheckBox(layers_group)
        self.grid_broken_visible.setChecked(True)
        layers_form.addRow(self._t("grid_status.normal"), self.grid_normal_visible)
        layers_form.addRow(self._t("grid_status.suspicious"), self.grid_suspicious_visible)
        layers_form.addRow(self._t("grid_status.broken"), self.grid_broken_visible)
        self.grid_error_types_title = QLabel(self._t("details.grid_error_types"), layers_group)
        self.grid_error_types_title.setWordWrap(True)
        layers_form.addRow(self.grid_error_types_title)
        self.grid_tuning_button = QPushButton(self._t("grid_tuning.open"), layers_group)
        self.grid_tuning_button.clicked.connect(self._request_grid_tuning)
        self.grid_tuning_button.setVisible(False)
        layers_form.addRow(self.grid_tuning_button)
        self.cell_bank_button = QPushButton(self._t("details.cell_bank"), layers_group)
        self.cell_bank_button.setToolTip(self._t("details.cell_bank_tooltip"))
        self.cell_bank_button.clicked.connect(self._request_cell_bank)
        self.cell_bank_button.setVisible(False)
        layers_form.addRow(self.cell_bank_button)
        self.grid_preview_status = QLabel("", layers_group)
        self.grid_preview_status.setWordWrap(True)
        self.grid_preview_status.setVisible(False)
        layers_form.addRow(self.grid_preview_status)
        self.grid_example_mode_button = QPushButton(self._t("grid_examples.mode"), layers_group)
        self.grid_example_mode_button.setCheckable(True)
        self.grid_example_mode_button.toggled.connect(self._set_grid_example_mode)
        self.grid_example_mode_button.setVisible(False)
        layers_form.addRow(self.grid_example_mode_button)
        self.grid_example_label_combo = QComboBox(layers_group)
        self.grid_example_label_combo.addItem(self._t("grid_examples.good"), "good")
        self.grid_example_label_combo.addItem(self._t("grid_examples.ignore"), "ignore")
        for label_key, error_type in GRID_INSPECTION_ERROR_TYPE_OPTIONS:
            self.grid_example_label_combo.addItem(self._t(label_key), str(error_type))
        self.grid_example_label_combo.setVisible(False)
        layers_form.addRow(self.grid_example_label_combo)
        self.grid_examples_open_button = QPushButton(self._t("grid_examples.open"), layers_group)
        self.grid_examples_open_button.clicked.connect(self._open_grid_examples_dialog)
        self.grid_examples_open_button.setVisible(False)
        layers_form.addRow(self.grid_examples_open_button)
        self.grid_example_clear_button = QPushButton(self._t("grid_examples.clear"), layers_group)
        self.grid_example_clear_button.clicked.connect(self._clear_grid_examples)
        self.grid_example_clear_button.setVisible(False)
        layers_form.addRow(self.grid_example_clear_button)
        self.grid_example_summary = QLabel(self._t("grid_examples.hint"), layers_group)
        self.grid_example_summary.setWordWrap(True)
        self.grid_example_summary.setVisible(False)
        layers_form.addRow(self.grid_example_summary)
        self.grid_error_type_checks: dict[str, QCheckBox] = {}
        for label_key, error_type in GRID_INSPECTION_ERROR_TYPE_OPTIONS:
            checkbox = QCheckBox(self._t(label_key), layers_group)
            checkbox.setIcon(grid_inspection_error_type_icon(error_type))
            checkbox.setChecked(str(error_type) in self._grid_detail_enabled_error_types)
            if str(error_type) in GRID_ERROR_TYPE_HINTS:
                checkbox.setToolTip(self._t(f"grid_error.{error_type}_hint"))
            self.grid_error_type_checks[str(error_type)] = checkbox
            layers_form.addRow(checkbox)
        # Shared with the main window: the presenter keeps both in step and re-analyzes this frame.
        self.grid_debris_min_area_control = DebrisMinAreaControl(self._t, parent=layers_group)
        layers_form.addRow(self._t("grid_tuning.debris_min_area"), self.grid_debris_min_area_control)
        for widget in self._grid_layer_controls():
            widget.setVisible(False)
            label = layers_form.labelForField(widget)
            if label is not None:
                label.setVisible(False)
        self.grid_error_types_title.setVisible(False)
        layers_layout.addWidget(layers_group)

        from ..core.features import show_pair_matrices

        comparison_score_group = QGroupBox(self._t("details.selected_comparison_score"), controls_host)
        comparison_score_layout = QVBoxLayout(comparison_score_group)
        self.comparison_score_card = _ExpandableDetailScoreCard(self._t("details.frame_score"), comparison_score_group)
        comparison_score_layout.addWidget(self.comparison_score_card)
        overview_layout.addWidget(comparison_score_group)

        findings_group = QGroupBox(self._t("details.findings_group"), controls_host)
        findings_layout = QVBoxLayout(findings_group)
        self.findings_status_label = QLabel(self._t("details.findings_loading"), findings_group)
        self.findings_status_label.setWordWrap(True)
        findings_layout.addWidget(self.findings_status_label)
        self.findings_list = QListWidget(findings_group)
        self.findings_list.setMaximumHeight(240)
        self.findings_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.findings_list.itemSelectionChanged.connect(self._on_finding_list_selected)
        findings_layout.addWidget(self.findings_list)
        self.findings_show_button = QPushButton(self._t("details.findings_show"), findings_group)
        self.findings_show_button.clicked.connect(self._show_findings_layer)
        findings_layout.addWidget(self.findings_show_button)
        overview_layout.addWidget(findings_group)
        self.findings_group = findings_group

        comparison_result_group = QGroupBox(self._t("details.comparisons"), controls_host)
        comparison_result_layout = QVBoxLayout(comparison_result_group)
        self.comparison_metrics_label = QLabel("-", comparison_result_group)
        self.comparison_metrics_label.setWordWrap(True)
        self.comparison_metrics_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.comparison_events_label = QLabel("-", comparison_result_group)
        self.comparison_events_label.setWordWrap(True)
        self.comparison_events_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        comparison_result_layout.addWidget(self.comparison_metrics_label)
        comparison_result_layout.addWidget(self.comparison_events_label)
        self.attention_issues_list = QListWidget(comparison_result_group)
        self.attention_issues_list.setMaximumHeight(160)
        self.attention_issues_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.attention_issues_list.itemSelectionChanged.connect(self._on_attention_issue_selected)
        comparison_result_layout.addWidget(self.attention_issues_list)
        attention_nav = QHBoxLayout()
        self.attention_prev_button = QPushButton(self._t("details.attention_prev"), comparison_result_group)
        self.attention_next_button = QPushButton(self._t("details.attention_next"), comparison_result_group)
        self.attention_prev_button.clicked.connect(lambda: self._step_attention_issue(-1))
        self.attention_next_button.clicked.connect(lambda: self._step_attention_issue(+1))
        attention_nav.addWidget(self.attention_prev_button)
        attention_nav.addWidget(self.attention_next_button)
        comparison_result_layout.addLayout(attention_nav)
        overview_layout.addWidget(comparison_result_group)
        if not show_pair_matrices():
            comparison_score_group.hide()
            comparison_result_group.hide()
        overview_layout.addStretch(1)
        self._attention_issues: tuple[AttentionIssue, ...] = ()
        self._pending_attention_focus: dict[str, object] | None = None
        layers_layout.addStretch(1)

        splitter.addWidget(viewer_widget)
        splitter.addWidget(controls_scroll)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([1080, 500])

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._pending_initial_fit:
            self._pending_initial_fit = False
            self._schedule_reset_view()

    def closeEvent(self, event) -> None:
        self._abandon_background_threads()
        super().closeEvent(event)

    def _abandon_background_threads(self) -> None:
        pairs = [
            (self._detail_worker, self._detail_thread),
            *self._retired_detail_workers,
            (self._confidence_worker, self._confidence_thread),
            *self._retired_confidence_workers,
            (self._attention_worker, self._attention_thread),
            *self._retired_attention_workers,
            (self._findings_worker, self._findings_thread),
            *self._retired_findings_workers,
        ]
        self._findings_worker = None
        self._findings_thread = None
        self._retired_findings_workers = []
        self._detail_worker = None
        self._detail_thread = None
        self._retired_detail_workers = []
        self._confidence_worker = None
        self._confidence_thread = None
        self._retired_confidence_workers = []
        self._attention_worker = None
        self._attention_thread = None
        self._retired_attention_workers = []
        self._detail_request_generation += 1
        self._confidence_request_generation += 1
        self._attention_request_generation += 1
        for worker, thread in pairs:
            _detach_running_thread(worker, thread)

    def keyPressEvent(self, event) -> None:
        # Ctrl+arrows go through the defects of the frame; plain arrows go to other frames.
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier and event.key() in (Qt.Key.Key_Right, Qt.Key.Key_Left):
            if self._step_marks(+1 if event.key() == Qt.Key.Key_Right else -1):
                event.accept()
                return
        if event.key() == Qt.Key.Key_Right:
            if self._legacy_step_record(+1):
                event.accept()
                return
        if event.key() == Qt.Key.Key_Down:
            if self._legacy_step_record(+1):
                event.accept()
                return
        if event.key() == Qt.Key.Key_Left:
            if self._legacy_step_record(-1):
                event.accept()
                return
        if event.key() == Qt.Key.Key_Up:
            if self._legacy_step_record(-1):
                event.accept()
                return
        if self._selected_result_kind() == "grid_cell_defects" and Qt.Key.Key_1 <= event.key() <= Qt.Key.Key_9:
            index = int(event.key()) - int(Qt.Key.Key_1)
            layers = self._grid_hotkey_layers()
            if index < len(layers) and layers[index].isEnabled():
                layers[index].toggle()
                event.accept()
                return
        super().keyPressEvent(event)

    # Legacy lite methods retained for compatibility with older detail-dialog flows.
    def _activate_base_hold(self) -> None:
        self._legacy_base_hold_active = True
        if self._hold_preview_mode is None:
            self._hold_preview_mode = "base"
        if self._hold_preview_mode != "confidence_source":
            self._hold_preview_pixmap = QPixmap()
        self._update_layer_states()

    def _deactivate_base_hold(self) -> None:
        self._legacy_base_hold_active = False
        was_grid_model_hold = self._hold_preview_mode == "grid_model_output"
        self._hold_preview_mode = None
        self.hold_preview_item.setPixmap(QPixmap())
        self._hold_preview_pixmap = QPixmap()
        if was_grid_model_hold:
            self.hold_preview_item.setPixmap(QPixmap())
        self._update_layer_states()

    def _legacy_update_frame_id_value(self) -> None:
        frame_id = "-"
        if self._record.identity is not None and self._record.identity.frame_id is not None:
            frame_id = str(self._record.identity.frame_id)
        self.frame_id_value.setText(frame_id)
        if hasattr(self, "frame_name_value"):
            self.frame_name_value.setText(str(self._record.display_name))

    def set_calibration_frame_keys(self, keys: tuple[str, ...], *, marked_keys: tuple[str, ...] = ()) -> None:
        self._calibration_frame_keys = tuple(str(key) for key in keys)
        self._calibration_marked_keys = tuple(str(key) for key in marked_keys)
        if self._calibration_frame_keys:
            records = tuple(
                row
                for row in tuple(self._build_result.records or ())
                if str(row.key) in set(self._calibration_frame_keys)
            )
            current_index = next(
                (index for index, row in enumerate(records) if str(row.key) == str(self._record.key)),
                0,
            )
            marked = (
                self._t("grid_tuning.marked")
                if str(self._record.key) in set(self._calibration_marked_keys)
                else self._t("grid_tuning.unmarked")
            )
            self.setWindowTitle(
                self._t(
                    "grid_tuning.calibration_title",
                    index=current_index + 1,
                    count=max(1, len(records)),
                    marked=marked,
                )
            )

    def install_frame_set_actions(self, actions) -> None:
        """Add «В выборку» and «Отсеять кадр / Вернуть кадр» for the shown frame."""

        if self._frame_set_actions is not None:
            self._frame_set_actions = actions
            self.refresh_frame_set_actions()
            return
        self._frame_set_actions = actions
        row = QWidget(self._frame_summary_group)
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(6)
        self._frame_set_add_button = QPushButton(self._t("frame_sets.card.add_to_set") + " ▾", row)
        self._frame_set_drop_button = QPushButton(row)
        row_layout.addWidget(self._frame_set_add_button)
        row_layout.addWidget(self._frame_set_drop_button)
        row_layout.addStretch(1)
        self._frame_summary_form.addRow(row)
        self._frame_set_add_button.clicked.connect(self._show_frame_set_menu)
        self._frame_set_drop_button.clicked.connect(self._toggle_frame_drop)
        self.refresh_frame_set_actions()

    def refresh_frame_set_actions(self) -> None:
        actions = self._frame_set_actions
        if actions is None or self._frame_set_drop_button is None:
            return
        dropped = actions.card_frame_dropped(str(self._record.key))
        self._frame_set_drop_button.setText(
            self._t("frame_sets.card.return" if dropped else "frame_sets.card.drop")
        )

    def _show_frame_set_menu(self) -> None:
        actions = self._frame_set_actions
        if actions is None or self._frame_set_add_button is None:
            return
        menu = actions.build_card_menu(str(self._record.key), self)
        menu.exec(self._frame_set_add_button.mapToGlobal(self._frame_set_add_button.rect().bottomLeft()))

    def _toggle_frame_drop(self) -> None:
        actions = self._frame_set_actions
        if actions is None:
            return
        actions.card_toggle_drop(str(self._record.key))
        self.refresh_frame_set_actions()

    def _legacy_step_record(self, delta: int) -> bool:
        records = tuple(self._build_result.records or ())
        allowed = tuple(getattr(self, "_calibration_frame_keys", ()) or ())
        if allowed:
            allowed_set = set(allowed)
            records = tuple(row for row in records if str(row.key) in allowed_set)
        if len(records) <= 1:
            return False
        current_key = str(self._record.key)
        current_index = next((index for index, row in enumerate(records) if row.key == current_key), -1)
        if current_index < 0:
            return False
        next_index = current_index + int(delta)
        if next_index < 0 or next_index >= len(records):
            return False
        self._record = records[next_index]
        if allowed:
            marked = (
                self._t("grid_tuning.marked")
                if str(self._record.key) in set(getattr(self, "_calibration_marked_keys", ()) or ())
                else self._t("grid_tuning.unmarked")
            )
            self.setWindowTitle(
                self._t(
                    "grid_tuning.calibration_title",
                    index=next_index + 1,
                    count=len(records),
                    marked=marked,
                )
            )
        else:
            self.setWindowTitle(self._t("details.window_title", name=self._record.display_name))
        self._legacy_update_frame_id_value()
        self._load_current_payload(reset_view=False, preserve_selection=True)
        self.refresh_frame_set_actions()
        callback = getattr(self, "_on_grid_frame_changed", None)
        if callable(callback):
            callback(self)
        return True

    def _layer_row(
        self,
        checkbox: QCheckBox,
        slider: QSlider,
        color_button: QPushButton | None = None,
        extras: tuple[QWidget, ...] = (),
    ) -> QWidget:
        row = QWidget(self)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(checkbox)
        for widget in extras:
            layout.addWidget(widget)
        layout.addWidget(slider, stretch=1)
        if color_button is not None:
            layout.addWidget(color_button)
        return row

    def _layer_mode_combo(self, modes: tuple[str, ...]) -> QComboBox:
        combo = QComboBox(self)
        for mode in modes:
            combo.addItem(self._t(f"details.layer_mode.{mode}"), mode)
        combo.setMinimumWidth(128)
        return combo

    def _threshold_slider(self) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal, self)
        slider.setRange(0, 100)
        slider.setValue(50)
        slider.setFixedWidth(72)
        slider.setToolTip(self._t("details.layer_threshold"))
        return slider

    def _opacity_slider(self, value: int) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal, self)
        slider.setRange(0, 100)
        slider.setValue(int(value))
        slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        return slider

    def _color_button(self) -> QPushButton:
        button = QPushButton("", self)
        button.setToolTip(self._t("details.color_button_tooltip"))
        button.setFixedSize(20, 20)
        button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        return button

    def _create_navigation_shortcuts(self) -> None:
        for key, delta in (
            (Qt.Key.Key_Right, +1),
            (Qt.Key.Key_Down, +1),
            (Qt.Key.Key_Left, -1),
            (Qt.Key.Key_Up, -1),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(lambda delta=delta: self._legacy_step_record(delta))
        for key, delta in (("Ctrl+Right", +1), ("Ctrl+Left", -1)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(lambda delta=delta: self._step_marks(delta))

    def _connect_signals(self) -> None:
        self.result_kind_combo.currentIndexChanged.connect(self._refresh_result_from_controls)
        self.layer_view_combo.currentIndexChanged.connect(self._refresh_scene_from_controls)
        self.grayscale_diff_checkbox.toggled.connect(self._refresh_scene_from_controls)
        self.overlay_view.leftClicked.connect(self._on_overlay_left_clicked)
        self.overlay_view.contextRequested.connect(self._on_overlay_context_requested)
        self.overlay_view.hoverMoved.connect(self._on_overlay_hover)
        self.overlay_view.hoverLeft.connect(self._hide_debris_hover)
        self.overlay_view.viewTransformChanged.connect(self._schedule_finding_labels)
        self.overlay_view.middlePressed.connect(self._activate_context_hold)
        self.overlay_view.middleReleased.connect(self._deactivate_base_hold)
        for widget in (
            self.original_visible,
            self.first_source_visible,
            self.second_source_visible,
            self.result_visible,
            self.grid_network_visible,
            self.grid_confidence_visible,
            self.grid_source_visible,
            self.grid_normal_visible,
            self.grid_suspicious_visible,
            self.grid_broken_visible,
        ):
            widget.toggled.connect(self._update_layer_states)
            widget.toggled.connect(self._refresh_grid_cell_defects_layer)
        for widget in getattr(self, "grid_error_type_checks", {}).values():
            widget.toggled.connect(self._refresh_grid_cell_defects_layer)
        conflict = getattr(self, "grid_error_type_checks", {}).get("class_conflict")
        if conflict is not None:
            conflict.toggled.connect(self._on_class_conflict_toggled)
        for widget in (
            self.original_opacity,
            self.first_source_opacity,
            self.second_source_opacity,
            self.result_opacity,
            self.grid_network_opacity,
            self.grid_confidence_opacity,
            self.grid_source_opacity,
        ):
            widget.valueChanged.connect(self._update_layer_states)
        for widget in (
            self.original_visible,
            self.first_source_visible,
            self.second_source_visible,
            self.result_visible,
            self.grid_network_visible,
            self.grid_confidence_visible,
            self.grid_source_visible,
        ):
            widget.toggled.connect(self._store_view_settings)
        for widget in (
            self.original_opacity,
            self.first_source_opacity,
            self.second_source_opacity,
            self.result_opacity,
            self.grid_network_opacity,
            self.grid_confidence_opacity,
            self.grid_source_opacity,
        ):
            widget.valueChanged.connect(self._store_view_settings)
        for widget in (
            self.grid_network_mode,
            self.grid_confidence_mode,
            self.grid_source_mode,
        ):
            widget.currentIndexChanged.connect(self._on_grid_layer_display_changed)
        for widget in (
            self.grid_network_threshold,
            self.grid_confidence_threshold,
        ):
            widget.valueChanged.connect(self._on_grid_layer_display_changed)
        self.grid_confidence_invert.toggled.connect(self._on_grid_layer_display_changed)
        self.grid_network_color_button.clicked.connect(lambda: self._choose_grid_layer_color("grid_network"))
        self.grid_partner_color_button.clicked.connect(lambda: self._choose_grid_layer_color("grid_partner"))
        self.grid_partner_visible.toggled.connect(self._update_layer_states)
        self.grid_partner_opacity.valueChanged.connect(self._update_layer_states)
        self.grid_confidence_color_button.clicked.connect(lambda: self._choose_grid_layer_color("grid_confidence"))
        self.result_kind_combo.currentIndexChanged.connect(self._store_view_settings)
        self.layer_view_combo.currentIndexChanged.connect(self._store_view_settings)
        self.grayscale_diff_checkbox.toggled.connect(self._store_view_settings)
        self.first_mask_color_button.clicked.connect(lambda: self._choose_named_color("first_mask"))
        self.second_mask_color_button.clicked.connect(lambda: self._choose_named_color("second_mask"))
        self.result_mask_color_button.clicked.connect(self._choose_active_result_color)

    def _populate_model_combos(self) -> None:
        """Keep the comparison model order implicit.

        The manager folder order already determines the comparison direction, so
        the dialog no longer exposes manual selectors here.
        """
        return

    def _schedule_reset_view(self) -> None:
        QTimer.singleShot(0, self.overlay_view.reset_view)

    def _model_display_name(self, model_id: str | None) -> str:
        if model_id is None:
            return "-"
        payload_names = self._payload.get("model_display_names") or {}
        if model_id in payload_names:
            return str(payload_names[model_id])
        for spec in self._build_result.model_specs:
            if spec.model_id == model_id:
                return spec.display_name
        return str(model_id)

    def _model_output_display_name(self, model_id: str | None) -> str:
        if model_id is None:
            return "-"
        payload_names = self._payload.get("model_output_display_names") or {}
        if model_id in payload_names:
            return str(payload_names[model_id])
        for spec in self._build_result.model_specs:
            if spec.model_id != model_id:
                continue
            prob_folder = getattr(spec, "prob_folder", None)
            if prob_folder is not None and getattr(prob_folder, "name", ""):
                return str(prob_folder.name)
            return spec.display_name
        return str(model_id)

    def _decode_model_source_key(self, source_key: str | None) -> tuple[str | None, str | None]:
        if not isinstance(source_key, str):
            return None, None
        if source_key.startswith("model_prob:"):
            return "probability", source_key.split(":", 1)[1]
        if source_key.startswith("model_mask:"):
            return "mask", source_key.split(":", 1)[1]
        if source_key.startswith("model:"):
            return "mask", source_key.split(":", 1)[1]
        return None, None

    def _status_label(self, status: str) -> str:
        return self._t(f"status.{status}")

    def _component_name_label(self, name: str) -> str:
        labels_en = {
            "source": "Source",
            "formula": "Formula",
            "definition": "Definition",
            "value": "Value",
            "model": "Model",
            "hot_region_count": "Hot region count",
            "mean_object_confidence": "Mean object confidence",
            "mean_object_probability": "Mean object probability",
            "uncertain_fraction": "Uncertain fraction",
            "mean_transition_width": "Mean transition width",
            "transition_width": "Transition width",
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
            "f1_at_r": "F1@r",
            "mean_localization_error": "Mean localization error",
            "localization_score": "Localization score",
            "localization_agreement": "Localization agreement",
            "count_error": "Count error",
            "count_agreement": "Count agreement",
            "connected_component_error": "Connected-component error",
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
            "summary_metric": "Сводная метрика",
            "mean_object_confidence": "Средняя объектная уверенность",
            "mean_core_confidence": "Средняя уверенность ядра",
            "mean_boundary_uncertainty": "Средняя неуверенность границы",
            "mean_weighted_confidence": "Средняя взвешенная уверенность",
            "mean_object_probability": "Среднее значение grayscale внутри объекта",
            "uncertain_fraction": "Доля сомнительных пикселей",
            "object_area_fraction": "Доля площади объекта",
            "polygon_count": "Число полигонов",
            "mean_point_confidence": "Средняя уверенность точек",
            "mean_center_confidence": "Средняя уверенность в центре точки",
            "mean_local_confidence": "Средняя локальная уверенность точки",
            "mean_point_probability": "Среднее значение grayscale по точкам",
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
            "f1_at_r": "F1@r",
            "mean_localization_error": "Средняя ошибка локализации",
            "localization_score": "Оценка локализации",
            "localization_agreement": "Согласованность локализации",
            "count_error": "Ошибка количества",
            "count_agreement": "Согласованность количества",
            "connected_component_error": "Ошибка числа компонент",
            "chamfer_score": "Оценка Chamfer",
            "hausdorff_score": "Оценка Хаусдорфа",
        }
        labels = labels_ru if getattr(self._translator, "language", "en") == "ru" else labels_en
        if name in labels:
            return labels[name]
        return name.replace("_", " ")

    def _component_value_text(self, value: str) -> str:
        values_en = {
            "variance/entropy risk map": "variance / entropy risk map",
            "mean entropy of consensus probability": "mean entropy of consensus probability",
            "mean variance over model probability maps": "mean variance over model probability maps",
            "acquisition_score": "acquisition_score",
        }
        values_ru = {
            "variance/entropy risk map": "карта риска по variance / entropy",
            "mean entropy of consensus probability": "средняя энтропия consensus probability",
            "mean variance over model probability maps": "средняя дисперсия probability maps моделей",
            "acquisition_score": "приоритет на разметку",
            "weighted": "взвешенная",
            "core": "ядро",
        }
        values = values_ru if getattr(self._translator, "language", "en") == "ru" else values_en
        return values.get(
            value, value.replace(" vs ", " против ") if getattr(self._translator, "language", "en") == "ru" else value
        )

    def _localize_metric_lines(self, lines: list[str]) -> list[str]:
        localized: list[str] = []
        for line in lines:
            stripped = line.lstrip()
            indent = line[: len(line) - len(stripped)]
            status_prefix = ""
            for status in ("active", "auxiliary", "legacy"):
                prefix = f"{status} "
                if stripped.startswith(prefix):
                    status_prefix = f"{self._status_label(status)} "
                    stripped = stripped[len(prefix) :]
                    break
            if ":" in stripped:
                name, value = stripped.split(":", 1)
                name = self._component_name_label(name.strip())
                value = self._component_value_text(value.strip())
                stripped = f"{status_prefix}{name}: {value}"
            else:
                stripped = status_prefix + self._component_value_text(stripped)
            localized.append(indent + stripped)
        return localized

    def _frame_type_label(self) -> str:
        return self._t("frame_type.point") if self._is_point_geometry() else self._t("frame_type.polygon")

    def _result_kind_hint(self, result_kind: str) -> str | None:
        if self._is_point_geometry() and result_kind == "point_matches":
            return self._t("hint.point_matches")
        if self._is_point_geometry() and result_kind == "confidence":
            return self._t("hint.point_confidence")
        if (not self._is_point_geometry()) and result_kind == "boundary":
            return self._t("hint.boundary_difference")
        if (not self._is_point_geometry()) and result_kind == "input_output":
            return self._t("hint.input_output_heatmap")
        if result_kind == "attention_issues":
            return self._t("hint.attention_issues")
        if result_kind in FINDINGS_RESULT_KINDS:
            return self._t(f"hint.{result_kind}")
        if result_kind == "grid_cell_defects":
            return self._t("hint.grid_cell_defects")
        if (not self._is_point_geometry()) and result_kind == "confidence":
            return self._t("hint.polygon_confidence")
        if result_kind == "iou":
            return self._t("hint.iou_overlap")
        if result_kind == "dice":
            return self._t("hint.dice_overlap")
        if result_kind == "bce":
            return self._t("hint.bce_heatmap")
        if result_kind == "confidence_bad_areas":
            return self._t("hint.confidence_bad_areas")
        if result_kind == "confidence_mix":
            return self._t("hint.confidence_mix")
        if result_kind == "result_confidence_bad_inside":
            return self._t("hint.result_confidence_bad_inside")
        if result_kind == "result_confidence_boundary_uncertainty":
            return self._t("hint.result_confidence_boundary_uncertainty")
        if result_kind == "result_confidence_conflict":
            return self._t("hint.result_confidence_conflict")
        if result_kind == "result_confidence_transition_uncertainty":
            return self._t("hint.result_confidence_transition_uncertainty")
        if result_kind == "confidence_low_mask":
            return self._t("hint.confidence_low_mask")
        if result_kind == "confidence_high_mask":
            return self._t("hint.confidence_high_mask")
        if result_kind == "confidence_final_mask":
            return self._t("hint.confidence_final_mask")
        if result_kind == "confidence_object_contours":
            return self._t("hint.confidence_object_contours")
        if result_kind == "confidence_branch_debug":
            return self._t("hint.confidence_branch_debug")
        if result_kind == "confidence_preprocessed":
            return self._t("hint.confidence_preprocessed_probability")
        if result_kind == "confidence_boundary_cues":
            return "Raw boundary cues before thinning"
        if result_kind == "confidence_thin_barrier":
            return "Thin barrier map used to stop object growth"
        if result_kind == "confidence_core_seeds":
            return "High-confidence object cores used as instance seeds"
        if result_kind == "confidence_candidate_region":
            return "Candidate region allowed for object expansion"
        if result_kind == "confidence_bridge_cuts":
            return "Weak bridge cuts inserted between conflicting objects"
        if result_kind == "confidence_barrier_stops":
            return "Pixels blocked from growth by barriers and bridge cuts"
        return None

    def _selected_score_hint(self) -> str | None:
        preferred_confidence_model = self._preferred_confidence_model_id()
        if preferred_confidence_model is not None:
            return (
                self._t("hint.intra_model_point") if self._is_point_geometry() else self._t("hint.confidence_polygon")
            )
        group_key = self._current_comparison_group()
        if group_key == "confidence_model_model":
            return self._t("hint.confidence_comparison")
        if group_key == "model_model":
            return (
                self._t("hint.model_model_point") if self._is_point_geometry() else self._t("hint.model_model_polygon")
            )
        return None

    def _preferred_group_from_metric(self) -> str:
        if self._is_confidence_comparison_context():
            return "confidence_model_model"
        if len(self._build_result.model_specs) >= 2:
            return "model_model"
        return "fallback"

    def _prefer_confidence_output_comparison(self) -> bool:
        if len(self._build_result.model_specs) != 1:
            return False
        only_model_id = self._build_result.model_specs[0].model_id
        if not self._model_confidence_output_available(only_model_id):
            return False
        metric_key = str(self._preferred_metric_key or "")
        if metric_key.startswith("model_confidence::"):
            return True
        if metric_key.startswith("model_output_confidence::"):
            return True
        if metric_key.startswith("model_uncertain_fraction::"):
            return True
        if metric_key.startswith("model_point_contrast::"):
            return True
        result_kind = self._selected_result_kind()
        return result_kind in {"confidence", "confidence_bad_areas", "confidence_mix"} or result_kind.startswith(
            "result_confidence_"
        )

    def _is_confidence_comparison_context(self) -> bool:
        if str(self._session_view_state.get("analysis_mode") or "") == CONFIDENCE_COMPARISON_MODE:
            return True
        return str(self._preferred_metric_key or "") in {
            "confidence_model_score",
            "confidence_difference_score",
            "confidence_bce_score",
            "confidence_threshold_crossing_score",
        }

    def _auto_model_model_tuple(self) -> tuple[str, str, str]:
        model_ids = self._ordered_model_ids_for_current_comparison()
        if self._is_confidence_comparison_context():
            confidence_model_ids = [
                model_id for model_id in model_ids if self._model_confidence_output_available(model_id)
            ]
            if len(confidence_model_ids) >= 2:
                return (
                    f"confidence_vs_confidence::{confidence_model_ids[0]}::{confidence_model_ids[1]}",
                    f"model_prob:{confidence_model_ids[0]}",
                    f"model_prob:{confidence_model_ids[1]}",
                )
        if len(model_ids) >= 2:
            return f"model_vs_model::{model_ids[0]}::{model_ids[1]}", f"model:{model_ids[0]}", f"model:{model_ids[1]}"
        if model_ids:
            only_model_id = model_ids[0]
            if self._prefer_confidence_output_comparison():
                return (
                    f"model_vs_confidence_output::{only_model_id}",
                    f"model:{only_model_id}",
                    f"model_prob:{only_model_id}",
                )
            return (
                f"model_vs_model::{only_model_id}::{only_model_id}",
                f"model:{only_model_id}",
                f"model:{only_model_id}",
            )
        return "none", "original", "original"

    def _current_comparison_group(self) -> str:
        return self._preferred_group_from_metric()

    def _ordered_model_ids_for_current_comparison(self) -> list[str]:
        model_ids = [str(spec.model_id) for spec in self._build_result.model_specs]
        preferred_model_id = str(self._preferred_model_id or "")
        if preferred_model_id and preferred_model_id in model_ids:
            return [preferred_model_id, *[model_id for model_id in model_ids if model_id != preferred_model_id]]
        return model_ids

    def _current_comparison_tuple(self) -> tuple[str, str, str]:
        return self._auto_model_model_tuple()

    def _start_loading_payload(self, *, reset_view: bool, preserve_selection: bool) -> None:
        self._stop_detail_worker()
        self._stop_confidence_worker()
        self._stop_attention_worker()
        self._detail_request_generation += 1
        generation = int(self._detail_request_generation)
        self._payload_loading = True
        previous_result_kind = self._selected_result_kind() if preserve_selection else self._sticky_result_kind
        default_model_id = self._preferred_confidence_model_id() or (
            self._build_result.model_specs[0].model_id if self._build_result.model_specs else None
        )
        max_side = int(getattr(self._build_result.options, "analysis_max_side", 0) or 0) or None
        self.comparison_score_card.set_payload(
            self._t("details.frame_score"),
            "Loading...",
            self._comparison_score_style(None),
            "Loading frame details...",
        )
        self._refresh_scene(reset_view=reset_view)
        self._refresh_info()
        self._detail_thread = QThread()
        self._detail_worker = DetailPayloadWorker(
            self._record,
            self._build_result,
            default_model_id,
            max_side,
            performance_config=self._performance_config,
        )
        self._detail_worker.moveToThread(self._detail_thread)
        self._detail_thread.started.connect(self._detail_worker.run)
        self._detail_worker.finished.connect(
            lambda payload, rv=reset_view, ps=preserve_selection, prk=previous_result_kind, g=generation: (
                self._on_payload_loaded(
                    payload,
                    reset_view=rv,
                    preserve_selection=ps,
                    previous_result_kind=prk,
                    generation=g,
                )
            )
        )
        self._detail_worker.failed.connect(
            lambda message, g=generation: self._on_detail_worker_failed(message, generation=g, worker_kind="detail")
        )
        self._detail_worker.finished.connect(self._detail_thread.quit)
        self._detail_worker.failed.connect(self._detail_thread.quit)
        worker = self._detail_worker
        thread = self._detail_thread
        self._detail_thread.finished.connect(lambda w=worker, t=thread: self._cleanup_detail_worker(w, t))
        self._detail_thread.start()
        self._start_findings_worker(generation)

    def _on_payload_loaded(
        self,
        payload: dict[str, object],
        *,
        reset_view: bool,
        preserve_selection: bool,
        previous_result_kind: str | None,
        generation: int | None = None,
    ) -> None:
        if generation is not None and int(generation) != int(self._detail_request_generation):
            return
        self._payload_loading = False
        self._payload = payload
        self._overlay_cache.clear()
        self._derived_cache.clear()
        self._attention_issue_list_ids = None
        self._set_confidence_loading_state(False)
        preferred_kind = (
            previous_result_kind if preserve_selection else (self._sticky_result_kind or self._restored_result_kind)
        )
        self._refresh_result_kind_options(preferred_kind)
        self._restored_result_kind = None
        self._apply_selected_model(self._selected_model_for_current_comparison())
        self._refresh_scene(reset_view=reset_view)
        self._refresh_info()
        self._apply_pending_grid_defect_focus()

    def _load_current_payload(self, *, reset_view: bool, preserve_selection: bool) -> None:
        self._start_loading_payload(reset_view=reset_view, preserve_selection=preserve_selection)

    def _cleanup_detail_worker(
        self,
        worker: DetailPayloadWorker | None = None,
        thread: QThread | None = None,
    ) -> None:
        target_worker = worker
        target_thread = thread
        if target_worker is None and target_thread is None:
            target_worker = self._detail_worker
            target_thread = self._detail_thread
        if target_worker is not None:
            target_worker.deleteLater()
        if target_thread is not None:
            target_thread.deleteLater()
        self._retired_detail_workers = [
            (retired_worker, retired_thread)
            for retired_worker, retired_thread in self._retired_detail_workers
            if retired_worker is not target_worker and retired_thread is not target_thread
        ]
        if (worker is None and thread is None) or (
            worker is self._detail_worker and thread is self._detail_thread
        ):
            self._detail_worker = None
            self._detail_thread = None

    def _stop_detail_worker(self) -> None:
        worker = self._detail_worker
        thread = self._detail_thread
        if worker is not None:
            request_cancel = getattr(worker, "request_cancel", None)
            if callable(request_cancel):
                request_cancel()
        if thread is not None:
            thread.quit()
            if thread.isRunning() and worker is not None:
                # Keep alive until the existing finished→cleanup handler runs.
                self._retired_detail_workers.append((worker, thread))
            elif worker is not None or thread is not None:
                self._cleanup_detail_worker(worker, thread)
        self._detail_worker = None
        self._detail_thread = None

    def _cleanup_confidence_worker(
        self,
        worker: DetailConfidenceWorker | None = None,
        thread: QThread | None = None,
        generation: int | None = None,
    ) -> None:
        target_worker = worker or self._confidence_worker
        target_thread = thread or self._confidence_thread
        if target_worker is not None:
            target_worker.deleteLater()
        if target_thread is not None:
            target_thread.deleteLater()
        self._retired_confidence_workers = [
            (retired_worker, retired_thread)
            for retired_worker, retired_thread in self._retired_confidence_workers
            if retired_worker is not target_worker and retired_thread is not target_thread
        ]
        if generation is None or int(generation) == int(self._confidence_request_generation):
            if worker is None or worker is self._confidence_worker:
                self._confidence_worker = None
            if thread is None or thread is self._confidence_thread:
                self._confidence_thread = None
            self._loading_confidence_model_id = None
            self._set_confidence_loading_state(False)

    def _cancel_confidence_worker(self) -> None:
        if self._confidence_worker is not None:
            request_cancel = getattr(self._confidence_worker, "request_cancel", None)
            if callable(request_cancel):
                request_cancel()

    def _stop_confidence_worker(self) -> None:
        previous_worker = self._confidence_worker
        previous_thread = self._confidence_thread
        self._cancel_confidence_worker()
        if previous_thread is not None:
            previous_thread.quit()
        if previous_worker is not None and previous_thread is not None:
            if previous_thread.isRunning():
                self._retired_confidence_workers.append((previous_worker, previous_thread))
            else:
                self._cleanup_confidence_worker(previous_worker, previous_thread)
        for worker, thread in list(self._retired_confidence_workers):
            if worker is not None:
                request_cancel = getattr(worker, "request_cancel", None)
                if callable(request_cancel):
                    request_cancel()
            if thread is not None and thread.isRunning():
                thread.quit()
        self._confidence_worker = None
        self._confidence_thread = None
        self._loading_confidence_model_id = None
        self._set_confidence_loading_state(False)

    def _on_detail_worker_failed(
        self, message: str, *, generation: int | None = None, worker_kind: str = "detail"
    ) -> None:
        if generation is not None:
            active_generation = (
                self._confidence_request_generation if worker_kind == "confidence" else self._detail_request_generation
            )
            if int(generation) != int(active_generation):
                return
        self._payload_loading = False
        self._set_confidence_loading_state(False)
        self.comparison_score_card.set_payload(
            self._t("details.frame_score"),
            "-",
            self._comparison_score_style(None),
            str(message),
        )

    def _confidence_payload_ready(self, model_id: str | None) -> bool:
        if model_id is None:
            return False
        confidence_row = self._confidence_metrics_for_model(model_id)
        if confidence_row is None:
            return False
        if self._is_point_geometry():
            return hasattr(confidence_row, "mean_point_confidence")
        return hasattr(confidence_row, "mean_object_confidence")

    def _result_kind_requires_confidence(self, kind: str | None = None) -> bool:
        result_kind = str(kind or self._selected_result_kind())
        return result_kind == "confidence" or result_kind.startswith("confidence_")

    def _start_confidence_loading(self, model_id: str | None) -> None:
        if model_id is None or not self._payload:
            return
        if self._confidence_payload_ready(model_id):
            return
        if self._loading_confidence_model_id == model_id and self._confidence_thread is not None:
            return
        previous_worker = self._confidence_worker
        previous_thread = self._confidence_thread
        self._cancel_confidence_worker()
        if previous_worker is not None and previous_thread is not None:
            self._retired_confidence_workers.append((previous_worker, previous_thread))
        self._confidence_request_generation += 1
        generation = int(self._confidence_request_generation)
        max_side = int(getattr(self._build_result.options, "analysis_max_side", 0) or 0) or None
        thread = QThread()
        worker = DetailConfidenceWorker(
            self._record,
            self._build_result,
            model_id,
            max_side,
            self._payload,
            performance_config=self._performance_config,
        )
        self._confidence_thread = thread
        self._confidence_worker = worker
        self._loading_confidence_model_id = model_id
        self._set_confidence_loading_state(True, model_id)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(
            lambda row, mid=model_id, g=generation: self._on_confidence_loaded(mid, row, generation=g)
        )
        worker.failed.connect(
            lambda message, g=generation: self._on_detail_worker_failed(message, generation=g, worker_kind="confidence")
        )
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(lambda w=worker, t=thread, g=generation: self._cleanup_confidence_worker(w, t, g))
        thread.start()

    def _on_confidence_loaded(self, model_id: str | None, confidence_row, *, generation: int | None = None) -> None:
        if generation is not None and int(generation) != int(self._confidence_request_generation):
            return
        if self._loading_confidence_model_id is not None and model_id != self._loading_confidence_model_id:
            return
        if model_id is None or confidence_row is None:
            return
        (self._payload.setdefault("model_confidence", {}))[model_id] = confidence_row
        self._invalidate_caches_preserving_attention()
        self._set_confidence_loading_state(False)
        self._refresh_scene(reset_view=False)
        self._refresh_info()

    def _invalidate_caches_preserving_attention(self) -> None:
        preserved_derived = {
            key: value
            for key, value in self._derived_cache.items()
            if isinstance(key, tuple) and key and str(key[0]).startswith("attention_issues")
        }
        preserved_overlay = {
            key: value
            for key, value in self._overlay_cache.items()
            if isinstance(key, tuple) and key and str(key[0]) == "attention_issues_pixmap"
        }
        self._derived_cache.clear()
        self._overlay_cache.clear()
        self._derived_cache.update(preserved_derived)
        self._overlay_cache.update(preserved_overlay)

    def _attention_compute_mode(self) -> str:
        from ..infra.services import default_settings

        settings = default_settings()
        return normalize_attention_compute_mode(
            settings.value(SETTINGS_ATTENTION_COMPUTE_MODE_KEY, DEFAULT_ATTENTION_COMPUTE_MODE, str)
        )

    def _ensure_confidence_ready(self) -> None:
        if not self._result_kind_requires_confidence():
            return
        model_id = self._confidence_model_id()
        if model_id is None or self._payload_loading:
            return
        self._start_confidence_loading(model_id)

    def _apply_selected_model(self, model_id: str | None) -> None:
        probabilities = self._payload.get("model_probabilities") or {}
        masks = self._payload.get("model_masks") or {}
        selected_model_id = model_id if model_id in probabilities else (next(iter(probabilities.keys()), None))
        fallback_prob = (
            np.zeros_like(next(iter(probabilities.values()))) if probabilities else np.zeros((1, 1), dtype=np.float32)
        )
        selected_prob = probabilities.get(selected_model_id, fallback_prob)
        selected_mask = masks.get(selected_model_id, np.asarray(selected_prob >= 0.5, dtype=bool))
        self._payload["selected_model_id"] = selected_model_id
        self._payload["selected_prob"] = np.asarray(selected_prob, dtype=np.float32)
        self._payload["selected_mask"] = np.asarray(selected_mask, dtype=bool)

    def _selected_model_for_current_comparison(self) -> str | None:
        preferred_model_id = str(self._preferred_model_id or "")
        model_ids = [spec.model_id for spec in self._build_result.model_specs]
        if preferred_model_id and preferred_model_id in model_ids:
            return preferred_model_id
        if model_ids:
            return model_ids[0]
        _preset_key, first_key, second_key = self._current_comparison_tuple()
        for source_key in (first_key, second_key):
            _source_kind, model_id = self._decode_model_source_key(source_key)
            if model_id is not None:
                return model_id
        return self._build_result.model_specs[0].model_id if self._build_result.model_specs else None

    def _preferred_confidence_model_id(self) -> str | None:
        metric_key = str(self._preferred_metric_key or "")
        if "::" not in metric_key:
            return None
        family, model_id = metric_key.split("::", 1)
        if family in {
            "model_confidence",
            "model_output_confidence",
            "model_uncertain_fraction",
            "model_point_contrast",
        }:
            return model_id
        return None

    def _confidence_model_id(self) -> str | None:
        preferred_model_id = self._preferred_confidence_model_id()
        if preferred_model_id:
            return preferred_model_id
        return self._selected_model_for_current_comparison()

    def _confidence_metrics_for_model(self, model_id: str | None):
        if model_id is None:
            return None
        return (self._payload.get("model_confidence") or {}).get(model_id)

    def _model_confidence_output_available(self, model_id: str | None) -> bool:
        if model_id is None:
            return False
        availability = self._payload.get("model_confidence_output_available")
        if isinstance(availability, dict) and model_id in availability:
            return bool(availability.get(model_id))
        return bool((getattr(self._record, "model_prob_paths", {}) or {}).get(model_id))

    def _model_threshold(self, model_id: str | None) -> float:
        if model_id is None:
            return 0.5
        for spec in self._build_result.model_specs:
            if spec.model_id == model_id:
                return float(spec.threshold)
        return 0.5

    def _polygon_confidence_render_data(self, model_id: str | None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        cache_key = ("polygon_confidence_render", model_id)
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, tuple) and len(cached) == 3:
            return cached
        if model_id is None:
            return None
        # Prefer uploaded confidence JPEG probabilities; mask soft-map is only a fallback.
        model_probability = None
        if self._model_confidence_output_available(model_id):
            output_probabilities = self._payload.get("model_output_probabilities") or {}
            if isinstance(output_probabilities, dict):
                model_probability = output_probabilities.get(model_id)
        if model_probability is None:
            model_probabilities = self._payload.get("model_probabilities") or {}
            model_probability = model_probabilities.get(model_id)
        if model_probability is None:
            return None
        probability = np.clip(np.asarray(model_probability, dtype=np.float32), 0.0, 1.0)
        if probability.ndim != 2 or probability.size == 0:
            return None
        source_mask = None
        model_masks = self._payload.get("model_masks") or {}
        model_mask = model_masks.get(model_id)
        if model_mask is not None:
            source_mask = np.asarray(model_mask, dtype=bool)
        if source_mask is None:
            source_mask = np.asarray(probability >= self._model_threshold(model_id), dtype=bool)
        strong_mask = np.asarray(source_mask, dtype=bool)
        if strong_mask.shape != probability.shape:
            strong_mask = np.zeros_like(probability, dtype=bool)
        support_weights = _support_weights_from_probability(probability, POLYGON_SUPPORT_THRESHOLD)
        support_mask = np.asarray(support_weights > 0.0, dtype=bool)
        if not np.any(support_mask):
            support_mask = strong_mask
        display_confidence = _confidence_display_map_from_probability(
            probability,
            support_mask=support_mask,
            support_threshold=POLYGON_SUPPORT_THRESHOLD,
        )
        result = (
            np.asarray(display_confidence, dtype=np.float32),
            np.asarray(support_weights, dtype=np.float32),
            np.asarray(support_mask, dtype=bool),
        )
        self._derived_cache[cache_key] = result
        return result

    def _confidence_bad_area_threshold(self) -> float:
        delta = float(self._payload.get("confidence_uncertainty_delta") or MODEL_CONFIDENCE_UNCERTAIN_DELTA)
        if not np.isfinite(delta):
            return float(DEFAULT_CONFIDENCE_BAD_AREA_THRESHOLD)
        return float(np.clip(1.0 - 2.0 * max(0.0, delta), 0.0, 0.999))

    def _model_output_uncertainty_map(self, model_id: str | None) -> np.ndarray:
        if model_id is None:
            return np.zeros_like(self._base_array(), dtype=np.float32)
        if not self._model_confidence_output_available(model_id):
            return np.zeros_like(self._base_array(), dtype=np.float32)
        probabilities = self._payload.get("model_output_probabilities") or {}
        confidence_map = probabilities.get(model_id)
        if confidence_map is None:
            return np.zeros_like(self._base_array(), dtype=np.float32)
        values = np.asarray(confidence_map, dtype=np.float32)
        crop_rect = None
        if crop_rect is not None:
            values = np.asarray(self._crop_ndarray(values, crop_rect), dtype=np.float32)
        return build_model_uncertainty(values)

    def _algorithmic_uncertainty_map(self, model_id: str | None) -> np.ndarray:
        if model_id is None:
            return np.zeros_like(self._base_array(), dtype=np.float32)
        if self._is_point_geometry():
            point_map = self._source_point_map(f"model:{model_id}")
            source = np.asarray(point_map, dtype=np.float32) if point_map is not None else None
        else:
            masks = self._payload.get("model_masks") or {}
            source = masks.get(model_id)
        if source is None:
            return np.zeros_like(self._base_array(), dtype=np.float32)
        values = np.asarray(source, dtype=np.float32)
        crop_rect = None
        if crop_rect is not None:
            values = np.asarray(self._crop_ndarray(values, crop_rect), dtype=np.float32)
        return build_algorithmic_uncertainty(
            values, boundary_radius=float(self._payload.get("boundary_radius") or 1.0) + 2.0
        )

    def _bad_area_intensity_pixmap(
        self, intensity: np.ndarray, color: QColor, *, alpha_scale: float = 245.0
    ) -> QPixmap:
        alpha = np.clip(np.asarray(intensity, dtype=np.float32), 0.0, 1.0)
        if alpha.ndim != 2 or alpha.size == 0:
            return QPixmap()
        height, width = alpha.shape
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        rgba[..., 0] = color.red()
        rgba[..., 1] = color.green()
        rgba[..., 2] = color.blue()
        rgba[..., 3] = np.clip(np.round(alpha * float(alpha_scale)), 0.0, 255.0).astype(np.uint8)
        image = QImage(rgba.data, width, height, int(rgba.strides[0]), QImage.Format.Format_RGBA8888).copy()
        return QPixmap.fromImage(image)

    def _confidence_bad_areas_pixmap(self, model_id: str | None) -> QPixmap:
        threshold = self._confidence_bad_area_threshold()
        cache_key = (
            "confidence_bad_areas",
            model_id,
            round(float(threshold), 4),
            None,
        )
        cached = self._overlay_cache.get(cache_key)
        if cached is not None:
            return cached
        uncertainty = self._model_output_uncertainty_map(model_id)
        intensity = confidence_bad_area_intensity(uncertainty, threshold=threshold)
        if not self._is_point_geometry():
            output_mask = self._output_mask_for_model(model_id)
            if output_mask is not None and output_mask.shape == intensity.shape:
                intensity = np.asarray(intensity, dtype=np.float32) * np.asarray(
                    self._result_confidence_interior_weight(output_mask),
                    dtype=np.float32,
                )
        pixmap = self._bad_area_intensity_pixmap(intensity, QColor(255, 48, 80, 255), alpha_scale=250.0)
        self._overlay_cache[cache_key] = pixmap
        return pixmap

    def _confidence_mix_pixmap(self, model_id: str | None) -> QPixmap:
        threshold = self._confidence_bad_area_threshold()
        cache_key = (
            "confidence_mix",
            model_id,
            round(float(threshold), 4),
            None,
        )
        cached = self._overlay_cache.get(cache_key)
        if cached is not None:
            return cached
        algorithmic_uncertainty = self._algorithmic_uncertainty_map(model_id)
        model_uncertainty = self._model_output_uncertainty_map(model_id)
        combined = combine_uncertainty_maps(
            algorithmic_uncertainty,
            model_uncertainty,
            algorithmic_threshold=threshold,
            model_threshold=threshold,
        )
        agreement = np.asarray(combined.agreement, dtype=np.float32)
        algorithmic_only = np.asarray(combined.algorithmic_only, dtype=np.float32)
        model_only = np.asarray(combined.model_only, dtype=np.float32)
        if agreement.ndim != 2 or agreement.size == 0:
            return QPixmap()
        height, width = agreement.shape
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        both_color = np.asarray([255.0, 216.0, 32.0], dtype=np.float32)
        algorithmic_color = np.asarray([0.0, 210.0, 255.0], dtype=np.float32)
        model_color = np.asarray([255.0, 0.0, 160.0], dtype=np.float32)
        both_weight = 1.45 * agreement
        algorithmic_weight = 0.85 * algorithmic_only
        model_weight = 0.95 * model_only
        total = both_weight + algorithmic_weight + model_weight
        active = total > 1e-6
        red = np.zeros_like(total, dtype=np.float32)
        green = np.zeros_like(total, dtype=np.float32)
        blue = np.zeros_like(total, dtype=np.float32)
        red[active] = (
            both_weight[active] * both_color[0]
            + algorithmic_weight[active] * algorithmic_color[0]
            + model_weight[active] * model_color[0]
        ) / total[active]
        green[active] = (
            both_weight[active] * both_color[1]
            + algorithmic_weight[active] * algorithmic_color[1]
            + model_weight[active] * model_color[1]
        ) / total[active]
        blue[active] = (
            both_weight[active] * both_color[2]
            + algorithmic_weight[active] * algorithmic_color[2]
            + model_weight[active] * model_color[2]
        ) / total[active]
        alpha = np.clip(0.95 * agreement + 0.62 * algorithmic_only + 0.68 * model_only, 0.0, 1.0)
        rgba[..., 0] = np.clip(np.round(red), 0.0, 255.0).astype(np.uint8)
        rgba[..., 1] = np.clip(np.round(green), 0.0, 255.0).astype(np.uint8)
        rgba[..., 2] = np.clip(np.round(blue), 0.0, 255.0).astype(np.uint8)
        rgba[..., 3] = np.clip(np.round(alpha * 255.0), 0.0, 255.0).astype(np.uint8)
        image = QImage(rgba.data, width, height, int(rgba.strides[0]), QImage.Format.Format_RGBA8888).copy()
        pixmap = QPixmap.fromImage(image)
        self._overlay_cache[cache_key] = pixmap
        return pixmap

    def _result_confidence_interior_weight(self, mask: np.ndarray) -> np.ndarray:
        mask_bool = np.asarray(mask, dtype=bool)
        if mask_bool.ndim != 2 or mask_bool.size == 0 or not np.any(mask_bool):
            return np.zeros_like(mask_bool, dtype=np.float32)
        distance_inside = np.asarray(_distance_transform(mask_bool), dtype=np.float32)
        weight = np.clip((distance_inside - 1.0) / 2.5, 0.0, 1.0)
        return np.asarray(weight * np.asarray(mask_bool, dtype=np.float32), dtype=np.float32)

    def _result_confidence_focus_intensity(self, raw: np.ndarray, support: np.ndarray) -> np.ndarray:
        values = np.clip(np.asarray(raw, dtype=np.float32) * np.asarray(support, dtype=np.float32), 0.0, 1.0)
        return np.clip((values - 0.06) / 0.94, 0.0, 1.0)

    def _result_confidence_diagnostic_intensity(self, model_id: str | None, kind: str) -> np.ndarray:
        cache_key = ("result_confidence_diagnostic", model_id, kind, None)
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, np.ndarray):
            return cached
        base = self._base_array()
        output_mask = self._output_mask_for_model(model_id)
        probabilities = self._payload.get("model_output_probabilities") or {}
        confidence_map = probabilities.get(model_id) if model_id is not None else None
        if output_mask is None or confidence_map is None:
            intensity = np.zeros_like(base, dtype=np.float32)
            self._derived_cache[cache_key] = intensity
            return intensity
        confidence = np.clip(np.asarray(confidence_map, dtype=np.float32), 0.0, 1.0)
        crop_rect = None
        if crop_rect is not None:
            confidence = np.asarray(self._crop_ndarray(confidence, crop_rect), dtype=np.float32)
        if confidence.shape != output_mask.shape:
            intensity = np.zeros_like(output_mask, dtype=np.float32)
            self._derived_cache[cache_key] = intensity
            return intensity
        uncertainty = build_model_uncertainty(confidence)
        low_confidence = 1.0 - confidence
        interior = self._result_confidence_interior_weight(output_mask)
        if kind == "result_confidence_bad_inside":
            intensity = self._result_confidence_focus_intensity(np.maximum(uncertainty, low_confidence), interior)
        elif kind == "result_confidence_conflict":
            intensity = self._result_confidence_focus_intensity(low_confidence, interior)
        else:
            boundary = np.asarray(_boundary_mask(output_mask), dtype=bool)
            radius = 5 if kind == "result_confidence_transition_uncertainty" else 2
            band = self._binary_dilate(boundary, radius)
            intensity = np.asarray(band, dtype=np.float32) * uncertainty
        intensity = np.clip(np.asarray(intensity, dtype=np.float32), 0.0, 1.0)
        self._derived_cache[cache_key] = intensity
        return intensity

    def _result_confidence_diagnostic_pixmap(self, model_id: str | None, kind: str) -> QPixmap:
        color_by_kind = {
            "result_confidence_bad_inside": QColor(255, 48, 80, 255),
            "result_confidence_boundary_uncertainty": QColor(255, 216, 32, 255),
            "result_confidence_conflict": QColor(255, 0, 160, 255),
            "result_confidence_transition_uncertainty": QColor(0, 210, 255, 255),
        }
        cache_key = (
            "result_confidence_diagnostic_pixmap",
            model_id,
            kind,
            None,
        )
        cached = self._overlay_cache.get(cache_key)
        if cached is not None:
            return cached
        intensity = self._result_confidence_diagnostic_intensity(model_id, kind)
        pixmap = self._bad_area_intensity_pixmap(
            intensity,
            color_by_kind.get(kind, QColor(255, 48, 80, 255)),
            alpha_scale=250.0,
        )
        self._overlay_cache[cache_key] = pixmap
        return pixmap

    def _confidence_color(self, value: float) -> tuple[int, int, int]:
        score = float(max(0.0, min(1.0, value)))
        if score <= 0.5:
            factor = score / 0.5
            return 255, int(round(200.0 * factor + 40.0)), 48
        factor = (score - 0.5) / 0.5
        return int(round(255.0 * (1.0 - factor))), 220, 70

    def _confidence_color_arrays(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        score = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
        red = np.empty(score.shape, dtype=np.uint8)
        green = np.empty(score.shape, dtype=np.uint8)
        blue = np.empty(score.shape, dtype=np.uint8)
        low_mask = score <= 0.5
        if np.any(low_mask):
            factor = np.clip(score[low_mask] / 0.5, 0.0, 1.0)
            red[low_mask] = 255
            green[low_mask] = np.clip(np.round(200.0 * factor + 40.0), 0.0, 255.0).astype(np.uint8)
            blue[low_mask] = 48
        high_mask = ~low_mask
        if np.any(high_mask):
            factor = np.clip((score[high_mask] - 0.5) / 0.5, 0.0, 1.0)
            red[high_mask] = np.clip(np.round(255.0 * (1.0 - factor)), 0.0, 255.0).astype(np.uint8)
            green[high_mask] = 220
            blue[high_mask] = 70
        return red, green, blue

    def _point_object_confidence_overlay_pixmap(self, model_id: str | None) -> QPixmap:
        cache_key = ("point_confidence", model_id, None)
        cached = self._overlay_cache.get(cache_key)
        if cached is not None:
            return cached
        if model_id is None:
            return QPixmap()
        confidence_row = self._confidence_metrics_for_model(model_id)
        if confidence_row is None:
            return QPixmap()
        objects = tuple(getattr(confidence_row, "objects", ()))
        crop_rect = None
        x_offset = 0.0
        y_offset = 0.0
        if crop_rect is not None:
            x0 = float(crop_rect.left())
            y0 = float(crop_rect.top())
            x1 = float(crop_rect.right())
            y1 = float(crop_rect.bottom())
            x_offset = x0
            y_offset = y0
            objects = tuple(
                point_row
                for point_row in objects
                if x0 <= float(getattr(point_row, "x", 0.0)) <= x1 and y0 <= float(getattr(point_row, "y", 0.0)) <= y1
            )
        if not objects:
            return QPixmap()
        base = self._base_array()
        height, width = base.shape
        pixmap = QPixmap(width, height)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for point_row in objects:
            score = float(getattr(point_row, "local_confidence", getattr(point_row, "center_confidence", 0.0)))
            red, green, blue = self._confidence_color(score)
            point_probability = float(getattr(point_row, "point_probability", 0.0))
            support_weight = (
                float(
                    max(
                        0.0,
                        min(
                            1.0,
                            (point_probability - float(POINT_SUPPORT_THRESHOLD))
                            / max(1e-8, 1.0 - float(POINT_SUPPORT_THRESHOLD)),
                        ),
                    )
                )
                if point_probability >= float(POINT_SUPPORT_THRESHOLD)
                else 0.0
            )
            color = QColor(red, green, blue, int(round(80.0 + 175.0 * support_weight)))
            radius = max(2, int(round(float(getattr(point_row, "radius", 1.0)) + 1.0 + 1.5 * score)))
            painter.setPen(QPen(color, 1.4))
            painter.setBrush(color)
            x = int(round(float(getattr(point_row, "x", 0.0)) - x_offset))
            y = int(round(float(getattr(point_row, "y", 0.0)) - y_offset))
            painter.drawEllipse(x - radius, y - radius, radius * 2, radius * 2)
        painter.end()
        self._overlay_cache[cache_key] = pixmap
        return pixmap

    def _confidence_source_grayscale(self, model_id: str | None) -> np.ndarray | None:
        """Return the uploaded confidence JPEG as grayscale, when available."""

        if model_id is None:
            return None
        cache_key = ("confidence_source_gray", model_id)
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, np.ndarray):
            return cached
        values: np.ndarray | None = None
        if self._model_confidence_output_available(model_id):
            output_probabilities = self._payload.get("model_output_probabilities") or {}
            if isinstance(output_probabilities, dict) and model_id in output_probabilities:
                candidate = np.asarray(output_probabilities.get(model_id), dtype=np.float32)
                if candidate.ndim == 2 and candidate.size > 0:
                    values = np.clip(np.rint(np.clip(candidate, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
        if values is None:
            path_text = str((getattr(self._record, "model_prob_paths", {}) or {}).get(model_id) or "")
            if path_text:
                try:
                    values = np.asarray(load_grayscale_image(Path(path_text)), dtype=np.uint8)
                except (OSError, TypeError, ValueError, RuntimeError) as error:
                    _LOGGER.warning("Could not load confidence source %s: %s", path_text, error)
                    values = None
        if values is None or values.ndim != 2 or values.size == 0:
            return None
        base = self._base_array()
        if tuple(values.shape) != tuple(base.shape):
            values = np.asarray(resize_grayscale_image(values, base.shape), dtype=np.uint8)
        self._derived_cache[cache_key] = values
        return values

    def _confidence_overlay_pixmap(self, model_id: str | None) -> QPixmap:
        crop_rect = None
        cache_key = ("confidence_frame_overlay", model_id, "source_jpeg" if self._model_confidence_output_available(model_id) else "derived")
        cached = self._overlay_cache.get(cache_key)
        if cached is not None:
            return cached
        if model_id is None:
            return QPixmap()
        if self._is_point_geometry():
            confidence_pixmap = self._point_object_confidence_overlay_pixmap(model_id)
            if not confidence_pixmap.isNull():
                self._overlay_cache[cache_key] = confidence_pixmap
                return confidence_pixmap
        # Show the uploaded confidence JPEG as-is when present (not a binary mask proxy).
        source_gray = self._confidence_source_grayscale(model_id)
        if source_gray is not None:
            pixmap = self._grayscale_to_pixmap(source_gray)
            self._overlay_cache[cache_key] = pixmap
            return pixmap
        render_data = self._polygon_confidence_render_data(model_id)
        if render_data is None:
            return QPixmap()
        confidence_map, support_weights, support_mask = render_data
        if crop_rect is not None:
            confidence_map = np.asarray(
                self._crop_ndarray(np.asarray(confidence_map, dtype=np.float32), crop_rect), dtype=np.float32
            )
            support_weights = np.asarray(
                self._crop_ndarray(np.asarray(support_weights, dtype=np.float32), crop_rect), dtype=np.float32
            )
            support_mask = np.asarray(self._crop_ndarray(np.asarray(support_mask, dtype=bool), crop_rect), dtype=bool)
        height, width = confidence_map.shape
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        red, green, blue = self._confidence_color_arrays(confidence_map)
        final_alpha = np.clip(np.round(235.0 * support_weights), 0.0, 255.0).astype(np.uint8)
        rgba[..., 0][support_mask] = red[support_mask]
        rgba[..., 1][support_mask] = green[support_mask]
        rgba[..., 2][support_mask] = blue[support_mask]
        rgba[..., 3][support_mask] = final_alpha[support_mask]
        image = QImage(rgba.data, width, height, int(rgba.strides[0]), QImage.Format.Format_RGBA8888).copy()
        pixmap = QPixmap.fromImage(image)
        self._overlay_cache[cache_key] = pixmap
        return pixmap

    def _comparison_model_ids(self) -> list[str]:
        _preset_key, first_key, second_key = self._current_comparison_tuple()
        result: list[str] = []
        for source_key in (first_key, second_key):
            _source_kind, model_id = self._decode_model_source_key(source_key)
            if model_id is not None and model_id not in result:
                result.append(model_id)
        return result

    def _pairwise_comparison_entry(
        self, model_a_id: str | None, model_b_id: str | None
    ) -> dict[str, float | str] | None:
        if not model_a_id or not model_b_id:
            return None
        pairwise = self._payload.get("pairwise_model_comparisons") or ()
        for row in pairwise:
            left = str(row.get("model_a", ""))
            right = str(row.get("model_b", ""))
            if {left, right} == {str(model_a_id), str(model_b_id)}:
                return row
        return None

    def _selected_comparison_score_info(self) -> tuple[str, float | None, list[str]]:
        if self._selected_result_kind() == "grid_cell_defects":
            result = self._grid_cell_analysis_result()
            bad_cells = int(getattr(result, "bad_cells", 0))
            lines = [
                f"severity_level: {getattr(result, 'severity_level', '-')}",
                *(
                    ["нет файла модели"]
                    if str(getattr(result, "model_file_status", "") or "") == "missing"
                    else []
                ),
                f"total_cells: {int(getattr(result, 'total_expected_cells', 0))}",
                f"detected_cells: {int(getattr(result, 'detected_cells', 0))}",
                f"normal_cells: {int(getattr(result, 'normal_cells', 0))}",
                f"bad_cells: {bad_cells}",
            ]
            return "Cell damage score", float(getattr(result, "damage_score", 0.0)), lines
        model_ids = self._comparison_model_ids()
        group_key = self._current_comparison_group()
        preferred_confidence_model = self._preferred_confidence_model_id()
        if preferred_confidence_model is None and self._selected_result_kind() == "confidence":
            preferred_confidence_model = self._confidence_model_id()
        if preferred_confidence_model is not None:
            confidence_row = self._confidence_metrics_for_model(preferred_confidence_model)
            if confidence_row is not None:
                if hasattr(confidence_row, "mean_object_confidence"):
                    lines = [
                        f"frame_uncertainty_score: {float(getattr(confidence_row, 'frame_uncertainty_score', 0.0)):.4f}",
                        f"mean_uncertainty: {float(getattr(confidence_row, 'mean_uncertainty', 0.0)):.4f}",
                        f"low_conf_fraction: {float(getattr(confidence_row, 'low_conf_fraction', 0.0)):.4f}",
                        f"worst_tail_uncertainty: {float(getattr(confidence_row, 'worst_tail_uncertainty', 0.0)):.4f}",
                        f"largest_low_conf_component: {float(getattr(confidence_row, 'largest_low_conf_component', 0.0)):.4f}",
                        f"mean_frame_confidence: {float(getattr(confidence_row, 'mean_object_confidence', 0.0)):.4f}",
                        f"mean_frame_probability: {float(getattr(confidence_row, 'mean_object_probability', 0.0)):.4f}",
                        f"uncertain_fraction: {float(getattr(confidence_row, 'uncertain_fraction', 0.0)):.4f}",
                        f"uncertain_support_fraction: {float(getattr(confidence_row, 'uncertain_support_fraction', 0.0)):.4f}",
                        f"top_uncertainty_mean: {float(getattr(confidence_row, 'top_uncertainty_mean', 0.0)):.4f}",
                        f"largest_uncertain_region_fraction: {float(getattr(confidence_row, 'largest_uncertain_region_fraction', 0.0)):.4f}",
                        f"focus_area_fraction: {float(getattr(confidence_row, 'object_area_fraction', 0.0)):.4f}",
                    ]
                    return (
                        self._t("details.frame_score"),
                        float(getattr(confidence_row, "frame_uncertainty_score", 0.0)),
                        lines,
                    )
                lines = [
                    f"frame_uncertainty_score: {float(getattr(confidence_row, 'frame_uncertainty_score', 0.0)):.4f}",
                    f"mean_uncertainty: {float(getattr(confidence_row, 'mean_uncertainty', 0.0)):.4f}",
                    f"low_conf_fraction: {float(getattr(confidence_row, 'low_conf_fraction', 0.0)):.4f}",
                    f"worst_tail_uncertainty: {float(getattr(confidence_row, 'worst_tail_uncertainty', 0.0)):.4f}",
                    f"largest_low_conf_component: {float(getattr(confidence_row, 'largest_low_conf_component', 0.0)):.4f}",
                    f"mean_point_confidence: {float(getattr(confidence_row, 'mean_point_confidence', 0.0)):.4f}",
                    f"mean_center_confidence: {float(getattr(confidence_row, 'mean_center_confidence', 0.0)):.4f}",
                    f"mean_local_confidence: {float(getattr(confidence_row, 'mean_local_confidence', 0.0)):.4f}",
                    f"mean_point_probability: {float(getattr(confidence_row, 'mean_point_probability', 0.0)):.4f}",
                    f"uncertain_support_fraction: {float(getattr(confidence_row, 'uncertain_support_fraction', 0.0)):.4f}",
                    f"top_uncertainty_mean: {float(getattr(confidence_row, 'top_uncertainty_mean', 0.0)):.4f}",
                    f"largest_uncertain_region_fraction: {float(getattr(confidence_row, 'largest_uncertain_region_fraction', 0.0)):.4f}",
                    f"mean_point_contrast: {float(getattr(confidence_row, 'mean_point_contrast', 0.0)):.4f}",
                    f"point_count: {int(getattr(confidence_row, 'point_count', 0))}",
                ]
                return (
                    self._t("details.frame_score"),
                    float(getattr(confidence_row, "frame_uncertainty_score", 0.0)),
                    lines,
                )
            quick = self._quick_confidence_score(preferred_confidence_model)
            if quick is not None:
                if self._is_point_geometry():
                    lines = [
                        f"frame_uncertainty_score: {quick['frame_uncertainty_score']:.4f}",
                        f"mean_uncertainty: {quick['mean_uncertainty']:.4f}",
                        f"low_conf_fraction: {quick['low_conf_fraction']:.4f}",
                        f"worst_tail_uncertainty: {quick['worst_tail_uncertainty']:.4f}",
                        f"largest_low_conf_component: {quick['largest_low_conf_component']:.4f}",
                        f"mean_point_confidence: {quick['mean_confidence']:.4f}",
                        f"mean_point_probability: {quick['mean_probability']:.4f}",
                        f"uncertain_fraction: {quick['uncertain_fraction']:.4f}",
                        f"uncertain_support_fraction: {quick['uncertain_support_fraction']:.4f}",
                        f"top_uncertainty_mean: {quick['top_uncertainty_mean']:.4f}",
                        f"largest_uncertain_region_fraction: {quick['largest_uncertain_region_fraction']:.4f}",
                        f"object_area_fraction: {quick['focus_fraction']:.4f}",
                    ]
                    return self._t("details.frame_score"), float(quick["frame_uncertainty_score"]), lines
                lines = [
                    f"frame_uncertainty_score: {quick['frame_uncertainty_score']:.4f}",
                    f"mean_uncertainty: {quick['mean_uncertainty']:.4f}",
                    f"low_conf_fraction: {quick['low_conf_fraction']:.4f}",
                    f"worst_tail_uncertainty: {quick['worst_tail_uncertainty']:.4f}",
                    f"largest_low_conf_component: {quick['largest_low_conf_component']:.4f}",
                    f"mean_frame_confidence: {quick['mean_confidence']:.4f}",
                    f"mean_frame_probability: {quick['mean_probability']:.4f}",
                    f"uncertain_fraction: {quick['uncertain_fraction']:.4f}",
                    f"uncertain_support_fraction: {quick['uncertain_support_fraction']:.4f}",
                    f"top_uncertainty_mean: {quick['top_uncertainty_mean']:.4f}",
                    f"largest_uncertain_region_fraction: {quick['largest_uncertain_region_fraction']:.4f}",
                    f"focus_area_fraction: {quick['focus_fraction']:.4f}",
                ]
                return self._t("details.frame_score"), float(quick["frame_uncertainty_score"]), lines
        if group_key == "model_model":
            if len(model_ids) >= 2:
                pairwise = self._pairwise_comparison_entry(model_ids[0], model_ids[1])
                if pairwise is not None:
                    active_kind = self._selected_result_kind()
                    if active_kind in {"iou", "dice", "bce"}:
                        metric_label_map = {
                            "iou": self._t("details.iou_overlap"),
                            "dice": self._t("details.dice_overlap"),
                            "bce": self._t("details.bce_heatmap"),
                        }
                        metric_lines = [
                            f"active iou: {float(pairwise.get('iou', 0.0)):.4f}",
                            f"active dice: {float(pairwise.get('dice', 0.0)):.4f}",
                            f"active bce: {float(pairwise.get('bce', 0.0)):.4f}",
                            f"active soft_dice: {float(pairwise.get('soft_dice', 0.0)):.4f}",
                            f"active soft_iou: {float(pairwise.get('soft_iou', 0.0)):.4f}",
                            f"active ssim: {float(pairwise.get('ssim', 0.0)):.4f}",
                        ]
                        return (
                            metric_label_map[active_kind],
                            float(pairwise.get(active_kind, 0.0)),
                            metric_lines,
                        )
                    score = float(pairwise.get("agreement_score", 0.0))
                    if self._is_point_geometry():
                        return (
                            self._t("details.frame_score"),
                            score,
                            [
                                f"active precision: {float(pairwise.get('precision', 0.0)):.4f}",
                                f"active recall: {float(pairwise.get('recall', 0.0)):.4f}",
                                f"active f1_at_r: {float(pairwise.get('f1', 0.0)):.4f}",
                                f"active mean_localization_error: {float(pairwise.get('mean_localization_error', 0.0)):.4f}",
                                f"active localization_agreement: {float(pairwise.get('localization_agreement', 0.0)):.4f}",
                                f"active count_agreement: {float(pairwise.get('count_agreement', 0.0)):.4f}",
                            ],
                        )
                    return (
                        self._t("details.frame_score"),
                        score,
                        [
                            f"active soft_dice: {float(pairwise.get('soft_dice', 0.0)):.4f}",
                            f"active soft_iou: {float(pairwise.get('soft_iou', 0.0)):.4f}",
                            f"active ssim: {float(pairwise.get('ssim', 0.0)):.4f}",
                            f"active dice: {float(pairwise.get('dice', 0.0)):.4f}",
                            f"active iou: {float(pairwise.get('iou', 0.0)):.4f}",
                            f"active hausdorff_distance: {float(pairwise.get('hausdorff_distance', 0.0)):.4f}",
                            f"active centroid_distance: {float(pairwise.get('centroid_distance', 0.0)):.4f}",
                            f"auxiliary mae: {float(pairwise.get('mae', 0.0)):.4f}",
                            f"auxiliary rmse: {float(pairwise.get('rmse', 0.0)):.4f}",
                            f"auxiliary count_agreement: {float(pairwise.get('count_agreement', 0.0)):.4f}",
                        ],
                    )
            return self._t("details.frame_score"), None, [self._t("details.score_unavailable")]
        return self._t("details.frame_score"), None, []

    def _on_model_a_changed(self, *_args) -> None:
        self._refresh_scene(reset_view=False)
        self._refresh_info()
        self._ensure_confidence_ready()
        self._store_view_settings()

    def _on_model_pair_changed(self, *_args) -> None:
        self._apply_selected_model(self._selected_model_for_current_comparison())
        self._refresh_scene(reset_view=False)
        self._refresh_info()
        self._ensure_confidence_ready()
        self._store_view_settings()

    def _refresh_result_from_controls(self, *_args) -> None:
        self._refresh_result_layer()
        self._refresh_dynamic_labels()
        self._update_result_controls()
        self._update_layer_states()
        self._refresh_info()
        if self._result_kind_requires_confidence():
            self._ensure_confidence_ready()
        else:
            self._set_confidence_loading_state(False)
        self._store_view_settings()

    def _refresh_scene_from_controls(self, *_args) -> None:
        self._refresh_scene(reset_view=False)
        self._refresh_info()
        if self._result_kind_requires_confidence():
            self._ensure_confidence_ready()
        else:
            self._set_confidence_loading_state(False)
        source_mode = self._selected_layer_view() == "source"
        self.first_color.setEnabled(not source_mode)
        self.second_color.setEnabled(not source_mode)
        self._store_view_settings()

    def _set_confidence_loading_state(self, active: bool, model_id: str | None = None) -> None:
        if not active:
            self.confidence_loading_label.setVisible(False)
            self.confidence_loading_bar.setVisible(False)
            return
        name = self._model_display_name(model_id) if model_id is not None else "model"
        self.confidence_loading_label.setText(f"Loading confidence: {name}")
        self.confidence_loading_label.setVisible(True)
        self.confidence_loading_bar.setVisible(True)

    def _selected_layer_view(self) -> str:
        return str(self.layer_view_combo.currentData() or "binary")

    def _crop_ndarray(self, array: np.ndarray, rect: QRectF | None) -> np.ndarray:
        if rect is None:
            return array
        if not isinstance(array, np.ndarray) or array.ndim < 2:
            return array
        left = max(0, int(np.floor(float(rect.left()))))
        top = max(0, int(np.floor(float(rect.top()))))
        right = min(int(array.shape[1]), int(np.ceil(float(rect.right()))))
        bottom = min(int(array.shape[0]), int(np.ceil(float(rect.bottom()))))
        if right <= left or bottom <= top:
            return array[:0, :0]
        if array.ndim == 2:
            return array[top:bottom, left:right]
        return array[top:bottom, left:right, ...]

    def _full_base_array(self) -> np.ndarray:
        cache_key = ("base_array", str(self._payload.get("selected_model_id") or ""))
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, np.ndarray):
            return cached
        original = self._payload.get("original_gray")
        if original is not None:
            base_array = np.asarray(original, dtype=np.uint8)
            if base_array.size > 0:
                self._derived_cache[cache_key] = base_array
                return base_array
        selected_prob = np.asarray(self._payload.get("selected_prob"), dtype=np.float32)
        if selected_prob.ndim == 2 and selected_prob.size > 0:
            base_array = np.clip(np.rint(selected_prob * 255.0), 0, 255).astype(np.uint8)
            self._derived_cache[cache_key] = base_array
            return base_array
        fallback = np.zeros((1, 1), dtype=np.uint8)
        self._derived_cache[cache_key] = fallback
        return fallback

    def _base_array(self) -> np.ndarray:
        return self._full_base_array()

    def _grid_has_original(self) -> bool:
        """True when an original/base photo is available for the grid detail base layer."""

        original = str(getattr(self._record, "original_path", "") or getattr(self._record, "base_path", "") or "")
        if not original:
            return False
        try:
            if not Path(original).is_file():
                return False
        except OSError:
            return False
        display = str(self._grid_inspection_source_path or "")
        if not display:
            return True
        try:
            return Path(display).resolve() == Path(original).resolve()
        except OSError:
            return display == original

    def _base_hold_available(self) -> bool:
        if self._selected_result_kind() == "grid_cell_defects":
            # Middle-click swaps original → model output; only useful when original is the base.
            return self._grid_has_original() and bool(self._grid_model_output_path())
        if self._payload.get("original_gray") is not None:
            return True
        return False

    def _activate_context_hold(self) -> None:
        if not self._base_hold_available():
            return
        if self._selected_result_kind() == "grid_cell_defects":
            self._hold_preview_mode = "grid_model_output"
            self._hold_preview_pixmap = self._grid_model_output_pixmap()
            self._legacy_base_hold_active = True
            self._update_layer_states()
            return
        self._hold_preview_mode = "base"
        self._activate_base_hold()

    def _grid_mark_status_visible(self, status: str) -> bool:
        if status == "normal":
            return bool(self.grid_normal_visible.isChecked())
        if status in {"suspicious", "artifact", "broken", "missing"}:
            return bool(self.grid_broken_visible.isChecked())
        return True

    def _conductor_zone_draw_mode(self, reasons: set[str]) -> str:
        from ..core.features import show_conductor_zone

        if "conductor_zone" not in reasons:
            return "cell"
        if show_conductor_zone():
            return "zone"
        if reasons - {"conductor_zone"}:
            return "cell"
        return "skip"

    def _grid_hotkey_layers(self) -> list[QCheckBox]:
        from ..core.features import show_conductor_zone

        hidden = set()
        if not show_conductor_zone():
            hidden.add("conductor_zone")
        error_types = [
            self.grid_error_type_checks[str(error_type)]
            for _label_key, error_type in GRID_INSPECTION_ERROR_TYPE_OPTIONS
            if str(error_type) in self.grid_error_type_checks and str(error_type) not in hidden
        ]
        return [
            self.grid_network_visible,
            self.grid_confidence_visible,
            self.grid_source_visible,
            self.grid_normal_visible,
            self.grid_broken_visible,
            *error_types,
        ]

    def _grid_network_available(self) -> bool:
        if self._grid_model_output_path():
            return True
        model_id = str(self._selected_model_for_current_comparison() or "")
        source_grays = self._payload.get("model_source_grays") or {}
        return bool(model_id and isinstance(source_grays, dict) and model_id in source_grays)

    def _grid_source_available(self) -> bool:
        return self._grid_has_original()

    def _apply_grid_layer_availability(self) -> None:
        missing = self._t("details.layer_missing")
        groups = (
            (
                self._grid_network_available(),
                (
                    self.grid_network_visible,
                    self.grid_network_mode,
                    self.grid_network_threshold,
                    self.grid_network_opacity,
                    self.grid_network_color_button,
                ),
            ),
            (
                self._grid_confidence_available(),
                (
                    self.grid_confidence_visible,
                    self.grid_confidence_mode,
                    self.grid_confidence_threshold,
                    self.grid_confidence_invert,
                    self.grid_confidence_opacity,
                    self.grid_confidence_color_button,
                ),
            ),
            (
                self._grid_source_available(),
                (
                    self.grid_source_visible,
                    self.grid_source_mode,
                    self.grid_source_opacity,
                ),
            ),
        )
        for available, widgets in groups:
            for widget in widgets:
                widget.setEnabled(bool(available))
                widget.setToolTip("" if available else missing)
        self._sync_grid_layer_mode_controls()

    def _combo_data(self, combo: QComboBox) -> str:
        return str(combo.currentData() or "")

    def _select_combo_data(self, combo: QComboBox, value: object) -> None:
        index = combo.findData(value)
        if index >= 0:
            combo.setCurrentIndex(index)

    def _sync_grid_layer_mode_controls(self) -> None:
        """Threshold, invert, and color belong to binary mode. Heatmap keeps the legend."""

        network_on = self.grid_network_visible.isEnabled()
        network_binary = network_on and self._combo_data(self.grid_network_mode) == "binary"
        self.grid_network_threshold.setEnabled(network_binary)
        self.grid_network_color_button.setEnabled(network_binary)
        if network_on:
            self.grid_network_threshold.setToolTip(self._t("details.layer_threshold"))
        confidence_on = self.grid_confidence_visible.isEnabled()
        confidence_binary = confidence_on and self._combo_data(self.grid_confidence_mode) == "binary"
        self.grid_confidence_threshold.setEnabled(confidence_binary)
        self.grid_confidence_invert.setEnabled(confidence_binary)
        self.grid_confidence_color_button.setEnabled(confidence_binary)
        if confidence_on:
            self.grid_confidence_threshold.setToolTip(self._t("details.layer_threshold"))
            self.grid_confidence_invert.setToolTip(self._t("details.layer_invert_hint"))
        show_legend = (
            confidence_on
            and self._combo_data(self.grid_confidence_mode) == "heatmap"
            and self._selected_result_kind() == "grid_cell_defects"
        )
        self.grid_confidence_legend.setVisible(show_legend)
        legend_layout = self.grid_confidence_legend.parentWidget().layout()
        if isinstance(legend_layout, QFormLayout):
            legend_label = legend_layout.labelForField(self.grid_confidence_legend)
            if legend_label is not None:
                legend_label.setVisible(show_legend)

    def _on_grid_layer_display_changed(self, *_args) -> None:
        self._sync_grid_layer_mode_controls()
        if self._selected_result_kind() == "grid_cell_defects":
            self._refresh_grid_layer_pixmaps()
        self._store_view_settings()

    def _choose_grid_layer_color(self, key: str) -> None:
        color = QColorDialog.getColor(self._named_color(key), self, self._t("details.color_dialog_title"))
        if not color.isValid():
            return
        colors = dict(self._session_view_state.get("colors") or {})
        colors[key] = color.name(QColor.NameFormat.HexRgb)
        self._session_view_state["colors"] = colors
        self._update_color_button_styles()
        self._on_grid_layer_display_changed()

    def _apply_grid_image_stack(self) -> None:
        """Source under confidence under the network mask. Marks stay above all three."""

        self.original_item.setZValue(0.0)
        self.second_source_item.setZValue(1.0)
        self.first_source_item.setZValue(2.0)
        self.partner_item.setZValue(2.5)
        self.result_item.setZValue(3.0)
        self.hold_preview_item.setZValue(4.0)
        self._apply_grid_layer_availability()
        show_source = self.grid_source_visible.isEnabled() and self.grid_source_visible.isChecked()
        show_confidence = self.grid_confidence_visible.isEnabled() and self.grid_confidence_visible.isChecked()
        show_network = self.grid_network_visible.isEnabled() and self.grid_network_visible.isChecked()
        self.original_item.setVisible(show_source)
        self.original_item.setOpacity(self.grid_source_opacity.value() / 100.0)
        self.second_source_item.setVisible(show_confidence)
        self.second_source_item.setOpacity(self.grid_confidence_opacity.value() / 100.0)
        self.first_source_item.setVisible(show_network)
        self.first_source_item.setOpacity(self.grid_network_opacity.value() / 100.0)
        show_partner = bool(self._grid_partner_model_id) and self.grid_partner_visible.isChecked()
        self.partner_item.setVisible(show_partner)
        self.partner_item.setOpacity(self.grid_partner_opacity.value() / 100.0)

    def _update_layer_states(self) -> None:
        grid_details = self._selected_result_kind() == "grid_cell_defects"
        if self._legacy_base_hold_active and self._hold_preview_mode == "grid_model_output":
            # Hold shows the network mask under the marks, without changing the checkboxes.
            self.original_item.setVisible(False)
            self.second_source_item.setVisible(False)
            self.first_source_item.setVisible(False)
            self.result_item.setVisible(False)
            if not self._hold_preview_pixmap.isNull():
                self.hold_preview_item.setPixmap(self._hold_preview_pixmap)
                self.hold_preview_item.setVisible(True)
                self.hold_preview_item.setOpacity(1.0)
            else:
                self.hold_preview_item.setVisible(False)
            return
        if self._legacy_base_hold_active:
            show_base = self._hold_preview_mode != "confidence_source"
            self.original_item.setVisible(show_base)
            self.original_item.setOpacity(self.original_opacity.value() / 100.0)
            self.first_source_item.setVisible(False)
            self.second_source_item.setVisible(False)
            self.result_item.setVisible(False)
            if self._hold_preview_mode == "confidence_source" and not self._hold_preview_pixmap.isNull():
                self.hold_preview_item.setPixmap(self._hold_preview_pixmap)
                self.hold_preview_item.setVisible(True)
                self.hold_preview_item.setOpacity(1.0)
            else:
                self.hold_preview_item.setVisible(False)
                return
        self.hold_preview_item.setVisible(False)
        if grid_details:
            self._apply_grid_image_stack()
        else:
            self.original_item.setVisible(self.original_visible.isChecked())
            self.original_item.setOpacity(self.original_opacity.value() / 100.0)
            self.first_source_item.setVisible(self.first_source_visible.isChecked())
            self.first_source_item.setOpacity(self.first_source_opacity.value() / 100.0)
            self.second_source_item.setVisible(self.second_source_visible.isChecked())
            self.second_source_item.setOpacity(self.second_source_opacity.value() / 100.0)
            self.original_item.setZValue(0.0)
            self.first_source_item.setZValue(1.0)
            self.second_source_item.setZValue(2.0)
            self.result_item.setZValue(3.0)
            self.hold_preview_item.setZValue(4.0)
        if grid_details:
            # Cell boxes are the scene marks. The result pixmap repeats them.
            self.result_item.setVisible(False)
        else:
            self.result_item.setVisible(self.result_visible.isChecked())
            self.result_item.setOpacity(self.result_opacity.value() / 100.0)

    def _source_mask(self, source_key: str | None) -> np.ndarray | None:
        cache_key = ("source_mask", source_key, bool(self._is_point_geometry()))
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, np.ndarray):
            return self._crop_ndarray(cached, None)
        if self._is_point_geometry():
            point_map = self._source_point_map(source_key)
            mask = np.asarray(point_map > 0.1, dtype=bool) if point_map is not None else None
            if mask is not None:
                self._derived_cache[cache_key] = mask
            return self._crop_ndarray(mask, None) if mask is not None else None
        source_kind, model_id = self._decode_model_source_key(source_key)
        if model_id is not None and source_kind == "mask":
            masks = self._payload.get("model_masks") or {}
            model_mask = masks.get(model_id)
            mask = np.asarray(model_mask, dtype=bool) if model_mask is not None else None
            if mask is not None:
                self._derived_cache[cache_key] = mask
            return self._crop_ndarray(mask, None) if mask is not None else None
        return None

    def _source_float_map(self, source_key: str | None) -> np.ndarray | None:
        source_kind, model_id = self._decode_model_source_key(source_key)
        if self._is_point_geometry():
            if model_id is not None and source_kind == "probability":
                probabilities = self._payload.get("model_output_probabilities") or {}
                model_prob = probabilities.get(model_id)
                value = np.asarray(model_prob, dtype=np.float32) if model_prob is not None else None
                return self._crop_ndarray(value, None) if value is not None else None
            point_map = self._source_point_map(source_key)
            value = np.asarray(point_map, dtype=np.float32) if point_map is not None else None
            return self._crop_ndarray(value, None) if value is not None else None
        if source_key == "original":
            original = self._payload.get("original_gray")
            value = np.asarray(original, dtype=np.float32) / 255.0 if original is not None else None
            return self._crop_ndarray(value, None) if value is not None else None
        if model_id is not None and source_kind == "probability":
            probabilities = self._payload.get("model_output_probabilities") or {}
            model_prob = probabilities.get(model_id)
            value = np.asarray(model_prob, dtype=np.float32) if model_prob is not None else None
            return self._crop_ndarray(value, None) if value is not None else None
        if model_id is not None and source_kind == "mask":
            source_grays = self._payload.get("model_source_grays") or {}
            model_gray = source_grays.get(model_id)
            if model_gray is not None:
                value = np.asarray(model_gray, dtype=np.float32)
            else:
                masks = self._payload.get("model_masks") or {}
                model_mask = masks.get(model_id)
                value = np.asarray(model_mask, dtype=np.float32) if model_mask is not None else None
            return self._crop_ndarray(value, None) if value is not None else None
        return None

    def _source_render_float_map(self, source_key: str | None) -> np.ndarray | None:
        source_kind, model_id = self._decode_model_source_key(source_key)
        if source_key == "original":
            original = self._payload.get("original_gray")
            value = np.asarray(original, dtype=np.float32) / 255.0 if original is not None else None
            return self._crop_ndarray(value, None) if value is not None else None
        if model_id is not None and source_kind == "probability":
            probabilities = self._payload.get("model_output_probabilities") or {}
            model_prob = probabilities.get(model_id)
            value = np.asarray(model_prob, dtype=np.float32) if model_prob is not None else None
            return self._crop_ndarray(value, None) if value is not None else None
        if model_id is not None and source_kind == "mask":
            source_grays = self._payload.get("model_source_grays") or {}
            model_gray = source_grays.get(model_id)
            if model_gray is not None:
                value = np.asarray(model_gray, dtype=np.float32)
                return self._crop_ndarray(value, None) if value is not None else None
        return self._source_float_map(source_key)

    def _input_output_heatmap_available(self) -> bool:
        if self._is_point_geometry():
            return False
        if self._payload.get("original_gray") is None:
            return False
        return self._input_output_model_id() is not None

    def _input_output_model_id(self) -> str | None:
        preferred_model_id = str(self._preferred_model_id or "")
        if preferred_model_id and (
            self._model_has_output(preferred_model_id) or self._model_confidence_output_available(preferred_model_id)
        ):
            return preferred_model_id
        preferred_model_id = self._selected_model_for_current_comparison()
        if self._model_has_output(preferred_model_id) or self._model_confidence_output_available(preferred_model_id):
            return preferred_model_id
        payload_model_id = str(self._payload.get("selected_model_id") or "")
        if payload_model_id and (
            self._model_has_output(payload_model_id) or self._model_confidence_output_available(payload_model_id)
        ):
            return payload_model_id
        probabilities = self._payload.get("model_probabilities") or {}
        masks = self._payload.get("model_masks") or {}
        for spec in self._build_result.model_specs:
            model_id = spec.model_id
            if model_id in probabilities and probabilities.get(model_id) is not None:
                return model_id
            if model_id in masks and masks.get(model_id) is not None:
                return model_id
        return preferred_model_id if self._model_has_output(preferred_model_id) else None

    def _model_has_output(self, model_id: str | None) -> bool:
        if model_id is None:
            return False
        probabilities = self._payload.get("model_probabilities") or {}
        masks = self._payload.get("model_masks") or {}
        return (model_id in probabilities and probabilities.get(model_id) is not None) or (
            model_id in masks and masks.get(model_id) is not None
        )

    def _binary_dilate(self, mask: np.ndarray, radius: int = 1) -> np.ndarray:
        mask_bool = np.asarray(mask, dtype=bool)
        if mask_bool.ndim != 2 or mask_bool.size == 0:
            return np.zeros_like(mask_bool, dtype=bool)
        if int(radius) <= 0 or not np.any(mask_bool):
            return mask_bool
        return np.asarray(_distance_transform(~mask_bool) <= float(radius), dtype=bool)

    def _input_edge_support(self) -> np.ndarray:
        cache_key = ("input_edge_support", None)
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, np.ndarray):
            return cached
        original = self._payload.get("original_gray")
        if original is None:
            support = np.zeros_like(self._base_array(), dtype=bool)
            self._derived_cache[cache_key] = support
            return support
        values = np.asarray(original, dtype=np.float32)
        crop_rect = None
        if crop_rect is not None:
            values = np.asarray(self._crop_ndarray(values, crop_rect), dtype=np.float32)
        if values.ndim != 2 or values.size == 0:
            support = np.zeros_like(self._base_array(), dtype=bool)
            self._derived_cache[cache_key] = support
            return support
        finite = np.asarray(values[np.isfinite(values)], dtype=np.float32)
        if finite.size == 0:
            support = np.zeros_like(values, dtype=bool)
            self._derived_cache[cache_key] = support
            return support
        low = float(np.percentile(finite, 5.0))
        high = float(np.percentile(finite, 95.0))
        if not np.isfinite(low) or not np.isfinite(high) or high <= low + 1e-6:
            normalized = np.zeros_like(values, dtype=np.float32)
        else:
            normalized = np.clip((values - low) / (high - low), 0.0, 1.0)
        grad_x = np.zeros_like(normalized, dtype=np.float32)
        grad_y = np.zeros_like(normalized, dtype=np.float32)
        grad_x[:, :-1] = np.abs(normalized[:, 1:] - normalized[:, :-1])
        grad_y[:-1, :] = np.abs(normalized[1:, :] - normalized[:-1, :])
        gradient = np.hypot(grad_x, grad_y)
        positive = gradient[gradient > 0.0]
        if positive.size > 0:
            threshold = float(np.percentile(positive, 85.0))
            threshold = max(threshold, float(np.mean(positive) + 0.5 * np.std(positive)), 0.04)
        else:
            threshold = 1.0
        support = np.asarray(gradient >= threshold, dtype=bool)
        if not np.any(support):
            support = np.asarray(gradient > 0.0, dtype=bool)
        support = self._binary_dilate(support, 1)
        self._derived_cache[cache_key] = support
        return support

    def _output_mask_for_model(self, model_id: str | None) -> np.ndarray | None:
        if model_id is None:
            return None
        cache_key = ("output_mask_for_model", model_id, None)
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, np.ndarray):
            return cached
        masks = self._payload.get("model_masks") or {}
        model_mask = masks.get(model_id)
        if model_mask is not None:
            mask = np.asarray(model_mask, dtype=bool)
        else:
            probabilities = self._payload.get("model_probabilities") or {}
            model_probability = probabilities.get(model_id)
            if model_probability is None:
                return None
            probability = np.clip(np.asarray(model_probability, dtype=np.float32), 0.0, 1.0)
            if probability.ndim != 2 or probability.size == 0:
                return None
            mask = np.asarray(probability >= self._model_threshold(model_id), dtype=bool)
        if mask.ndim != 2 or mask.size == 0:
            return None
        crop_rect = None
        if crop_rect is not None:
            mask = np.asarray(self._crop_ndarray(mask, crop_rect), dtype=bool)
        self._derived_cache[cache_key] = mask
        return mask

    def _input_output_heatmap_intensity(self, model_id: str | None) -> np.ndarray:
        cache_key = ("input_output_heatmap_intensity", model_id, None)
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, np.ndarray):
            return cached
        base = self._base_array()
        output_mask = self._output_mask_for_model(model_id)
        if self._payload.get("original_gray") is None or output_mask is None:
            intensity = np.zeros_like(base, dtype=np.float32)
            self._derived_cache[cache_key] = intensity
            return intensity
        input_edges = self._input_edge_support()
        output_boundary = np.asarray(_boundary_mask(output_mask), dtype=bool)
        if input_edges.shape != output_boundary.shape:
            intensity = np.zeros_like(base, dtype=np.float32)
            self._derived_cache[cache_key] = intensity
            return intensity
        if not np.any(input_edges) and not np.any(output_boundary):
            intensity = np.zeros_like(base, dtype=np.float32)
            self._derived_cache[cache_key] = intensity
            return intensity
        tolerance = max(2.0, float(self._payload.get("boundary_radius") or 1.0) + 1.5)
        input_band = self._binary_dilate(input_edges, 1)
        output_band = self._binary_dilate(output_boundary, 1)
        dist_to_input = np.asarray(_distance_transform(~input_band), dtype=np.float32)
        dist_to_output = np.asarray(_distance_transform(~output_band), dtype=np.float32)
        output_mismatch = np.clip(dist_to_input / float(tolerance), 0.0, 1.0) * np.asarray(
            output_boundary, dtype=np.float32
        )
        input_miss = np.clip(dist_to_output / float(tolerance), 0.0, 1.0) * np.asarray(input_edges, dtype=np.float32)
        intensity = np.clip(np.maximum(output_mismatch, input_miss), 0.0, 1.0)
        self._derived_cache[cache_key] = intensity
        return intensity

    def _input_output_heatmap_pixmap(self, model_id: str | None) -> QPixmap:
        cache_key = (
            "input_output_heatmap_pixmap",
            model_id,
            None,
            self._named_color("input_output_mask").name(QColor.NameFormat.HexArgb),
        )
        cached = self._overlay_cache.get(cache_key)
        if cached is not None:
            return cached
        intensity = self._input_output_heatmap_intensity(model_id)
        pixmap = self._bad_area_intensity_pixmap(intensity, self._named_color("input_output_mask"), alpha_scale=250.0)
        self._overlay_cache[cache_key] = pixmap
        return pixmap

    def _grid_cell_defect_source(self, model_id: str | None) -> np.ndarray:
        if model_id is None:
            return self._base_array()
        source_grays = self._payload.get("model_source_grays") or {}
        source = source_grays.get(model_id)
        if source is None:
            probabilities = self._payload.get("model_output_probabilities") or {}
            source = probabilities.get(model_id)
        if source is None:
            probabilities = self._payload.get("model_probabilities") or {}
            source = probabilities.get(model_id)
        if source is None:
            masks = self._payload.get("model_masks") or {}
            source = masks.get(model_id)
        if source is None:
            return self._base_array()
        values = np.asarray(source)
        if values.ndim != 2 or values.size == 0:
            return self._base_array()
        if values.size > 0 and float(np.nanmax(values)) <= 1.0:
            values = values.astype(np.float32) * 255.0
        values = np.clip(np.nan_to_num(values, nan=0.0, posinf=255.0, neginf=0.0), 0.0, 255.0).astype(np.uint8)
        crop_rect = None
        if crop_rect is not None:
            values = np.asarray(self._crop_ndarray(values, crop_rect), dtype=np.uint8)
        return values

    def _grid_layer_state_key(self) -> tuple[bool, ...]:
        return (
            bool(self.grid_normal_visible.isChecked()),
            bool(self.grid_suspicious_visible.isChecked()),
            bool(self.grid_broken_visible.isChecked()),
        ) + tuple(
            bool(self.grid_error_type_checks.get(str(error_type)).isChecked())
            for _label_key, error_type in GRID_INSPECTION_ERROR_TYPE_OPTIONS
            if self.grid_error_type_checks.get(str(error_type)) is not None
        )

    def _grid_cell_analysis_result(self, model_id: str | None = None):
        if self._grid_inspection_result is not None:
            return self._grid_inspection_result
        return self._empty_grid_cell_analysis_result()

    def _empty_grid_cell_analysis_result(self) -> GridFrameAnalysisResult:
        base = self._base_array()
        height, width = np.asarray(base).shape[:2] if np.asarray(base).ndim >= 2 else (1, 1)
        return GridFrameAnalysisResult(
            frame_id=str(getattr(self._record, "key", "") or ""),
            frame_path=str(getattr(self._record, "original_path", "") or getattr(self._record, "base_path", "") or ""),
            image_width=max(1, int(width)),
            image_height=max(1, int(height)),
            grid_rows=0,
            grid_cols=0,
            total_expected_cells=0,
            detected_cells=0,
            normal_cells=0,
            suspicious_cells=0,
            broken_cells=0,
            missing_cells=0,
            artifact_cells=0,
            damage_score=0.0,
            severity_level="OK",
            grid_detected=False,
            per_cell_results=(),
            component_count=0,
        )

    def _grid_scene_base_array(self) -> np.ndarray:
        mask = self._grid_model_output_native_array()
        if mask is not None and mask.size > 1:
            return mask
        result = self._grid_cell_analysis_result()
        width = max(1, int(getattr(result, "image_width", 0) or 1))
        height = max(1, int(getattr(result, "image_height", 0) or 1))
        path_text = str(self._grid_inspection_source_path or "")
        cache_key = ("grid_scene_base_array", path_text, width, height)
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, np.ndarray):
            return cached
        if path_text:
            try:
                values = np.asarray(load_grayscale_image(Path(path_text)), dtype=np.uint8)
                if values.ndim == 2 and values.size > 0:
                    if tuple(values.shape) != (height, width):
                        values = np.asarray(resize_grayscale_image(values, (height, width)), dtype=np.uint8)
                    self._derived_cache[cache_key] = values
                    return values
            except (OSError, TypeError, ValueError, RuntimeError) as error:
                _LOGGER.warning("Could not load grid detail source %s: %s", path_text, error)
        fallback = np.zeros((height, width), dtype=np.uint8)
        self._derived_cache[cache_key] = fallback
        return fallback

    def _grid_confidence_path(self) -> str:
        model_id = str(self._selected_model_for_current_comparison() or "")
        prob_paths = getattr(self._record, "model_prob_paths", {}) or {}
        if model_id and model_id in prob_paths:
            return str(prob_paths.get(model_id) or "")
        if prob_paths:
            return str(next(iter(prob_paths.values())) or "")
        return ""

    def _grid_confidence_available(self) -> bool:
        model_id = self._selected_model_for_current_comparison()
        if self._model_confidence_output_available(model_id):
            return True
        path_text = self._grid_confidence_path()
        if not path_text:
            return False
        try:
            return Path(path_text).is_file()
        except OSError:
            return False

    def _grid_confidence_probability_map(self) -> np.ndarray | None:
        result = self._grid_cell_analysis_result()
        width = max(1, int(getattr(result, "image_width", 0) or 1))
        height = max(1, int(getattr(result, "image_height", 0) or 1))
        model_id = str(self._selected_model_for_current_comparison() or "")
        path_text = self._grid_confidence_path()
        cache_key = ("grid_confidence_probability", model_id, path_text, width, height)
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, np.ndarray):
            return cached

        values: np.ndarray | None = None
        output_probabilities = self._payload.get("model_output_probabilities") or {}
        if (
            model_id
            and self._model_confidence_output_available(model_id)
            and isinstance(output_probabilities, dict)
            and model_id in output_probabilities
        ):
            candidate = np.asarray(output_probabilities.get(model_id), dtype=np.float32)
            if candidate.ndim == 2 and candidate.size > 0:
                values = np.clip(candidate, 0.0, 1.0)
        if values is None and path_text:
            try:
                gray = np.asarray(load_grayscale_image(Path(path_text)), dtype=np.float32)
                if gray.ndim == 2 and gray.size > 0:
                    peak = float(np.nanmax(gray)) if gray.size else 0.0
                    values = np.clip(gray / 255.0 if peak > 1.0 else gray, 0.0, 1.0).astype(np.float32)
            except (OSError, TypeError, ValueError, RuntimeError) as error:
                _LOGGER.warning("Could not load grid confidence %s: %s", path_text, error)
                values = None
        if values is None:
            return None
        if tuple(values.shape) != (height, width):
            scaled = resize_grayscale_image(
                np.clip(np.rint(values * 255.0), 0, 255).astype(np.uint8),
                (height, width),
            )
            values = (np.asarray(scaled, dtype=np.float32) / 255.0).astype(np.float32)
        self._derived_cache[cache_key] = values
        return values

    def _grid_confidence_overlay_pixmap(self) -> QPixmap:
        model_id = str(self._selected_model_for_current_comparison() or "")
        path_text = self._grid_confidence_path()
        result = self._grid_cell_analysis_result()
        width = max(1, int(getattr(result, "image_width", 0) or 1))
        height = max(1, int(getattr(result, "image_height", 0) or 1))
        cache_key = ("grid_confidence_overlay", model_id, path_text, width, height, "source_jpeg")
        cached = self._overlay_cache.get(cache_key)
        if isinstance(cached, QPixmap) and not cached.isNull():
            return cached
        # Prefer the uploaded confidence JPEG grayscale over a false-color/binary proxy.
        source_gray = self._confidence_source_grayscale(model_id) if model_id else None
        if source_gray is None:
            probability = self._grid_confidence_probability_map()
            if probability is None:
                return QPixmap()
            source_gray = np.clip(np.rint(probability * 255.0), 0, 255).astype(np.uint8)
        if tuple(source_gray.shape) != (height, width):
            source_gray = np.asarray(resize_grayscale_image(source_gray, (height, width)), dtype=np.uint8)
        pixmap = self._grayscale_to_pixmap(source_gray)
        self._overlay_cache[cache_key] = pixmap
        return pixmap

    def _grid_reference_photo_array(self, shape: tuple[int, int]) -> np.ndarray | None:
        path_text = str(getattr(self._record, "original_path", "") or getattr(self._record, "base_path", "") or "")
        if not path_text:
            return None
        cache_key = ("grid_reference_photo", path_text, tuple(shape))
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, np.ndarray):
            return cached
        try:
            values = np.asarray(load_grayscale_image(Path(path_text)), dtype=np.uint8)
        except (OSError, TypeError, ValueError, RuntimeError):
            return None
        if values.ndim != 2 or values.size <= 1:
            return None
        if tuple(values.shape) != tuple(shape):
            values = np.asarray(resize_grayscale_image(values, shape), dtype=np.uint8)
        self._derived_cache[cache_key] = values
        return values

    def _grid_model_output_native_array(self) -> np.ndarray | None:
        path_text = self._grid_model_output_path()
        if not path_text:
            return None
        cache_key = ("grid_model_output_native", path_text)
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, np.ndarray):
            return cached
        try:
            values = np.asarray(load_grayscale_image(Path(path_text)), dtype=np.uint8)
        except (OSError, TypeError, ValueError, RuntimeError):
            return None
        if values.ndim != 2 or values.size <= 1:
            return None
        self._derived_cache[cache_key] = values
        return values

    def set_dirt_result(self, result, *, known: bool = True, config=None) -> None:
        """Dirty regions of the shown frame (None: not looked for)."""

        overlay = getattr(self, "dirt_overlay", None)
        if overlay is not None:
            overlay.set_result(result, known=known, config=config)

    def focus_dirt_zone(self, frame_key: str, region) -> None:
        """Outline one dirty zone (picked in the «By dirt zones» tree) and zoom to it."""

        overlay = getattr(self, "dirt_overlay", None)
        if overlay is not None:
            overlay.set_highlight(frame_key, region)
        self.focus_grid_cell_defect({"bbox": tuple(region.bbox[:4]), "dirt_zone": True})

    def set_dirt_error_context(self, regions, *, hide_in_dirt: bool = False, pair_regions=()) -> None:
        """Dirty regions used to tag or hide cell/pair error marks in this frame window."""

        self._dirt_error_regions = tuple(regions or ())
        self._dirt_error_pair_regions = tuple(pair_regions or ())
        self._hide_dirt_errors = bool(hide_in_dirt)
        self._dirt_error_level_cache = {}
        if self._selected_result_kind() == "grid_cell_defects":
            self._rebuild_grid_mark_items()

    def _grid_cell_dirt_level(self, cell) -> str:
        regions = getattr(self, "_dirt_error_regions", ()) or ()
        pair_regions = getattr(self, "_dirt_error_pair_regions", ()) or ()
        if not regions and not pair_regions:
            return ""
        cache = self.__dict__.setdefault("_dirt_error_level_cache", {})
        cid = id(cell)
        if cid in cache:
            return cache[cid]
        from ..core.dirt_error_link import cell_dirt_level

        reasons = {str(reason) for reason in (getattr(cell, "reasons", ()) or ())}
        if not reasons or reasons == {"conductor_zone"}:
            # Never in dirt, as in filter_frame_result_by_dirt (matrix) and the error list.
            cache[cid] = ""
            return ""
        active_regions = pair_regions if (reasons & {"class_conflict", "network_only"}) and pair_regions else regions
        level = cell_dirt_level(cell, active_regions)
        cache[cid] = level
        return level

    def set_grid_pair_partner(self, model_id: str | None, name: str = "") -> None:
        """Show the mask of the second network of a ones/zeros pair over the first one (None hides it)."""

        normalized = str(model_id or "") or None
        if normalized == self._grid_partner_model_id:
            return
        self._grid_partner_model_id = normalized
        self.grid_partner_layer_title.setText(name or self._t("details.grid_partner_layer"))
        if normalized:
            # Both networks as coloured masks: their overlap is what the pair is about.
            self._select_combo_data(self.grid_network_mode, "binary")
        self._set_grid_detail_layer_rows(self._selected_result_kind() == "grid_cell_defects")
        if self._selected_result_kind() == "grid_cell_defects":
            self._refresh_grid_layer_pixmaps()
        self._update_color_button_styles()

    def _grid_partner_mask_path(self) -> str:
        if not self._grid_partner_model_id:
            return ""
        return str((getattr(self._record, "model_mask_paths", {}) or {}).get(self._grid_partner_model_id) or "")

    def _grid_partner_mask_array(self) -> np.ndarray | None:
        path_text = self._grid_partner_mask_path()
        if not path_text:
            return None
        shape = tuple(self._grid_model_output_array().shape)
        cache_key = ("grid_partner_mask_array", path_text, shape)
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, np.ndarray):
            return cached
        try:
            values = np.asarray(load_grayscale_image(Path(path_text)), dtype=np.uint8)
        except (OSError, TypeError, ValueError, RuntimeError) as error:
            _LOGGER.warning("Could not load the second network mask %s: %s", path_text, error)
            return None
        if values.ndim != 2 or values.size == 0:
            return None
        if len(shape) == 2 and tuple(values.shape) != shape:
            values = np.asarray(resize_grayscale_image(values, shape), dtype=np.uint8)
        self._derived_cache[cache_key] = values
        return values

    def _grid_model_output_path(self) -> str:
        model_id = str(self._selected_model_for_current_comparison() or "")
        mask_paths = getattr(self._record, "model_mask_paths", {}) or {}
        if model_id and model_id in mask_paths:
            return str(mask_paths.get(model_id) or "")
        if mask_paths:
            return str(next(iter(mask_paths.values())) or "")
        return ""

    def _grid_model_output_layer_available(self) -> bool:
        """True when NN output should appear as its own details layer (not only as the base)."""

        path_text = self._grid_model_output_path()
        model_id = str(self._selected_model_for_current_comparison() or "")
        source_grays = self._payload.get("model_source_grays") or {}
        has_payload_gray = bool(
            model_id and isinstance(source_grays, dict) and model_id in source_grays
        )
        if not path_text and not has_payload_gray:
            return False
        if self._grid_has_original():
            return True
        # Without an original photo the base layer already shows the model output — skip duplicate.
        base = str(self._grid_inspection_source_path or "")
        if not path_text:
            return False
        if not base:
            return True
        try:
            return Path(base).resolve() != Path(path_text).resolve()
        except OSError:
            return base != path_text

    def _grid_model_output_array(self) -> np.ndarray:
        """Grayscale neural-network output aligned to the grid inspection frame size."""

        result = self._grid_cell_analysis_result()
        width = max(1, int(getattr(result, "image_width", 0) or 1))
        height = max(1, int(getattr(result, "image_height", 0) or 1))
        model_id = str(self._selected_model_for_current_comparison() or "")
        path_text = self._grid_model_output_path()
        cache_key = ("grid_model_output_array", model_id, path_text, width, height)
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, np.ndarray):
            return cached

        values: np.ndarray | None = None
        source_grays = self._payload.get("model_source_grays") or {}
        if model_id and isinstance(source_grays, dict) and model_id in source_grays:
            gray = np.asarray(source_grays.get(model_id), dtype=np.float32)
            if gray.ndim == 2 and gray.size > 0:
                values = np.clip(np.rint(gray * 255.0), 0, 255).astype(np.uint8)
        if values is None and path_text:
            try:
                values = np.asarray(load_grayscale_image(Path(path_text)), dtype=np.uint8)
            except (OSError, TypeError, ValueError, RuntimeError) as error:
                _LOGGER.warning("Could not load grid model output %s: %s", path_text, error)
                values = None
        if values is None or values.ndim != 2 or values.size == 0:
            values = np.zeros((height, width), dtype=np.uint8)
        elif tuple(values.shape) != (height, width):
            values = np.asarray(resize_grayscale_image(values, (height, width)), dtype=np.uint8)
        self._derived_cache[cache_key] = values
        return values

    def _grid_model_output_pixmap(self) -> QPixmap:
        model_id = str(self._selected_model_for_current_comparison() or "")
        path_text = self._grid_model_output_path()
        result = self._grid_cell_analysis_result()
        width = max(1, int(getattr(result, "image_width", 0) or 1))
        height = max(1, int(getattr(result, "image_height", 0) or 1))
        cache_key = ("grid_model_output_pixmap", model_id, path_text, width, height)
        cached = self._overlay_cache.get(cache_key)
        if isinstance(cached, QPixmap) and not cached.isNull():
            return cached
        pixmap = self._grayscale_to_pixmap(self._grid_model_output_array())
        self._overlay_cache[cache_key] = pixmap
        return pixmap

    def _refresh_grid_layer_pixmaps(self) -> None:
        """Rebuild layer pixmaps from cached arrays. Opacity stays on the graphics items."""

        shape = tuple(self._grid_scene_base_array().shape)
        reference = self._grid_reference_photo_array(shape)
        self.original_item.setPixmap(
            self._grid_gray_layer_pixmap("source", reference, identity=str(self._record.original_path or ""))
        )
        self.original_item.setTransform(QTransform())
        if self._grid_confidence_available():
            self.second_source_item.setPixmap(self._grid_confidence_layer_pixmap())
            self._scale_pixmap_item_to_scene(self.second_source_item)
        else:
            self.second_source_item.setPixmap(QPixmap())
            self.second_source_item.setTransform(QTransform())
        if self._grid_network_available():
            self.first_source_item.setPixmap(self._grid_network_layer_pixmap())
            self._scale_pixmap_item_to_scene(self.first_source_item)
        else:
            self.first_source_item.setPixmap(QPixmap())
            self.first_source_item.setTransform(QTransform())
        partner = self._grid_partner_mask_array()
        if partner is not None:
            self.partner_item.setPixmap(
                self._grid_binary_pixmap(
                    "partner",
                    partner,
                    color=self._named_color("grid_partner"),
                    threshold=50,
                    invert=False,
                    identity=self._grid_partner_mask_path(),
                )
            )
            self._scale_pixmap_item_to_scene(self.partner_item)
        else:
            self.partner_item.setPixmap(QPixmap())
            self.partner_item.setTransform(QTransform())
        self._apply_grid_image_stack()

    def _grid_gray_layer_pixmap(self, layer: str, gray: np.ndarray | None, *, identity: str) -> QPixmap:
        if gray is None or np.asarray(gray).size == 0:
            return QPixmap()
        values = np.asarray(gray, dtype=np.uint8)
        cache_key = ("grid_layer_gray", layer, "original", identity, tuple(values.shape))
        cached = self._overlay_cache.get(cache_key)
        if isinstance(cached, QPixmap) and not cached.isNull():
            return cached
        pixmap = self._grayscale_to_pixmap(values)
        self._overlay_cache[cache_key] = pixmap
        return pixmap

    def _grid_binary_pixmap(
        self,
        layer: str,
        gray: np.ndarray,
        *,
        color: QColor,
        threshold: int,
        invert: bool,
        identity: str,
    ) -> QPixmap:
        values = np.asarray(gray, dtype=np.uint8)
        level = int(round(float(threshold) / 100.0 * 255.0))
        cache_key = (
            "grid_layer_binary",
            layer,
            identity,
            tuple(values.shape),
            int(threshold),
            bool(invert),
            color.name(QColor.NameFormat.HexRgb),
        )
        cached = self._overlay_cache.get(cache_key)
        if isinstance(cached, QPixmap) and not cached.isNull():
            return cached
        mask = values < level if invert else values >= level
        pixmap = self._mask_to_pixmap(mask, color)
        self._overlay_cache[cache_key] = pixmap
        return pixmap

    def _grid_network_layer_pixmap(self) -> QPixmap:
        gray = self._grid_model_output_array()
        identity = self._grid_model_output_path()
        if self._combo_data(self.grid_network_mode) == "binary":
            return self._grid_binary_pixmap(
                "network",
                gray,
                color=self._named_color("grid_network"),
                threshold=int(self.grid_network_threshold.value()),
                invert=False,
                identity=identity,
            )
        return self._grid_gray_layer_pixmap("network", gray, identity=identity)

    def _grid_network_mask_pixmap(self) -> QPixmap:
        """Binary network mask: pixels at or above the layer threshold keep the layer color."""

        return self._grid_binary_pixmap(
            "network",
            self._grid_model_output_array(),
            color=self._named_color("grid_network"),
            threshold=int(self.grid_network_threshold.value()),
            invert=False,
            identity=self._grid_model_output_path(),
        )

    def _grid_confidence_layer_pixmap(self) -> QPixmap:
        mode = self._combo_data(self.grid_confidence_mode)
        if mode == "heatmap":
            return self._grid_confidence_uncertainty_pixmap()
        probability = self._grid_confidence_probability_map()
        if probability is None:
            return QPixmap()
        gray = np.clip(np.rint(np.clip(probability, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
        identity = self._grid_confidence_path()
        if mode == "binary":
            return self._grid_binary_pixmap(
                "confidence",
                gray,
                color=self._named_color("grid_confidence"),
                threshold=int(self.grid_confidence_threshold.value()),
                invert=bool(self.grid_confidence_invert.isChecked()),
                identity=identity,
            )
        return self._grid_gray_layer_pixmap("confidence", gray, identity=identity)

    def _set_confidence_legend(self, low: float, high: float) -> None:
        self._grid_confidence_scale = (float(low), float(high))
        text = self._t("details.confidence_scale", low=f"{low:.3f}", high=f"{high:.3f}")
        self.grid_confidence_legend.setText(text)
        self.grid_confidence_legend.setToolTip(text)

    def _grid_confidence_uncertainty_pixmap(self) -> QPixmap:
        """Heatmap of uncertainty: confident pixels clear, the frame minimum opaque red."""

        model_id = str(self._selected_model_for_current_comparison() or "")
        path_text = self._grid_confidence_path()
        result = self._grid_cell_analysis_result()
        width = max(1, int(getattr(result, "image_width", 0) or 1))
        height = max(1, int(getattr(result, "image_height", 0) or 1))
        cache_key = ("grid_confidence_heatmap", model_id, path_text, width, height)
        scale_key = ("grid_confidence_scale", model_id, path_text, width, height)
        cached = self._overlay_cache.get(cache_key)
        scale = self._derived_cache.get(scale_key)
        if isinstance(cached, QPixmap) and not cached.isNull() and isinstance(scale, tuple) and len(scale) == 2:
            self._set_confidence_legend(float(scale[0]), float(scale[1]))
            return cached
        probability = self._grid_confidence_probability_map()
        if probability is None:
            return QPixmap()
        finite = probability[np.isfinite(probability)]
        if finite.size == 0:
            return QPixmap()
        low = float(np.percentile(finite, 5))
        high = float(np.percentile(finite, 95))
        if high - low < 1e-4:
            low = float(np.min(finite))
            high = float(np.max(finite))
        span = high - low
        if span < 1e-4:
            uncertainty = np.zeros(probability.shape, dtype=np.float32)
        else:
            uncertainty = np.clip((high - probability) / span, 0.0, 1.0).astype(np.float32)
        rgba = np.zeros((*uncertainty.shape, 4), dtype=np.uint8)
        rgba[..., 0] = 255
        rgba[..., 1] = np.clip((1.0 - uncertainty) * 210.0, 0.0, 255.0).astype(np.uint8)
        rgba[..., 2] = np.clip((1.0 - uncertainty) * 32.0, 0.0, 255.0).astype(np.uint8)
        rgba[..., 3] = np.clip(uncertainty * 255.0, 0.0, 255.0).astype(np.uint8)
        image = QImage(
            rgba.data, uncertainty.shape[1], uncertainty.shape[0], int(rgba.strides[0]), QImage.Format.Format_RGBA8888
        ).copy()
        pixmap = QPixmap.fromImage(image)
        self._overlay_cache[cache_key] = pixmap
        self._derived_cache[scale_key] = (low, high)
        self._set_confidence_legend(low, high)
        return pixmap

    def _grid_cell_defects_pixmap(self, model_id: str | None) -> QPixmap:
        """A clear layer of the frame's size: the marks are scene items (_rebuild_grid_mark_items),
        drawn once and sharp at any zoom."""

        selected_model = self._selected_model_for_current_comparison() if model_id is None else model_id
        result = self._grid_cell_analysis_result(selected_model)
        self._comparison_score = float(getattr(result, "damage_score", getattr(result, "score", 0.0)))
        height = max(1, int(getattr(result, "image_height", 0) or 1))
        width = max(1, int(getattr(result, "image_width", 0) or 1))
        cache_key = ("grid_cell_defects_clear", width, height)
        cached = self._overlay_cache.get(cache_key)
        if cached is not None:
            return cached
        pixmap = QPixmap(width, height)
        pixmap.fill(Qt.GlobalColor.transparent)
        self._overlay_cache[cache_key] = pixmap
        return pixmap

    def _grid_cell_color(self, cell) -> QColor:
        from .ui_constants import grid_display_error_type

        reasons = {str(reason) for reason in (getattr(cell, "reasons", ()) or ())}
        checks = getattr(self, "grid_error_type_checks", None) if self is not None else None
        # A switched-off type does not colour the cell: the next finding of it does.
        enabled = (
            {key for key, checkbox in checks.items() if checkbox.isChecked()} if isinstance(checks, dict) and checks else None
        )
        shown = grid_display_error_type(reasons, enabled) or grid_display_error_type(reasons)
        if shown is not None:
            return grid_inspection_error_type_color(shown)
        if str(getattr(cell, "status", "") or "") == "artifact":
            return grid_inspection_error_type_color("small_artifact")
        if str(getattr(cell, "status", "") or "") == "suspicious":
            return QColor(251, 191, 36)
        return QColor(148, 163, 184)

    def _grid_cell_fill_and_frame(self, cell) -> tuple[QColor | None, QColor | None]:
        """Colours of a mark: the fill of its first visible finding and, for a sparse cell, its frame."""

        from .ui_constants import grid_fill_and_frame

        reasons = tuple(str(reason) for reason in (getattr(cell, "reasons", ()) or ()))
        checks = getattr(self, "grid_error_type_checks", None)
        enabled = {key for key, checkbox in checks.items() if checkbox.isChecked()} if isinstance(checks, dict) and checks else None
        fill, frame = grid_fill_and_frame(reasons, enabled)
        return (
            grid_inspection_error_type_color(fill) if fill is not None else None,
            grid_inspection_error_type_color(frame) if frame is not None else None,
        )

    def _grid_cell_error_type_visible(self, cell) -> bool:
        if bool(getattr(self, "_hide_dirt_errors", False)) and self._grid_cell_dirt_level(cell):
            return False
        reasons = tuple(str(reason) for reason in (getattr(cell, "reasons", ()) or ()))
        if not reasons:
            return True
        for reason in reasons:
            checkbox = self.grid_error_type_checks.get(reason)
            if checkbox is not None and checkbox.isChecked():
                return True
        return False

    def _grid_error_type_label(self, error_type: str) -> str:
        labels = {str(value): self._t(label_key) for label_key, value in GRID_INSPECTION_ERROR_TYPE_OPTIONS}
        return labels.get(str(error_type), str(error_type or self._t("grid_error.defect")))

    def _refresh_result_kind_options(self, preferred_kind: str | None = None) -> None:
        if self._allowed_result_kinds:
            allowed_kinds = self._effective_allowed_kinds()
            allowed = set(allowed_kinds)
            current_kind = str(
                preferred_kind
                or self._sticky_result_kind
                or self.result_kind_combo.currentData()
                or allowed_kinds[0]
            )
            if current_kind not in allowed:
                current_kind = allowed_kinds[0]
            labels_by_kind = {
                "grid_cell_defects": self._t("details.grid_cell_defects"),
                **{kind: self._t(f"details.{kind}") for kind in HEURISTIC_RESULT_KINDS},
                **{kind: self._t(f"details.{kind}") for kind in FINDINGS_RESULT_KINDS},
            }
            self.result_kind_combo.blockSignals(True)
            self.result_kind_combo.clear()
            for kind in allowed_kinds:
                self.result_kind_combo.addItem(labels_by_kind.get(kind, kind), kind)
                combo_index = self.result_kind_combo.count() - 1
                self.result_kind_combo.setItemData(
                    combo_index, self._result_kind_hint(kind) or "", Qt.ItemDataRole.ToolTipRole
                )
            index = self.result_kind_combo.findData(current_kind)
            self.result_kind_combo.setCurrentIndex(index if index >= 0 else 0)
            self.result_kind_combo.setEnabled(self.result_kind_combo.count() > 1)
            self.result_kind_combo.blockSignals(False)
            self._sticky_result_kind = self._selected_result_kind()
            self.result_kind_combo.setToolTip(self._result_kind_hint(self._selected_result_kind()) or "")
            return

        current_kind = str(preferred_kind or self._sticky_result_kind or self.result_kind_combo.currentData() or "")
        if not current_kind:
            # Everything the checks found on the frame first.
            current_kind = FINDINGS_MARKS_KIND
        confidence_model_id = self._confidence_model_id()
        confidence_output_available = self._model_confidence_output_available(confidence_model_id)
        result_confidence_kinds = {
            "result_confidence_bad_inside",
            "result_confidence_boundary_uncertainty",
            "result_confidence_conflict",
            "result_confidence_transition_uncertainty",
        }
        if not confidence_output_available and current_kind in {
            "confidence_bad_areas",
            "confidence_mix",
            *result_confidence_kinds,
        }:
            current_kind = "point_matches" if self._is_point_geometry() else "diff"
        if not self._input_output_heatmap_available() and current_kind == "input_output":
            current_kind = "point_matches" if self._is_point_geometry() else "diff"
        items: list[tuple[str, str | None]] = []

        def append_header(label: str) -> None:
            items.append((label, None))

        def append_item(label: str, key: str) -> None:
            items.append((f"  {label}", key))

        append_header(self._t("details.result_group_findings"))
        append_item(self._t("details.findings"), FINDINGS_MARKS_KIND)
        append_item(self._t("details.findings_heat"), FINDINGS_HEAT_KIND)
        if self._findings_photo_maps_available():
            for kind in PHOTO_MAP_KINDS:
                append_item(self._t(f"details.{kind}"), kind)

        risk_summary = self._payload.get("single_result_risk")
        if risk_summary is not None:
            append_header(self._t("details.result_group_single_result_risk"))
            append_item(self._t("details.risk_structure_regions"), "risk_structure")
            if getattr(risk_summary, "source_alignment_risk", None) is not None:
                append_item(self._t("details.risk_source_regions"), "risk_source")
            elif getattr(risk_summary, "source_mask_agreement_risk", None) is not None:
                append_item(self._t("details.risk_source_regions"), "risk_source")
            if getattr(risk_summary, "confidence_risk", None) is not None:
                append_item(self._t("details.risk_confidence_regions"), "risk_confidence")

        append_header(self._t("details.result_group_mask_comparison"))
        append_item(self._t("details.comparison_difference"), "diff")
        if self._is_point_geometry():
            append_item(self._t("details.point_matches"), "point_matches")
        else:
            append_item(self._t("details.iou_overlap"), "iou")
            append_item(self._t("details.dice_overlap"), "dice")
            append_header(self._t("details.result_group_error_heatmaps"))
            append_item(self._t("details.bce_heatmap"), "bce")
            if self._input_output_heatmap_available():
                append_item(self._t("details.input_output_heatmap"), "input_output")
            append_header(self._t("details.result_group_geometry"))
            append_item(self._t("details.boundary_difference"), "boundary")
            append_item(self._t("details.grid_cell_defects"), "grid_cell_defects")
        append_header(self._t("details.result_group_confidence_maps"))
        append_item(self._t("details.attention_issues"), "attention_issues")
        append_item(self._t("details.model_confidence_map"), "confidence")
        if confidence_output_available:
            append_item(self._t("details.confidence_bad_areas"), "confidence_bad_areas")
            append_item(self._t("details.confidence_mix"), "confidence_mix")
            append_header(self._t("details.result_group_result_confidence"))
            append_item(self._t("details.result_confidence_bad_inside"), "result_confidence_bad_inside")
            append_item(self._t("details.result_confidence_conflict"), "result_confidence_conflict")

        grouped_layers: dict[str, list[tuple[str, str]]] = {}
        for layer in tuple(self._payload.get("comparison_raster_layers") or ()):
            layer_id = str(getattr(layer, "layer_id", "") or "")
            title = str(getattr(layer, "title", layer_id) or layer_id)
            if layer_id:
                group_key = self._comparison_layer_result_group(layer)
                grouped_layers.setdefault(group_key, []).append((title, f"comparison_layer::{layer_id}"))
        for group_key in ("pixel", "geometry", "skeleton", "topology", "soft_confidence", "ensemble", "other"):
            group_items = grouped_layers.get(group_key) or []
            if not group_items:
                continue
            append_header(self._comparison_layer_result_group_title(group_key))
            for title, key in group_items:
                append_item(title, key)
        self.result_kind_combo.blockSignals(True)
        self.result_kind_combo.clear()
        for label, key in items:
            self.result_kind_combo.addItem(label, key)
            combo_index = self.result_kind_combo.count() - 1
            if key is None:
                model_item = self.result_kind_combo.model().item(combo_index)
                if model_item is not None:
                    model_item.setEnabled(False)
                    font = model_item.font()
                    font.setBold(True)
                    model_item.setFont(font)
                    model_item.setForeground(QBrush(QColor("#9fb6cf")))
                self.result_kind_combo.setItemData(combo_index, label, Qt.ItemDataRole.ToolTipRole)
            else:
                self.result_kind_combo.setItemData(
                    combo_index, self._result_kind_hint(str(key)) or "", Qt.ItemDataRole.ToolTipRole
                )
        index = self.result_kind_combo.findData(current_kind)
        if index < 0 and self._sticky_result_kind is not None:
            index = self.result_kind_combo.findData(self._sticky_result_kind)
        if index < 0:
            for item_index in range(self.result_kind_combo.count()):
                if self.result_kind_combo.itemData(item_index) is not None:
                    index = item_index
                    break
        self.result_kind_combo.setCurrentIndex(index if index >= 0 else 0)
        self.result_kind_combo.setEnabled(True)
        self.result_kind_combo.blockSignals(False)
        self._sticky_result_kind = self._selected_result_kind()
        self.result_kind_combo.setToolTip(self._result_kind_hint(self._selected_result_kind()) or "")

    def _selected_result_kind(self) -> str:
        return str(self.result_kind_combo.currentData() or "diff")

    def _comparison_layer_result_group(self, layer: object) -> str:
        raw_group = str(getattr(layer, "layer_group", "") or "").strip().lower()
        layer_id = str(getattr(layer, "layer_id", "") or "").strip().lower()
        if raw_group in {"pixel", "geometry", "skeleton", "soft_confidence", "ensemble"}:
            return raw_group
        if raw_group == "topology":
            return "topology"
        if "topology" in layer_id or "euler" in layer_id or "beta" in layer_id:
            return "topology"
        if "skeleton" in layer_id:
            return "skeleton"
        if "boundary" in layer_id or "geometry" in layer_id:
            return "geometry"
        if "confidence" in layer_id or "probability" in layer_id or "soft" in layer_id or "threshold" in layer_id:
            return "soft_confidence"
        if "vote" in layer_id or "consensus" in layer_id or "ensemble" in layer_id or "uncertainty" in layer_id:
            return "ensemble"
        if "mask" in layer_id or "xor" in layer_id:
            return "pixel"
        return "other"

    def _comparison_layer_result_group_title(self, group_key: str) -> str:
        return {
            "pixel": self._t("details.result_group_model_differences"),
            "geometry": self._t("details.result_group_boundaries"),
            "skeleton": self._t("details.result_group_skeleton"),
            "topology": self._t("details.result_group_topology"),
            "soft_confidence": self._t("details.result_group_soft_heatmaps"),
            "ensemble": self._t("details.result_group_ensemble"),
        }.get(str(group_key), self._t("details.result_group_other"))

    def _comparison_raster_layer(self, layer_id: str | None):
        target = str(layer_id or "")
        for layer in tuple(self._payload.get("comparison_raster_layers") or ()):
            if str(getattr(layer, "layer_id", "") or "") == target:
                return layer
        return None

    def _comparison_raster_layer_pixmap(self, layer_id: str | None) -> QPixmap:
        cache_key = (
            "comparison_raster_layer",
            str(layer_id or ""),
            None,
            self._named_color("difference_mask").name(QColor.NameFormat.HexArgb),
        )
        cached = self._overlay_cache.get(cache_key)
        if isinstance(cached, QPixmap):
            return cached
        layer = self._comparison_raster_layer(layer_id)
        if layer is None:
            return QPixmap()
        image = np.asarray(
            getattr(layer, "image", np.zeros_like(self._base_array(), dtype=np.float32)), dtype=np.float32
        )
        crop_rect = None
        if crop_rect is not None:
            image = np.asarray(self._crop_ndarray(image, crop_rect), dtype=np.float32)
        pixmap = self._bad_area_intensity_pixmap(
            np.clip(image, 0.0, 1.0), self._named_color("difference_mask"), alpha_scale=250.0
        )
        self._overlay_cache[cache_key] = pixmap
        return pixmap

    def _is_point_geometry(self) -> bool:
        return str(self._payload.get("geometry_mode") or "mask") == "point"

    def _source_point_map(self, source_key: str | None) -> np.ndarray | None:
        cache_key = ("source_point_map", source_key)
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, np.ndarray):
            return cached
        source_kind, model_id = self._decode_model_source_key(source_key)
        if model_id is not None and source_kind == "mask":
            model_views = self._payload.get("model_views") or {}
            view = model_views.get(model_id)
            point_map = _point_map_from_view(view) if view is not None else None
            if point_map is not None:
                self._derived_cache[cache_key] = point_map
            return point_map
        return None

    def _source_point_view(self, source_key: str | None):
        source_kind, model_id = self._decode_model_source_key(source_key)
        if model_id is not None and source_kind == "mask":
            return (self._payload.get("model_views") or {}).get(model_id)
        return None

    def _boundary_input(self, source_key: str | None) -> np.ndarray:
        mask = self._source_mask(source_key)
        if mask is None:
            return np.zeros_like(self._base_array(), dtype=bool)
        return np.asarray(_boundary_mask(mask), dtype=bool)

    def _point_match_pairs(
        self, first_points: tuple[object, ...], second_points: tuple[object, ...], radius: float
    ) -> tuple[list[tuple[int, int, float]], set[int], set[int]]:
        threshold = max(0.0, float(radius))
        candidate_pairs: list[tuple[float, int, int]] = []
        for index_a, point_a in enumerate(first_points):
            for index_b, point_b in enumerate(second_points):
                distance = float(
                    np.hypot(
                        float(getattr(point_a, "x", 0.0)) - float(getattr(point_b, "x", 0.0)),
                        float(getattr(point_a, "y", 0.0)) - float(getattr(point_b, "y", 0.0)),
                    )
                )
                if distance <= threshold:
                    candidate_pairs.append((distance, index_a, index_b))
        candidate_pairs.sort(key=lambda item: (item[0], item[1], item[2]))
        pairs: list[tuple[int, int, float]] = []
        matched_a: set[int] = set()
        matched_b: set[int] = set()
        for distance, index_a, index_b in candidate_pairs:
            if index_a in matched_a or index_b in matched_b:
                continue
            matched_a.add(index_a)
            matched_b.add(index_b)
            pairs.append((index_a, index_b, distance))
        return pairs, matched_a, matched_b

    def _point_matches_pixmap(self, first_key: str | None, second_key: str | None) -> QPixmap:
        cache_key = (
            "point_matches",
            first_key,
            second_key,
            float(self._payload.get("point_match_radius") or 3.0),
            None,
            self._named_color("difference_mask").name(QColor.NameFormat.HexArgb),
            self._named_color("first_mask").name(QColor.NameFormat.HexArgb),
            self._named_color("second_mask").name(QColor.NameFormat.HexArgb),
        )
        cached = self._overlay_cache.get(cache_key)
        if cached is not None:
            return cached
        base = self._base_array()
        height, width = base.shape
        pixmap = QPixmap(width, height)
        pixmap.fill(Qt.GlobalColor.transparent)
        first_view = self._source_point_view(first_key)
        second_view = self._source_point_view(second_key)
        first_points = tuple(getattr(first_view, "points", ())) if first_view is not None else tuple()
        second_points = tuple(getattr(second_view, "points", ())) if second_view is not None else tuple()
        crop_rect = None
        x_offset = 0.0
        y_offset = 0.0
        if crop_rect is not None:
            x0 = float(crop_rect.left())
            y0 = float(crop_rect.top())
            x1 = float(crop_rect.right())
            y1 = float(crop_rect.bottom())
            x_offset = x0
            y_offset = y0
            first_points = tuple(
                point
                for point in first_points
                if x0 <= float(getattr(point, "x", 0.0)) <= x1 and y0 <= float(getattr(point, "y", 0.0)) <= y1
            )
            second_points = tuple(
                point
                for point in second_points
                if x0 <= float(getattr(point, "x", 0.0)) <= x1 and y0 <= float(getattr(point, "y", 0.0)) <= y1
            )
        pairs, matched_first, matched_second = self._point_match_pairs(
            first_points, second_points, float(self._payload.get("point_match_radius") or 3.0)
        )
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        line_pen = QPen(self._named_color("difference_mask"), 1.5)
        painter.setPen(line_pen)
        for index_a, index_b, _distance in pairs:
            point_a = first_points[index_a]
            point_b = second_points[index_b]
            painter.drawLine(
                int(round(float(getattr(point_a, "x", 0.0)) - x_offset)),
                int(round(float(getattr(point_a, "y", 0.0)) - y_offset)),
                int(round(float(getattr(point_b, "x", 0.0)) - x_offset)),
                int(round(float(getattr(point_b, "y", 0.0)) - y_offset)),
            )
        for index, point in enumerate(first_points):
            radius = max(2, int(round(float(getattr(point, "radius", 0.0)) + 1.0)))
            color = QColor(70, 220, 120, 240) if index in matched_first else self._named_color("first_mask")
            painter.setPen(QPen(color, 1.2))
            painter.setBrush(color)
            x = int(round(float(getattr(point, "x", 0.0)) - x_offset))
            y = int(round(float(getattr(point, "y", 0.0)) - y_offset))
            painter.drawEllipse(x - radius, y - radius, radius * 2, radius * 2)
        for index, point in enumerate(second_points):
            if index in matched_second:
                continue
            radius = max(2, int(round(float(getattr(point, "radius", 0.0)) + 1.0)))
            color = self._named_color("second_mask")
            painter.setPen(QPen(color, 1.2))
            painter.setBrush(color)
            x = int(round(float(getattr(point, "x", 0.0)) - x_offset))
            y = int(round(float(getattr(point, "y", 0.0)) - y_offset))
            painter.drawEllipse(x - radius, y - radius, radius * 2, radius * 2)
        painter.end()
        self._overlay_cache[cache_key] = pixmap
        return pixmap

    def _current_operation_mode(self) -> ComparisonMode:
        stored_mode = self.operation_combo.currentData()
        if isinstance(stored_mode, ComparisonMode):
            if stored_mode in {ComparisonMode.DISAGREEMENT, ComparisonMode.GRAYSCALE_DIFF}:
                return (
                    ComparisonMode.GRAYSCALE_DIFF
                    if self.grayscale_diff_checkbox.isChecked()
                    else ComparisonMode.DISAGREEMENT
                )
            return stored_mode
        return (
            ComparisonMode.GRAYSCALE_DIFF if self.grayscale_diff_checkbox.isChecked() else ComparisonMode.DISAGREEMENT
        )

    def _update_result_controls(self) -> None:
        show_difference_controls = self._selected_result_kind() == "diff"
        self.operation_label.setVisible(show_difference_controls)
        self.grayscale_diff_checkbox.setVisible(show_difference_controls)
        show_mask_colors = self._selected_layer_view() == "binary"
        self.first_mask_color_button.setVisible(show_mask_colors)
        self.second_mask_color_button.setVisible(show_mask_colors)
        selected_kind = self._selected_result_kind()
        show_result_color = show_mask_colors and (
            selected_kind in {"diff", "boundary", "input_output", "iou", "dice", "bce"}
            or selected_kind.startswith("result_confidence_")
            or selected_kind.startswith("comparison_layer::")
        )
        self.result_mask_color_button.setVisible(show_result_color)
        self.result_mask_color_button.setEnabled(show_result_color)
        grid_details = self._selected_result_kind() == "grid_cell_defects"
        layer_form = self.layer_view_combo.parentWidget().layout() if self.layer_view_combo.parentWidget() else None
        layer_label = layer_form.labelForField(self.layer_view_combo) if isinstance(layer_form, QFormLayout) else None
        self.layer_view_combo.setVisible(not grid_details)
        if layer_label is not None:
            layer_label.setVisible(not grid_details)
        self._set_grid_detail_layer_rows(grid_details)
        self._set_grid_layer_controls_visible(grid_details)
        self._update_color_button_styles()

    def _grid_layer_controls(self) -> tuple[QWidget, ...]:
        debris_control = getattr(self, "grid_debris_min_area_control", None)
        return (
            self.grid_normal_visible,
            self.grid_suspicious_visible,
            self.grid_broken_visible,
            *tuple(getattr(self, "grid_error_type_checks", {}).values()),
            *((debris_control,) if debris_control is not None else ()),
        )

    def _set_grid_layer_controls_visible(self, visible: bool) -> None:
        overlay = getattr(self, "dirt_overlay", None)
        if overlay is not None:
            overlay.widget.setVisible(bool(visible))
            overlay.set_active(bool(visible))
        layout = (
            self.grid_normal_visible.parentWidget().layout()
            if self.grid_normal_visible.parentWidget() is not None
            else None
        )
        if hasattr(self, "grid_error_types_title"):
            self.grid_error_types_title.setVisible(bool(visible))
        from ..core.features import show_conductor_zone, show_grid_examples, show_threshold_window

        if hasattr(self, "grid_tuning_button"):
            self.grid_tuning_button.setVisible(bool(visible) and show_threshold_window())
        if hasattr(self, "cell_bank_button"):
            self.cell_bank_button.setVisible(bool(visible))
        example_names = (
            "grid_example_mode_button",
            "grid_example_label_combo",
            "grid_examples_open_button",
            "grid_example_clear_button",
            "grid_example_summary",
        )
        for name in ("grid_preview_status", *example_names):
            widget = getattr(self, name, None)
            if widget is None:
                continue
            show_widget = bool(visible)
            if name in example_names and not show_grid_examples():
                show_widget = False
            widget.setVisible(show_widget)
        hidden_types = set()
        if not show_conductor_zone():
            hidden_types.add("conductor_zone")
        checks = getattr(self, "grid_error_type_checks", {}) or {}
        for widget in self._grid_layer_controls():
            show_widget = bool(visible)
            if widget is self.grid_suspicious_visible:
                show_widget = False
            for error_type, checkbox in checks.items():
                if checkbox is widget and str(error_type) in hidden_types:
                    show_widget = False
            widget.setVisible(show_widget)
            if isinstance(layout, QFormLayout):
                label = layout.labelForField(widget)
                if label is not None:
                    label.setVisible(show_widget)

    def _set_grid_detail_layer_rows(self, grid_details: bool) -> None:
        for widget in (self.grid_partner_layer_title, self.grid_partner_layer_row):
            widget.setVisible(bool(grid_details) and bool(self._grid_partner_model_id))
        for widget in (
            self.grid_network_layer_title,
            self.grid_network_layer_row,
            self.grid_confidence_layer_title,
            self.grid_confidence_layer_row,
            self.grid_confidence_legend,
            self.grid_source_layer_title,
            self.grid_source_layer_row,
            self.grid_marks_title,
        ):
            widget.setVisible(bool(grid_details))
        self.original_layer_title.setVisible(not grid_details)
        self.original_layer_row.setVisible(not grid_details)
        self.first_source_layer_title.setVisible(not grid_details)
        self.first_source_layer_row.setVisible(not grid_details)
        self.second_source_layer_title.setVisible(not grid_details)
        self.second_source_layer_row.setVisible(not grid_details)
        self.result_layer_title.setVisible(not grid_details)
        self.result_layer_row.setVisible(not grid_details)
        if grid_details:
            self._apply_grid_layer_availability()
            self.first_mask_color_button.setVisible(False)
            self.second_mask_color_button.setVisible(False)
        else:
            self.original_layer_title.setText(self._t("details.original"))
            self.first_source_layer_title.setText(self._t("details.selected_source"))
            self.second_source_layer_title.setText(self._t("details.comparison_source"))
            self.result_layer_title.setText(self._result_overlay_title())
            self.first_mask_color_button.setVisible(True)

    def _on_overlay_context_requested(self, scene_pos: QPointF, global_pos: QPoint) -> None:
        """Right click on a cell of the defect view: compare it with the layer's bank or add it there."""

        callback = getattr(self, "_on_cell_bank_context", None)
        if not callable(callback) or self._selected_result_kind() != "grid_cell_defects":
            return
        from PyQt6.QtWidgets import QMenu

        scale_x, scale_y = self._grid_scene_scale()
        point = (int(scene_pos.x() / max(scale_x, 1e-6)), int(scene_pos.y() / max(scale_y, 1e-6)))
        menu = QMenu(self)
        actions = {
            menu.addAction(self._t("details.cell_bank_compare")): "compare",
            menu.addAction(self._t("details.cell_bank_add")): "add",
            menu.addAction(self._t("details.cell_bank_add_size")): "add_size",
        }
        # «Not an error → normal»: the defect under the mouse, or every defect shown in the frame.
        norm_callback = getattr(self, "_on_norm_requested", None)
        norm_actions: dict[object, list] = {}
        if callable(norm_callback):
            menu.addSeparator()
            under = self._marked_cell_at(scene_pos)
            shown = list(self._grid_defect_cells())
            one = menu.addAction(self._t("details.norm_one"))
            one.setEnabled(under is not None)
            norm_actions[one] = [under] if under is not None else []
            every = menu.addAction(self._t("details.norm_all", count=len(shown)))
            every.setEnabled(bool(shown))
            norm_actions[every] = shown
        chosen = menu.exec(global_pos)
        if chosen in actions:
            callback(self, point, actions[chosen])
        elif chosen in norm_actions and norm_actions[chosen]:
            norm_callback(self, norm_actions[chosen])

    def _request_cell_bank(self) -> None:
        callback = getattr(self, "_on_cell_bank_requested", None)
        if callable(callback):
            callback(self)

    def selected_grid_defect_bbox(self) -> tuple[int, int, int, int] | None:
        """Box of the defect in the yellow frame, if one is selected."""

        value = (self._pending_grid_defect_focus or {}).get("bbox") if self._selection_overlay_items else None
        if not isinstance(value, (tuple, list)) or len(value) < 4:
            return None
        try:
            return tuple(int(round(float(part))) for part in value[:4])  # type: ignore[return-value]
        except (TypeError, ValueError):
            return None

    def _request_grid_tuning(self) -> None:
        callback = getattr(self, "_on_grid_tuning_requested", None)
        if callable(callback):
            callback(self)

    def set_grid_examples(self, examples: list[dict[str, object]]) -> None:
        self._grid_examples = list(examples)
        self._refresh_grid_example_summary()

    def set_grid_example_candidates(self, cells) -> None:
        self._grid_example_candidates = tuple(cells or ())

    def show_grid_preview_message(self, message: str) -> None:
        if hasattr(self, "grid_preview_status"):
            self.grid_preview_status.setText(str(message))

    def set_class_conflict_available(self, available: bool, *, user_wants: bool, tooltip: str) -> None:
        checkbox = getattr(self, "grid_error_type_checks", {}).get("class_conflict")
        if checkbox is None:
            return
        from .ui_constants import apply_class_conflict_checkbox

        apply_class_conflict_checkbox(
            checkbox,
            available=bool(available),
            user_wants=bool(user_wants),
            tooltip=str(tooltip),
        )

    def _on_class_conflict_toggled(self, checked: bool) -> None:
        checkbox = getattr(self, "grid_error_type_checks", {}).get("class_conflict")
        if checkbox is None or not checkbox.isEnabled():
            return
        callback = getattr(self, "_on_class_conflict_user_wants_changed", None)
        if callable(callback):
            callback(bool(checked))

    def apply_grid_inspection_preview(self, result, cells=None) -> None:
        self._grid_inspection_result = result
        if cells is not None:
            self._grid_example_candidates = tuple(cells)
        defect_count = sum(
            1
            for cell in (getattr(result, "per_cell_results", ()) or ())
            if str(getattr(cell, "status", "") or "") not in {"normal", "zone"}
        )
        self.show_grid_preview_message(self._t("grid_tuning.preview_count", count=defect_count))
        self._clear_grid_cell_defects_overlay_cache()
        self._refresh_grid_example_summary()
        if self._selected_result_kind() == "grid_cell_defects":
            self._refresh_result_layer()
            self._refresh_info()

    def _refresh_grid_example_summary(self) -> None:
        if not hasattr(self, "grid_example_summary"):
            return
        defects = [item for item in self._grid_examples if str(item.get("label")) != "good"]
        good = [item for item in self._grid_examples if str(item.get("label")) == "good"]
        current = tuple(getattr(self._grid_inspection_result, "per_cell_results", ()) or ())
        defect_hits = sum(1 for item in defects if self._example_overlaps_defect(item, current))
        good_hits = sum(1 for item in good if not self._example_overlaps_defect(item, current))
        similar_defects = 0
        similar_good = 0
        for cell in current:
            if str(getattr(cell, "status", "")) == "normal":
                continue
            if any(self._example_similar(item, cell) for item in defects) and not any(
                self._example_overlaps_cell(item, cell) for item in defects
            ):
                similar_defects += 1
            if any(self._example_similar(item, cell) for item in good):
                similar_good += 1
        if not self._grid_examples:
            self.grid_example_summary.setText(self._t("grid_examples.hint"))
            return
        self.grid_example_summary.setText(
            self._t(
                "grid_examples.summary",
                defects=f"{defect_hits}/{len(defects)}",
                good=f"{good_hits}/{len(good)}",
                similar_defects=str(similar_defects),
                similar_good=str(similar_good),
            )
        )

    @staticmethod
    def _example_overlaps_cell(example: dict[str, object], cell) -> bool:
        bbox = tuple(example.get("bbox", ()))
        if len(bbox) < 4:
            return False
        left, top, width, height = (float(value) for value in bbox[:4])
        other_left = float(getattr(cell, "left", 0))
        other_top = float(getattr(cell, "top", 0))
        other_width = float(getattr(cell, "width", 0))
        other_height = float(getattr(cell, "height", 0))
        return not (
            left + width < other_left
            or other_left + other_width < left
            or top + height < other_top
            or other_top + other_height < top
        )

    def _grid_good_example_hides_cell(self, cell) -> bool:
        good = [item for item in self._grid_examples if str(item.get("label")) == "good"]
        if not good or str(getattr(cell, "status", "")) == "normal":
            return False
        cell_reasons = {str(reason) for reason in (getattr(cell, "reasons", ()) or ())}
        current = tuple(getattr(self._grid_inspection_result, "per_cell_results", ()) or ())
        for example in good:
            if self._example_overlaps_cell(example, cell):
                return True
            for other in current:
                if other is cell or str(getattr(other, "status", "")) == "normal":
                    continue
                if not self._example_overlaps_cell(example, other):
                    continue
                other_reasons = {str(reason) for reason in (getattr(other, "reasons", ()) or ())}
                if cell_reasons.intersection(other_reasons) and self._example_similar({"bbox": getattr(other, "bbox", ())}, cell):
                    return True
        return False

    def _example_overlaps_defect(self, example: dict[str, object], cells) -> bool:
        return any(
            str(getattr(cell, "status", "")) != "normal" and self._example_overlaps_cell(example, cell)
            for cell in cells
        )

    @staticmethod
    def _example_similar(example: dict[str, object], cell) -> bool:
        bbox = tuple(example.get("bbox", ()))
        if len(bbox) < 4:
            return False
        example_width = max(1.0, float(bbox[2]))
        example_height = max(1.0, float(bbox[3]))
        cell_width = max(1.0, float(getattr(cell, "width", 1)))
        cell_height = max(1.0, float(getattr(cell, "height", 1)))
        area_ratio = (cell_width * cell_height) / (example_width * example_height)
        aspect_gap = abs((example_width / example_height) - (cell_width / cell_height))
        return 0.55 <= area_ratio <= 1.8 and aspect_gap <= 0.45

    def _set_grid_example_mode(self, enabled: bool) -> None:
        self._grid_example_mode = bool(enabled)

    def _clear_grid_examples(self) -> None:
        self._grid_examples = []
        self._publish_grid_examples()
        self._sync_grid_examples_dialog()
        self._clear_grid_cell_defects_overlay_cache()
        self._refresh_grid_example_summary()
        if self._selected_result_kind() == "grid_cell_defects":
            self._refresh_result_layer()

    def _example_source_pixmap(self) -> QPixmap:
        pixmap = self.original_item.pixmap()
        if pixmap is None or pixmap.isNull():
            pixmap = self.first_source_item.pixmap()
        return pixmap if pixmap is not None else QPixmap()

    def _open_grid_examples_dialog(self) -> None:
        from .grid_examples_dialog import GridExamplesDialog

        existing = getattr(self, "_grid_examples_dialog", None)
        if existing is not None:
            existing.close()
        dialog = GridExamplesDialog(self._t, self._grid_examples, self._example_source_pixmap(), parent=self)
        dialog.examplesChanged.connect(self._on_grid_examples_dialog_changed)
        self._grid_examples_dialog = dialog
        dialog.show()
        dialog.raise_()

    def _sync_grid_examples_dialog(self) -> None:
        dialog = getattr(self, "_grid_examples_dialog", None)
        if dialog is None:
            return
        dialog.set_examples(self._grid_examples, self._example_source_pixmap())

    def _on_grid_examples_dialog_changed(self, examples: list) -> None:
        self._grid_examples = [dict(item) for item in examples]
        self._publish_grid_examples()
        self._clear_grid_cell_defects_overlay_cache()
        self._refresh_grid_example_summary()
        if self._selected_result_kind() == "grid_cell_defects":
            self._refresh_result_layer()

    def _publish_grid_examples(self) -> None:
        callback = getattr(self, "_on_grid_examples_changed", None)
        if callable(callback):
            callback(list(self._grid_examples))

    def _publish_grid_defect_count(self) -> None:
        result = self._grid_inspection_result
        if result is None:
            return
        count = sum(
            1
            for cell in (getattr(result, "per_cell_results", ()) or ())
            if str(getattr(cell, "status", "")) != "normal"
            and not self._grid_good_example_hides_cell(cell)
            and self._grid_cell_error_type_visible(cell)
        )
        self.show_grid_preview_message(self._t("grid_tuning.preview_count", count=count))

    def _scale_pixmap_item_to_scene(self, item) -> None:
        pixmap = item.pixmap()
        scene = self.overlay_view.scene()
        if pixmap is None or pixmap.isNull() or scene is None:
            item.setTransform(QTransform())
            return
        rect = scene.sceneRect()
        item.setTransform(
            QTransform.fromScale(
                max(rect.width(), 1.0) / max(float(pixmap.width()), 1.0),
                max(rect.height(), 1.0) / max(float(pixmap.height()), 1.0),
            )
        )

    def _grid_scene_scale(self) -> tuple[float, float]:
        scene = self.overlay_view.scene()
        result = self._grid_cell_analysis_result()
        image_width = max(1.0, float(getattr(result, "image_width", 1) or 1))
        image_height = max(1.0, float(getattr(result, "image_height", 1) or 1))
        if scene is None:
            return 1.0, 1.0
        rect = scene.sceneRect()
        return max(rect.width(), 1.0) / image_width, max(rect.height(), 1.0) / image_height

    def _clear_grid_mark_items(self) -> None:
        scene = self.overlay_view.scene()
        for item in list(getattr(self, "_grid_mark_items", ()) or ()):
            if scene is not None:
                scene.removeItem(item)
        self._grid_mark_items = []

    def _rebuild_grid_mark_items(self) -> None:
        """The marks of the frame (ui.defect_marks): an outline or a shape per type, the conductor zone
        faint under them; a type singled out in the legend keeps its colour, the others fade."""

        from .defect_marks import add_mark_items, shown_types

        self._clear_grid_mark_items()
        self._grid_marked_cells = []
        self._grid_type_counts = {}
        scene = self.overlay_view.scene()
        if scene is None or self._selected_result_kind() != "grid_cell_defects":
            self._sync_grid_legend()
            return
        scale_x, scale_y = self._grid_scene_scale()
        result = self._grid_cell_analysis_result()
        checks = getattr(self, "grid_error_type_checks", {}) or {}
        enabled = {key for key, checkbox in checks.items() if checkbox.isChecked()} if checks else None
        solo = self._grid_solo_type
        hot = self._grid_hot_cell
        items: list = []
        for cell in getattr(result, "per_cell_results", ()) or ():
            status = str(getattr(cell, "status", "") or "")
            if not self._grid_mark_status_visible(status):
                continue
            if status != "normal" and self._grid_good_example_hides_cell(cell):
                continue
            if status != "normal" and not self._grid_cell_error_type_visible(cell):
                continue
            reasons = {str(reason) for reason in (getattr(cell, "reasons", ()) or ())}
            zone_mode = self._conductor_zone_draw_mode(reasons)
            if zone_mode == "skip":
                continue
            if status == "normal" or not reasons:
                x, y, w, h = (float(value) for value in tuple(getattr(cell, "bbox", (0, 0, 1, 1)))[:4])
                pen = QPen(QColor(148, 163, 184, 120), 1.0)
                pen.setCosmetic(True)
                item = scene.addRect(QRectF(x * scale_x, y * scale_y, w * scale_x, h * scale_y), pen, QBrush(Qt.BrushStyle.NoBrush))
                item.setZValue(29.0)
                items.append(item)
                continue
            types = shown_types(reasons, enabled)
            if zone_mode == "cell":
                types = [kind for kind in types if kind != "conductor_zone"]
            if not types:
                continue
            for kind in types:
                self._grid_type_counts[kind] = self._grid_type_counts.get(kind, 0) + 1
            is_zone = types == ["conductor_zone"]
            is_hot = cell is hot
            dim = solo is not None and solo not in types
            for item in add_mark_items(scene, cell, scale_x, scale_y, types, dim=dim, hot=is_hot):
                item.setZValue(25.0 if is_zone else (32.0 if is_hot else 30.0))
                items.append(item)
            if not is_zone:
                self._grid_marked_cells.append(cell)
        self._grid_marked_cells.sort(key=lambda cell: (tuple(cell.bbox)[1], tuple(cell.bbox)[0]))
        for example in self._grid_examples:
            bbox = tuple(example.get("bbox", ()))
            if len(bbox) < 4:
                continue
            label = str(example.get("label") or "good")
            color = QColor(34, 197, 94) if label == "good" else grid_inspection_error_type_color(label)
            pen = QPen(color, 4.0, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            rect = QRectF(
                float(bbox[0]) * scale_x,
                float(bbox[1]) * scale_y,
                max(8.0, float(bbox[2]) * scale_x),
                max(8.0, float(bbox[3]) * scale_y),
            )
            item = scene.addRect(rect, pen, QBrush(Qt.BrushStyle.NoBrush))
            item.setZValue(40.0)
            items.append(item)
        self._grid_mark_items = items
        self._sync_grid_legend()

    # Legend, hover and the way through the defects -------------------------------------------------

    def _grid_type_label(self, error_type: str) -> str:
        labels = {str(value): self._t(label_key) for label_key, value in GRID_INSPECTION_ERROR_TYPE_OPTIONS}
        return labels.get(str(error_type), str(error_type))

    def _sync_grid_legend(self) -> None:
        bar = getattr(self, "grid_legend_bar", None)
        if bar is None:
            return
        shown = self._selected_result_kind() == "grid_cell_defects"
        bar.setVisible(bool(shown))
        if not shown:
            return
        from .defect_marks import shown_types

        counts = self._grid_type_counts
        order = shown_types(counts)
        for kind in list(self._grid_legend_buttons):
            if kind not in counts:
                button = self._grid_legend_buttons.pop(kind)
                self._grid_legend_layout.removeWidget(button)
                button.deleteLater()
        for index, kind in enumerate(order):
            button = self._grid_legend_buttons.get(kind)
            if button is None:
                button = QToolButton(bar)
                button.setCheckable(True)
                button.setIcon(grid_inspection_error_type_icon(kind))
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
                button.setToolTip(self._t("details.legend_solo_hint"))
                button.clicked.connect(lambda _checked=False, kind=kind: self._toggle_grid_solo(kind))
                self._grid_legend_buttons[kind] = button
            self._grid_legend_layout.insertWidget(index, button)
            button.setText(f"{self._grid_type_label(kind)} · {counts[kind]}")
            button.blockSignals(True)
            button.setChecked(self._grid_solo_type == kind)
            button.blockSignals(False)
        if self._grid_solo_type is not None and self._grid_solo_type not in counts:
            self._grid_solo_type = None
        cells = self._grid_navigable_cells()
        if self._grid_defect_index >= len(cells):
            self._grid_defect_index = -1
        position = "—" if self._grid_defect_index < 0 else str(self._grid_defect_index + 1)
        self.grid_defect_position_label.setText(f"{position} / {len(cells)}")
        self.grid_defect_position_label.setToolTip(self._t("details.defect_steps_hint"))
        for button in (self.grid_prev_defect_button, self.grid_next_defect_button):
            button.setEnabled(bool(cells))
            button.setToolTip(self._t("details.defect_steps_hint"))

    def _toggle_grid_solo(self, kind: str) -> None:
        self._grid_solo_type = None if self._grid_solo_type == kind else str(kind)
        self._grid_defect_index = -1
        self._rebuild_grid_mark_items()

    def _grid_navigable_cells(self) -> list:
        from .defect_marks import shown_types

        cells = list(self._grid_marked_cells)
        if self._grid_solo_type is None:
            return cells
        return [cell for cell in cells if self._grid_solo_type in shown_types(getattr(cell, "reasons", ()) or ())]

    def _step_grid_defect(self, delta: int) -> bool:
        """The next or the previous defect of the frame (of the singled-out type), zoomed to."""

        if self._selected_result_kind() != "grid_cell_defects":
            return False
        cells = self._grid_navigable_cells()
        if not cells:
            return False
        if self._grid_defect_index < 0:
            self._grid_defect_index = 0 if delta > 0 else len(cells) - 1
        else:
            self._grid_defect_index = (self._grid_defect_index + int(delta)) % len(cells)
        cell = cells[self._grid_defect_index]
        scale_x, scale_y = self._grid_scene_scale()
        x, y, w, h = (float(value) for value in tuple(cell.bbox)[:4])
        self._pending_grid_defect_focus = {"bbox": (x * scale_x, y * scale_y, w * scale_x, h * scale_y)}
        self._grid_hot_cell = cell
        self._rebuild_grid_mark_items()
        self._apply_pending_grid_defect_focus()
        return True

    def _marked_cell_at(self, scene_pos: QPointF):
        """The smallest marked defect under the cursor, with a few screen pixels of slack."""

        if self._selected_result_kind() != "grid_cell_defects":
            return None
        scale_x, scale_y = self._grid_scene_scale()
        x = float(scene_pos.x()) / max(scale_x, 1e-6)
        y = float(scene_pos.y()) / max(scale_y, 1e-6)
        view_scale = max(abs(float(self.overlay_view.transform().m11())), 1e-6)
        slack = DEBRIS_HOVER_SLACK_SCREEN_PX / (view_scale * max(scale_x, 1e-6))
        chosen, chosen_area = None, None
        for cell in self._grid_marked_cells or self._grid_defect_cells():
            left, top, width, height = (float(value) for value in tuple(cell.bbox)[:4])
            if left - slack <= x <= left + width + slack and top - slack <= y <= top + height + slack:
                area = width * height
                if chosen_area is None or area < chosen_area:
                    chosen, chosen_area = cell, area
        return chosen

    def _grid_defect_cells(self) -> list:
        """The shown defects of the frame (what the marks are drawn for), without drawing them."""

        from .defect_marks import shown_types

        checks = getattr(self, "grid_error_type_checks", {}) or {}
        enabled = {key for key, checkbox in checks.items() if checkbox.isChecked()} if checks else None
        found = []
        for cell in getattr(self._grid_cell_analysis_result(), "per_cell_results", ()) or ():
            status = str(getattr(cell, "status", "") or "")
            reasons = {str(reason) for reason in (getattr(cell, "reasons", ()) or ())}
            if status == "normal" or not reasons or not self._grid_mark_status_visible(status):
                continue
            if self._grid_good_example_hides_cell(cell) or not self._grid_cell_error_type_visible(cell):
                continue
            if [kind for kind in shown_types(reasons, enabled) if kind != "conductor_zone"]:
                found.append(cell)
        return found

    def _grid_mark_hover_text(self, cell) -> str:
        from .defect_marks import shown_types

        types = shown_types(getattr(cell, "reasons", ()) or ())
        lines = [" + ".join(self._grid_type_label(kind) for kind in types)]
        x, y, w, h = (int(value) for value in tuple(cell.bbox)[:4])
        lines.append(self._t("details.mark_size", width=w, height=h, x=x, y=y))
        if "small_artifact" in types:
            debris = self._debris_hover_text(cell)
            if debris:
                lines.append(debris)
        dirt_level = self._grid_cell_dirt_level(cell)
        if dirt_level:
            lines.append(self._t("dirt.error_in_dirt", level=self._t(f"dirt.level.{dirt_level}")))
        return "\n".join(line for line in lines if line)

    def _debris_cell_at(self, scene_pos: QPointF):
        """Smallest shown debris mark under the cursor, with a few screen pixels of slack for tiny pieces."""

        if self._selected_result_kind() != "grid_cell_defects":
            return None
        scale_x, scale_y = self._grid_scene_scale()
        x = float(scene_pos.x()) / max(scale_x, 1e-6)
        y = float(scene_pos.y()) / max(scale_y, 1e-6)
        view_scale = max(abs(float(self.overlay_view.transform().m11())), 1e-6)
        slack = DEBRIS_HOVER_SLACK_SCREEN_PX / (view_scale * max(scale_x, 1e-6))
        chosen = None
        chosen_area = None
        for cell in getattr(self._grid_cell_analysis_result(), "per_cell_results", ()) or ():
            if "small_artifact" not in tuple(getattr(cell, "reasons", ()) or ()):
                continue
            if not self._grid_mark_status_visible(str(getattr(cell, "status", "") or "")):
                continue
            if self._grid_good_example_hides_cell(cell) or not self._grid_cell_error_type_visible(cell):
                continue
            left = float(getattr(cell, "left", 0))
            top = float(getattr(cell, "top", 0))
            width = float(getattr(cell, "width", 0))
            height = float(getattr(cell, "height", 0))
            if left - slack <= x <= left + width + slack and top - slack <= y <= top + height + slack:
                area = width * height
                if chosen_area is None or area < chosen_area:
                    chosen = cell
                    chosen_area = area
        return chosen

    def _debris_hover_text(self, cell) -> str:
        area = dict(getattr(cell, "feature_snapshot", ()) or ()).get(CONTOUR_AREA_FEATURE)
        if area is None:
            return ""
        control = getattr(self, "grid_debris_min_area_control", None)
        if control is None:
            return self._t("grid_tuning.debris_hover", area=int(round(float(area))))
        return self._t(
            "grid_tuning.debris_hover_with_limit",
            area=int(round(float(area))),
            limit=int(control.value()),
        )

    def _on_overlay_hover(self, scene_pos: QPointF, global_pos: QPoint) -> None:
        if self._selected_result_kind() == FINDINGS_MARKS_KIND:
            finding = self._finding_at(scene_pos)
            if finding is not self._finding_hot:
                self._finding_hot = finding
                self._rebuild_finding_items()
            if finding is None:
                self._hide_debris_hover()
                return
            QToolTip.showText(global_pos, self._finding_hover_text(finding), self.overlay_view.viewport())
            return
        cell = self._marked_cell_at(scene_pos)
        if cell is not self._grid_hot_cell:
            self._grid_hot_cell = cell
            self._rebuild_grid_mark_items()
        text = "" if cell is None else self._grid_mark_hover_text(cell)
        if not text:
            self._hide_debris_hover()
            return
        QToolTip.showText(global_pos, text, self.overlay_view.viewport())

    def _hide_debris_hover(self) -> None:
        QToolTip.hideText()

    def _on_overlay_left_clicked(self, scene_pos: QPointF, _modifiers) -> None:
        if not self._grid_example_mode or self._selected_result_kind() != "grid_cell_defects":
            return
        scale_x, scale_y = self._grid_scene_scale()
        x = float(scene_pos.x()) / max(scale_x, 1e-6)
        y = float(scene_pos.y()) / max(scale_y, 1e-6)
        chosen = None
        chosen_area = None
        for cell in self._grid_example_candidates:
            left = float(getattr(cell, "left", 0))
            top = float(getattr(cell, "top", 0))
            width = float(getattr(cell, "width", 0))
            height = float(getattr(cell, "height", 0))
            if width <= 0 or height <= 0:
                continue
            if left <= x <= left + width and top <= y <= top + height:
                area = width * height
                if chosen_area is None or area < chosen_area:
                    chosen = cell
                    chosen_area = area
        label = str(self.grid_example_label_combo.currentData() or "good")
        if chosen is None:
            side = 48.0
            bbox = (int(round(x - side / 2)), int(round(y - side / 2)), int(side), int(side))
        else:
            bbox = (
                int(getattr(chosen, "left", 0)),
                int(getattr(chosen, "top", 0)),
                max(1, int(getattr(chosen, "width", 1))),
                max(1, int(getattr(chosen, "height", 1))),
            )
        existing = next(
            (item for item in self._grid_examples if tuple(item.get("bbox", ())) == bbox and str(item.get("label")) == label),
            None,
        )
        if existing is not None:
            self._grid_examples.remove(existing)
        else:
            features = None
            snapshot = tuple(getattr(chosen, "feature_snapshot", ()) or ())
            if snapshot:
                features = {str(key): float(value) for key, value in snapshot}
            self._grid_examples.append(
                {
                    "label": "normal" if label == "good" else label,
                    "bbox": bbox,
                    "features": features,
                    "frame_key": str(getattr(self._record, "key", "") or ""),
                }
            )
        self._publish_grid_examples()
        self._sync_grid_examples_dialog()
        self._clear_grid_cell_defects_overlay_cache()
        self._refresh_grid_example_summary()
        self._refresh_result_layer()

    def _refresh_grid_cell_defects_layer(self, *_args) -> None:
        if self._selected_result_kind() != "grid_cell_defects":
            return
        self._clear_grid_cell_defects_overlay_cache()
        self._refresh_result_layer()
        self._refresh_info()

    def _clear_grid_cell_defects_overlay_cache(self, model_id: str | None = None) -> None:
        selected_model = self._selected_model_for_current_comparison() if model_id is None else model_id
        for key in list(self._overlay_cache):
            if not (isinstance(key, tuple) and key and key[0] == "grid_cell_defects"):
                continue
            if selected_model is None or len(key) < 2 or key[1] == selected_model:
                self._overlay_cache.pop(key, None)

    def _result_pixmap_for_model(self, model_id: str | None) -> QPixmap:
        kind = self._selected_result_kind()
        if kind in {"risk_structure", "risk_source", "risk_confidence"}:
            return self._single_result_risk_pixmap(kind)
        if kind in HEURISTIC_RESULT_KINDS:
            return self._heuristic_check_pixmap(kind)
        if kind.startswith("comparison_layer::"):
            return self._comparison_raster_layer_pixmap(kind.split("::", 1)[1])
        if kind == "confidence":
            return self._confidence_overlay_pixmap(model_id)
        if kind == "confidence_bad_areas":
            return self._confidence_bad_areas_pixmap(model_id)
        if kind == "confidence_mix":
            return self._confidence_mix_pixmap(model_id)
        if kind.startswith("result_confidence_"):
            return self._result_confidence_diagnostic_pixmap(model_id, kind)
        if kind == "input_output":
            return self._input_output_heatmap_pixmap(model_id)
        if kind in {"boundary", "point_matches", "diff", "iou", "dice", "bce"}:
            pixmap = self.result_item.pixmap()
            return QPixmap(pixmap)
        pixmap = self.result_item.pixmap()
        return QPixmap(pixmap)

    def _single_result_risk_pixmap(self, kind: str) -> QPixmap:
        cache_key = ("single_result_risk", str(kind))
        cached = self._overlay_cache.get(cache_key)
        if cached is not None:
            return cached
        base = self._base_array()
        intensity = np.zeros(base.shape, dtype=np.float32)
        summary = self._payload.get("single_result_risk")
        prefixes = {
            "risk_structure": ("empty_mask", "full_mask", "tiny_components", "fragmented_mask", "rough_boundary", "excess_holes", "skeleton_complexity", "edge_clipping", "batch_outlier."),
            "risk_source": ("unsupported_boundary", "source_mask_mismatch"),
            "risk_confidence": ("low_confidence",),
        }.get(str(kind), ())
        height, width = intensity.shape
        for reason in tuple(getattr(summary, "reasons", ()) or ()):
            code = str(getattr(reason, "code", ""))
            if not any(code.startswith(prefix) for prefix in prefixes):
                continue
            bbox = getattr(reason, "bbox", None)
            if bbox is None:
                continue
            x, y, w, h = (float(value) for value in bbox)
            x0 = max(0, min(width, int(round(x * width))))
            y0 = max(0, min(height, int(round(y * height))))
            x1 = max(x0 + 1, min(width, int(round((x + w) * width))))
            y1 = max(y0 + 1, min(height, int(round((y + h) * height))))
            intensity[y0:y1, x0:x1] = np.maximum(
                intensity[y0:y1, x0:x1], float(getattr(reason, "contribution", 0.0))
            )
        pixmap = self._bad_area_intensity_pixmap(intensity, self._named_color("input_output_mask"), alpha_scale=250.0)
        self._overlay_cache[cache_key] = pixmap
        return pixmap

    def _heuristic_check_pixmap(self, kind: str) -> QPixmap:
        """Boxes of the heuristic findings of one group, as strong as each finding."""

        cache_key = ("heuristic_check", str(kind))
        cached = self._overlay_cache.get(cache_key)
        if cached is not None:
            return cached
        base = self._base_array()
        intensity = np.zeros(base.shape, dtype=np.float32)
        codes = set(_HEURISTIC_KIND_CODES.get(str(kind), ()))
        summary = self._payload.get("heuristic_check")
        height, width = intensity.shape
        for reason in tuple(getattr(summary, "reasons", ()) or ()):
            bbox = getattr(reason, "bbox", None)
            if bbox is None or str(getattr(reason, "code", "")) not in codes:
                continue
            x, y, w, h = (float(value) for value in bbox)
            x0 = max(0, min(width, int(round(x * width))))
            y0 = max(0, min(height, int(round(y * height))))
            x1 = max(x0 + 1, min(width, int(round((x + w) * width))))
            y1 = max(y0 + 1, min(height, int(round((y + h) * height))))
            intensity[y0:y1, x0:x1] = np.maximum(
                intensity[y0:y1, x0:x1], max(0.35, float(getattr(reason, "contribution", 0.0)))
            )
        pixmap = self._bad_area_intensity_pixmap(intensity, self._named_color("input_output_mask"), alpha_scale=250.0)
        self._overlay_cache[cache_key] = pixmap
        return pixmap

    def _sanitize_export_component(self, value: str) -> str:
        text = str(value or "").strip()
        if not text:
            return "item"
        sanitized = [ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in text]
        collapsed = "".join(sanitized).strip("._")
        return collapsed or "item"

    def _result_overlay_title(self) -> str:
        kind = self._selected_result_kind()
        if kind.startswith("comparison_layer::"):
            layer = self._comparison_raster_layer(kind.split("::", 1)[1])
            return str(getattr(layer, "title", "") or kind.split("::", 1)[1])
        if kind == "boundary":
            return self._t("details.boundary_difference")
        if kind == "iou":
            return self._t("details.iou_overlap")
        if kind == "dice":
            return self._t("details.dice_overlap")
        if kind == "bce":
            return self._t("details.bce_heatmap")
        if kind == "input_output":
            return self._t("details.input_output_heatmap")
        if kind == "grid_cell_defects":
            return self._t("details.grid_cell_defects")
        if kind == "point_matches":
            return self._t("details.point_matches")
        if kind == "confidence":
            return self._t("details.model_confidence_map")
        if kind == "confidence_bad_areas":
            return self._t("details.confidence_bad_areas")
        if kind == "confidence_mix":
            return self._t("details.confidence_mix")
        if kind == "result_confidence_bad_inside":
            return self._t("details.result_confidence_bad_inside")
        if kind == "result_confidence_boundary_uncertainty":
            return self._t("details.result_confidence_boundary_uncertainty")
        if kind == "result_confidence_conflict":
            return self._t("details.result_confidence_conflict")
        if kind == "result_confidence_transition_uncertainty":
            return self._t("details.result_confidence_transition_uncertainty")
        if kind == "risk_structure":
            return self._t("details.risk_structure_regions")
        if kind == "risk_source":
            return self._t("details.risk_source_regions")
        if kind == "risk_confidence":
            return self._t("details.risk_confidence_regions")
        if kind in HEURISTIC_RESULT_KINDS:
            return self._t(f"details.{kind}")
        return self._t("details.difference_heatmap")

    def _refresh_dynamic_labels(self) -> None:
        _preset_key, first_key, second_key = self._current_comparison_tuple()
        self.first_source_layer_title.setText(self._source_display_name(first_key))
        self.second_source_layer_title.setText(self._source_display_name(second_key))
        self.result_layer_title.setText(self._result_overlay_title())
        self._update_color_button_styles()

    def _source_display_name(self, source_key: str | None) -> str:
        if source_key == "original":
            return self._t("details.original")
        source_kind, model_id = self._decode_model_source_key(source_key)
        if model_id is not None and source_kind == "probability":
            return self._model_output_display_name(model_id)
        if model_id is not None:
            return self._model_display_name(model_id)
        return str(source_key or "-")

    def _source_pixmap(self, source_key: str | None, color: QColor, *, prefer_grayscale: bool) -> QPixmap:
        cache_key = (
            "source_pixmap",
            source_key,
            self._selected_layer_view(),
            bool(prefer_grayscale),
            bool(self._is_point_geometry()),
            None,
            color.name(QColor.NameFormat.HexArgb),
        )
        cached = self._overlay_cache.get(cache_key)
        if cached is not None:
            return cached
        view_mode = self._selected_layer_view()
        render_float_map = self._source_render_float_map(source_key)
        float_map = self._source_float_map(source_key)
        if source_key == "original" and render_float_map is not None:
            pixmap = self._grayscale_to_pixmap(np.clip(np.rint(render_float_map * 255.0), 0, 255).astype(np.uint8))
            self._overlay_cache[cache_key] = pixmap
            return pixmap
        if view_mode == "source" and render_float_map is not None:
            pixmap = self._grayscale_to_pixmap(np.clip(np.rint(render_float_map * 255.0), 0, 255).astype(np.uint8))
            self._overlay_cache[cache_key] = pixmap
            return pixmap
        if self._is_point_geometry() and float_map is not None and source_key != "original":
            pixmap = self._intensity_to_pixmap(np.asarray(float_map, dtype=np.float32), color)
            self._overlay_cache[cache_key] = pixmap
            return pixmap
        if self._is_point_geometry() and source_key == "original" and float_map is not None:
            pixmap = self._intensity_to_pixmap(np.asarray(float_map, dtype=np.float32), color)
            self._overlay_cache[cache_key] = pixmap
            return pixmap
        if prefer_grayscale and render_float_map is not None:
            pixmap = self._grayscale_to_pixmap(np.clip(np.rint(render_float_map * 255.0), 0, 255).astype(np.uint8))
            self._overlay_cache[cache_key] = pixmap
            return pixmap
        mask = self._source_mask(source_key)
        if mask is not None:
            pixmap = self._mask_to_pixmap(mask, color)
            self._overlay_cache[cache_key] = pixmap
            return pixmap
        if render_float_map is not None:
            pixmap = self._grayscale_to_pixmap(np.clip(np.rint(render_float_map * 255.0), 0, 255).astype(np.uint8))
            self._overlay_cache[cache_key] = pixmap
            return pixmap
        empty = QPixmap()
        self._overlay_cache[cache_key] = empty
        return empty

    def _comparison_input(self, source_key: str | None, mode: ComparisonMode) -> np.ndarray:
        if mode == ComparisonMode.GRAYSCALE_DIFF:
            value = self._source_float_map(source_key)
            if value is not None:
                return np.asarray(value, dtype=np.float32)
            reference = self._base_array()
            return np.zeros_like(reference, dtype=np.float32)
        value = self._source_mask(source_key)
        if value is not None:
            return np.asarray(value, dtype=bool)
        reference = self._base_array()
        return np.zeros_like(reference, dtype=bool)

    def _comparison_probability_input(self, source_key: str | None) -> np.ndarray:
        source_kind, model_id = self._decode_model_source_key(source_key)
        if model_id is not None:
            probabilities = self._payload.get("model_output_probabilities") or {}
            model_probability = probabilities.get(model_id)
            if model_probability is not None:
                value = np.asarray(model_probability, dtype=np.float32)
                crop_rect = None
                if crop_rect is not None:
                    value = np.asarray(self._crop_ndarray(value, crop_rect), dtype=np.float32)
                return np.clip(value, 0.0, 1.0)
        value = self._source_float_map(source_key)
        if value is None:
            return np.zeros_like(self._base_array(), dtype=np.float32)
        values = np.asarray(value, dtype=np.float32)
        if values.size > 0 and float(np.nanmax(values)) > 1.0:
            values = values / 255.0
        return np.clip(values, 0.0, 1.0)

    def _pairwise_comparison_inputs(
        self, first_key: str | None, second_key: str | None, mode: ComparisonMode
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._comparison_input(first_key, mode), self._comparison_input(second_key, mode)

    def _comparison_overlay_result(
        self,
        first_key: str | None,
        second_key: str | None,
        mode: ComparisonMode,
        color: QColor,
    ) -> tuple[QPixmap, float]:
        cache_key = (
            "comparison_overlay",
            first_key,
            second_key,
            str(mode.value),
            None,
            color.name(QColor.NameFormat.HexArgb),
        )
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, tuple) and len(cached) == 2:
            pixmap, score = cached
            if isinstance(pixmap, QPixmap):
                return pixmap, float(score)
        first, second = self._pairwise_comparison_inputs(first_key, second_key, mode)
        heatmap, score = compute_comparison(first, second, mode)
        pixmap = self._intensity_to_pixmap(np.asarray(heatmap, dtype=np.float32), color)
        result = (pixmap, float(score))
        self._derived_cache[cache_key] = result
        return result

    def _comparison_overlap_result(
        self,
        first_key: str | None,
        second_key: str | None,
        *,
        metric: str,
    ) -> tuple[QPixmap, float]:
        cache_key = (
            "comparison_overlap",
            first_key,
            second_key,
            str(metric),
            None,
            self._named_color("difference_mask").name(QColor.NameFormat.HexArgb),
            self._named_color("first_mask").name(QColor.NameFormat.HexArgb),
            self._named_color("second_mask").name(QColor.NameFormat.HexArgb),
        )
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, tuple) and len(cached) == 2:
            pixmap, score = cached
            if isinstance(pixmap, QPixmap):
                return pixmap, float(score)
        first = self._source_mask(first_key)
        second = self._source_mask(second_key)
        if first is None or second is None:
            return QPixmap(), 0.0
        first_bool = np.asarray(first, dtype=bool)
        second_bool = np.asarray(second, dtype=bool)
        if first_bool.shape != second_bool.shape or first_bool.ndim != 2 or first_bool.size == 0:
            return QPixmap(), 0.0
        intersection = np.logical_and(first_bool, second_bool)
        area_first = int(np.count_nonzero(first_bool))
        area_second = int(np.count_nonzero(second_bool))
        intersection_area = int(np.count_nonzero(intersection))
        union_area = area_first + area_second - intersection_area
        if metric == "dice":
            score = (
                1.0
                if (area_first + area_second) <= 0
                else float((2.0 * intersection_area) / max(1, area_first + area_second))
            )
        else:
            score = 1.0 if union_area <= 0 else float(intersection_area / max(1, union_area))
        height, width = first_bool.shape
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        result_color = self._named_color("difference_mask")
        alpha_value = int(np.clip(np.round(110.0 + 145.0 * float(score)), 0.0, 255.0))
        rgba[intersection, 0] = result_color.red()
        rgba[intersection, 1] = result_color.green()
        rgba[intersection, 2] = result_color.blue()
        rgba[intersection, 3] = alpha_value
        image = QImage(rgba.data, width, height, int(rgba.strides[0]), QImage.Format.Format_RGBA8888).copy()
        pixmap = QPixmap.fromImage(image)
        result = (pixmap, float(score))
        self._derived_cache[cache_key] = result
        return result

    def _bce_heatmap_result(self, first_key: str | None, second_key: str | None) -> tuple[QPixmap, float]:
        cache_key = (
            "bce_heatmap",
            first_key,
            second_key,
            None,
            self._named_color("input_output_mask").name(QColor.NameFormat.HexArgb),
        )
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, tuple) and len(cached) == 2:
            pixmap, score = cached
            if isinstance(pixmap, QPixmap):
                return pixmap, float(score)
        first = self._comparison_probability_input(first_key)
        second = self._comparison_probability_input(second_key)
        if first.shape != second.shape or first.ndim != 2 or first.size == 0:
            return QPixmap(), 0.0
        eps = 1e-6
        first_clipped = np.clip(first, eps, 1.0 - eps)
        second_clipped = np.clip(second, eps, 1.0 - eps)
        forward = -(first_clipped * np.log(second_clipped) + (1.0 - first_clipped) * np.log(1.0 - second_clipped))
        backward = -(second_clipped * np.log(first_clipped) + (1.0 - second_clipped) * np.log(1.0 - first_clipped))
        heatmap = np.asarray((forward + backward) * 0.5, dtype=np.float32)
        score = float(np.mean(heatmap, dtype=np.float64)) if heatmap.size else 0.0
        display = np.clip(1.0 - np.exp(-heatmap), 0.0, 1.0)
        pixmap = self._bad_area_intensity_pixmap(display, self._named_color("input_output_mask"), alpha_scale=250.0)
        result = (pixmap, score)
        self._derived_cache[cache_key] = result
        return result

    def _boundary_overlay_result(
        self, first_key: str | None, second_key: str | None, color: QColor
    ) -> tuple[QPixmap, float]:
        cache_key = (
            "boundary_overlay",
            first_key,
            second_key,
            None,
            color.name(QColor.NameFormat.HexArgb),
        )
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, tuple) and len(cached) == 2:
            pixmap, score = cached
            if isinstance(pixmap, QPixmap):
                return pixmap, float(score)
        first = self._boundary_input(first_key)
        second = self._boundary_input(second_key)
        heatmap, score = compute_comparison(first, second, ComparisonMode.DISAGREEMENT)
        pixmap = self._intensity_to_pixmap(np.asarray(heatmap, dtype=np.float32), color)
        result = (pixmap, float(score))
        self._derived_cache[cache_key] = result
        return result

    def _refresh_scene(self, *, reset_view: bool) -> None:
        if self._payload_loading and not self._payload and self._grid_inspection_result is None:
            self.original_item.setPixmap(QPixmap())
            self.first_source_item.setPixmap(QPixmap())
            self.second_source_item.setPixmap(QPixmap())
            self.result_item.setPixmap(QPixmap())
            self._update_layer_states()
            return
        grid_details = self._selected_result_kind() == "grid_cell_defects"
        base_array = self._grid_scene_base_array() if grid_details else self._base_array()
        height, width = base_array.shape
        scene = self.overlay_view.scene()
        assert scene is not None
        scene.setSceneRect(0.0, 0.0, float(width), float(height))
        overlay = getattr(self, "dirt_overlay", None)
        if overlay is not None:
            overlay.rebuild()
        base_pixmap_key = (
            (
                "grid_base_pixmap",
                self._grid_model_output_path(),
                width,
                height,
            )
            if grid_details
            else ("base_pixmap", str(self._payload.get("selected_model_id") or ""))
        )
        base_pixmap = self._overlay_cache.get(base_pixmap_key)
        if base_pixmap is None:
            base_pixmap = self._grayscale_to_pixmap(base_array)
            self._overlay_cache[base_pixmap_key] = base_pixmap
        if not grid_details:
            self.original_item.setPixmap(base_pixmap)
        _preset_key, first_key, second_key = self._current_comparison_tuple()
        mode = self._current_operation_mode()
        prefer_grayscale = self._selected_result_kind() == "diff" and mode == ComparisonMode.GRAYSCALE_DIFF
        if grid_details:
            self._refresh_grid_layer_pixmaps()
        else:
            self.first_source_item.setPixmap(
                self._source_pixmap(first_key, self._named_color("first_mask"), prefer_grayscale=prefer_grayscale)
            )
            self.second_source_item.setPixmap(
                self._source_pixmap(second_key, self._named_color("second_mask"), prefer_grayscale=prefer_grayscale)
            )
        self._refresh_result_layer()
        self._refresh_dynamic_labels()
        self._update_result_controls()
        self._update_layer_states()
        if reset_view:
            self._schedule_reset_view()

    def _clear_selection_overlay_items(self) -> None:
        items = list(getattr(self, "_selection_overlay_items", ()) or ())
        if not items:
            self._selection_overlay_items = []
            return
        scene = self.overlay_view.scene()
        for item in items:
            if scene is not None:
                scene.removeItem(item)
        self._selection_overlay_items = []

    def _sync_selection_overlay_items(self) -> None:
        self._clear_selection_overlay_items()

    def focus_grid_cell_defect(self, payload: dict[str, object] | None) -> None:
        self._pending_grid_defect_focus = dict(payload or {})
        index = self.result_kind_combo.findData("grid_cell_defects")
        if index >= 0 and self.result_kind_combo.currentIndex() != index:
            self.result_kind_combo.setCurrentIndex(index)
        if self._payload_loading:
            return
        self._refresh_scene(reset_view=False)
        self._apply_pending_grid_defect_focus()

    def focus_attention_issue(self, payload: dict[str, object] | None) -> None:
        self._pending_attention_focus = dict(payload or {})
        index = self.result_kind_combo.findData("attention_issues")
        if index >= 0 and self.result_kind_combo.currentIndex() != index:
            self.result_kind_combo.setCurrentIndex(index)
        if self._payload_loading:
            return
        self._refresh_scene(reset_view=False)
        self._apply_pending_attention_focus()

    def _apply_pending_attention_focus(self) -> None:
        payload = self._pending_attention_focus
        if not payload or self._payload_loading:
            return
        bbox_value = payload.get("bbox")
        if not isinstance(bbox_value, (tuple, list)) or len(bbox_value) < 4:
            return
        try:
            nx, ny, nw, nh = (float(bbox_value[0]), float(bbox_value[1]), float(bbox_value[2]), float(bbox_value[3]))
        except Exception:
            return
        if nw <= 0.0 or nh <= 0.0:
            return
        base = self._base_array()
        height, width = base.shape[:2]
        x = nx * width
        y = ny * height
        w = max(1.0, nw * width)
        h = max(1.0, nh * height)
        scene = self.overlay_view.scene()
        if scene is None:
            return
        self._clear_selection_overlay_items()
        rect = QRectF(x, y, w, h)
        pen = QPen(QColor(255, 230, 72, 255), 2.0)
        pen.setCosmetic(True)
        item = scene.addRect(rect, pen, QBrush(Qt.BrushStyle.NoBrush))
        item.setZValue(50.0)
        self._selection_overlay_items = [item]
        margin = max(18.0, max(w, h) * 3.0)
        target = rect.adjusted(-margin, -margin, margin, margin).intersected(scene.sceneRect())
        if target.isNull():
            target = rect.adjusted(-margin, -margin, margin, margin)
        self.overlay_view._smooth_zoom.stop()
        self.overlay_view.fitInView(target, Qt.AspectRatioMode.KeepAspectRatio)
        self.overlay_view.centerOn(rect.center())

    def _resolve_attention_issues(self, model_id: str | None = None) -> tuple[AttentionIssue, ...]:
        target_model = str(model_id or self._confidence_model_id() or self._selected_model_for_current_comparison() or "")
        compute_mode = self._attention_compute_mode()
        cache_key = ("attention_issues_resolved", target_model, compute_mode)
        cached = self._derived_cache.get(cache_key)
        if isinstance(cached, tuple):
            return cached
        by_model = self._payload.get("attention_issues_by_model") or {}
        raw_issues: tuple[AttentionIssue, ...] = ()
        if isinstance(by_model, dict) and target_model in by_model:
            raw_issues = attention_issues_from_payload(by_model.get(target_model))
            self._derived_cache[cache_key] = tuple(raw_issues)
            return tuple(raw_issues)
        self._ensure_attention_issues_ready(target_model, compute_mode)
        return ()

    def _ensure_attention_issues_ready(self, model_id: str, compute_mode: str) -> None:
        if not model_id or not self._payload:
            return
        cache_key = ("attention_issues_resolved", model_id, compute_mode)
        if isinstance(self._derived_cache.get(cache_key), tuple):
            return
        if self._loading_attention_model_id == model_id and self._attention_thread is not None:
            return
        masks = self._payload.get("model_masks") or {}
        mask = masks.get(model_id) if isinstance(masks, dict) else None
        output_probs = self._payload.get("model_output_probabilities") or {}
        probs = self._payload.get("model_probabilities") or {}
        original = self._payload.get("original_gray")
        available = self._payload.get("model_confidence_output_available") or {}
        values = None
        source = "output"
        if (
            isinstance(output_probs, dict)
            and model_id in output_probs
            and bool(available.get(model_id, False))
        ):
            values = output_probs[model_id]
            source = "confidence"
        elif isinstance(probs, dict) and model_id in probs:
            values = probs[model_id]
            source = "output"
        if values is None:
            self._derived_cache[cache_key] = ()
            return

        previous_worker = self._attention_worker
        previous_thread = self._attention_thread
        if previous_worker is not None:
            request_cancel = getattr(previous_worker, "request_cancel", None)
            if callable(request_cancel):
                request_cancel()
        if previous_thread is not None:
            previous_thread.quit()
            if previous_worker is not None and previous_thread.isRunning():
                self._retired_attention_workers.append((previous_worker, previous_thread))

        self._attention_request_generation += 1
        generation = int(self._attention_request_generation)
        thread = QThread()
        worker = AttentionIssuesWorker(
            values=values,
            mask=mask,
            original=original,
            source=source,
            model_id=model_id,
            compute_mode=compute_mode,
            performance_config=self._performance_config,
        )
        self._attention_thread = thread
        self._attention_worker = worker
        self._loading_attention_model_id = model_id
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(
            lambda payload, mid=model_id, mode=compute_mode, g=generation: self._on_attention_issues_loaded(
                mid, mode, payload, generation=g
            )
        )
        worker.failed.connect(
            lambda _message, mid=model_id, mode=compute_mode, g=generation: self._on_attention_issues_loaded(
                mid, mode, {"issues": []}, generation=g
            )
        )
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(lambda w=worker, t=thread: self._cleanup_attention_worker(w, t))
        thread.start()

    def _on_attention_issues_loaded(
        self,
        model_id: str,
        compute_mode: str,
        payload: object,
        *,
        generation: int | None = None,
    ) -> None:
        if generation is not None and int(generation) != int(self._attention_request_generation):
            return
        issues_payload = payload.get("issues") if isinstance(payload, dict) else ()
        issues = attention_issues_from_payload(issues_payload)
        cache_key = ("attention_issues_resolved", model_id, compute_mode)
        self._derived_cache[cache_key] = tuple(issues)
        by_model = dict(self._payload.get("attention_issues_by_model") or {})
        by_model[model_id] = [issue.to_dict() for issue in issues]
        self._payload["attention_issues_by_model"] = by_model
        self._loading_attention_model_id = None
        if self._selected_result_kind() == "attention_issues":
            self._overlay_cache.pop(("attention_issues_pixmap", model_id, compute_mode), None)
            self._refresh_result_layer()
            self._refresh_info()

    def _cleanup_attention_worker(self, worker=None, thread: QThread | None = None) -> None:
        target_worker = worker or self._attention_worker
        target_thread = thread or self._attention_thread
        if target_worker is not None:
            target_worker.deleteLater()
        if target_thread is not None:
            target_thread.deleteLater()
        self._retired_attention_workers = [
            (retired_worker, retired_thread)
            for retired_worker, retired_thread in self._retired_attention_workers
            if retired_worker is not target_worker and retired_thread is not target_thread
        ]
        if worker is None or worker is self._attention_worker:
            self._attention_worker = None
        if thread is None or thread is self._attention_thread:
            self._attention_thread = None
            self._loading_attention_model_id = None

    def _stop_attention_worker(self) -> None:
        worker = self._attention_worker
        thread = self._attention_thread
        if worker is not None:
            request_cancel = getattr(worker, "request_cancel", None)
            if callable(request_cancel):
                request_cancel()
        if thread is not None:
            thread.quit()
            if thread.isRunning() and worker is not None:
                self._retired_attention_workers.append((worker, thread))
            elif worker is not None or thread is not None:
                self._cleanup_attention_worker(worker, thread)
        self._attention_worker = None
        self._attention_thread = None
        self._loading_attention_model_id = None
        self._attention_request_generation += 1

    def _attention_issues_pixmap(self, model_id: str | None) -> QPixmap:
        target_model = str(model_id or self._confidence_model_id() or self._selected_model_for_current_comparison() or "")
        compute_mode = self._attention_compute_mode()
        cache_key = ("attention_issues_pixmap", target_model, compute_mode)
        cached = self._overlay_cache.get(cache_key)
        issues = self._resolve_attention_issues(model_id)
        if self._attention_issues != issues:
            self._attention_issues = issues
            self._populate_attention_issues_list(issues)
        elif not hasattr(self, "attention_issues_list") or self.attention_issues_list.count() == 0:
            self._populate_attention_issues_list(issues)
        if isinstance(cached, QPixmap) and not cached.isNull():
            return cached
        if not issues and self._loading_attention_model_id == target_model:
            return QPixmap()
        base = self._base_array()
        height, width = base.shape[:2]
        image = QImage(width, height, QImage.Format.Format_ARGB32)
        image.fill(QColor(0, 0, 0, 0))
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for issue in issues:
            color = attention_issue_type_color(issue.issue_type)
            color.setAlpha(90)
            x = float(issue.bbox[0]) * width
            y = float(issue.bbox[1]) * height
            w = max(2.0, float(issue.bbox[2]) * width)
            h = max(2.0, float(issue.bbox[3]) * height)
            rect = QRectF(x, y, w, h)
            painter.fillRect(rect, color)
            border = QColor(color)
            border.setAlpha(220)
            pen = QPen(border, 2.0)
            painter.setPen(pen)
            painter.drawRect(rect)
        painter.end()
        pixmap = QPixmap.fromImage(image)
        self._overlay_cache[cache_key] = pixmap
        return pixmap

    def _populate_attention_issues_list(self, issues: tuple[AttentionIssue, ...]) -> None:
        if not hasattr(self, "attention_issues_list"):
            return
        issue_ids = tuple(issue.issue_id for issue in issues)
        if getattr(self, "_attention_issue_list_ids", None) == issue_ids and self.attention_issues_list.count() > 0:
            return
        self._attention_issue_list_ids = issue_ids
        blocker = QSignalBlocker(self.attention_issues_list)
        self.attention_issues_list.clear()
        if not issues:
            item = QListWidgetItem(self._t("details.attention_issues_empty"))
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.attention_issues_list.addItem(item)
            del blocker
            return
        for issue in issues:
            label = f"{self._t(issue.label_key)} · {issue.severity} · {issue.score:.2f}"
            item = QListWidgetItem(attention_issue_type_icon(issue.issue_type), label)
            item.setData(Qt.ItemDataRole.UserRole, issue.to_dict())
            self.attention_issues_list.addItem(item)
        del blocker
        if self.attention_issues_list.count() > 0:
            self.attention_issues_list.setCurrentRow(0)

    def _on_attention_issue_selected(self) -> None:
        item = self.attention_issues_list.currentItem() if hasattr(self, "attention_issues_list") else None
        if item is None:
            return
        payload = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(payload, dict):
            self.focus_attention_issue(payload)

    def _step_attention_issue(self, delta: int) -> None:
        if not hasattr(self, "attention_issues_list") or self.attention_issues_list.count() <= 0:
            return
        row = self.attention_issues_list.currentRow()
        if row < 0:
            row = 0
        next_row = (row + int(delta)) % self.attention_issues_list.count()
        self.attention_issues_list.setCurrentRow(next_row)

    def _apply_pending_grid_defect_focus(self) -> None:
        payload = self._pending_grid_defect_focus
        if not payload or self._payload_loading:
            return
        bbox_value = payload.get("bbox")
        if not isinstance(bbox_value, (tuple, list)) or len(bbox_value) < 4:
            return
        try:
            x, y, width, height = (
                float(bbox_value[0]),
                float(bbox_value[1]),
                float(bbox_value[2]),
                float(bbox_value[3]),
            )
        except Exception:
            return
        if width <= 0.0 or height <= 0.0:
            return
        scene = self.overlay_view.scene()
        if scene is None:
            return
        self._clear_selection_overlay_items()
        rect = QRectF(x, y, width, height)
        if not payload.get("dirt_zone"):
            # A dirty zone is outlined by the dirt layer itself, not boxed.
            pen = QPen(QColor(255, 230, 72, 255), 2.0)
            pen.setCosmetic(True)
            item = scene.addRect(rect, pen, QBrush(Qt.BrushStyle.NoBrush))
            item.setZValue(50.0)
            self._selection_overlay_items = [item]
        margin = max(18.0, max(width, height) * 3.0)
        target = rect.adjusted(-margin, -margin, margin, margin).intersected(scene.sceneRect())
        if target.isNull():
            target = rect.adjusted(-margin, -margin, margin, margin)
        self.overlay_view._smooth_zoom.stop()
        self.overlay_view.fitInView(target, Qt.AspectRatioMode.KeepAspectRatio)
        self.overlay_view.centerOn(rect.center())


    # Findings of the validation checks -----------------------------------------------------------------

    def _effective_allowed_kinds(self) -> tuple[str, ...]:
        """The layers of a restricted window, with the findings first (not for memory cells)."""

        base = tuple(self._allowed_result_kinds)
        if not base or base == ("grid_cell_defects",):
            return base
        extra = [FINDINGS_MARKS_KIND, FINDINGS_HEAT_KIND]
        if self._findings_photo_maps_available():
            extra.extend(PHOTO_MAP_KINDS)
        return tuple(extra) + tuple(kind for kind in base if kind not in extra)

    def _findings_photo_maps_available(self) -> bool:
        payload = self._findings_payload or {}
        return payload.get("photo_quality") is not None and payload.get("photo_metal") is not None

    def _findings_enabled(self) -> bool:
        """The findings of the validation checks are not for the memory-cell window."""

        return tuple(self._allowed_result_kinds) != ("grid_cell_defects",)

    def _start_findings_worker(self, generation: int) -> None:
        self._stop_findings_worker()
        self._clear_finding_items()
        self._findings_payload = None
        self._finding_index = -1
        self._finding_hot = None
        self._finding_list_keys = None
        enabled = self._findings_enabled()
        self.findings_group.setVisible(enabled)
        self._findings_loading = enabled
        if not enabled:
            return
        thread = QThread()
        worker = DetailFindingsWorker(self._record, self._build_result, performance_config=self._performance_config)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(lambda payload, g=generation: self._on_findings_loaded(payload, g))
        worker.failed.connect(lambda message, g=generation: self._on_findings_failed(message, g))
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(lambda w=worker, t=thread: self._cleanup_findings_worker(w, t))
        self._findings_worker = worker
        self._findings_thread = thread
        self._sync_findings_panel()
        thread.start()

    def _stop_findings_worker(self) -> None:
        worker, thread = self._findings_worker, self._findings_thread
        if thread is not None:
            thread.quit()
            if thread.isRunning() and worker is not None:
                self._retired_findings_workers.append((worker, thread))
            else:
                self._cleanup_findings_worker(worker, thread)
        self._findings_worker = None
        self._findings_thread = None

    def _cleanup_findings_worker(self, worker, thread) -> None:
        if worker is not None:
            worker.deleteLater()
        if thread is not None:
            thread.deleteLater()
        self._retired_findings_workers = [
            (old_worker, old_thread)
            for old_worker, old_thread in self._retired_findings_workers
            if old_worker is not worker and old_thread is not thread
        ]
        if worker is self._findings_worker:
            self._findings_worker = None
        if thread is self._findings_thread:
            self._findings_thread = None

    def _on_findings_loaded(self, payload: dict[str, object], generation: int) -> None:
        if int(generation) != int(self._detail_request_generation):
            return
        self._findings_loading = False
        self._findings_payload = dict(payload or {})
        kinds = {finding.kind for finding in self._findings_all()}
        if self._finding_solo_kind not in kinds:
            self._finding_solo_kind = None
        self._sync_findings_model_combo()
        sticky = self._sticky_result_kind if self._sticky_result_kind in PHOTO_MAP_KINDS else None
        if self._payload or self._allowed_result_kinds:
            self._refresh_result_kind_options(sticky or self._selected_result_kind())
        if self._selected_result_kind() in FINDINGS_RESULT_KINDS and not self._payload_loading:
            self._refresh_result_layer()
        else:
            self._sync_findings_panel()

    def _on_findings_failed(self, message: str, generation: int) -> None:
        if int(generation) != int(self._detail_request_generation):
            return
        self._findings_loading = False
        self._findings_payload = {"findings": (), "error": str(message)}
        self._sync_findings_panel()

    def _findings_all(self) -> tuple:
        return tuple((self._findings_payload or {}).get("findings") or ())

    def _findings_merged(self) -> tuple[list, dict[int, tuple]]:
        """The findings with repeats folded (ui.finding_marks.merge_findings), worked out once per
        payload: the same thing found by two checks, a fault of the photo found once per model."""

        payload = self._findings_payload
        if payload is None:
            return [], {}
        merged = payload.get("_merged")
        if merged is None:
            pairs = merge_findings(self._findings_all())
            merged = ([lead for lead, _twins in pairs], {id(lead): twins for lead, twins in pairs})
            payload["_merged"] = merged
        return merged

    def _findings_model_filter(self) -> str | None:
        combo = getattr(self, "findings_model_combo", None)
        value = combo.currentData() if combo is not None else None
        return str(value) if value else None

    def _findings_shown(self) -> list:
        model = self._findings_model_filter()
        leads, _twins = self._findings_merged()
        return [finding for finding in leads if model is None or not finding.model_id or finding.model_id == model]

    def _findings_navigable(self) -> list:
        shown = self._findings_shown()
        if self._finding_solo_kind is not None:
            shown = [finding for finding in shown if finding.kind == self._finding_solo_kind]
        # Places top to bottom and left to right, worst first in one place; the whole frame last.
        return sorted(
            shown,
            key=lambda finding: (
                finding.box is None,
                round((finding.box or (0, 0, 0, 0))[1], 3),
                round((finding.box or (0, 0, 0, 0))[0], 3),
                -finding.severity,
            ),
        )

    def _findings_model_names(self) -> dict[str, str]:
        return {str(spec.model_id): str(spec.display_name or spec.model_id) for spec in self._build_result.model_specs}

    def _sync_findings_model_combo(self) -> None:
        combo = self.findings_model_combo
        current = combo.currentData()
        ids = list(
            dict.fromkeys(
                [
                    *[str(value) for value in ((self._findings_payload or {}).get("model_ids") or ())],
                    *[finding.model_id for finding in self._findings_all() if finding.model_id],
                ]
            )
        )
        names = self._findings_model_names()
        blocker = QSignalBlocker(combo)
        combo.clear()
        combo.addItem(self._t("details.findings_all_models"), None)
        for model_id in ids:
            combo.addItem(names.get(model_id, model_id), model_id)
        index = combo.findData(current)
        combo.setCurrentIndex(index if index >= 0 else 0)
        del blocker
        combo.setVisible(len(ids) > 1)

    def _on_findings_filter_changed(self, _index: int) -> None:
        self._finding_index = -1
        self._finding_hot = None
        self._finding_list_keys = None
        if self._selected_result_kind() in FINDINGS_RESULT_KINDS:
            self._refresh_result_layer()
        else:
            self._sync_findings_panel()

    def _translated(self, key: str, fallback: str) -> str:
        text = self._t(key)
        return fallback if text == key else text

    def _finding_kind_label(self, kind: str) -> str:
        """The kind in words: findings' own names, then those of the heuristic check and the attention
        markers; a batch outlier keeps the feature it is about."""

        text = str(kind)
        base, _dot, rest = text.partition(".")
        for key in (f"finding.kind.{text}", f"finding.kind.{base}", f"heuristic.reason.{base}", f"attention.issue.{text}"):
            label = self._t(key)
            if label != key:
                return f"{label} ({rest})" if rest and not key.endswith(text) else label
        return text

    def _finding_diagnosis_label(self, diagnosis: str) -> str:
        return self._translated(f"finding.diagnosis.{diagnosis}", str(diagnosis))

    def _finding_detector_label(self, detector: str) -> str:
        return self._translated(f"finding.detector.{detector}", str(detector))

    def _finding_mark_label(self, finding) -> str:
        text = self._finding_kind_label(finding.kind)
        if finding.model_id and self.findings_model_combo.count() > 2:
            text += f" · {self._findings_model_names().get(finding.model_id, finding.model_id)}"
        return text

    def _finding_list_text(self, finding) -> str:
        kind, diagnosis = self._finding_kind_label(finding.kind), self._finding_diagnosis_label(finding.diagnosis)
        parts = [kind] if diagnosis == kind else [kind, diagnosis]
        if finding.model_id:
            parts.append(self._findings_model_names().get(finding.model_id, finding.model_id))
        if finding.box is None:
            parts.append(self._t("details.findings_whole_frame"))
        parts.append(f"{finding.severity:.2f}")
        twins = self._findings_merged()[1].get(id(finding), ())
        if twins:
            parts.append(self._t("details.findings_checks", count=len({item.detector for item in (finding, *twins)})))
        return " · ".join(parts)

    def _finding_hover_text(self, finding) -> str:
        names = self._findings_model_names()
        twins = self._findings_merged()[1].get(id(finding), ())
        lines = [f"{self._finding_kind_label(finding.kind)} — {self._finding_diagnosis_label(finding.diagnosis)}"]
        models = list(dict.fromkeys(item.model_id for item in (finding, *twins) if item.model_id))
        if models:
            lines.append(self._t("details.findings_model", name=", ".join(names.get(model, model) for model in models)))
        lines.append(
            self._t(
                "details.findings_found_by",
                detector=self._finding_detector_label(finding.detector),
                severity=f"{finding.severity:.2f}",
            )
        )
        try:
            base = self._base_array()
            shape = (int(base.shape[0]), int(base.shape[1]))
        except Exception:
            shape = None
        box = finding.pixel_box(shape) if shape is not None else None
        if box is None:
            lines.append(self._t("details.findings_whole_frame"))
        else:
            x, y, w, h = (int(round(value)) for value in box)
            lines.append(self._t("details.mark_size", width=max(1, w), height=max(1, h), x=x, y=y))
        for name, value in finding.evidence:
            if name == "reference":
                reference = self._findings_model_names().get(str(value), str(value))
                lines.append(self._t("details.findings_against", name=self._translated(f"finding.reference.{value}", reference)))
                continue
            label = self._translated(f"finding.evidence.{name}", str(name))
            shown = f"{value:.2f}" if isinstance(value, float) else str(value)
            lines.append(f"{label}: {shown}")
        if finding.detail:
            lines.append(str(finding.detail))
        seen = {(finding.detector, finding.diagnosis)}
        for twin in twins:
            if (twin.detector, twin.diagnosis) in seen:
                continue
            seen.add((twin.detector, twin.diagnosis))
            lines.append(
                self._t(
                    "details.findings_also",
                    detector=self._finding_detector_label(twin.detector),
                    diagnosis=self._finding_diagnosis_label(twin.diagnosis),
                )
            )
        return "\n".join(lines)

    def _sync_findings_panel(self) -> None:
        kind = self._selected_result_kind()
        bar = getattr(self, "findings_legend_bar", None)
        if bar is None:
            return
        bar.setVisible(kind == FINDINGS_MARKS_KIND)
        shown = self._findings_shown()
        counts: dict[str, int] = {}
        for finding in shown:
            counts[finding.kind] = counts.get(finding.kind, 0) + 1
        order = sorted(counts, key=kind_sort_key)
        for old_kind in list(self._findings_legend_buttons):
            if old_kind not in counts:
                button = self._findings_legend_buttons.pop(old_kind)
                self._findings_legend_layout.removeWidget(button)
                button.deleteLater()
        anchor = self._findings_legend_layout.indexOf(self._findings_chip_anchor)
        for index, finding_kind in enumerate(order):
            button = self._findings_legend_buttons.get(finding_kind)
            if button is None:
                button = QToolButton(bar)
                button.setCheckable(True)
                button.setIcon(kind_icon(finding_kind))
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
                button.setToolTip(self._t("details.legend_solo_hint"))
                button.clicked.connect(lambda _checked=False, value=finding_kind: self._toggle_finding_solo(value))
                self._findings_legend_buttons[finding_kind] = button
            self._findings_legend_layout.insertWidget(anchor + 1 + index, button)
            button.setText(f"{self._finding_kind_label(finding_kind)} · {counts[finding_kind]}")
            button.blockSignals(True)
            button.setChecked(self._finding_solo_kind == finding_kind)
            button.blockSignals(False)
        navigable = self._findings_navigable()
        if self._finding_index >= len(navigable):
            self._finding_index = -1
        position = "—" if self._finding_index < 0 else str(self._finding_index + 1)
        self.findings_position_label.setText(f"{position} / {len(navigable)}")
        for button in (self.findings_prev_button, self.findings_next_button):
            button.setEnabled(bool(navigable))
            button.setToolTip(self._t("details.defect_steps_hint"))
        # The list of the panel: every finding the filter shows, in the order Ctrl+arrows go.
        keys = tuple((finding.detector, finding.kind, finding.model_id, finding.box) for finding in navigable)
        if keys != self._finding_list_keys:
            self._finding_list_keys = keys
            blocker = QSignalBlocker(self.findings_list)
            self.findings_list.clear()
            for row, finding in enumerate(navigable):
                item = QListWidgetItem(kind_icon(finding.kind), self._finding_list_text(finding))
                item.setToolTip(self._finding_hover_text(finding))
                item.setData(Qt.ItemDataRole.UserRole, row)
                self.findings_list.addItem(item)
            del blocker
        if 0 <= self._finding_index < self.findings_list.count():
            blocker = QSignalBlocker(self.findings_list)
            self.findings_list.setCurrentRow(self._finding_index)
            del blocker
        payload = self._findings_payload or {}
        if self._findings_loading:
            status = self._t("details.findings_loading")
        elif payload.get("error"):
            status = self._t("details.findings_failed", error=str(payload.get("error")))
        elif not self._findings_all():
            status = self._t("details.findings_none")
        else:
            status = self._t("details.findings_count", count=len(self._findings_all()), shown=len(shown))
            computed = [self._finding_detector_label(name) for name in payload.get("computed") or ()]
            if computed:
                status += "\n" + self._t("details.findings_computed_now", checks=", ".join(computed))
        self.findings_status_label.setText(status)
        self.findings_show_button.setVisible(kind not in FINDINGS_RESULT_KINDS)

    def _toggle_finding_solo(self, kind: str) -> None:
        self._finding_solo_kind = None if self._finding_solo_kind == kind else str(kind)
        self._finding_index = -1
        self._finding_hot = None
        self._finding_list_keys = None
        self._rebuild_finding_items()

    def _show_findings_layer(self) -> None:
        index = self.result_kind_combo.findData(FINDINGS_MARKS_KIND)
        if index >= 0:
            self.result_kind_combo.setCurrentIndex(index)

    def _clear_finding_items(self) -> None:
        scene = self.overlay_view.scene() if hasattr(self, "overlay_view") else None
        for item in list(self._finding_items):
            try:
                if scene is not None and item.scene() is scene:
                    scene.removeItem(item)
            except RuntimeError:
                pass
        self._finding_items = []
        self._clear_finding_labels()
        self._finding_label_stacks = []

    def _rebuild_finding_items(self) -> None:
        """The marks of the findings over the frame (ui.finding_marks); a kind singled out in the legend
        keeps its colour, the others fade; the finding under the cursor or stepped to is lit."""

        self._clear_finding_items()
        scene = self.overlay_view.scene()
        if scene is None or self._selected_result_kind() != FINDINGS_MARKS_KIND:
            self._sync_findings_panel()
            return
        rect = scene.sceneRect()
        width, height = max(1.0, rect.width()), max(1.0, rect.height())
        labels_on = self.findings_labels_check.isChecked()
        band = 0
        items: list = []
        shown = sorted(self._findings_shown(), key=lambda finding: (finding is self._finding_hot, finding.severity))
        bands: dict[int, int] = {}
        for finding in shown:
            dim = self._finding_solo_kind is not None and finding.kind != self._finding_solo_kind
            hot = finding is self._finding_hot
            frame_band = 0
            if finding.box is None:
                frame_band = band
                bands[id(finding)] = band
                band += 1
            for item in add_finding_items(scene, finding, width, height, dim=dim, hot=hot, frame_band=frame_band):
                item.setZValue(38.0 if hot else (27.0 if dim else 33.0))
                items.append(item)
        stacks: list = []
        if labels_on:
            # One stack of labels per place (overlapping boxes), hung under the place: the lit one
            # first, then the worst; the whole frame's findings in one stack in the corner.
            labelled = [finding for finding in shown if self._finding_solo_kind is None or finding.kind == self._finding_solo_kind]
            labelled.sort(key=lambda finding: (finding is not self._finding_hot, -finding.severity))
            for place in label_places(labelled):
                lead = place[0]
                if lead.box is None:
                    inset = 3.0 + 6.0 * float(band)
                    anchor = QPointF(inset + 2.0, inset + 2.0)
                else:
                    boxes = [scene_rect(item, width, height) for item in place]
                    anchor = QPointF(min(box.left() for box in boxes), max(box.bottom() for box in boxes))
                lines = []
                seen: set[str] = set()
                for finding in place:
                    text = self._finding_mark_label(finding)
                    if text in seen:
                        continue
                    seen.add(text)
                    lines.append((text, color_of(finding.kind), finding is self._finding_hot))
                stacks.append((anchor, lines))
        self._finding_label_stacks = stacks
        self._finding_label_scale = None
        self._finding_items = items
        self._relayout_finding_labels(force=True)
        self._sync_findings_panel()

    def _clear_finding_labels(self) -> None:
        scene = self.overlay_view.scene() if hasattr(self, "overlay_view") else None
        for item in list(getattr(self, "_finding_label_items", ())):
            try:
                if scene is not None and item.scene() is scene and item.parentItem() is None:
                    scene.removeItem(item)
            except RuntimeError:
                pass
        self._finding_label_items = []

    def _relayout_finding_labels(self, force: bool = False) -> None:
        """The labels of the findings laid out for the present zoom: a stack that would cover another
        is left out (ui.finding_marks.place_labels); zooming in brings it back."""

        scene = self.overlay_view.scene()
        stacks = getattr(self, "_finding_label_stacks", None) or []
        scale = max(abs(float(self.overlay_view.transform().m11())), 1e-6)
        previous = getattr(self, "_finding_label_scale", None)
        if not force and previous is not None and abs(scale / previous - 1.0) < 0.03:
            return
        self._clear_finding_labels()
        self._finding_label_scale = scale
        if scene is None or not stacks or self._selected_result_kind() != FINDINGS_MARKS_KIND:
            return
        sized = [(anchor, label_stack_size(lines)) for anchor, lines in stacks]
        items: list = []
        for index in place_labels(sized, scale):
            anchor, lines = stacks[index]
            for item in add_label_stack(scene, anchor, lines):
                item.setZValue(39.0)
                items.append(item)
        self._finding_label_items = items

    def _schedule_finding_labels(self) -> None:
        if not getattr(self, "_finding_label_stacks", None):
            return
        timer = getattr(self, "_finding_label_timer", None)
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(80)
            timer.timeout.connect(lambda: self._relayout_finding_labels())
            self._finding_label_timer = timer
        timer.start()

    def _finding_at(self, scene_pos: QPointF):
        """The smallest shown finding under the cursor, with a few screen pixels of slack."""

        scene = self.overlay_view.scene()
        if scene is None:
            return None
        rect = scene.sceneRect()
        width, height = max(1.0, rect.width()), max(1.0, rect.height())
        view_scale = max(abs(float(self.overlay_view.transform().m11())), 1e-6)
        slack = DEBRIS_HOVER_SLACK_SCREEN_PX / view_scale
        chosen, chosen_area = None, None
        candidates = self._findings_navigable() if self._finding_solo_kind is not None else self._findings_shown()
        for finding in candidates:
            box = scene_rect(finding, width, height)
            if box is None:
                continue
            if box.left() - slack <= scene_pos.x() <= box.right() + slack and box.top() - slack <= scene_pos.y() <= box.bottom() + slack:
                area = box.width() * box.height()
                if chosen_area is None or area < chosen_area:
                    chosen, chosen_area = finding, area
        return chosen

    def _focus_finding(self, finding) -> None:
        self._finding_hot = finding
        self._rebuild_finding_items()
        scene = self.overlay_view.scene()
        if scene is None:
            return
        rect = scene.sceneRect()
        box = scene_rect(finding, max(1.0, rect.width()), max(1.0, rect.height()))
        self.overlay_view._smooth_zoom.stop()
        if box is None:
            self.overlay_view.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
            self._relayout_finding_labels()
            return
        margin = max(18.0, max(box.width(), box.height()) * 3.0)
        target = box.adjusted(-margin, -margin, margin, margin).intersected(rect)
        if target.isNull():
            target = box.adjusted(-margin, -margin, margin, margin)
        self.overlay_view.fitInView(target, Qt.AspectRatioMode.KeepAspectRatio)
        self.overlay_view.centerOn(box.center())
        self._relayout_finding_labels()

    def _step_finding(self, delta: int) -> bool:
        """The next or the previous finding of the frame (of the kind singled out), zoomed to."""

        if self._selected_result_kind() != FINDINGS_MARKS_KIND:
            return False
        navigable = self._findings_navigable()
        if not navigable:
            return False
        if self._finding_index < 0:
            self._finding_index = 0 if delta > 0 else len(navigable) - 1
        else:
            self._finding_index = (self._finding_index + int(delta)) % len(navigable)
        self._focus_finding(navigable[self._finding_index])
        return True

    def _step_marks(self, delta: int) -> bool:
        return self._step_grid_defect(delta) or self._step_finding(delta)

    def _on_finding_list_selected(self) -> None:
        item = self.findings_list.currentItem()
        if item is None:
            return
        row = item.data(Qt.ItemDataRole.UserRole)
        navigable = self._findings_navigable()
        if not isinstance(row, int) or not (0 <= row < len(navigable)):
            return
        if self._selected_result_kind() != FINDINGS_MARKS_KIND:
            self._show_findings_layer()
        self._finding_index = row
        self._focus_finding(navigable[row])

    @staticmethod
    def _rgba_pixmap(rgba: np.ndarray) -> QPixmap:
        rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
        height, width = rgba.shape[:2]
        image = QImage(rgba.data, width, height, int(rgba.strides[0]), QImage.Format.Format_RGBA8888).copy()
        return QPixmap.fromImage(image)

    def _findings_base_shape(self) -> tuple[int, int] | None:
        try:
            base = self._base_array()
        except Exception:
            return None
        if base is None or getattr(base, "ndim", 0) < 2:
            return None
        return int(base.shape[0]), int(base.shape[1])

    def _findings_result_pixmap(self, kind: str) -> QPixmap:
        shape = self._findings_base_shape()
        payload = self._findings_payload or {}
        if shape is None or kind == FINDINGS_MARKS_KIND:
            return QPixmap()
        height, width = shape
        import cv2

        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        if kind == FINDINGS_HEAT_KIND:
            heat = finding_heat(self._findings_shown(), (height, width), blur=max(1.0, min(height, width) / 300.0))
            rgba[..., 0] = 255
            rgba[..., 1] = np.clip(255.0 * (1.0 - heat), 0, 255).astype(np.uint8)
            rgba[..., 3] = np.clip(200.0 * np.sqrt(heat), 0, 255).astype(np.uint8)
            return self._rgba_pixmap(rgba)
        quality = payload.get("photo_quality")
        metal = payload.get("photo_metal")
        if quality is None or metal is None:
            return QPixmap()
        if kind == "photo_quality":
            poor = cv2.resize(1.0 - np.asarray(quality, dtype=np.float32), (width, height), interpolation=cv2.INTER_NEAREST)
            rgba[..., 0] = 239
            rgba[..., 1] = 68
            rgba[..., 2] = 68
            rgba[..., 3] = np.clip(190.0 * poor, 0, 255).astype(np.uint8)
            return self._rgba_pixmap(rgba)
        photo_metal = cv2.resize(np.asarray(metal, dtype=np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        if kind == "photo_metal":
            edge = photo_metal & ~(cv2.erode(photo_metal.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
            rgba[photo_metal] = (34, 197, 94, 70)
            rgba[edge] = (34, 197, 94, 220)
            return self._rgba_pixmap(rgba)
        masks = payload.get("masks") or {}
        model_id = self._findings_model_filter() or self._selected_model_for_current_comparison()
        if model_id not in masks:
            model_id = next(iter(masks), None)
        if model_id is None:
            return QPixmap()
        mask = cv2.resize(np.asarray(masks[model_id], dtype=np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        rgba[mask & ~photo_metal] = (239, 68, 68, 190)
        rgba[photo_metal & ~mask] = (59, 130, 246, 190)
        return self._rgba_pixmap(rgba)

    def _refresh_result_layer(self) -> None:
        if self._payload_loading and not self._payload and self._grid_inspection_result is None:
            self._comparison_score = None
            self.result_item.setPixmap(QPixmap())
            self._clear_selection_overlay_items()
            self._update_layer_states()
            return
        _preset_key, first_key, second_key = self._current_comparison_tuple()
        mode = self._current_operation_mode()
        kind = self._selected_result_kind()
        confidence_model_id = self._confidence_model_id()
        if kind in FINDINGS_RESULT_KINDS:
            self._comparison_score = None
            self.result_item.setPixmap(self._findings_result_pixmap(kind))
        elif kind.startswith("comparison_layer::"):
            self._comparison_score = None
            self.result_item.setPixmap(self._comparison_raster_layer_pixmap(kind.split("::", 1)[1]))
        elif kind in {"risk_structure", "risk_source", "risk_confidence"}:
            self._comparison_score = None
            self.result_item.setPixmap(self._single_result_risk_pixmap(kind))
        elif kind in HEURISTIC_RESULT_KINDS:
            self._comparison_score = None
            self.result_item.setPixmap(self._heuristic_check_pixmap(kind))
        elif kind == "confidence":
            self._comparison_score = None
            self.result_item.setPixmap(self._confidence_overlay_pixmap(confidence_model_id))
        elif kind == "attention_issues":
            self._comparison_score = None
            self.result_item.setPixmap(self._attention_issues_pixmap(confidence_model_id))
            self._apply_pending_attention_focus()
        elif kind == "confidence_bad_areas":
            self._comparison_score = None
            self.result_item.setPixmap(self._confidence_bad_areas_pixmap(confidence_model_id))
        elif kind == "confidence_mix":
            self._comparison_score = None
            self.result_item.setPixmap(self._confidence_mix_pixmap(confidence_model_id))
        elif kind.startswith("result_confidence_"):
            self._comparison_score = None
            self.result_item.setPixmap(self._result_confidence_diagnostic_pixmap(confidence_model_id, kind))
        elif kind == "boundary":
            pixmap, score = self._boundary_overlay_result(first_key, second_key, self._named_color("boundary_mask"))
            self._comparison_score = float(score)
            self.result_item.setPixmap(pixmap)
        elif kind == "input_output":
            self._comparison_score = None
            self.result_item.setPixmap(self._input_output_heatmap_pixmap(self._input_output_model_id()))
        elif kind == "grid_cell_defects":
            self.result_item.setPixmap(self._grid_cell_defects_pixmap(self._selected_model_for_current_comparison()))
            self._scale_pixmap_item_to_scene(self.result_item)
        elif kind == "point_matches":
            self._comparison_score = None
            self.result_item.setPixmap(self._point_matches_pixmap(first_key, second_key))
        elif kind == "iou":
            pixmap, score = self._comparison_overlap_result(first_key, second_key, metric="iou")
            self._comparison_score = float(score)
            self.result_item.setPixmap(pixmap)
        elif kind == "dice":
            pixmap, score = self._comparison_overlap_result(first_key, second_key, metric="dice")
            self._comparison_score = float(score)
            self.result_item.setPixmap(pixmap)
        elif kind == "bce":
            pixmap, score = self._bce_heatmap_result(first_key, second_key)
            self._comparison_score = float(score)
            self.result_item.setPixmap(pixmap)
        else:
            pixmap, score = self._comparison_overlay_result(
                first_key, second_key, mode, self._named_color("difference_mask")
            )
            self._comparison_score = float(score)
            self.result_item.setPixmap(pixmap)
        self._sync_selection_overlay_items()
        self._update_layer_states()
        self._rebuild_finding_items()
        if kind == "grid_cell_defects":
            self._rebuild_grid_mark_items()
            self._publish_grid_defect_count()
            self._apply_pending_grid_defect_focus()

    def _quick_confidence_score(self, model_id: str | None) -> dict[str, float] | None:
        if model_id is None:
            return None
        model_probabilities = self._payload.get("model_probabilities") or {}
        model_probability = model_probabilities.get(model_id)
        if model_probability is None:
            return None
        probability = np.clip(np.asarray(model_probability, dtype=np.float32), 0.0, 1.0)
        if probability.ndim != 2 or probability.size == 0:
            return None
        model_mask = self._source_mask(f"model:{model_id}")
        if model_mask is None:
            model_mask = np.asarray(probability >= self._model_threshold(model_id), dtype=bool)
        confidence = _confidence_map_from_probability(probability)
        support_weights = _support_weights_from_probability(probability, POLYGON_SUPPORT_THRESHOLD)
        support_mask = support_weights > 0.0
        weight_total = float(np.sum(np.asarray(support_weights, dtype=np.float64), dtype=np.float64))
        delta = float(self._payload.get("confidence_uncertainty_delta") or MODEL_CONFIDENCE_UNCERTAIN_DELTA)
        uncertain = np.abs(probability - 0.5) <= max(0.0, delta)
        (
            frame_uncertainty_score,
            mean_uncertainty,
            low_conf_fraction,
            worst_tail_uncertainty,
            largest_low_conf_component,
        ) = _frame_uncertainty_components_from_probability(
            probability,
            support_threshold=POLYGON_SUPPORT_THRESHOLD,
        )
        return {
            "mean_confidence": float(
                np.sum(np.asarray(support_weights * confidence, dtype=np.float64), dtype=np.float64)
                / max(1e-8, weight_total)
            )
            if weight_total > 0.0
            else 0.0,
            "mean_probability": float(
                np.sum(np.asarray(support_weights * probability, dtype=np.float64), dtype=np.float64)
                / max(1e-8, weight_total)
            )
            if weight_total > 0.0
            else 0.0,
            "uncertain_fraction": float(np.mean(uncertain[support_mask], dtype=np.float64))
            if np.any(support_mask)
            else 0.0,
            "frame_uncertainty_score": float(frame_uncertainty_score),
            "mean_uncertainty": float(mean_uncertainty),
            "low_conf_fraction": float(low_conf_fraction),
            "worst_tail_uncertainty": float(worst_tail_uncertainty),
            "largest_low_conf_component": float(largest_low_conf_component),
            "uncertain_support_fraction": float(low_conf_fraction),
            "top_uncertainty_mean": float(worst_tail_uncertainty),
            "largest_uncertain_region_fraction": float(largest_low_conf_component),
            "focus_fraction": float(np.count_nonzero(support_mask) / max(1, support_mask.size)),
        }

    def _comparison_score_metric_key(self) -> str:
        if self._selected_result_kind() == "grid_cell_defects":
            return GRID_INSPECTION_DAMAGE_METRIC_KEY
        return str(self._preferred_metric_key or self._build_result.selected_metric_key or "overall_frame_score")

    def _comparison_score_style(self, value: float | None, metric_key: str | None = None) -> str:
        """The same badge as in the main window (core/score_scale): word and colour always agree."""

        active_metric = str(metric_key or self._comparison_score_metric_key())
        return metric_badge_style(
            active_metric,
            value,
            point_match_radius=float(getattr(self._build_result.options, "point_match_radius", 3.0) or 3.0),
            bce_score_cap=float(BCE_SCORE_CAP),
            padding="8px 12px",
            radius=10,
        )

    def _comparison_score_text(self, value: float | None, metric_key: str | None = None) -> str:
        if value is None:
            return "-"
        active_metric = str(metric_key or self._comparison_score_metric_key())
        level_key = metric_level_key(
            active_metric,
            value,
            point_match_radius=float(getattr(self._build_result.options, "point_match_radius", 3.0) or 3.0),
            bce_score_cap=float(BCE_SCORE_CAP),
        )
        if level_key is None:
            return "-"
        return f"{self._t(level_key)} {format_metric_value(active_metric, value)}"

    def _heuristic_check_metrics_text(self, check) -> str:
        lines = [f"{self._t('heuristic.verdict')}: {self._t(f'heuristic.verdict.{check.verdict}')}"]
        if check.total_risk is not None:
            lines.append(f"{self._t('metric.heuristic_check_score')}: {float(check.total_risk):.1f}/100")
        for key, value in (
            ("metric.heuristic_gross_risk", getattr(check, "gross_risk", None)),
            ("metric.heuristic_topology_risk", check.topology_risk),
            ("metric.heuristic_contamination_risk", check.contamination_risk),
            ("metric.heuristic_width_risk", check.width_risk),
            ("metric.heuristic_geometry_risk", check.geometry_risk),
            ("metric.heuristic_batch_risk", check.batch_outlier_risk),
        ):
            if value is not None:
                lines.append(f"{self._t(key)}: {float(value):.1f}")
        features = dict(check.feature_values or {})
        if "width_narrow" in features:
            lines.append(
                self._t(
                    "heuristic.widths",
                    width=f"{float(features['width_narrow']):.1f}",
                    gap=f"{float(features.get('gap_narrow', 0.0)):.1f}",
                )
            )
        for key in ("residue_fraction", "particle_fraction", "stain_fraction"):
            if key in features:
                lines.append(f"{self._t(f'heuristic.feature.{key}')}: {100.0 * float(features[key]):.2f}%")
        return "\n".join(lines)

    def _heuristic_reason_text(self, reason) -> str:
        code = str(getattr(reason, "code", ""))
        family, _dot, feature = code.partition(".")
        label = self._t(f"heuristic.reason.{family}")
        if feature:
            label = f"{label}: {feature}"
        detail = str(getattr(reason, "detail", "") or "")
        if detail and family in {"etch_over", "etch_under", "width_spread"}:
            label = f"{label} ({detail})"
        return f"{label} — {float(getattr(reason, 'contribution', 0.0)) * 100.0:.0f}%"

    def _refresh_comparison_panel(self) -> None:
        metrics_label = getattr(self, "comparison_metrics_label", None)
        events_label = getattr(self, "comparison_events_label", None)
        if metrics_label is None or events_label is None:
            return
        check = self._payload.get("heuristic_check")
        if check is not None:
            metrics_label.setText(self._heuristic_check_metrics_text(check))
            events_label.setText(
                "\n".join(self._heuristic_reason_text(reason) for reason in tuple(check.reasons or ()))
                or self._t("heuristic.no_reasons")
            )
            return
        risk_summary = self._payload.get("single_result_risk")
        if risk_summary is not None:
            values = [
                f"risk: {float(getattr(risk_summary, 'total_risk', 0.0)):.1f}/100",
                f"structure: {float(getattr(risk_summary, 'structure_risk', 0.0)):.1f}",
                f"sensitivity: {getattr(risk_summary, 'sensitivity', 'balanced')}",
                f"evidence: {', '.join(getattr(risk_summary, 'evidence', ()) or ())}",
            ]
            for label, attribute in (
                ("batch", "batch_outlier_risk"),
                ("source", "source_alignment_risk"),
                ("source_mask", "source_mask_agreement_risk"),
                ("confidence", "confidence_risk"),
            ):
                value = getattr(risk_summary, attribute, None)
                if value is not None:
                    values.append(f"{label}: {float(value):.1f}")
            feature_values = dict(getattr(risk_summary, "feature_values", {}) or {})
            if "source_iou" in feature_values:
                values.append(f"source_iou: {float(feature_values['source_iou']):.3f}")
            if "source_dice" in feature_values:
                values.append(f"source_dice: {float(feature_values['source_dice']):.3f}")
            contributions = dict(getattr(risk_summary, "component_contributions", {}) or {})
            if contributions:
                values.append(
                    "contributions: "
                    + ", ".join(
                        f"{key}={float(value):.1f}"
                        for key, value in sorted(contributions.items())
                    )
                )
            metrics_label.setText("\n".join(values))
            reasons = tuple(getattr(risk_summary, "reasons", ()) or ())
            events_label.setText(
                "\n".join(
                    f"{reason.code}: {float(reason.contribution) * 100.0:.1f}% [{reason.severity}]"
                    for reason in reasons
                )
                or "Risk reasons: -"
            )
            return
        if self._selected_result_kind() == "grid_cell_defects":
            result = self._grid_cell_analysis_result()
            bad_cells = int(getattr(result, "bad_cells", 0))
            metrics_label.setText(
                "\n".join(
                    [
                        f"damage_score: {float(getattr(result, 'damage_score', 0.0)):.4f}",
                        f"severity_level: {getattr(result, 'severity_level', '-')}",
                        *(
                            ["нет файла модели"]
                            if str(getattr(result, "model_file_status", "") or "") == "missing"
                            else []
                        ),
                        f"cells: {int(getattr(result, 'total_expected_cells', 0))}",
                        f"detected_cells: {int(getattr(result, 'detected_cells', 0))}",
                        f"normal/bad: {int(getattr(result, 'normal_cells', 0))}/{bad_cells}",
                    ]
                )
            )
            bad_cells = [
                cell
                for cell in getattr(result, "per_cell_results", getattr(result, "cells", ())) or ()
                if str(getattr(cell, "status", "")) != "normal"
            ]
            if not bad_cells:
                events_label.setText("Cell defects: -")
                return
            lines = []
            for cell in sorted(bad_cells, key=lambda item: float(getattr(item, "score", 0.0)), reverse=True)[:18]:
                bbox = tuple(getattr(cell, "bbox", (0, 0, 0, 0)) or (0, 0, 0, 0))
                row = int(getattr(cell, "row", -1))
                col = int(getattr(cell, "col", getattr(cell, "column", -1)))
                reasons = ", ".join(
                    self._grid_error_type_label(str(reason)) for reason in (getattr(cell, "reasons", ()) or ())
                )
                status = self._t(f"grid_status.{getattr(cell, 'status', '-')}")
                cluster_label = str(getattr(cell, "feature_cluster_label", "") or "")
                cluster_text = f", cluster {cluster_label}" if cluster_label else ""
                lines.append(
                    f"r{row} c{col} {status}: "
                    f"score {float(getattr(cell, 'score', 0.0)):.2f}, bbox {bbox}, {reasons or '-'}{cluster_text}"
                )
            events_label.setText("\n".join(lines))
            return
        result = self._payload.get("comparison_result")
        if result is None:
            metrics_label.setText("Metrics: -")
            events_label.setText("Events: -")
            return
        risk = dict(getattr(result, "risk", {}) or {})
        risk_lines = [f"risk.{key}: {float(value):.3f}" for key, value in sorted(risk.items()) if value is not None]
        metrics = [
            metric
            for metric in tuple(getattr(result, "metrics", ()) or ())
            if bool(getattr(metric, "valid", False)) and getattr(metric, "value", None) is not None
        ]
        metric_lines = []
        for metric in metrics[:14]:
            value = getattr(metric, "value", None)
            if isinstance(value, float):
                value_text = f"{value:.4f}"
            else:
                value_text = str(value)
            unit = str(getattr(metric, "unit", "") or "")
            metric_lines.append(
                f"{getattr(metric, 'group', '-')}.{getattr(metric, 'name', '-')}: {value_text}{(' ' + unit) if unit else ''}"
            )
        layer_ids = [
            str(getattr(layer, "layer_id", "") or "")
            for layer in tuple(getattr(result, "raster_layers", ()) or ())
            if str(getattr(layer, "layer_id", "") or "")
        ]
        metrics_label.setText("\n".join([*risk_lines, *metric_lines, f"layers: {', '.join(layer_ids[:12]) or '-'}"]))

        events = tuple(getattr(result, "events", ()) or ())
        if not events:
            events_label.setText("Events: -")
            return
        event_lines = []
        for event in sorted(events, key=lambda item: float(getattr(item, "risk", 0.0)), reverse=True)[:8]:
            bbox = tuple(getattr(event, "bbox", (0, 0, 0, 0)) or (0, 0, 0, 0))
            event_lines.append(
                f"{getattr(event, 'event_type', '-')}: risk {float(getattr(event, 'risk', 0.0)):.2f}, "
                f"bbox {bbox}, layers {', '.join(getattr(event, 'recommended_layers', []) or [])}"
            )
        events_label.setText("\n".join(event_lines))

    def _refresh_info(self) -> None:
        if self._payload_loading and not self._payload:
            self.comparison_score_card.set_payload(
                self._t("details.selected_comparison_score"),
                "Loading...",
                self._comparison_score_style(None),
                "Loading frame details...",
            )
            return
        self._refresh_comparison_panel()
        self.comparison_score_card.show()
        _preset_key, first_key, second_key = self._current_comparison_tuple()
        result_kind = self._selected_result_kind()

        score_title, score_value, score_lines = self._selected_comparison_score_info()
        score_metric_key = {
            "iou": "iou",
            "dice": "dice",
            "bce": "bce",
        }.get(result_kind, str(self._comparison_score_metric_key() or "overall_frame_score"))

        comparison_lines: list[str] = []
        comparison_lines.append(f"{self._t('details.frame_type')}: {self._frame_type_label()}")
        if score_value is not None:
            comparison_lines.append(f"{score_title}: {float(score_value):.4f}")
        else:
            comparison_lines.append(f"{score_title}: {self._t('details.score_unavailable')}")
        comparison_lines.extend(self._localize_metric_lines(score_lines))
        if self._loading_confidence_model_id is not None and self._result_kind_requires_confidence(result_kind):
            comparison_lines.append("Loading confidence visualization...")
        self.comparison_score_card.set_payload(
            score_title,
            self._comparison_score_text(score_value, score_metric_key),
            self._comparison_score_style(score_value, score_metric_key),
            "\n".join(comparison_lines),
            self._selected_score_hint() or "",
        )

    def _grayscale_to_pixmap(self, array: np.ndarray) -> QPixmap:
        contiguous = np.ascontiguousarray(np.asarray(array, dtype=np.uint8))
        height, width = contiguous.shape
        image = QImage(
            contiguous.data, width, height, int(contiguous.strides[0]), QImage.Format.Format_Grayscale8
        ).copy()
        return QPixmap.fromImage(image.convertToFormat(QImage.Format.Format_RGB888))

    def _mask_to_pixmap(self, mask: np.ndarray, color: QColor) -> QPixmap:
        mask_uint8 = np.ascontiguousarray(np.asarray(mask, dtype=bool).astype(np.uint8))
        height, width = mask_uint8.shape
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        rgba[..., 0] = color.red()
        rgba[..., 1] = color.green()
        rgba[..., 2] = color.blue()
        rgba[..., 3] = mask_uint8 * 255
        image = QImage(rgba.data, width, height, int(rgba.strides[0]), QImage.Format.Format_RGBA8888).copy()
        return QPixmap.fromImage(image)

    def _intensity_to_pixmap(self, intensity: np.ndarray, color: QColor) -> QPixmap:
        alpha = np.clip(np.asarray(intensity, dtype=np.float32), 0.0, 1.0)
        if alpha.ndim != 2:
            alpha = np.zeros((1, 1), dtype=np.float32)
        height, width = alpha.shape
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        rgba[..., 0] = color.red()
        rgba[..., 1] = color.green()
        rgba[..., 2] = color.blue()
        rgba[..., 3] = np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)
        image = QImage(rgba.data, width, height, int(rgba.strides[0]), QImage.Format.Format_RGBA8888).copy()
        return QPixmap.fromImage(image)

    def _named_color(self, key: str) -> QColor:
        defaults = {
            "first_mask": QColor(80, 210, 255, 255),
            "second_mask": QColor(255, 0, 140, 255),
            "difference_mask": QColor(255, 196, 0, 255),
            "boundary_mask": QColor(255, 210, 0, 235),
            "input_output_mask": QColor(255, 88, 40, 255),
            "grid_network": QColor(80, 210, 255, 255),
            "grid_confidence": QColor(239, 68, 68, 255),
            "grid_partner": QColor(255, 170, 40, 255),
        }
        value = (self._session_view_state.get("colors") or {}).get(key)
        if isinstance(value, str):
            color = QColor(value)
            if color.isValid():
                return color
        return QColor(defaults[key])

    def _set_named_color(self, key: str, color: QColor) -> None:
        if not color.isValid():
            return
        colors = dict(self._session_view_state.get("colors") or {})
        colors[key] = color.name(QColor.NameFormat.HexArgb)
        self._session_view_state["colors"] = colors
        self._invalidate_color_dependent_caches(key)
        self._update_color_button_styles()
        self._refresh_scene(reset_view=False)
        self._refresh_info()
        self._store_view_settings()

    def _invalidate_color_dependent_caches(self, color_key: str) -> None:
        """Drop overlays that embed the named color; keep attention and unrelated derived data."""

        color_tokens = {
            "first_mask": ("first", "source"),
            "second_mask": ("second", "source"),
            "difference_mask": ("diff", "difference"),
            "boundary_mask": ("boundary",),
            "input_output_mask": ("input_output",),
        }.get(str(color_key), (str(color_key),))

        def _matches(cache_key: object) -> bool:
            if not isinstance(cache_key, tuple) or not cache_key:
                return True
            text = " ".join(str(part).lower() for part in cache_key)
            if str(cache_key[0]).startswith("attention_issues"):
                return False
            return any(token in text for token in color_tokens)

        self._overlay_cache = {key: value for key, value in self._overlay_cache.items() if not _matches(key)}
        self._derived_cache = {key: value for key, value in self._derived_cache.items() if not _matches(key)}

    def _invalidate_model_scoped_caches(self, model_id: str | None) -> None:
        model_token = str(model_id or "")

        def _matches(cache_key: object) -> bool:
            if not isinstance(cache_key, tuple) or not cache_key:
                return True
            if str(cache_key[0]).startswith("attention_issues"):
                return model_token in {str(part) for part in cache_key}
            return model_token != "" and model_token in {str(part) for part in cache_key}

        self._overlay_cache = {key: value for key, value in self._overlay_cache.items() if not _matches(key)}
        self._derived_cache = {key: value for key, value in self._derived_cache.items() if not _matches(key)}
        self._attention_issue_list_ids = None

    def _choose_named_color(self, key: str) -> None:
        initial = self._named_color(key)
        color = QColorDialog.getColor(initial, self, self._t("details.color_dialog_title"))
        if color.isValid():
            self._set_named_color(key, color)

    def _active_result_color_key(self) -> str | None:
        kind = self._selected_result_kind()
        if kind == "boundary":
            return "boundary_mask"
        if kind == "input_output":
            return "input_output_mask"
        if kind in {"iou", "dice"}:
            return "difference_mask"
        if kind.startswith("comparison_layer::"):
            return "difference_mask"
        if kind == "bce":
            return "input_output_mask"
        if kind == "diff":
            return "difference_mask"
        return None

    def _choose_active_result_color(self) -> None:
        key = self._active_result_color_key()
        if key is not None:
            self._choose_named_color(key)

    def _update_color_button_styles(self) -> None:
        mapping = {
            self.first_mask_color_button: "first_mask",
            self.second_mask_color_button: "second_mask",
            self.result_mask_color_button: self._active_result_color_key() or "difference_mask",
            self.grid_network_color_button: "grid_network",
            self.grid_confidence_color_button: "grid_confidence",
            self.grid_partner_color_button: "grid_partner",
        }
        for button, key in mapping.items():
            color = self._named_color(key)
            button.setStyleSheet(
                f"padding: 0px; border-radius: 4px; border: 1px solid #30445a; background-color: {color.name(QColor.NameFormat.HexRgb)};"
            )

    def _build_view_settings_payload(self) -> dict[str, object]:
        payload = {
            "layer_view": self._selected_layer_view(),
            "result_kind": self._selected_result_kind(),
            "comparison_mode": str(self._current_operation_mode().value),
            "grayscale_diff": bool(self.grayscale_diff_checkbox.isChecked()),
            "preferred_model_id": self._preferred_model_id,
            "export_folder": str(self._export_folder) if self._export_folder is not None else None,
            "original_visible": bool(self.original_visible.isChecked()),
            "first_visible": bool(self.first_source_visible.isChecked()),
            "second_visible": bool(self.second_source_visible.isChecked()),
            "result_visible": bool(self.result_visible.isChecked()),
            "original_opacity": int(self.original_opacity.value()),
            "first_opacity": int(self.first_source_opacity.value()),
            "second_opacity": int(self.second_source_opacity.value()),
            "result_opacity": int(self.result_opacity.value()),
            "grid_network_visible": bool(self.grid_network_visible.isChecked()),
            "grid_confidence_visible": bool(self.grid_confidence_visible.isChecked()),
            "grid_source_visible": bool(self.grid_source_visible.isChecked()),
            "grid_network_opacity": int(self.grid_network_opacity.value()),
            "grid_confidence_opacity": int(self.grid_confidence_opacity.value()),
            "grid_source_opacity": int(self.grid_source_opacity.value()),
            "grid_network_mode": self._combo_data(self.grid_network_mode),
            "grid_network_threshold": int(self.grid_network_threshold.value()),
            "grid_confidence_mode": self._combo_data(self.grid_confidence_mode),
            "grid_confidence_threshold": int(self.grid_confidence_threshold.value()),
            "grid_confidence_invert": bool(self.grid_confidence_invert.isChecked()),
            "grid_source_mode": self._combo_data(self.grid_source_mode),
            "colors": dict(self._session_view_state.get("colors") or {}),
        }
        return payload

    def _restore_view_settings(self) -> None:
        payload = dict(self._session_view_state or {})
        blockers = [
            QSignalBlocker(self.result_kind_combo),
            QSignalBlocker(self.layer_view_combo),
            QSignalBlocker(self.operation_combo),
            QSignalBlocker(self.grayscale_diff_checkbox),
            QSignalBlocker(self.original_visible),
            QSignalBlocker(self.first_source_visible),
            QSignalBlocker(self.second_source_visible),
            QSignalBlocker(self.result_visible),
            QSignalBlocker(self.original_opacity),
            QSignalBlocker(self.first_source_opacity),
            QSignalBlocker(self.second_source_opacity),
            QSignalBlocker(self.result_opacity),
            QSignalBlocker(self.grid_network_visible),
            QSignalBlocker(self.grid_confidence_visible),
            QSignalBlocker(self.grid_source_visible),
            QSignalBlocker(self.grid_network_opacity),
            QSignalBlocker(self.grid_confidence_opacity),
            QSignalBlocker(self.grid_source_opacity),
            QSignalBlocker(self.grid_network_mode),
            QSignalBlocker(self.grid_confidence_mode),
            QSignalBlocker(self.grid_source_mode),
            QSignalBlocker(self.grid_network_threshold),
            QSignalBlocker(self.grid_confidence_threshold),
            QSignalBlocker(self.grid_confidence_invert),
        ]
        _ = blockers
        preferred_model_id = payload.get("preferred_model_id")
        if isinstance(preferred_model_id, str) and preferred_model_id:
            self._preferred_model_id = preferred_model_id
        layer_view = payload.get("layer_view")
        if layer_view in {"binary", "source"}:
            index = self.layer_view_combo.findData(layer_view)
            if index >= 0:
                self.layer_view_combo.setCurrentIndex(index)
        comparison_mode = payload.get("comparison_mode")
        comparison_mode_value = str(getattr(comparison_mode, "value", comparison_mode) or "")
        comparison_mode_enum = None
        if comparison_mode_value:
            try:
                comparison_mode_enum = ComparisonMode(comparison_mode_value)
            except Exception:
                comparison_mode_enum = None
        if comparison_mode_value:
            index = self.operation_combo.findData(
                comparison_mode_enum if comparison_mode_enum is not None else comparison_mode_value
            )
            if index >= 0:
                self.operation_combo.setCurrentIndex(index)
            self.grayscale_diff_checkbox.setChecked(comparison_mode_enum == ComparisonMode.GRAYSCALE_DIFF)
        elif bool(payload.get("grayscale_diff", False)):
            index = self.operation_combo.findData(ComparisonMode.GRAYSCALE_DIFF)
            if index >= 0:
                self.operation_combo.setCurrentIndex(index)
            self.grayscale_diff_checkbox.setChecked(True)
        else:
            self.grayscale_diff_checkbox.setChecked(False)
        export_folder = payload.get("export_folder")
        if isinstance(export_folder, str) and export_folder:
            self._export_folder = Path(export_folder)
        self._restored_result_kind = str(payload.get("result_kind") or "") or None
        self._sticky_result_kind = self._restored_result_kind
        self.original_visible.setChecked(bool(payload.get("original_visible", self.original_visible.isChecked())))
        self.first_source_visible.setChecked(bool(payload.get("first_visible", self.first_source_visible.isChecked())))
        self.second_source_visible.setChecked(
            bool(payload.get("second_visible", self.second_source_visible.isChecked()))
        )
        self.result_visible.setChecked(bool(payload.get("result_visible", self.result_visible.isChecked())))
        self.original_opacity.setValue(int(payload.get("original_opacity", self.original_opacity.value())))
        self.first_source_opacity.setValue(int(payload.get("first_opacity", self.first_source_opacity.value())))
        self.second_source_opacity.setValue(int(payload.get("second_opacity", self.second_source_opacity.value())))
        self.result_opacity.setValue(int(payload.get("result_opacity", self.result_opacity.value())))
        self.grid_network_visible.setChecked(bool(payload.get("grid_network_visible", self.grid_network_visible.isChecked())))
        self.grid_confidence_visible.setChecked(
            bool(payload.get("grid_confidence_visible", self.grid_confidence_visible.isChecked()))
        )
        self.grid_source_visible.setChecked(bool(payload.get("grid_source_visible", self.grid_source_visible.isChecked())))
        self.grid_network_opacity.setValue(int(payload.get("grid_network_opacity", self.grid_network_opacity.value())))
        self.grid_confidence_opacity.setValue(
            int(payload.get("grid_confidence_opacity", self.grid_confidence_opacity.value()))
        )
        self.grid_source_opacity.setValue(int(payload.get("grid_source_opacity", self.grid_source_opacity.value())))
        if "grid_network_mode" in payload:
            self._select_combo_data(self.grid_network_mode, payload.get("grid_network_mode"))
        if "grid_confidence_mode" in payload:
            self._select_combo_data(self.grid_confidence_mode, payload.get("grid_confidence_mode"))
        if "grid_source_mode" in payload:
            self._select_combo_data(self.grid_source_mode, payload.get("grid_source_mode"))
        self.grid_network_threshold.setValue(int(payload.get("grid_network_threshold", self.grid_network_threshold.value())))
        self.grid_confidence_threshold.setValue(
            int(payload.get("grid_confidence_threshold", self.grid_confidence_threshold.value()))
        )
        self.grid_confidence_invert.setChecked(
            bool(payload.get("grid_confidence_invert", self.grid_confidence_invert.isChecked()))
        )
        self._sync_grid_layer_mode_controls()
        self._update_color_button_styles()

    def set_preferred_model_id(self, model_id: str | None) -> None:
        normalized = str(model_id or "") or None
        if normalized == self._preferred_model_id:
            return
        previous = self._preferred_model_id
        self._preferred_model_id = normalized
        self._session_view_state["preferred_model_id"] = self._preferred_model_id
        self._invalidate_model_scoped_caches(previous)
        self._invalidate_model_scoped_caches(normalized)
        self._apply_selected_model(self._selected_model_for_current_comparison())
        self._refresh_result_kind_options(self._selected_result_kind())
        self._refresh_scene(reset_view=False)
        self._refresh_info()
        self._store_view_settings()
        self._update_color_button_styles()

    def _store_view_settings(self, *_args) -> None:
        payload = self._build_view_settings_payload()
        self._session_view_state.clear()
        self._session_view_state.update(payload)
        self._sticky_result_kind = str(payload.get("result_kind") or "") or self._sticky_result_kind
        callback = self._on_view_state_changed
        if callable(callback):
            callback(dict(self._session_view_state))


# Backward-compatible alias for legacy lite imports.
LiteFrameDetailsDialog = ExtendFrameDetailsDialog
