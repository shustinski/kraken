"""Main window for the extended validation gradient widget."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from PyQt6.QtCore import QEvent, QSettings, QRectF, QSignalBlocker, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QAction, QActionGroup, QColor, QDesktopServices, QKeySequence, QPainter, QPen, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMenu,
    QMenuBar,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)
from kraken_core.analysis_protocol import AnalysisProfileKind

from ..infra.services import KarakalSettingsService, default_settings
from ..updater import (
    karakal_changelog_path,
    load_karakal_last_update_check,
    load_karakal_update_channel,
    load_karakal_update_client_config,
    load_karakal_update_root,
    save_karakal_update_channel,
)
from .update_flow import STATE_AVAILABLE, STATE_DOWNLOADING, KarakalUpdateManager
from ..core.analysis_modes import ANALYSIS_MODE_OPTIONS, default_confidence_model_id
from ..core.analysis_profiles import AnalysisPreflightReport, DEFAULT_ANALYSIS_PROFILE
from ..core.domain import BuildResult
from ..core.pair_agreement import AGREEMENT_MAX_COVER, AGREEMENT_RUN_MAX_COVER
from ..core.pair_conflict import CONFLICT_ANALYSIS_FLOOR_PX, CONFLICT_MIN_AREA_PX, CONFLICT_MIN_CELL_SHARE
from ..core.sparse_cells import DEFAULT_SPARSE_FREE_SIDES, DEFAULT_SPARSE_REACH_SITES, SPARSE_FREE_SIDES_RANGE, SPARSE_REACH_RANGE
from PyQt6.QtWidgets import QDoubleSpinBox as _SparseSpin, QGridLayout
from ..core.performance import PerformanceConfig
from ..ui.toolbar_icons import toolbar_icon
from ..ui.app_icon import apply_karakal_icon
from ..core.features import (
    display_version,
    show_app_mode_switch,
    show_confidence_defects,
    show_conductor_zone,
    show_other_analysis_profiles,
    show_other_mode_export,
    show_pair_matrices,
    show_reference_frame,
    released_build,
)
from ..version import __version__
from ..ui.i18n import Translator, set_current_language
from ..ui.analysis_setup import APP_MODES, AnalysisSetupPanel
from ..ui.debris_min_area_control import DebrisMinAreaControl
from ..ui.dirt_tab import DirtTab
from ..ui.home_page import HomePage
from ..ui.frame_sets_panel import FrameSetsViewBadge
from ..ui.matrix_view import MatrixLegendWidget, MatrixListWidget, MatrixMiniMapWidget
from ..ui.profiling_dialog import ProfilingDialog
from ..ui.history_dialog import StandaloneHistoryDialog
from ..ui.ui_constants import (
    BOUNDARY_RADIUS_RANGE,
    COMPARISON_TARGET_OPTIONS,
    CONFIDENCE_UNCERTAINTY_PROFILE_OPTIONS,
    CONTROL_PANEL_SPLITTER_SIZES,
    DEFAULT_BOUNDARY_RADIUS,
    DEFAULT_CELL_SIZE,
    DEFAULT_COMPARISON_TARGET,
    DEFAULT_CONFIDENCE_UNCERTAINTY_PROFILE,
    DEFAULT_SINGLE_RESULT_SENSITIVITY,
    DEFAULT_ANALYSIS_MODE,
    DEFAULT_FRAMES_PER_ROW,
    DEFAULT_GEOMETRY_MODE,
    DEFAULT_GRADIENT_NAME,
    DEFAULT_MASK_THRESHOLD,
    DEFAULT_POLYGON_COMPARE_PROFILE,
    DEFAULT_POINT_CONFIDENCE_RADIUS,
    DEFAULT_POINT_EXTRACTION_MODE,
    DEFAULT_POINT_MATCH_RADIUS,
    DEFAULT_POLYGON_CONFIDENCE_SUMMARY,
    DEFAULT_MATRIX_COLUMNS,
    DEFAULT_MATRIX_LAYOUT_MODE,
    DEFAULT_MATRIX_SCORE_VIEW_MODE,
    DEFAULT_MATRIX_METRIC_KEY,
    DEFAULT_METRIC_SCOPE,
    DEFAULT_MATRIX_ROWS,
    GRID_INSPECTION_DEFAULT_ERROR_TYPES,
    GRID_INSPECTION_DAMAGE_METRIC_KEY,
    GRID_ERROR_TYPE_HINTS,
    GRID_INSPECTION_ERROR_TYPE_OPTIONS,
    grid_inspection_error_type_icon,
    DEFAULT_TOTAL_FRAMES,
    DEFAULT_WINDOW_HEIGHT,
    DEFAULT_WINDOW_WIDTH,
    EXTEND_LANGUAGE_BUTTON_OBJECT_NAME,
    EXTEND_ROOT_OBJECT_NAME,
    widget_stylesheet,
    FRAMES_PER_ROW_RANGE,
    GEOMETRY_MODE_OPTIONS,
    MASK_THRESHOLD_RANGE,
    MATRIX_COLUMNS_RANGE,
    METRIC_SETTINGS_COMBO_MIN_CONTENTS_LENGTH,
    METRIC_SETTINGS_LABEL_MIN_WIDTH,
    MATRIX_METRIC_GROUP_OPTIONS,
    MATRIX_METRIC_OPTIONS,
    MATRIX_SCORE_VIEW_OPTIONS,
    GRADIENT_LABELS,
    MATRIX_ROWS_RANGE,
    OVERVIEW_PANEL_MAX_WIDTH,
    PERCENTILE_BAND_BOUNDS,
    PERCENTILE_BAND_COLORS,
    PERCENTILE_BAND_LABELS,
    PERCENTILE_BAND_TITLES,
    POINT_CONFIDENCE_RADIUS_RANGE,
    POINT_MATCH_RADIUS_RANGE,
    POLYGON_CONFIDENCE_SUMMARY_OPTIONS,
    POLYGON_COMPARE_PROFILE_OPTIONS,
    SETTINGS_LABEL_MIN_WIDTH,
    SINGLE_RESULT_SENSITIVITY_OPTIONS,
    TOTAL_FRAMES_RANGE,
)
from .presenter import KarakalPresenter
from .state import ExtendMatrixTabState, ExtendPreviewPanel




class _ExpandableScoreCard(QWidget):
    """Show one score as a clickable card with expandable details."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.title_label = QLabel(title, self)
        self.title_label.setWordWrap(True)
        value_row = QWidget(self)
        value_layout = QHBoxLayout(value_row)
        value_layout.setContentsMargins(0, 0, 0, 0)
        value_layout.setSpacing(6)
        self.value_button = QPushButton('-', value_row)
        self.value_button.setCheckable(True)
        self.value_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.value_button.setStyleSheet('padding: 6px 10px; border-radius: 8px; background-color: #2f3844; color: #edf3fb; font-weight: 700; border: none; text-align: center;')
        self.percentile_label = QLabel('-', value_row)
        self.percentile_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.percentile_label.setMinimumWidth(72)
        self.percentile_label.setStyleSheet('padding: 6px 10px; border-radius: 8px; background-color: #2f3844; color: #edf3fb; font-weight: 700;')
        self.details_label = QLabel('', self)
        self.details_label.setWordWrap(True)
        self.details_label.setStyleSheet('padding: 4px 6px; color: #c9d3df; background-color: #11161d; border-radius: 6px;')
        self.details_label.hide()
        self.value_button.toggled.connect(self._on_toggled)
        value_layout.addWidget(self.value_button, stretch=1)
        value_layout.addWidget(self.percentile_label)
        layout.addWidget(self.title_label)
        layout.addWidget(value_row)
        layout.addWidget(self.details_label)

    def _on_toggled(self, checked: bool) -> None:
        self.details_label.setVisible(bool(checked) and bool(self.details_label.text().strip()))

    def set_payload(self, text: str, style: str, details: str, *, visible: bool, percentile_text: str = '-', percentile_style: str | None = None, tooltip: str = '') -> None:
        self.setVisible(visible)
        self.value_button.setText(text)
        self.value_button.setStyleSheet(style + '; border: none; text-align: center;')
        self.percentile_label.setText(percentile_text)
        self.percentile_label.setStyleSheet((percentile_style or style) + ';')
        self.percentile_label.setVisible(visible and bool(percentile_text.strip()))
        self.details_label.setText(details)
        self.details_label.setVisible(bool(self.value_button.isChecked()) and bool(details.strip()) and visible)
        self.setToolTip(tooltip)
        self.title_label.setToolTip(tooltip)
        self.value_button.setToolTip(tooltip)
        self.percentile_label.setToolTip(tooltip)
        self.details_label.setToolTip(tooltip)


class _NoWheelSpinBox(QSpinBox):
    """Ignore wheel scrolling to avoid accidental value changes inside the control panel."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._clamp_to_max_on_edit = False
        self.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.setAccelerated(False)
        self.lineEdit().textEdited.connect(self._clamp_edited_text_to_maximum)

    def set_clamp_to_max_on_edit(self, enabled: bool) -> None:
        self._clamp_to_max_on_edit = bool(enabled)

    def _clamp_edited_text_to_maximum(self, text: str) -> None:
        if not self._clamp_to_max_on_edit:
            return
        stripped = str(text).strip()
        if not stripped.isdigit():
            return
        value = int(stripped)
        maximum = int(self.maximum())
        if value > maximum:
            self.setValue(maximum)
            self.lineEdit().selectAll()

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        event.ignore()


class _NoWheelDoubleSpinBox(QDoubleSpinBox):
    """Ignore wheel scrolling to avoid accidental value changes inside the control panel."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.setAccelerated(False)

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        event.ignore()


class _NoWheelComboBox(QComboBox):
    """Ignore wheel scrolling unless the popup list is explicitly open."""

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        view = self.view()
        if view is not None and view.isVisible():
            super().wheelEvent(event)
            return
        event.ignore()


class _PercentileHistogramWidget(QWidget):
    """Draw a compact histogram over fixed percentile bins."""

    binClicked = pyqtSignal(int)
    binDoubleClicked = pyqtSignal(int)
    binContextMenuRequested = pyqtSignal(int, object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._counts = [0] * len(PERCENTILE_BAND_BOUNDS)
        self._total = 0
        self._active_bin: int | None = None
        self.setMinimumHeight(120)

    def set_payload(self, counts: list[int], total: int, *, active_bin: int | None = None) -> None:
        expected = len(PERCENTILE_BAND_BOUNDS)
        self._counts = [int(value) for value in counts[:expected]] + [0] * max(0, expected - len(counts))
        self._counts = self._counts[:expected]
        self._total = int(total)
        self._active_bin = None if active_bin is None else int(active_bin)
        self.update()

    def _chart_rect(self) -> QRectF:
        return QRectF(self.rect().adjusted(6, 8, -6, -20))

    def _bar_rects(self, rect: QRectF) -> list[QRectF]:
        if rect.width() <= 0 or rect.height() <= 0:
            return []
        max_count = max(1, max(self._counts, default=1))
        band_count = max(1, len(self._counts))
        bar_width = max(12.0, rect.width() / max(4.0, band_count * 1.25))
        gap = max(6.0, (rect.width() - bar_width * band_count) / max(1.0, band_count - 1.0))
        rects: list[QRectF] = []
        for index, count in enumerate(self._counts):
            height_ratio = float(count) / float(max_count)
            bar_height = max(2.0, (rect.height() - 24.0) * height_ratio) if count > 0 else 2.0
            left = rect.left() + index * (bar_width + gap)
            top = rect.bottom() - 18.0 - bar_height
            rects.append(QRectF(left, top, bar_width, bar_height))
        return rects

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self._chart_rect()
        if rect.width() <= 0 or rect.height() <= 0:
            painter.end()
            return
        painter.fillRect(rect, QColor('#11161d'))
        labels = PERCENTILE_BAND_LABELS
        for index, bar_rect in enumerate(self._bar_rects(rect)):
            count = self._counts[index]
            color = QColor(PERCENTILE_BAND_COLORS[index])
            painter.fillRect(bar_rect, color)
            if self._active_bin == index:
                painter.setPen(QPen(QColor('#f5f8fc'), 2.0))
                painter.drawRect(bar_rect.adjusted(0.5, 0.5, -0.5, -0.5))
            painter.setPen(QPen(QColor('#dce7f3')))
            painter.drawText(QRectF(bar_rect.left() - 6.0, bar_rect.top() - 16.0, bar_rect.width() + 12.0, 14.0), Qt.AlignmentFlag.AlignCenter, str(count))
            painter.drawText(QRectF(bar_rect.left() - 8.0, rect.bottom() - 16.0, bar_rect.width() + 16.0, 14.0), Qt.AlignmentFlag.AlignCenter, labels[index])
        painter.end()

    def mousePressEvent(self, event) -> None:
        if event.button() not in {Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton}:
            super().mousePressEvent(event)
            return
        point = event.position()
        for index, bar_rect in enumerate(self._bar_rects(self._chart_rect())):
            if bar_rect.contains(point):
                if event.button() == Qt.MouseButton.RightButton:
                    self.binContextMenuRequested.emit(index, event.globalPosition().toPoint())
                else:
                    self.binClicked.emit(index)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mouseDoubleClickEvent(event)
            return
        point = event.position()
        for index, bar_rect in enumerate(self._bar_rects(self._chart_rect())):
            if bar_rect.contains(point):
                self.binDoubleClicked.emit(index)
                event.accept()
                return
        super().mouseDoubleClickEvent(event)


class _PercentileHistogramCard(QWidget):
    """Show one metric percentile distribution as a compact chart card."""

    binClicked = pyqtSignal(str, int)
    binDoubleClicked = pyqtSignal(str, int)
    binContextMenuRequested = pyqtSignal(str, int, object)

    def __init__(self, title: str, metric_key: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._metric_key = str(metric_key)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        self.setStyleSheet('background-color: #1a2028; border: 1px solid #304050; border-radius: 10px;')
        self.title_label = QLabel(title, self)
        self.title_label.setWordWrap(True)
        self.summary_label = QLabel('-', self)
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet('color: #c9d3df; background: transparent; border: none;')
        self.chart = _PercentileHistogramWidget(self)
        self.chart.binClicked.connect(lambda index: self.binClicked.emit(self._metric_key, index))
        self.chart.binDoubleClicked.connect(lambda index: self.binDoubleClicked.emit(self._metric_key, index))
        self.chart.binContextMenuRequested.connect(lambda index, global_pos: self.binContextMenuRequested.emit(self._metric_key, index, global_pos))
        layout.addWidget(self.title_label)
        layout.addWidget(self.summary_label)
        layout.addWidget(self.chart)

    def set_payload(self, title: str, counts: list[int], total: int, *, visible: bool, active_bin: int | None = None, tooltip: str = '') -> None:
        self.setVisible(visible)
        self.title_label.setText(title)
        self.chart.set_payload(counts, total, active_bin=active_bin)
        labels = PERCENTILE_BAND_TITLES
        translator = Translator()
        summary = ' | '.join(f'{label}: {int(count)}' for label, count in zip(labels, counts))
        if active_bin is not None and 0 <= int(active_bin) < len(labels):
            summary = f'{translator.tr("hist.selected")}: {labels[int(active_bin)]} | ' + summary
        self.summary_label.setText(summary)
        self.setToolTip(tooltip)
        self.title_label.setToolTip(tooltip)
        self.summary_label.setToolTip(tooltip)
        self.chart.setToolTip(tooltip)


class _CorrelationColumnWidget(QFrame):
    """Show one colored correlation column as one clickable filter block."""

    columnClicked = pyqtSignal(str)
    columnDoubleClicked = pyqtSignal(str)

    def __init__(self, title: str, band: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.band = str(band)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        self.header_button = QPushButton(title, self)
        self.header_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header_button.clicked.connect(lambda: self.columnClicked.emit(self.band))
        self.header_button.installEventFilter(self)
        self.summary_label = QLabel('-', self)
        self.summary_label.setWordWrap(True)
        self.summary_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.summary_label.setStyleSheet('color: #c9d3df; background: transparent; border: none;')
        self.summary_label.hide()
        layout.addWidget(self.header_button)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self._refresh_style(False)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.header_button and event.type() == QEvent.Type.MouseButtonDblClick:
            if event.button() == Qt.MouseButton.LeftButton:
                self.columnDoubleClicked.emit(self.band)
                event.accept()
                return True
        return super().eventFilter(watched, event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.columnClicked.emit(self.band)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.columnDoubleClicked.emit(self.band)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def _refresh_style(self, active: bool) -> None:
        palette = ('#8c2f39', '#ffe9ec', '#b84a58') if self.band == 'bad' else ('#1f5f3b', '#e9fff1', '#2d7a50')
        border_width = '2px' if active else '1px'
        self.setStyleSheet(
            'QFrame {'
            f'background-color: {palette[0]}; color: {palette[1]}; border: {border_width} solid {palette[2]}; '
            'border-radius: 10px;'
            '}'
            'QLabel { color: #f4f7fb; background: transparent; border: none; }'
        )
        self.header_button.setStyleSheet(
            'QPushButton {'
            f'background-color: rgba(0, 0, 0, 0.10); color: {palette[1]}; border: 0px; '
            'border-radius: 8px; padding: 8px 10px; font-weight: 700; text-align: left;'
            '}'
        )

    def set_payload(self, frame_count: int, mean_hits: float, max_hits: int, *, active: bool) -> None:
        self._refresh_style(active)
        self.summary_label.clear()
        self.summary_label.hide()


class KarakalWidget(QWidget):

    """Embeddable widget for multi-model segmentation quality evaluation."""

    qualityPublicationRequested = pyqtSignal(object)
    standaloneAnalysisRepeatRequested = pyqtSignal(object)

    def __init__(self, parent: QWidget | None = None, *, settings: QSettings | None = None) -> None:
        super().__init__(parent)
        self.setObjectName(EXTEND_ROOT_OBJECT_NAME)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(widget_stylesheet())
        apply_karakal_icon(self)
        self._settings_service = KarakalSettingsService(settings or default_settings())
        self._performance_config = self._settings_service.load_performance_config()
        language = self._settings_service.load_language()
        if released_build() and not language:
            language = "ru"
        set_current_language(language)
        self._i18n = Translator(language)
        self._t = self._i18n.tr
        self._update_manager: KarakalUpdateManager | None = None

        self._build_ui()
        self.profiling_dialog = ProfilingDialog(self._performance_config, self)
        self.profiling_dialog.configurationChanged.connect(self._on_performance_config_changed)
        self._setup_menu_bar()

        self._presenter = KarakalPresenter(self, self._settings_service)
        self._connect_signals()
        self._connect_projects()
        self._presenter._restore_persisted_state()
        self._apply_build_profile()
        self._presenter._refresh_folder_rows()
        self._presenter._sync_action_buttons()
        self._update_manager = KarakalUpdateManager(
            self,
            lambda *args, **kwargs: self._t(*args, **kwargs),
            is_busy=lambda: self._presenter._worker_thread is not None,
            cancel_busy=self._presenter._request_cancel_build,
            close_app=self._close_for_update,
        )
        self._update_manager.stateChanged.connect(lambda _state: self._sync_update_button())
        self.set_sidebar_collapsed(self._settings_service.load_sidebar_collapsed(), persist=False)
        self._sync_update_button()
        self._update_manager.start()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self._menu_bar = QMenuBar(self)
        root_layout.addWidget(self._menu_bar)
        self.sidebar_toggle_button = QToolButton(self._menu_bar)
        self.sidebar_toggle_button.setObjectName("sidebarToggle")
        self.sidebar_toggle_button.setIcon(toolbar_icon("sidebar_collapse"))
        self.sidebar_toggle_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._menu_bar.setCornerWidget(self.sidebar_toggle_button, Qt.Corner.TopLeftCorner)

        # Home page (compute and export, the matrix of a snapshot, recent selections) first, the
        # workspace behind it.
        self.root_stack = QStackedWidget(self)
        self.home_page = HomePage(self._t, self.root_stack)
        self.root_stack.addWidget(self.home_page)
        content = QWidget(self.root_stack)
        content_layout = QHBoxLayout(content)
        content_layout.setContentsMargins(8, 6, 8, 8)
        content_layout.setSpacing(6)
        self.workspace = content
        self.root_stack.addWidget(content)
        root_layout.addWidget(self.root_stack, stretch=1)

        # Collapsed left panel: a narrow rail with expand, add folder, run and pause.
        self.side_rail = QWidget(content)
        self.side_rail.setObjectName("sideRail")
        self.side_rail.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.side_rail.setFixedWidth(44)
        rail_layout = QVBoxLayout(self.side_rail)
        rail_layout.setContentsMargins(5, 6, 5, 6)
        rail_layout.setSpacing(6)

        def rail_button(icon_name: str) -> QToolButton:
            button = QToolButton(self.side_rail)
            button.setProperty("railButton", True)
            button.setIcon(toolbar_icon(icon_name))
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            rail_layout.addWidget(button)
            return button

        self.rail_expand_button = rail_button("sidebar_expand")
        self.rail_add_folder_button = rail_button("folder_add")
        self.rail_run_button = rail_button("play")
        self.rail_pause_button = rail_button("pause")
        self.rail_pause_button.hide()
        rail_layout.addStretch(1)
        self.side_rail.hide()
        content_layout.addWidget(self.side_rail)

        splitter = QSplitter(Qt.Orientation.Horizontal, content)
        content_layout.addWidget(splitter, stretch=1)

        control_scroll = QScrollArea(splitter)
        control_scroll.setWidgetResizable(True)
        control_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        control_scroll.setMinimumWidth(420)
        control_host = QWidget(control_scroll)
        control_layout = QVBoxLayout(control_host)
        control_layout.setContentsMargins(0, 0, 0, 0)
        control_layout.setSpacing(10)
        control_scroll.setWidget(control_host)
        self.control_scroll = control_scroll

        self.thumbnail_size_spin = _NoWheelSpinBox(self)
        self.thumbnail_size_spin.setRange(DEFAULT_CELL_SIZE, DEFAULT_CELL_SIZE)
        self.thumbnail_size_spin.setValue(DEFAULT_CELL_SIZE)
        self.thumbnail_size_spin.setEnabled(False)

        self.layout_mode_combo = _NoWheelComboBox(self)
        self._populate_layout_mode_combo(DEFAULT_MATRIX_LAYOUT_MODE)
        self.layout_mode_combo.hide()
        self.matrix_score_view_combo = _NoWheelComboBox(self)
        self._populate_matrix_score_view_combo(DEFAULT_MATRIX_SCORE_VIEW_MODE)
        self.matrix_gradient_combo = _NoWheelComboBox(self)
        self._populate_gradient_combo(DEFAULT_GRADIENT_NAME)

        self.total_frames_spin = _NoWheelSpinBox(self)
        self.total_frames_spin.setRange(*TOTAL_FRAMES_RANGE)
        self.total_frames_spin.setValue(DEFAULT_TOTAL_FRAMES)
        self.total_frames_spin.hide()
        self.frames_per_row_spin = _NoWheelSpinBox(self)
        self.frames_per_row_spin.setRange(*FRAMES_PER_ROW_RANGE)
        self.frames_per_row_spin.setValue(DEFAULT_FRAMES_PER_ROW)
        self.matrix_rows_spin = _NoWheelSpinBox(self)
        self.matrix_rows_spin.setRange(*MATRIX_ROWS_RANGE)
        self.matrix_rows_spin.setValue(DEFAULT_MATRIX_ROWS)
        self.matrix_rows_spin.hide()
        self.matrix_columns_spin = _NoWheelSpinBox(self)
        self.matrix_columns_spin.setRange(*MATRIX_COLUMNS_RANGE)
        self.matrix_columns_spin.setValue(DEFAULT_MATRIX_COLUMNS)
        self.matrix_columns_spin.hide()
        self.analysis_mode_combo = _NoWheelComboBox(self)
        self._populate_analysis_mode_combo(DEFAULT_ANALYSIS_MODE)
        self.comparison_target_combo = _NoWheelComboBox(self)
        self._populate_comparison_target_combo(DEFAULT_COMPARISON_TARGET)
        self.geometry_mode_combo = _NoWheelComboBox(self)
        self._populate_geometry_mode_combo(DEFAULT_GEOMETRY_MODE)
        self.mask_threshold_spin = _NoWheelDoubleSpinBox(self)
        self.mask_threshold_spin.setRange(*MASK_THRESHOLD_RANGE)
        self.mask_threshold_spin.setSingleStep(0.05)
        self.mask_threshold_spin.setDecimals(2)
        self.mask_threshold_spin.setValue(DEFAULT_MASK_THRESHOLD)
        self.mask_threshold_spin.setEnabled(False)
        self.mask_threshold_spin.hide()
        self.boundary_radius_spin = _NoWheelSpinBox(self)
        self.boundary_radius_spin.setRange(*BOUNDARY_RADIUS_RANGE)
        self.boundary_radius_spin.setValue(DEFAULT_BOUNDARY_RADIUS)
        self.boundary_radius_spin.setEnabled(False)
        self.boundary_radius_spin.hide()
        self.polygon_compare_profile_combo = _NoWheelComboBox(self)
        self._populate_polygon_compare_profile_combo(DEFAULT_POLYGON_COMPARE_PROFILE)
        self.confidence_uncertainty_profile_combo = _NoWheelComboBox(self)
        self._populate_confidence_uncertainty_profile_combo(DEFAULT_CONFIDENCE_UNCERTAINTY_PROFILE)
        self.single_result_sensitivity_combo = _NoWheelComboBox(self)
        self._populate_single_result_sensitivity_combo(DEFAULT_SINGLE_RESULT_SENSITIVITY)
        self.polygon_confidence_summary_combo = _NoWheelComboBox(self)
        self._populate_polygon_confidence_summary_combo(DEFAULT_POLYGON_CONFIDENCE_SUMMARY)
        self.point_match_radius_spin = _NoWheelDoubleSpinBox(self)
        self.point_match_radius_spin.setRange(*POINT_MATCH_RADIUS_RANGE)
        self.point_match_radius_spin.setSingleStep(0.5)
        self.point_match_radius_spin.setDecimals(1)
        self.point_match_radius_spin.setValue(DEFAULT_POINT_MATCH_RADIUS)
        self.point_confidence_radius_spin = _NoWheelSpinBox(self)
        self.point_confidence_radius_spin.setRange(*POINT_CONFIDENCE_RADIUS_RANGE)
        self.point_confidence_radius_spin.setValue(DEFAULT_POINT_CONFIDENCE_RADIUS)
        self.point_extraction_mode_combo = _NoWheelComboBox(self)
        self._populate_point_extraction_mode_combo(DEFAULT_POINT_EXTRACTION_MODE)
        self.grid_reference_frame_label = QLabel(self._t("grid_reference.none"), self)
        self.grid_reference_frame_label.setWordWrap(True)
        self.grid_reference_frame_select_button = QPushButton(self._t("grid_reference.select_current"), self)
        self.grid_reference_frame_folder_button = QPushButton(self._t("grid_reference.select_folder"), self)
        self.grid_reference_frame_clear_button = QPushButton(self._t("grid_reference.clear"), self)
        self.grid_error_type_checks: dict[str, QCheckBox] = {}
        for label_key, error_type in GRID_INSPECTION_ERROR_TYPE_OPTIONS:
            checkbox = QCheckBox(self._t(label_key), self)
            checkbox.setIcon(grid_inspection_error_type_icon(error_type))
            checkbox.setChecked(str(error_type) in GRID_INSPECTION_DEFAULT_ERROR_TYPES)
            if str(error_type) == "class_conflict":
                checkbox.setEnabled(False)
                checkbox.setChecked(False)
                checkbox.setToolTip(self._t("grid_error.class_conflict_unavailable"))
            if str(error_type) in GRID_ERROR_TYPE_HINTS:
                checkbox.setToolTip(self._t(f"grid_error.{error_type}_hint"))
            self.grid_error_type_checks[str(error_type)] = checkbox
        self.grid_layer_compute_checks: dict[str, QCheckBox] = {}
        for layer_key, label_key in (
            ("confidence", "grid_layer.confidence"),
            ("binary", "grid_layer.binary"),
        ):
            checkbox = QCheckBox(self._t(label_key), self)
            checkbox.setChecked(True)
            self.grid_layer_compute_checks[str(layer_key)] = checkbox
        self.grid_layer_display_combo = _NoWheelComboBox(self)
        for layer_key, label_key in (
            ("confidence", "grid_layer.confidence"),
            ("binary", "grid_layer.binary"),
        ):
            self.grid_layer_display_combo.addItem(self._t(label_key), layer_key)
        self.grid_layer_display_combo.setCurrentIndex(self.grid_layer_display_combo.findData("confidence"))
        self.grid_tuning_preset_combo = _NoWheelComboBox(self)
        for preset_key in ("soft", "balanced", "strict", "custom"):
            self.grid_tuning_preset_combo.addItem(self._t(f"grid_tuning.preset.{preset_key}"), preset_key)
        self.grid_tuning_preset_combo.setCurrentIndex(self.grid_tuning_preset_combo.findData("balanced"))
        self.grid_debris_min_area_control = DebrisMinAreaControl(self._t, parent=self)
        # Sparse cell search area: «auto» (DEFAULT_SPARSE_REACH_SITES pitches each way) or the operator's
        # X and Y in lattice pitches, each a slider with its number; free sides as 2 | 3 | 4 buttons.
        from ..ui.filter_settings import ChoiceButtons, SpinSlider

        self.grid_sparse_reach_box = QWidget(self)
        sparse_layout = QGridLayout(self.grid_sparse_reach_box)
        sparse_layout.setContentsMargins(0, 0, 0, 0)
        sparse_layout.setHorizontalSpacing(6)
        sparse_layout.setVerticalSpacing(2)
        self.grid_sparse_reach_auto_check = QCheckBox(self._t("grid_tuning.sparse_reach_auto"), self.grid_sparse_reach_box)
        self.grid_sparse_reach_auto_check.setChecked(True)
        sparse_layout.addWidget(self.grid_sparse_reach_auto_check, 0, 0, 1, 2)
        self._grid_sparse_reach_axis_labels = []
        for row_index, (axis, name) in enumerate((("x", "grid_sparse_reach_x_spin"), ("y", "grid_sparse_reach_y_spin")), start=1):
            label = QLabel(self._t(f"grid_tuning.sparse_reach_{axis}"), self.grid_sparse_reach_box)
            self._grid_sparse_reach_axis_labels.append((label, f"grid_tuning.sparse_reach_{axis}"))
            spin = _SparseSpin(self.grid_sparse_reach_box)
            spin.setRange(float(SPARSE_REACH_RANGE[0]), float(SPARSE_REACH_RANGE[1]))
            spin.setDecimals(1)
            spin.setSingleStep(0.5)
            spin.setValue(float(DEFAULT_SPARSE_REACH_SITES))
            spin.setKeyboardTracking(False)
            spin.setEnabled(False)
            spin.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            setattr(self, name, spin)
            sparse_layout.addWidget(label, row_index, 0)
            pair = SpinSlider(spin, parent=self.grid_sparse_reach_box)
            self._grid_sparse_sliders = [*getattr(self, "_grid_sparse_sliders", []), pair.slider]
            sparse_layout.addWidget(pair, row_index, 1)
        free_label = QLabel(self._t("grid_tuning.sparse_free_sides"), self.grid_sparse_reach_box)
        self._grid_sparse_reach_axis_labels.append((free_label, "grid_tuning.sparse_free_sides"))
        self.grid_sparse_free_spin = _NoWheelSpinBox(self.grid_sparse_reach_box)
        self.grid_sparse_free_spin.setRange(int(SPARSE_FREE_SIDES_RANGE[0]), int(SPARSE_FREE_SIDES_RANGE[1]))
        self.grid_sparse_free_spin.setValue(int(DEFAULT_SPARSE_FREE_SIDES))
        self.grid_sparse_free_spin.setKeyboardTracking(False)
        self.grid_sparse_free_choice = ChoiceButtons(
            self.grid_sparse_free_spin, range(int(SPARSE_FREE_SIDES_RANGE[0]), int(SPARSE_FREE_SIDES_RANGE[1]) + 1),
            parent=self.grid_sparse_reach_box,
        )
        sparse_layout.addWidget(free_label, 3, 0)
        sparse_layout.addWidget(self.grid_sparse_free_choice, 3, 1)
        self.grid_sparse_reach_hint = QLabel(self.grid_sparse_reach_box)
        self.grid_sparse_reach_hint.setWordWrap(True)
        self.grid_sparse_reach_hint.setStyleSheet("color: #8a94a3;")
        sparse_layout.addWidget(self.grid_sparse_reach_hint, 4, 0, 1, 2)
        sparse_layout.setColumnStretch(1, 1)
        self.grid_sparse_reach_box.setToolTip(self._t("grid_tuning.sparse_reach_hint"))
        # Conflicts of a ones/zeros pair: shown from this area and this share of the smaller cell.
        self.grid_conflict_min_area_spin = _NoWheelSpinBox(self)
        self.grid_conflict_min_area_spin.setRange(int(CONFLICT_ANALYSIS_FLOOR_PX), 2000)
        self.grid_conflict_min_area_spin.setValue(int(CONFLICT_MIN_AREA_PX))
        self.grid_conflict_min_area_spin.setSuffix(" px")
        self.grid_conflict_min_area_spin.setKeyboardTracking(False)
        self.grid_conflict_min_area_spin.setToolTip(self._t("grid_tuning.conflict_min_area_hint"))
        self.grid_conflict_min_share_spin = _NoWheelSpinBox(self)
        self.grid_conflict_min_share_spin.setRange(0, 100)
        self.grid_conflict_min_share_spin.setValue(int(round(CONFLICT_MIN_CELL_SHARE * 100)))
        self.grid_conflict_min_share_spin.setSuffix(" %")
        self.grid_conflict_min_share_spin.setKeyboardTracking(False)
        self.grid_conflict_min_share_spin.setToolTip(self._t("grid_tuning.conflict_min_share_hint"))
        self.grid_agreement_cover_spin = _NoWheelSpinBox(self)
        self.grid_agreement_cover_spin.setRange(5, int(round(AGREEMENT_RUN_MAX_COVER * 100)))
        self.grid_agreement_cover_spin.setValue(int(round(AGREEMENT_MAX_COVER * 100)))
        self.grid_agreement_cover_spin.setSuffix(" %")
        self.grid_agreement_cover_spin.setKeyboardTracking(False)
        self.grid_agreement_cover_spin.setToolTip(self._t("grid_tuning.agreement_cover_hint"))
        self.metric_group_combo = _NoWheelComboBox(self)
        for label, key in MATRIX_METRIC_GROUP_OPTIONS:
            self.metric_group_combo.addItem(self._t(label), key)
        self.metric_group_combo.hide()
        self.metric_scope_combo = _NoWheelComboBox(self)
        self._populate_metric_scope_combo(None, DEFAULT_METRIC_SCOPE)
        self.metric_combo = _NoWheelComboBox(self)
        self._populate_metric_combo(DEFAULT_MATRIX_METRIC_KEY)
        self.frame_type_filter_combo = _NoWheelComboBox(self)
        self._populate_frame_type_filter_combo('all')
        # Holds the current mode for the presenter; the user switches it on the setup panel.
        self.app_mode_combo = _NoWheelComboBox(self)
        self.app_mode_combo.hide()
        self._populate_app_mode_combo("validation")

        self.analysis_setup_panel = AnalysisSetupPanel(self._t, control_host)
        self.analysis_setup_panel.set_profile(DEFAULT_ANALYSIS_PROFILE)
        control_layout.addWidget(self.analysis_setup_panel)

        self.persistent_history_button = QPushButton("История анализов в БД", control_host)
        self.persistent_history_button.setObjectName("persistentAnalysisHistoryButton")
        control_layout.addWidget(self.persistent_history_button)

        self.run_history_group = QGroupBox(self._t("run_history.group"), control_host)
        run_history_layout = QVBoxLayout(self.run_history_group)
        run_history_layout.setContentsMargins(6, 6, 6, 6)
        self.run_history_list = QListWidget(self.run_history_group)
        self.run_history_list.setMaximumHeight(120)
        run_history_layout.addWidget(self.run_history_list)
        self.run_history_group.hide()
        control_layout.addWidget(self.run_history_group)

        # Model output folders: no title, the toolbar and the hint of an empty list say what it is.
        folders_group = QGroupBox(control_host)
        folders_group.setObjectName("foldersGroup")
        self.folders_group = folders_group
        folders_layout = QVBoxLayout(folders_group)

        toolbar_layout = QHBoxLayout()
        toolbar_layout.setContentsMargins(0, 0, 0, 0)
        toolbar_layout.setSpacing(4)

        def tool_button(icon_name: str, tooltip_key: str) -> QToolButton:
            button = QToolButton(folders_group)
            button.setAutoRaise(True)
            button.setProperty("toolbarButton", True)
            button.setIcon(toolbar_icon(icon_name))
            button.setToolTip(self._t(tooltip_key))
            toolbar_layout.addWidget(button)
            return button

        self.btn_add_folder = tool_button("folder_add", "folders.add_model")
        self.btn_clear_folders = tool_button("clear", "folders.clear_models")
        self.btn_export_layer = tool_button("export", "context.export_result_layer_jpgs_auto")

        self.frame_search_input = QLineEdit(folders_group)
        self.frame_search_input.setPlaceholderText(self._t("frame_search.placeholder"))
        self.frame_search_input.setToolTip(self._t("frame_search.tooltip"))
        self.frame_search_input.setClearButtonEnabled(True)
        self.frame_search_input.setMaximumWidth(110)
        toolbar_layout.addWidget(self.frame_search_input)
        self.btn_frame_search = tool_button("search", "frame_search.button")
        toolbar_layout.addStretch(1)

        # Pause sits next to the main button and shows only while a task runs.
        self.btn_pause = QPushButton(folders_group)
        self.btn_pause.setProperty("runButton", True)
        self.btn_pause.setProperty("runState", "pause")
        self.btn_pause.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_pause.hide()
        toolbar_layout.addWidget(self.btn_pause)
        # The main button: run, (re)compute or stop, by the state of the analysis.
        self.btn_run = QPushButton(folders_group)
        self.btn_run.setProperty("runButton", True)
        self.btn_run.setProperty("runState", "go")
        self.btn_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_run.setMinimumWidth(128)
        toolbar_layout.addWidget(self.btn_run)
        folders_layout.addLayout(toolbar_layout)

        self.build_progress = QProgressBar(folders_group)
        self.build_progress.setTextVisible(True)
        self.build_progress.setRange(0, 1)
        self.build_progress.setValue(0)
        self.build_progress.hide()
        folders_layout.addWidget(self.build_progress)

        self.folders_empty_hint = QLabel(self._t("folders.empty_hint"), folders_group)
        self.folders_empty_hint.setWordWrap(True)
        self.folders_empty_hint.setStyleSheet("color: #8a97a5; padding: 6px 2px;")
        folders_layout.addWidget(self.folders_empty_hint)

        self.folder_list = QListWidget(folders_group)
        self.folder_list.setObjectName("folderList")
        self.folder_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.folder_list.setSpacing(2)
        # A row with open settings is taller than a usual row: scroll by pixels, not whole rows.
        self.folder_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        # Layers are reordered by dragging their handle (or Alt+Up / Alt+Down).
        self.folder_list.setDragEnabled(True)
        self.folder_list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.folder_list.setDefaultDropAction(Qt.DropAction.MoveAction)
        folders_layout.addWidget(self.folder_list, stretch=1)
        control_layout.addWidget(folders_group)

        pair_group = QGroupBox("Pair matrix", control_host)
        self.pair_matrix_group = pair_group
        pair_group.setCheckable(True)
        pair_group.setChecked(False)
        pair_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        pair_layout = QVBoxLayout(pair_group)
        pair_layout.setContentsMargins(6, 6, 6, 6)
        pair_layout.setSpacing(0)
        self.pair_matrix_body = QWidget(pair_group)
        pair_body_layout = QVBoxLayout(self.pair_matrix_body)
        pair_body_layout.setContentsMargins(0, 0, 0, 0)
        pair_body_layout.setSpacing(6)
        self.pair_matrix_table = QTableWidget(self.pair_matrix_body)
        self.pair_matrix_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.pair_matrix_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.pair_matrix_table.setAlternatingRowColors(False)
        self.pair_matrix_table.verticalHeader().setVisible(True)
        self.pair_matrix_table.horizontalHeader().setVisible(True)
        self.pair_matrix_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.pair_matrix_table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.pair_matrix_table.horizontalHeader().setDefaultSectionSize(92)
        self.pair_matrix_table.verticalHeader().setDefaultSectionSize(28)
        self.pair_matrix_table.verticalHeader().setMinimumSectionSize(28)
        self.pair_matrix_table.horizontalHeader().setMinimumSectionSize(72)
        self.pair_matrix_table.setWordWrap(False)
        self.pair_matrix_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.pair_matrix_table.setMinimumHeight(120)
        pair_body_layout.addWidget(self.pair_matrix_table)
        self.pair_matrix_legend = QLabel("", self.pair_matrix_body)
        self.pair_matrix_legend.setWordWrap(True)
        self.pair_matrix_legend.setStyleSheet("color: #8a97a5;")
        pair_body_layout.addWidget(self.pair_matrix_legend)
        self.active_pair_list = QListWidget(self.pair_matrix_body)
        self.active_pair_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.active_pair_list.setSpacing(2)
        self.active_pair_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.active_pair_list.setMinimumHeight(72)
        self.active_pair_list.setMaximumHeight(160)
        pair_body_layout.addWidget(self.active_pair_list)
        self.pair_matrix_body.hide()
        pair_layout.addWidget(self.pair_matrix_body)
        control_layout.addWidget(pair_group)

        self.analysis_settings_group = QGroupBox(self._t("ui.analysis_setup"), control_host)
        self.analysis_settings_group.setCheckable(True)
        self.analysis_settings_group.setChecked(False)
        analysis_settings_layout = QVBoxLayout(self.analysis_settings_group)
        analysis_settings_layout.setContentsMargins(6, 6, 6, 6)
        analysis_settings_layout.setSpacing(0)
        self.analysis_settings_body = QWidget(self.analysis_settings_group)
        analysis_settings_body_layout = QVBoxLayout(self.analysis_settings_body)
        analysis_settings_body_layout.setContentsMargins(0, 0, 0, 0)
        analysis_settings_body_layout.setSpacing(0)
        analysis_settings_body_layout.addWidget(self._build_matrix_settings_widget())
        self.analysis_settings_body.hide()
        analysis_settings_layout.addWidget(self.analysis_settings_body)
        control_layout.addWidget(self.analysis_settings_group)

        self.left_mode_stack = QStackedWidget(control_host)
        validation_controls_page = QWidget(self.left_mode_stack)
        validation_controls_layout = QVBoxLayout(validation_controls_page)
        validation_controls_layout.setContentsMargins(0, 0, 0, 0)
        validation_controls_layout.setSpacing(10)

        self.metric_settings_group = QGroupBox(self._t("ui.metric_focus"), validation_controls_page)
        metric_settings_layout = QVBoxLayout(self.metric_settings_group)
        metric_settings_layout.setContentsMargins(4, 4, 4, 4)
        metric_settings_layout.setSpacing(0)
        metric_settings_layout.addWidget(self._build_metric_settings_widget())
        validation_controls_layout.addWidget(self.metric_settings_group)
        validation_controls_layout.addStretch(1)
        self.left_mode_stack.addWidget(validation_controls_page)

        self.left_mode_stack.setCurrentIndex(0)
        control_layout.addWidget(self.left_mode_stack, stretch=1)

        self.main_mode_stack = QStackedWidget(splitter)
        validation_page = QWidget(self.main_mode_stack)
        validation_layout = QVBoxLayout(validation_page)
        validation_layout.setContentsMargins(0, 0, 0, 0)
        validation_layout.setSpacing(6)

        self.validation_matrix_title = QLabel(self._t("validation.matrix.title"), validation_page)
        validation_layout.addWidget(self.validation_matrix_title)

        self.matrix_tabs = QTabWidget(validation_page)
        self.matrix_tabs.setTabsClosable(True)
        self.matrix_tabs.setMovable(True)
        self.matrix_tabs.setDocumentMode(True)
        self.empty_matrix_page = QWidget(self.matrix_tabs)
        empty_layout = QVBoxLayout(self.empty_matrix_page)
        empty_layout.setContentsMargins(48, 48, 48, 48)
        empty_layout.addStretch(1)
        self.empty_matrix_title = QLabel(self._t("empty_matrix.title"), self.empty_matrix_page)
        self.empty_matrix_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_matrix_title.setStyleSheet("font-size: 20px; font-weight: 700; color: #d8e3ef;")
        self.empty_matrix_text = QLabel(self._t("empty_matrix.text"), self.empty_matrix_page)
        self.empty_matrix_text.setWordWrap(True)
        self.empty_matrix_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_matrix_text.setStyleSheet("font-size: 13px; color: #94a6ba;")
        empty_layout.addWidget(self.empty_matrix_title)
        empty_layout.addWidget(self.empty_matrix_text)
        empty_layout.addStretch(1)
        self.show_empty_matrix_state()
        validation_layout.addWidget(self.matrix_tabs)
        self.main_mode_stack.addWidget(validation_page)

        self.grid_inspection_page = self._build_grid_inspection_mode_panel(self.main_mode_stack)
        self.main_mode_stack.addWidget(self.grid_inspection_page)
        self.main_mode_stack.setCurrentIndex(0)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes(list(CONTROL_PANEL_SPLITTER_SIZES))

        self.update_tool_button = QToolButton(self._menu_bar)
        self.update_tool_button.setAutoRaise(True)
        self.update_tool_button.setObjectName("updateToolButton")
        self.update_tool_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.update_tool_button.setText("Update")
        self.update_tool_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.update_tool_button.clicked.connect(self._on_update_button_clicked)

        self.language_toggle_button = QToolButton(self._menu_bar)
        self.language_toggle_button.setAutoRaise(True)
        self.language_toggle_button.setObjectName(EXTEND_LANGUAGE_BUTTON_OBJECT_NAME)
        self.language_toggle_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._top_corner_widget = QWidget(self._menu_bar)
        top_corner_layout = QHBoxLayout(self._top_corner_widget)
        top_corner_layout.setContentsMargins(0, 0, 0, 0)
        top_corner_layout.setSpacing(4)
        self.kraken_publish_button = QPushButton("Отправить в Kraken", self._top_corner_widget)
        self.kraken_publish_button.setObjectName("sendQualityToKrakenButton")
        self.kraken_publish_button.setEnabled(False)
        self.kraken_publish_button.setToolTip("Доступно в управляемом запуске из Kraken")
        self.kraken_publish_button.clicked.connect(self._publish_quality_to_kraken)
        self.project_status_label = QLabel("", self._top_corner_widget)
        self.project_status_label.setStyleSheet("color: #8a94a3; padding-right: 8px;")
        top_corner_layout.addWidget(self.project_status_label)
        top_corner_layout.addWidget(self.kraken_publish_button)
        top_corner_layout.addWidget(self.update_tool_button)
        top_corner_layout.addWidget(self.language_toggle_button)
        self._update_language_toggle_button()

    def set_kraken_publish_available(self, available: bool) -> None:
        self.kraken_publish_button.setEnabled(bool(available))
        self.kraken_publish_button.setToolTip(
            "Опубликовать текущую матрицу качества, не закрывая Karakal"
            if available else "Доступно в управляемом запуске из Kraken"
        )

    def _publish_quality_to_kraken(self) -> None:
        state = self._presenter._current_tab_state()
        if state is None or state.build_result is None:
            return
        result = state.build_result
        metric = str(result.selected_metric_key or "overall_frame_score")
        frames = []
        for record in result.records:
            value = None
            if record.summary is not None:
                value = record.summary.metric_values.get(metric)
            if value is None and record.score_ready:
                value = record.score
            if value is None:
                continue
            frames.append(
                {
                    "frame_key": record.key,
                    "confidence": max(0.0, min(1.0, float(value))),
                }
            )
        self.qualityPublicationRequested.emit(
            {
                "metric": metric,
                "frames": frames,
                "parameters": {
                    "geometry_mode": result.options.geometry_mode.value,
                    "comparison_mode": result.options.comparison_mode.value,
                },
            }
        )

    def _build_management_mode_controls_panel(self, parent: QWidget) -> QWidget:
        controls_host = QWidget(parent)
        controls_layout = QVBoxLayout(controls_host)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(8)

        self.management_scenario_combo = _NoWheelComboBox(controls_host)
        self._populate_management_scenario_combo("primary_labeling_selection")
        self.management_target_ratio_spin = _NoWheelDoubleSpinBox(controls_host)
        self.management_target_ratio_spin.setRange(5.0, 25.0)
        self.management_target_ratio_spin.setSingleStep(1.0)
        self.management_target_ratio_spin.setDecimals(0)
        self.management_target_ratio_spin.setSuffix("%")
        self.management_target_ratio_spin.setValue(10.0)
        self.management_diversity_check = QCheckBox(self._t("management.primary.diversity"), controls_host)
        self.management_diversity_check.setChecked(True)

        self._management_highlight_mode_row = self._build_setting_row(self._t("management.highlight_mode"), self.management_scenario_combo, compact=True)
        self._management_target_ratio_row = self._build_setting_row(self._t("management.primary.target_ratio"), self.management_target_ratio_spin, compact=True)
        self._management_diversity_row = self._build_setting_row(self._t("management.primary.enable_diversity_filter"), self.management_diversity_check, compact=True)
        controls_layout.addWidget(self._management_highlight_mode_row)
        controls_layout.addWidget(self._management_target_ratio_row)
        controls_layout.addWidget(self._management_diversity_row)

        self.management_assignee_colors_button = QPushButton(self._t("management.button.assignee_colors"), controls_host)
        controls_layout.addWidget(self.management_assignee_colors_button)
        controls_layout.addStretch(1)
        return controls_host

    def _build_management_mode_panel(self, parent: QWidget) -> QWidget:
        host = QWidget(parent)
        root_layout = QVBoxLayout(host)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(6)

        self.management_main_splitter = QSplitter(Qt.Orientation.Horizontal, host)
        root_layout.addWidget(self.management_main_splitter, stretch=1)
        matrix_host = QWidget(self.management_main_splitter)
        matrix_layout = QVBoxLayout(matrix_host)
        matrix_layout.setContentsMargins(0, 0, 0, 0)
        matrix_layout.setSpacing(6)
        matrix_header = QWidget(matrix_host)
        matrix_header_layout = QHBoxLayout(matrix_header)
        matrix_header_layout.setContentsMargins(0, 0, 0, 0)
        matrix_header_layout.setSpacing(8)
        matrix_title_host = QWidget(matrix_header)
        matrix_title_layout = QVBoxLayout(matrix_title_host)
        matrix_title_layout.setContentsMargins(0, 0, 0, 0)
        matrix_title_layout.setSpacing(2)
        self.management_matrix_title = QLabel(self._t("management.matrix.title"), matrix_title_host)
        self.management_matrix_legend = QLabel(self._t("management.matrix.legend"), matrix_title_host)
        self.management_matrix_legend.setWordWrap(True)
        matrix_title_layout.addWidget(self.management_matrix_title)
        matrix_title_layout.addWidget(self.management_matrix_legend)
        matrix_header_layout.addWidget(matrix_title_host, stretch=1)
        matrix_layout.addWidget(matrix_header)

        matrix_row = QWidget(matrix_host)
        matrix_row_layout = QHBoxLayout(matrix_row)
        matrix_row_layout.setContentsMargins(0, 0, 0, 0)
        matrix_row_layout.setSpacing(8)

        self.management_matrix_view = MatrixListWidget(matrix_row)
        self.management_matrix_view.set_management_visual_mode(True)
        matrix_row_layout.addWidget(self.management_matrix_view, stretch=1)

        management_overview = QWidget(matrix_row)
        management_overview_layout = QVBoxLayout(management_overview)
        management_overview_layout.setContentsMargins(0, 0, 0, 0)
        management_overview_layout.setSpacing(6)
        self.management_matrix_minimap = MatrixMiniMapWidget(management_overview)
        self.management_matrix_minimap.setMinimumHeight(150)
        self.management_matrix_minimap.setMaximumHeight(220)
        management_overview_layout.addWidget(self.management_matrix_minimap)
        management_overview.setMinimumWidth(240)
        management_overview.setMaximumWidth(240)
        management_overview.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        matrix_row_layout.addWidget(management_overview)

        matrix_layout.addWidget(matrix_row, stretch=1)

        self.management_matrix_view.overviewChanged.connect(
            lambda image, visible_rect, selected_position, selected_blink_on, processing_positions, reference_position: self.management_matrix_minimap.set_overview(
                image,
                visible_rect,
                selected_position,
                selected_blink_on,
                processing_positions,
                reference_position,
            )
        )
        self.management_main_splitter.setStretchFactor(0, 4)
        self.management_main_splitter.setStretchFactor(1, 1)
        self.management_main_splitter.setSizes([1700, 300])
        return host

    def _build_grid_inspection_mode_panel(self, parent: QWidget) -> QWidget:
        host = QWidget(parent)
        root_layout = QVBoxLayout(host)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(6)

        header = QWidget(host)
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(2)
        self.grid_inspection_title = QLabel(self._t("grid_inspection.matrix.title"), header)
        header_layout.addWidget(self.grid_inspection_title)
        self._grid_matrix_layer_row = QWidget(header)
        matrix_layer_layout = QHBoxLayout(self._grid_matrix_layer_row)
        matrix_layer_layout.setContentsMargins(0, 0, 0, 0)
        matrix_layer_layout.setSpacing(6)
        self.grid_matrix_layer_label = QLabel(self._t("grid_matrix_layer.label"), self._grid_matrix_layer_row)
        matrix_layer_layout.addWidget(self.grid_matrix_layer_label)
        self.grid_matrix_layer_combo = _NoWheelComboBox(self._grid_matrix_layer_row)
        matrix_layer_layout.addWidget(self.grid_matrix_layer_combo, stretch=1)
        header_layout.addWidget(self._grid_matrix_layer_row)
        self._grid_matrix_layer_row.setVisible(False)
        self._grid_matrix_fill_row = QWidget(header)
        fill_layout = QHBoxLayout(self._grid_matrix_fill_row)
        fill_layout.setContentsMargins(0, 0, 0, 0)
        fill_layout.setSpacing(6)
        self.grid_matrix_fill_label = QLabel(self._t("grid_matrix_fill.label"), self._grid_matrix_fill_row)
        fill_layout.addWidget(self.grid_matrix_fill_label)
        self.grid_matrix_fill_combo = _NoWheelComboBox(self._grid_matrix_fill_row)
        self.grid_matrix_fill_combo.addItem(self._t("grid_matrix_fill.errors"), "errors")
        self.grid_matrix_fill_combo.addItem(self._t("grid_matrix_fill.dirt"), "dirt")
        self.grid_matrix_fill_combo.setToolTip(self._t("grid_matrix_fill.hint"))
        fill_layout.addWidget(self.grid_matrix_fill_combo, stretch=1)
        header_layout.addWidget(self._grid_matrix_fill_row)
        self.grid_inspection_legend = MatrixLegendWidget(header)
        header_layout.addWidget(self.grid_inspection_legend)
        root_layout.addWidget(header)

        self.grid_inspection_content_tabs = QTabWidget(host)
        self.grid_inspection_content_tabs.setDocumentMode(True)
        grid_matrix_page = QWidget(self.grid_inspection_content_tabs)
        grid_matrix_layout = QVBoxLayout(grid_matrix_page)
        grid_matrix_layout.setContentsMargins(0, 0, 0, 0)
        self.grid_inspection_view_badge = FrameSetsViewBadge(grid_matrix_page)
        grid_matrix_layout.addWidget(self.grid_inspection_view_badge)

        row = QWidget(grid_matrix_page)
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(8)
        self.grid_inspection_matrix_views: dict[str, MatrixListWidget] = {}
        layer_view = MatrixListWidget(row)
        layer_view.set_grid_inspection_visual_mode(True)
        self.grid_inspection_matrix_views["unified"] = layer_view
        self.grid_inspection_matrix_view = layer_view
        self.grid_inspection_legend.set_scale_info(self.grid_inspection_matrix_view.color_scale_info())
        row_layout.addWidget(layer_view, stretch=1)

        overview = QWidget(row)
        overview_layout = QVBoxLayout(overview)
        overview_layout.setContentsMargins(0, 0, 0, 0)
        overview_layout.setSpacing(6)
        self.grid_inspection_matrix_minimap = MatrixMiniMapWidget(overview)
        self.grid_inspection_matrix_minimap.setMinimumHeight(150)
        self.grid_inspection_matrix_minimap.setMaximumHeight(220)
        overview_layout.addWidget(self.grid_inspection_matrix_minimap)

        self.grid_inspection_errors_group = QGroupBox(self._t("grid_errors.group"), overview)
        # The checkbox in the title collapses the block down to that title.
        self.grid_inspection_errors_group.setCheckable(True)
        self.grid_inspection_errors_group.setChecked(True)
        group_layout = QVBoxLayout(self.grid_inspection_errors_group)
        group_layout.setContentsMargins(8, 8, 8, 8)
        group_layout.setSpacing(0)
        self.grid_inspection_errors_body = QWidget(self.grid_inspection_errors_group)
        errors_layout = QVBoxLayout(self.grid_inspection_errors_body)
        errors_layout.setContentsMargins(0, 0, 0, 0)
        errors_layout.setSpacing(6)
        group_layout.addWidget(self.grid_inspection_errors_body)
        self.grid_inspection_error_filter = QComboBox(self.grid_inspection_errors_body)
        self._populate_grid_inspection_error_filter("all")
        self.grid_inspection_hide_dirt_errors_check = QCheckBox(
            self._t("dirt.hide_errors_in_dirt"), self.grid_inspection_errors_body
        )
        self.grid_inspection_hide_dirt_errors_check.setToolTip(self._t("dirt.hide_errors_in_dirt_hint"))
        self.grid_inspection_hide_dirt_errors_check.setChecked(False)
        self.grid_inspection_error_counter = QLabel("0 / 0", self.grid_inspection_errors_body)
        self.grid_inspection_error_counter.setWordWrap(True)
        self.grid_inspection_error_list = QListWidget(self.grid_inspection_errors_body)
        # Several objects can be selected (Ctrl / Shift): «Not an error → normal» takes them all.
        self.grid_inspection_error_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.grid_inspection_error_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.grid_inspection_error_list.setAlternatingRowColors(True)
        self.grid_inspection_error_list.setUniformItemSizes(False)
        self.grid_inspection_error_list.setWordWrap(True)
        self.grid_inspection_error_list.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.grid_inspection_error_list.setSpacing(1)
        self.grid_inspection_error_list.setMinimumHeight(180)
        # Second view of the same errors: grouped by the dirty zones they lie in.
        self.grid_inspection_error_view_combo = QComboBox(self.grid_inspection_errors_body)
        self._populate_grid_inspection_error_view("list")
        from ..ui.dirt_error_tree_view import DirtErrorTreeWidget

        self.grid_inspection_error_tree = DirtErrorTreeWidget(self._t, self.grid_inspection_errors_body)
        self.grid_inspection_error_tree.setMinimumHeight(180)
        self.grid_inspection_error_tree.setVisible(False)
        filter_row = QHBoxLayout()
        filter_row.setContentsMargins(0, 0, 0, 0)
        filter_row.setSpacing(6)
        filter_row.addWidget(self.grid_inspection_error_view_combo)
        filter_row.addWidget(self.grid_inspection_error_filter, stretch=1)
        errors_layout.addLayout(filter_row)
        errors_layout.addWidget(self.grid_inspection_hide_dirt_errors_check)
        errors_layout.addWidget(self.grid_inspection_error_counter)
        errors_layout.addWidget(self.grid_inspection_error_list, stretch=1)
        errors_layout.addWidget(self.grid_inspection_error_tree, stretch=1)
        overview_layout.addWidget(self.grid_inspection_errors_group, stretch=1)
        self._grid_overview_layout = overview_layout
        overview_layout.addStretch(0)

        overview.setMinimumWidth(240)
        overview.setMaximumWidth(320)
        overview.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        row_layout.addWidget(overview)
        grid_matrix_layout.addWidget(row, stretch=1)

        (
            grid_percentiles_page,
            self.grid_inspection_histogram_cards,
            self.grid_inspection_repeated_bad_column,
            self.grid_inspection_repeated_good_column,
            self.grid_inspection_percentile_full_matrix_check,
            self.grid_inspection_correlation_limit_spin,
        ) = self._build_histograms_panel(
            self.grid_inspection_content_tabs,
            (GRID_INSPECTION_DAMAGE_METRIC_KEY,),
            None,
        )
        self.grid_inspection_content_tabs.addTab(grid_matrix_page, self._t("tab.matrix"))
        # Dirty regions: found from the masks and confidence maps alone, with the cell check or on demand.
        self.dirt_controls = DirtTab(self._t, self.grid_inspection_content_tabs)
        self.grid_inspection_content_tabs.addTab(self.dirt_controls, self._t("dirt.tab"))
        self.dirt_controls.titleChanged.connect(
            lambda text: self.grid_inspection_content_tabs.setTabText(
                self.grid_inspection_content_tabs.indexOf(self.dirt_controls), text
            )
        )
        self.grid_inspection_content_tabs.addTab(grid_percentiles_page, self._t("tab.percentiles"))
        self.grid_percentiles_page = grid_percentiles_page
        root_layout.addWidget(self.grid_inspection_content_tabs, stretch=1)

        for layer_view in self.grid_inspection_matrix_views.values():
            layer_view.colorScaleChanged.connect(
                lambda info, view=layer_view: self.grid_inspection_legend.set_scale_info(info)
                if self.grid_inspection_matrix_view is view
                else None
            )
            layer_view.overviewChanged.connect(
                lambda image, visible_rect, selected_position, selected_blink_on, processing_positions, reference_position, view=layer_view: (
                    self.grid_inspection_matrix_minimap.set_overview(
                        image,
                        visible_rect,
                        selected_position,
                        selected_blink_on,
                        processing_positions,
                        reference_position,
                    )
                    if self.grid_inspection_matrix_view is view
                    else None
                )
            )
        return host

    def set_grid_errors_expanded(self, expanded: bool) -> None:
        """Show the defect list, or leave only the block title at the top of the column."""

        expanded = bool(expanded)
        blocker = QSignalBlocker(self.grid_inspection_errors_group)
        self.grid_inspection_errors_group.setChecked(expanded)
        del blocker
        self.grid_inspection_errors_body.setVisible(expanded)
        layout = self._grid_overview_layout
        index = layout.indexOf(self.grid_inspection_errors_group)
        layout.setStretch(index, 1 if expanded else 0)
        layout.setStretch(index + 1, 0 if expanded else 1)

    def _activate_grid_inspection_layer_tab(self, index: int) -> None:
        keys = ("confidence", "binary")
        layer_key = keys[max(0, min(int(index), len(keys) - 1))]
        self.grid_inspection_matrix_view = self.grid_inspection_matrix_views[layer_key]
        self.grid_inspection_legend.set_scale_info(self.grid_inspection_matrix_view.color_scale_info())
        self._presenter._on_grid_inspection_layer_changed(layer_key)

    def _set_app_mode(self, mode: str) -> None:
        normalized = str(mode or "validation").strip().lower()
        is_grid_inspection = normalized == "grid_inspection"
        if is_grid_inspection:
            self.main_mode_stack.setCurrentIndex(1)
            self.left_mode_stack.setCurrentIndex(0)
        else:
            self.main_mode_stack.setCurrentIndex(0)
            self.left_mode_stack.setCurrentIndex(0)
        if hasattr(self, "_analysis_task_group"):
            self._analysis_task_group.setVisible(not is_grid_inspection)

    def _setup_menu_bar(self) -> None:
        self._menu_bar.clear()
        project_menu = self._menu_bar.addMenu(self._t("menu.project"))
        for label_key, shortcut, slot in (
            ("menu.project.home", "", self.show_home_page),
            ("menu.project.open", "Ctrl+O", lambda: self._project_call("open_dialog")),
            ("menu.project.save", "Ctrl+S", lambda: self._project_call("save_current")),
            ("menu.project.save_as", "Ctrl+Shift+S", lambda: self._project_call("save_as")),
            ("menu.project.folder", "", lambda: self._project_call("open_projects_folder")),
        ):
            action = QAction(self._t(label_key), project_menu)
            if shortcut:
                action.setShortcut(QKeySequence(shortcut))
            action.triggered.connect(lambda _checked=False, slot=slot: slot())
            project_menu.addAction(action)
        view_menu = self._menu_bar.addMenu(self._t("menu.view"))
        self._open_matrix_window_action = QAction(self._t("matrix_window.open"), view_menu)
        self._open_matrix_window_action.triggered.connect(
            lambda _checked=False: self._presenter._open_detached_matrix_window()
        )
        view_menu.addAction(self._open_matrix_window_action)
        view_menu.addSeparator()
        attention_menu = view_menu.addMenu(self._t("menu.attention_compute"))
        self._attention_compute_action_group = QActionGroup(attention_menu)
        self._attention_compute_action_group.setExclusive(True)
        current_attention_mode = self._settings_service.load_attention_compute_mode()
        for mode_key, label_key in (
            ("lightweight", "menu.attention_compute.lightweight"),
            ("standard", "menu.attention_compute.standard"),
        ):
            action = attention_menu.addAction(self._t(label_key))
            action.setCheckable(True)
            action.setData(mode_key)
            action.setChecked(mode_key == current_attention_mode)
            self._attention_compute_action_group.addAction(action)
        self._attention_compute_action_group.triggered.connect(self._on_attention_compute_mode_triggered)
        settings_menu = self._menu_bar.addMenu(self._t("menu.settings"))
        file_naming_action = QAction(self._t("menu.settings.file_naming"), settings_menu)
        file_naming_action.triggered.connect(self._show_file_naming_dialog)
        settings_menu.addAction(file_naming_action)
        settings_menu.addSeparator()
        data_folder_action = QAction(self._t("menu.settings.data_folder"), settings_menu)
        data_folder_action.triggered.connect(self._choose_data_folder)
        settings_menu.addAction(data_folder_action)
        open_data_action = QAction(self._t("menu.settings.open_data_folder"), settings_menu)
        open_data_action.triggered.connect(self._open_data_folder)
        settings_menu.addAction(open_data_action)
        live_hints_action = QAction(self._t("menu.settings.live_hints"), settings_menu)
        live_hints_action.setCheckable(True)
        live_hints_action.setChecked(self._settings_service.load_flag("ui/live_hints", True))
        live_hints_action.toggled.connect(self._on_live_hints_toggled)
        settings_menu.addAction(live_hints_action)
        settings_menu.addSeparator()
        save_profile_action = QAction(self._t("menu.settings.save_profile"), settings_menu)
        save_profile_action.triggered.connect(lambda _checked=False: self._presenter.save_profile_dialog())
        settings_menu.addAction(save_profile_action)
        self._profiles_menu = settings_menu.addMenu(self._t("menu.settings.profiles"))
        self._profiles_menu.aboutToShow.connect(self._fill_profiles_menu)
        diagnostics_menu = self._menu_bar.addMenu("Diagnostics" if self._i18n.language == "en" else "Диагностика")
        profiling_action = QAction(
            "Validation profiling…" if self._i18n.language == "en" else "Профилирование Validation…",
            diagnostics_menu,
        )
        profiling_action.triggered.connect(self._show_profiling_dialog)
        diagnostics_menu.addAction(profiling_action)
        save_diag_action = QAction(
            "Save diagnostics…" if self._i18n.language == "en" else "Сохранить диагностику…",
            diagnostics_menu,
        )
        save_diag_action.triggered.connect(self._save_diagnostics_bundle)
        diagnostics_menu.addAction(save_diag_action)
        self._setup_help_menu()
        self._menu_bar.setCornerWidget(self._top_corner_widget, Qt.Corner.TopRightCorner)
        self._sync_update_button()

    # Projects and the home page ----------------------------------------------------------------

    def _project_controller(self):
        presenter = getattr(self, "_presenter", None)
        return getattr(presenter, "_project_controller", None) if presenter is not None else None

    def _project_call(self, name: str):
        controller = self._project_controller()
        if controller is None:
            return None
        result = getattr(controller, name)()
        if name == "open_dialog" and result:
            self.show_workspace()
        return result

    def _connect_projects(self) -> None:
        controller = self._project_controller()
        home = self.home_page
        home.otherProjectRequested.connect(lambda: self._project_call("open_dialog"))
        home.projectsFolderRequested.connect(lambda: self._project_call("open_projects_folder"))
        if controller is None:
            return
        controller.statusChanged.connect(self.project_status_label.setText)
        # Tests and scripts that drive the workspace start without the home page.
        if os.environ.get("KARAKAL_HOME_PAGE", "1") != "0":
            self.show_home_page()
        else:
            self.show_workspace()

    def show_home_page(self) -> None:
        presenter = getattr(self, "_presenter", None)
        batch = getattr(presenter, "_batch_controller", None) if presenter is not None else None
        if batch is not None:
            # The matrix may have saved a project meanwhile; the frames per row may have changed.
            batch._show()
        self.root_stack.setCurrentWidget(self.home_page)

    def show_workspace(self) -> None:
        self.root_stack.setCurrentWidget(self.workspace)

    # Defect filter panel ---------------------------------------------------------------------------

    def _build_filter_sections(self) -> None:
        """The settings of each filter, to show under it: debris size, the sparse cell area, the
        ones/zeros conflict thresholds, the cover of «only one network found»."""

        from ..ui.filter_settings import FilterSettingsSection, SpinSlider

        sections: dict[str, FilterSettingsSection] = {}
        debris = FilterSettingsSection(self)
        self._grid_debris_min_area_row = self._build_setting_row(self._t("grid_filter.debris_min_area"), self.grid_debris_min_area_control)
        debris.add_widget(self._grid_debris_min_area_row)
        sections["small_artifact"] = debris
        sparse = FilterSettingsSection(self)
        self._grid_sparse_reach_row = self._build_setting_row(self._t("grid_filter.sparse_area"), self.grid_sparse_reach_box)
        sparse.add_widget(self._grid_sparse_reach_row)
        sections["sparse_cell"] = sparse
        conflict = FilterSettingsSection(self)
        area_pair = SpinSlider(self.grid_conflict_min_area_spin, log=True, parent=conflict)
        share_pair = SpinSlider(self.grid_conflict_min_share_spin, parent=conflict)
        self._grid_conflict_min_area_row = self._build_setting_row(self._t("grid_filter.conflict_min_area"), area_pair)
        self._grid_conflict_min_share_row = self._build_setting_row(self._t("grid_filter.conflict_min_share"), share_pair)
        conflict.add_widget(self._grid_conflict_min_area_row)
        conflict.add_widget(self._grid_conflict_min_share_row)
        sections["class_conflict"] = conflict
        agreement = FilterSettingsSection(self)
        cover_pair = SpinSlider(self.grid_agreement_cover_spin, parent=agreement)
        self._grid_agreement_cover_row = self._build_setting_row(self._t("grid_filter.agreement_cover"), cover_pair)
        agreement.add_widget(self._grid_agreement_cover_row)
        sections["network_only"] = agreement
        self._grid_filter_sections = sections
        self._build_live_hints(area_pair, share_pair, cover_pair)

    def _build_live_hints(self, area_pair, share_pair, cover_pair) -> None:
        """Animated hints of the settings (ui.live_hints): on hovering a setting's title or dragging
        its slider; the titles carry «ⓘ»."""

        from ..ui.live_hints import LiveHint

        self._live_hints_on = self._settings_service.load_flag("ui/live_hints", True)
        enabled = lambda: bool(getattr(self, "_live_hints_on", True))  # noqa: E731
        sparse_title = getattr(self._grid_sparse_reach_row, "_title_label", None)
        specs = (
            (
                "debris",
                lambda: {"min_area": self.grid_debris_min_area_control.value()},
                (self._grid_debris_min_area_row, getattr(self.grid_debris_min_area_control, "_slider", None)),
            ),
            (
                "sparse",
                lambda: {
                    "reach_x": 4.0 if self.grid_sparse_reach_auto_check.isChecked() else self.grid_sparse_reach_x_spin.value(),
                    "reach_y": 4.0 if self.grid_sparse_reach_auto_check.isChecked() else self.grid_sparse_reach_y_spin.value(),
                    "free_sides": self.grid_sparse_free_spin.value(),
                },
                (sparse_title, *getattr(self, "_grid_sparse_sliders", []), self.grid_sparse_free_choice),
            ),
            (
                "conflict",
                lambda: {"min_area": self.grid_conflict_min_area_spin.value(), "min_share": self.grid_conflict_min_share_spin.value()},
                (getattr(self._grid_conflict_min_area_row, "_title_label", None), area_pair.slider,
                 getattr(self._grid_conflict_min_share_row, "_title_label", None), share_pair.slider),
            ),
            (
                "agreement",
                lambda: {"cover": self.grid_agreement_cover_spin.value()},
                (getattr(self._grid_agreement_cover_row, "_title_label", None), cover_pair.slider),
            ),
        )
        self._live_hints = []
        for key, values, widgets in specs:
            widgets = [widget for widget in widgets if widget is not None]
            # The debris row: its title, not the whole row (the number box opens no hint).
            widgets = [getattr(widget, "_title_label", widget) for widget in widgets]
            self._live_hints.append(
                LiveHint(key, values, widgets, enabled=enabled, translate=self._t, parent=self._grid_inspection_tuning_group if hasattr(self, "_grid_inspection_tuning_group") else self)
            )
        for row in (self._grid_debris_min_area_row, self._grid_sparse_reach_row, self._grid_conflict_min_area_row,
                    self._grid_conflict_min_share_row, self._grid_agreement_cover_row):
            row._live_hint = True  # type: ignore[attr-defined]
            label = getattr(row, "_title_label", None)
            if label is not None:
                label.setText(label.text() + "  ⓘ")
                label.setCursor(Qt.CursorShape.WhatsThisCursor)

    def _on_live_hints_toggled(self, checked: bool) -> None:
        self._live_hints_on = bool(checked)
        self._settings_service.save_flag("ui/live_hints", bool(checked))
        self._settings_service.sync()
        if not checked:
            for hint in getattr(self, "_live_hints", ()):
                hint.popup.hide()

    def _sync_filter_sections(self) -> None:
        """A filter's settings show when the switch is on and the filter is on and can be used."""

        shown = bool(getattr(self, "grid_filter_settings_check", None) is not None and self.grid_filter_settings_check.isChecked())
        for error_type, section in (getattr(self, "_grid_filter_sections", {}) or {}).items():
            checkbox = self.grid_error_type_checks.get(error_type)
            usable = checkbox is None or (
                checkbox.isChecked() and not checkbox.testAttribute(Qt.WidgetAttribute.WA_ForceDisabled)
            )
            section.setVisible(shown and usable)

    def _on_filter_settings_toggled(self, checked: bool) -> None:
        self._settings_service.save_flag("ui/filter_settings_shown", bool(checked))
        self._settings_service.sync()
        self._sync_filter_sections()

    def _on_reference_toggled(self, checked: bool) -> None:
        self._grid_reference_toggle.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)
        self._grid_reference_frame_row.setVisible(bool(checked))

    def _choose_data_folder(self) -> None:
        """Karakal's own folder: projects, profiles and exports (core.data_folder)."""

        from ..core.data_folder import EXPORTS, PROFILES, PROJECTS, data_root, set_data_root

        from PyQt6.QtWidgets import QFileDialog

        chosen = QFileDialog.getExistingDirectory(self, self._t("data_folder.choose"), str(data_root()))
        if not chosen:
            return
        set_data_root(chosen)
        self._settings_service.save_data_folder(chosen)
        self._settings_service.sync()
        projects = getattr(self._presenter, "_project_controller", None)
        if projects is not None:
            projects.data_folder_changed()
        QMessageBox.information(
            self,
            self._t("menu.settings.data_folder"),
            self._t("data_folder.chosen", path=str(data_root()), projects=PROJECTS, profiles=PROFILES, exports=EXPORTS),
        )

    def _fill_profiles_menu(self) -> None:
        from ..core.data_folder import profiles_dir
        from ..core.profiles import list_profiles

        menu = self._profiles_menu
        menu.clear()
        profiles = list_profiles()
        for path in profiles:
            action = menu.addAction(path.stem)
            action.triggered.connect(lambda _checked=False, path=path: self._presenter.load_profile(path))
        if not profiles:
            empty = menu.addAction(self._t("profiles.none"))
            empty.setEnabled(False)
        menu.addSeparator()
        folder = menu.addAction(self._t("profiles.open_folder"))
        folder.triggered.connect(lambda _checked=False: QDesktopServices.openUrl(QUrl.fromLocalFile(str(profiles_dir()))))

    def _open_data_folder(self) -> None:
        from ..core.data_folder import data_root

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(data_root())))

    def _show_file_naming_dialog(self) -> None:
        from ..ui.file_naming_dialog import FileNamingDialog

        dialog = FileNamingDialog(self._t, self._settings_service.load_frame_naming(), parent=self)
        if dialog.exec() != FileNamingDialog.DialogCode.Accepted:
            return
        self._settings_service.save_frame_naming(dialog.naming())
        self._settings_service.sync()
        # The readiness table counts frames by these suffixes.
        self._presenter._sync_action_buttons()

    def _on_attention_compute_mode_triggered(self, action) -> None:
        mode = str(action.data() or "lightweight")
        self._settings_service.save_attention_compute_mode(mode)
        self._settings_service.sync()
        if mode == "standard":
            QMessageBox.information(
                self,
                self._t("dialog.info_title") if hasattr(self, "_t") else "Info",
                self._t("menu.attention_compute.recompute_hint"),
            )

    @property
    def performance_config(self) -> PerformanceConfig:
        return self._performance_config

    def _show_profiling_dialog(self) -> None:
        self.profiling_dialog.show()
        self.profiling_dialog.raise_()
        self.profiling_dialog.activateWindow()

    def _save_diagnostics_bundle(self) -> None:
        from PyQt6.QtWidgets import QFileDialog

        from ..core.diagnostics import pack_diagnostics_zip

        try:
            default_name = f"karakal_diagnostics_{__version__}.zip"
            target, _filter = QFileDialog.getSaveFileName(
                self,
                "Save diagnostics" if self._i18n.language == "en" else "Сохранить диагностику",
                default_name,
                "ZIP (*.zip)",
            )
            if not target:
                return
            packed = pack_diagnostics_zip(Path(target), version=str(__version__), launch_args=list(sys.argv))
            QMessageBox.information(
                self,
                self._t("dialog.info_title") if hasattr(self, "_t") else "Info",
                str(packed),
            )
        except Exception as error:
            QMessageBox.critical(self, self._t("dialog.warning_title"), str(error))

    def _on_performance_config_changed(self, config: object) -> None:
        if not isinstance(config, PerformanceConfig):
            return
        self._performance_config = config
        self._settings_service.save_performance_config(config)
        self._settings_service.sync()

    def _setup_help_menu(self) -> None:
        """Help: update channel, what's new, any version, check now, about."""

        config = load_karakal_update_client_config()
        selected_channel = load_karakal_update_channel(config)
        help_menu = self._menu_bar.addMenu(self._t("menu.help"))
        self._help_menu = help_menu
        self._update_channel_menu = help_menu.addMenu(self._t("update.channel_menu"))
        self._update_channel_action_group = QActionGroup(self._update_channel_menu)
        self._update_channel_action_group.setExclusive(True)
        channel_labels = {
            "stable": self._t("update.channel.stable"),
            "beta": self._t("update.channel.beta"),
        }
        for channel in config.available_channels:
            normalized_channel = str(channel or "").strip().lower()
            label = channel_labels.get(normalized_channel, normalized_channel or "stable")
            if normalized_channel == "stable":
                label = f"{label} — {self._t('update.channel.stable_hint')}"
            action = self._update_channel_menu.addAction(label)
            action.setCheckable(True)
            action.setData(normalized_channel)
            action.setChecked(normalized_channel == selected_channel)
            self._update_channel_action_group.addAction(action)
        self._update_channel_action_group.triggered.connect(self._on_update_channel_triggered)
        self._whats_new_action = help_menu.addAction(self._t("update.whats_new"))
        self._whats_new_action.triggered.connect(self._show_whats_new)
        self._choose_version_action = help_menu.addAction(self._t("update.choose_version"))
        self._choose_version_action.triggered.connect(self._on_choose_version)
        self._check_updates_action = help_menu.addAction(self._t("update.check"))
        self._check_updates_action.triggered.connect(self._on_manual_update_check)
        help_menu.addSeparator()
        self._about_action = help_menu.addAction(self._t("menu.help.about"))
        self._about_action.triggered.connect(self._show_about)

    def _on_update_button_clicked(self, _checked: bool = False) -> None:
        if self._update_manager is not None:
            self._update_manager.on_button_clicked()

    def _sync_update_button(self) -> None:
        """Grey «Update»; blue «Update to X» when a newer version waits; percent while copying."""

        button = getattr(self, "update_tool_button", None)
        manager = self._update_manager
        if button is None:
            return
        state = manager.state if manager is not None else ""
        button.setText(manager.button_text() if manager is not None else self._t("update.button"))
        button.setToolTip(manager.button_tooltip() if manager is not None else "")
        button.setEnabled(state != STATE_DOWNLOADING)
        if state in {STATE_AVAILABLE, STATE_DOWNLOADING}:
            button.setStyleSheet(
                "QToolButton#updateToolButton { background-color: #0e639c; color: #ffffff; "
                "border: 1px solid #1177bb; border-radius: 4px; padding: 2px 10px; font-weight: 600; }"
                "QToolButton#updateToolButton:hover { background-color: #1177bb; }"
                "QToolButton#updateToolButton:disabled { background-color: #0b4f7d; color: #d7e6f3; }"
            )
        else:
            button.setStyleSheet("")
        # The menu bar sizes its corner widget once: give the longer «Update to X» its room.
        corner = getattr(self, "_top_corner_widget", None)
        menu_bar = getattr(self, "_menu_bar", None)
        if corner is not None and menu_bar is not None and menu_bar.cornerWidget(Qt.Corner.TopRightCorner) is corner:
            corner.adjustSize()
            menu_bar.setCornerWidget(corner, Qt.Corner.TopRightCorner)
            corner.show()

    def _close_for_update(self) -> None:
        """The installer replaces the program: close the standalone window, or this widget in Kraken."""

        top = self.window()
        (top if isinstance(top, KarakalMainWindow) else self).close()

    def _on_manual_update_check(self, _checked: bool = False) -> None:
        if self._update_manager is not None:
            self._update_manager.check(manual=True)

    def _on_choose_version(self, _checked: bool = False) -> None:
        if self._update_manager is not None:
            self._update_manager.choose_version()

    def _show_about(self, _checked: bool = False) -> None:
        root = load_karakal_update_root() or self._t("update.about.no_folder")
        last_check = load_karakal_last_update_check() or self._t("update.about.never")
        channel = load_karakal_update_channel()
        QMessageBox.about(
            self,
            self._t("menu.help.about"),
            self._t(
                "update.about.text",
                version=display_version() or __version__,
                channel=self._t(f"update.channel.{channel}") if channel in {"stable", "beta"} else channel,
                folder=root,
                last_check=last_check,
            ),
        )

    def _show_whats_new(self, _checked: bool = False) -> None:
        """History of changes bundled with this build (CHANGELOG.md)."""

        from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QTextBrowser, QVBoxLayout

        try:
            text = karakal_changelog_path().read_text(encoding="utf-8")
        except OSError:
            text = self._t("update.whats_new.missing")
        dialog = QDialog(self)
        dialog.setWindowTitle(self._t("update.whats_new.title", version=display_version()))
        dialog.resize(720, 560)
        layout = QVBoxLayout(dialog)
        browser = QTextBrowser(dialog)
        browser.setOpenExternalLinks(True)
        browser.setMarkdown(text)
        layout.addWidget(browser)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, dialog)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    def _on_update_channel_triggered(self, action) -> None:
        channel = str(action.data() or "").strip().lower()
        if channel:
            save_karakal_update_channel(channel)
            # Another channel may have another newest version: the button follows at once.
            if self._update_manager is not None:
                self._update_manager.check(manual=False)

    def _populate_app_mode_combo(self, selected_mode: str | None) -> None:
        current = str(selected_mode or "validation")
        self.app_mode_combo.blockSignals(True)
        self.app_mode_combo.clear()
        for mode, label_key in APP_MODES:
            self.app_mode_combo.addItem(self._t(label_key), mode)
        index = self.app_mode_combo.findData(current)
        self.app_mode_combo.setCurrentIndex(index if index >= 0 else 0)
        self.app_mode_combo.blockSignals(False)

    def _populate_layout_mode_combo(self, selected_mode: str | None) -> None:
        current = str(selected_mode or DEFAULT_MATRIX_LAYOUT_MODE)
        self.layout_mode_combo.blockSignals(True)
        self.layout_mode_combo.clear()
        self.layout_mode_combo.addItem(self._t("matrix.layout.indexed"), "indexed_grid")
        index = self.layout_mode_combo.findData(current)
        self.layout_mode_combo.setCurrentIndex(index if index >= 0 else 0)
        self.layout_mode_combo.blockSignals(False)

    def _populate_matrix_score_view_combo(self, selected_mode: str | None) -> None:
        current = str(selected_mode or DEFAULT_MATRIX_SCORE_VIEW_MODE)
        self.matrix_score_view_combo.blockSignals(True)
        self.matrix_score_view_combo.clear()
        for label_key, key in MATRIX_SCORE_VIEW_OPTIONS:
            self.matrix_score_view_combo.addItem(self._t(label_key), key)
        index = self.matrix_score_view_combo.findData(current)
        self.matrix_score_view_combo.setCurrentIndex(index if index >= 0 else 0)
        self.matrix_score_view_combo.blockSignals(False)

    def _populate_gradient_combo(self, selected_name: str | None) -> None:
        current = str(selected_name or DEFAULT_GRADIENT_NAME)
        self.matrix_gradient_combo.blockSignals(True)
        self.matrix_gradient_combo.clear()
        for name, label_key in GRADIENT_LABELS.items():
            self.matrix_gradient_combo.addItem(self._t(label_key), name)
        index = self.matrix_gradient_combo.findData(current)
        self.matrix_gradient_combo.setCurrentIndex(index if index >= 0 else 0)
        self.matrix_gradient_combo.blockSignals(False)

    def _populate_analysis_mode_combo(self, selected_mode: str | None) -> None:
        current = str(selected_mode or DEFAULT_ANALYSIS_MODE)
        self.analysis_mode_combo.blockSignals(True)
        self.analysis_mode_combo.clear()
        for label_key, key in ANALYSIS_MODE_OPTIONS:
            self.analysis_mode_combo.addItem(self._t(label_key), key)
        index = self.analysis_mode_combo.findData(current)
        self.analysis_mode_combo.setCurrentIndex(index if index >= 0 else 0)
        self.analysis_mode_combo.blockSignals(False)

    def _populate_comparison_target_combo(self, selected_target: str | None) -> None:
        current = str(selected_target or DEFAULT_COMPARISON_TARGET)
        self.comparison_target_combo.blockSignals(True)
        self.comparison_target_combo.clear()
        for label_key, key in COMPARISON_TARGET_OPTIONS:
            self.comparison_target_combo.addItem(self._t(label_key), key)
        index = self.comparison_target_combo.findData(current)
        self.comparison_target_combo.setCurrentIndex(index if index >= 0 else 0)
        self.comparison_target_combo.blockSignals(False)

    def _populate_geometry_mode_combo(self, selected_mode: str | None) -> None:
        current = str(selected_mode or DEFAULT_GEOMETRY_MODE)
        self.geometry_mode_combo.blockSignals(True)
        self.geometry_mode_combo.clear()
        labels = {
            "mask": self._t("geometry.mask"),
            "point": self._t("geometry.point"),
        }
        for label, key in GEOMETRY_MODE_OPTIONS:
            if str(key) == "auto":
                continue
            self.geometry_mode_combo.addItem(labels.get(str(key), str(label)), key)
        index = self.geometry_mode_combo.findData(current)
        self.geometry_mode_combo.setCurrentIndex(index if index >= 0 else 0)
        self.geometry_mode_combo.blockSignals(False)

    def _populate_polygon_confidence_summary_combo(self, selected_value: str | None) -> None:
        current = str(selected_value or DEFAULT_POLYGON_CONFIDENCE_SUMMARY)
        self.polygon_confidence_summary_combo.blockSignals(True)
        self.polygon_confidence_summary_combo.clear()
        for label_key, key in POLYGON_CONFIDENCE_SUMMARY_OPTIONS:
            self.polygon_confidence_summary_combo.addItem(self._t(label_key), key)
        index = self.polygon_confidence_summary_combo.findData(current)
        self.polygon_confidence_summary_combo.setCurrentIndex(index if index >= 0 else 0)
        self.polygon_confidence_summary_combo.blockSignals(False)

    def _populate_grid_inspection_error_filter(self, selected_error_type: str | None = None) -> None:
        combo = getattr(self, "grid_inspection_error_filter", None)
        if combo is None:
            return
        # Conductor zones are not list defects: keep the type out of this filter only.
        # Settings checkboxes and the frame window still offer «conductor_zone».
        list_filter_types = tuple(
            (label_key, error_type)
            for label_key, error_type in GRID_INSPECTION_ERROR_TYPE_OPTIONS
            if str(error_type) != "conductor_zone"
        )
        current = str(selected_error_type or combo.currentData() or "all")
        allowed = {"all"} | {str(error_type) for _label_key, error_type in list_filter_types}
        if current not in allowed:
            # Installed builds may still hold a removed key (e.g. conductor_zone): fall back to All.
            current = "all"
        blocker = QSignalBlocker(combo)
        combo.clear()
        combo.addItem(self._t("grid_error.all"), "all")
        for label_key, error_type in list_filter_types:
            combo.addItem(grid_inspection_error_type_icon(error_type), self._t(label_key), error_type)
        index = combo.findData(current)
        combo.setCurrentIndex(index if index >= 0 else 0)
        del blocker

    def _populate_grid_inspection_error_view(self, selected: str | None = None) -> None:
        combo = getattr(self, "grid_inspection_error_view_combo", None)
        if combo is None:
            return
        current = str(selected or combo.currentData() or "list")
        blocker = QSignalBlocker(combo)
        combo.clear()
        combo.addItem(self._t("grid_errors.view.by_type"), "list")
        combo.addItem(self._t("grid_errors.view.by_dirt"), "dirt_tree")
        combo.setToolTip(self._t("grid_errors.view.hint"))
        index = combo.findData(current)
        combo.setCurrentIndex(index if index >= 0 else 0)
        del blocker

    def _populate_polygon_compare_profile_combo(self, selected_value: str | None) -> None:
        current = str(selected_value or DEFAULT_POLYGON_COMPARE_PROFILE)
        self.polygon_compare_profile_combo.blockSignals(True)
        self.polygon_compare_profile_combo.clear()
        for label_key, key in POLYGON_COMPARE_PROFILE_OPTIONS:
            self.polygon_compare_profile_combo.addItem(self._t(label_key), key)
        index = self.polygon_compare_profile_combo.findData(current)
        if index < 0:
            index = self.polygon_compare_profile_combo.findData(DEFAULT_POLYGON_COMPARE_PROFILE)
        self.polygon_compare_profile_combo.setCurrentIndex(index if index >= 0 else 0)
        self.polygon_compare_profile_combo.blockSignals(False)

    def _populate_confidence_uncertainty_profile_combo(self, selected_value: str | None) -> None:
        current = str(selected_value or DEFAULT_CONFIDENCE_UNCERTAINTY_PROFILE)
        self.confidence_uncertainty_profile_combo.blockSignals(True)
        self.confidence_uncertainty_profile_combo.clear()
        for label_key, key in CONFIDENCE_UNCERTAINTY_PROFILE_OPTIONS:
            self.confidence_uncertainty_profile_combo.addItem(self._t(label_key), key)
        index = self.confidence_uncertainty_profile_combo.findData(current)
        self.confidence_uncertainty_profile_combo.setCurrentIndex(index if index >= 0 else 0)
        self.confidence_uncertainty_profile_combo.blockSignals(False)

    def _populate_single_result_sensitivity_combo(self, selected_value: str | None) -> None:
        current = str(selected_value or DEFAULT_SINGLE_RESULT_SENSITIVITY)
        self.single_result_sensitivity_combo.blockSignals(True)
        self.single_result_sensitivity_combo.clear()
        for label_key, key in SINGLE_RESULT_SENSITIVITY_OPTIONS:
            self.single_result_sensitivity_combo.addItem(self._t(label_key), key)
        index = self.single_result_sensitivity_combo.findData(current)
        self.single_result_sensitivity_combo.setCurrentIndex(index if index >= 0 else 1)
        self.single_result_sensitivity_combo.blockSignals(False)

    def _metric_scope_label(self, spec, *, output_only: bool = False) -> str:
        base_name = str(getattr(spec, "display_name", "") or getattr(getattr(spec, "mask_folder", None), "name", "") or getattr(spec, "model_id", ""))
        confidence_folder = getattr(spec, "prob_folder", None)
        confidence_name = str(getattr(confidence_folder, "name", "") or "")
        if output_only:
            if confidence_name and confidence_name != base_name:
                return f"{confidence_name} ({base_name})"
            return confidence_name or base_name
        if confidence_name and confidence_name != base_name:
            return f"{base_name} ({confidence_name})"
        return base_name

    def _populate_metric_scope_combo(self, build_result: BuildResult | None, selected_scope: str | None, *, output_only: bool = False) -> None:
        current = str(selected_scope or "")
        self.metric_scope_combo.blockSignals(True)
        self.metric_scope_combo.clear()
        if build_result is not None:
            for spec in build_result.model_specs:
                self.metric_scope_combo.addItem(self._metric_scope_label(spec, output_only=output_only), str(spec.model_id))
        if build_result is None and self.metric_scope_combo.count() <= 0 and current:
            self.metric_scope_combo.addItem(current, current)
        index = self.metric_scope_combo.findData(current)
        if index < 0 and build_result is not None:
            fallback = default_confidence_model_id(build_result, output_only=output_only)
            index = self.metric_scope_combo.findData(fallback)
        self.metric_scope_combo.setCurrentIndex(index if index >= 0 else 0)
        self.metric_scope_combo.setToolTip(self._t('analysis.confidence_model'))
        self.metric_scope_combo.blockSignals(False)

    def _metric_text_for_key(self, metric_key: str, build_result: BuildResult | None = None) -> str:
        metric_key_text = str(metric_key)
        if metric_key_text == GRID_INSPECTION_DAMAGE_METRIC_KEY:
            return self._t("metric.grid_inspection_damage_score")
        for label_key, key, _group in MATRIX_METRIC_OPTIONS:
            if str(key) == metric_key_text:
                return self._t(label_key)
        translated = self._t(f"metric.{metric_key_text}")
        if translated != f"metric.{metric_key_text}":
            return translated
        pair_parts = metric_key_text.split("::")
        if len(pair_parts) == 4 and pair_parts[0] == "pair":
            model_a, model_b, operation = pair_parts[1], pair_parts[2], pair_parts[3]
            names = {
                str(spec.model_id): str(spec.display_name or spec.model_id)
                for spec in tuple(getattr(build_result, "model_specs", ()) or ())
            }
            operation_label = {"xor": "XOR", "iou": "IoU", "dice": "Dice"}.get(operation, operation)
            return f"{names.get(model_a, model_a)} -> {names.get(model_b, model_b)} [{operation_label}]"
        if '::' in metric_key_text:
            family, model_id = metric_key_text.split('::', 1)
            model_name = model_id
            if build_result is not None:
                for spec in build_result.model_specs:
                    if spec.model_id == model_id:
                        model_name = spec.display_name
                        break
            if family == 'model_confidence':
                return f"{self._t('metric.model_confidence')} [{model_name}]"
            if family == 'model_output_confidence':
                return f"{self._t('metric.model_output_confidence')} [{model_name}]"
            if family == 'model_uncertain_fraction':
                return f"{self._t('metric.model_uncertain_fraction')} [{model_name}]"
            if family == 'model_point_contrast':
                return f"{self._t('metric.model_point_contrast')} [{model_name}]"
        return metric_key_text

    @staticmethod
    def _is_overall_score_metric(metric_key: str) -> bool:
        return str(metric_key).startswith("overall_")

    def _populate_metric_combo(self, selected_metric_key: str | None) -> None:
        current = str(selected_metric_key or DEFAULT_MATRIX_METRIC_KEY)
        self.metric_combo.blockSignals(True)
        self.metric_combo.clear()
        for label_key, key, _group in MATRIX_METRIC_OPTIONS:
            self.metric_combo.addItem(self._t(label_key), key)
        index = self.metric_combo.findData(current)
        self.metric_combo.setCurrentIndex(index if index >= 0 else 0)
        self.metric_combo.blockSignals(False)

    def _populate_frame_type_filter_combo(self, selected_value: str | None) -> None:
        current = str(selected_value or 'all')
        self.frame_type_filter_combo.blockSignals(True)
        self.frame_type_filter_combo.clear()
        self.frame_type_filter_combo.addItem(self._t('frame_type.all'), 'all')
        self.frame_type_filter_combo.addItem(self._t('frame_type.polygon'), 'polygon')
        self.frame_type_filter_combo.addItem(self._t('frame_type.point'), 'point')
        index = self.frame_type_filter_combo.findData(current)
        self.frame_type_filter_combo.setCurrentIndex(index if index >= 0 else 0)
        self.frame_type_filter_combo.blockSignals(False)

    def _populate_point_extraction_mode_combo(self, selected_value: str | None) -> None:
        current = str(selected_value or DEFAULT_POINT_EXTRACTION_MODE)
        self.point_extraction_mode_combo.blockSignals(True)
        self.point_extraction_mode_combo.clear()
        self.point_extraction_mode_combo.addItem(self._t("point_extraction.component_centroids"), "component_centroids")
        self.point_extraction_mode_combo.addItem(self._t("point_extraction.local_maxima_legacy"), "local_maxima_legacy")
        index = self.point_extraction_mode_combo.findData(current)
        self.point_extraction_mode_combo.setCurrentIndex(index if index >= 0 else 0)
        self.point_extraction_mode_combo.blockSignals(False)

    def _build_matrix_settings_widget(self) -> QWidget:
        widget = QWidget(self)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)
        self._matrix_pixel_size_row = self._build_setting_row(self._t("matrix.pixel_size"), self.thumbnail_size_spin)
        self._matrix_analysis_mode_row = self._build_setting_row(self._t("analysis.mode"), self.analysis_mode_combo)
        self._matrix_comparison_target_row = self._build_setting_row(self._t("comparison_target.label"), self.comparison_target_combo)
        self._matrix_geometry_row = self._build_setting_row(self._t("analysis.object_type"), self.geometry_mode_combo)
        self._matrix_polygon_compare_profile_row = self._build_setting_row(self._t("matrix.polygon_compare_profile"), self.polygon_compare_profile_combo)
        self._matrix_confidence_delta_row = self._build_setting_row(self._t('matrix.confidence_delta'), self.confidence_uncertainty_profile_combo)
        self._matrix_single_result_sensitivity_row = self._build_setting_row(
            self._t("single_result.sensitivity.label"), self.single_result_sensitivity_combo
        )
        self._matrix_polygon_confidence_summary_row = self._build_setting_row(self._t('matrix.polygon_confidence_summary'), self.polygon_confidence_summary_combo)
        self._matrix_point_radius_row = self._build_setting_row(self._t('matrix.point_match_radius'), self.point_match_radius_spin)
        self._matrix_point_confidence_radius_row = self._build_setting_row(self._t('matrix.point_confidence_radius'), self.point_confidence_radius_spin)
        self._matrix_point_mode_row = self._build_setting_row(self._t('matrix.point_extraction_mode'), self.point_extraction_mode_combo)
        self._matrix_layout_row = None
        self._matrix_score_view_row = self._build_setting_row(self._t("matrix.score_view"), self.matrix_score_view_combo)
        self._matrix_gradient_row = self._build_setting_row(self._t("matrix.gradient"), self.matrix_gradient_combo)
        self._matrix_frame_type_filter_row = self._build_setting_row(self._t('matrix.frame_type_filter'), self.frame_type_filter_combo)
        self._matrix_total_frames_row = None
        self._matrix_frames_per_row_row = self._build_setting_row(self._t("matrix.frames_per_row"), self.frames_per_row_spin)
        self._matrix_rows_row = None
        self._matrix_columns_row = None
        grid_reference_control = QWidget(widget)
        grid_reference_layout = QVBoxLayout(grid_reference_control)
        grid_reference_layout.setContentsMargins(0, 0, 0, 0)
        grid_reference_layout.setSpacing(4)
        grid_reference_layout.addWidget(self.grid_reference_frame_label)
        grid_reference_buttons = QWidget(grid_reference_control)
        grid_reference_buttons_layout = QHBoxLayout(grid_reference_buttons)
        grid_reference_buttons_layout.setContentsMargins(0, 0, 0, 0)
        grid_reference_buttons_layout.setSpacing(6)
        grid_reference_buttons_layout.addWidget(self.grid_reference_frame_select_button)
        grid_reference_buttons_layout.addWidget(self.grid_reference_frame_folder_button)
        grid_reference_buttons_layout.addWidget(self.grid_reference_frame_clear_button)
        grid_reference_layout.addWidget(grid_reference_buttons)
        self._grid_reference_frame_row = self._build_setting_row(self._t("grid_reference.label"), grid_reference_control)
        self._analysis_task_group = QGroupBox(self._t("ui.analysis_task"), widget)
        analysis_layout = QVBoxLayout(self._analysis_task_group)
        analysis_layout.setContentsMargins(8, 8, 8, 8)
        analysis_layout.setSpacing(8)
        for row in (
            self._matrix_pixel_size_row,
            self._matrix_analysis_mode_row,
            self._matrix_comparison_target_row,
            self._matrix_geometry_row,
            self._matrix_polygon_compare_profile_row,
            self._matrix_confidence_delta_row,
            self._matrix_single_result_sensitivity_row,
            self._matrix_polygon_confidence_summary_row,
            self._matrix_point_radius_row,
            self._matrix_point_confidence_radius_row,
            self._matrix_point_mode_row,
        ):
            analysis_layout.addWidget(row)

        self._matrix_view_group = QGroupBox(self._t("ui.matrix_view"), widget)
        matrix_layout = QVBoxLayout(self._matrix_view_group)
        matrix_layout.setContentsMargins(8, 8, 8, 8)
        matrix_layout.setSpacing(8)
        for row in (
            self._matrix_score_view_row,
            self._matrix_gradient_row,
            self._matrix_frame_type_filter_row,
            self._matrix_frames_per_row_row,
        ):
            if row is not None:
                matrix_layout.addWidget(row)
        self._grid_inspection_tuning_group = QGroupBox(self._t("grid_tuning.group"), widget)
        grid_tuning_layout = QVBoxLayout(self._grid_inspection_tuning_group)
        grid_tuning_layout.setContentsMargins(8, 8, 8, 8)
        grid_tuning_layout.setSpacing(8)
        self._grid_reference_toggle = QToolButton(self._grid_inspection_tuning_group)
        self._grid_reference_toggle.setCheckable(True)
        self._grid_reference_toggle.setChecked(False)
        self._grid_reference_toggle.setAutoRaise(True)
        self._grid_reference_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._grid_reference_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self._grid_reference_toggle.setText(self._t("grid_reference.toggle"))
        self._grid_reference_toggle.toggled.connect(self._on_reference_toggled)
        grid_tuning_layout.addWidget(self._grid_reference_toggle)
        grid_tuning_layout.addWidget(self._grid_reference_frame_row)
        self._grid_reference_frame_row.setVisible(False)
        self._grid_tuning_preset_row = self._build_setting_row(
            self._t("grid_tuning.preset"),
            self.grid_tuning_preset_combo,
        )
        grid_tuning_layout.addWidget(self._grid_tuning_preset_row)
        self.grid_inspection_status_label = QLabel(self._t("grid_tuning.status_preset"), self._grid_inspection_tuning_group)
        self.grid_inspection_status_label.setWordWrap(True)
        grid_tuning_layout.addWidget(self.grid_inspection_status_label)
        self._grid_layer_compute_title = QLabel(self._t("grid_tuning.compute_layers"), self._grid_inspection_tuning_group)
        self._grid_layer_compute_title.setWordWrap(True)
        grid_tuning_layout.addWidget(self._grid_layer_compute_title)
        for layer_key in ("confidence", "binary"):
            checkbox = self.grid_layer_compute_checks.get(str(layer_key))
            if checkbox is not None:
                checkbox.setParent(self._grid_inspection_tuning_group)
                grid_tuning_layout.addWidget(checkbox)
        self._grid_layer_display_row = self._build_setting_row(
            self._t("grid_tuning.display_layer"),
            self.grid_layer_display_combo,
        )
        self._grid_layer_display_row.setVisible(False)
        grid_tuning_layout.addWidget(self._grid_layer_display_row)
        types_header = QWidget(self._grid_inspection_tuning_group)
        types_header_layout = QHBoxLayout(types_header)
        types_header_layout.setContentsMargins(0, 0, 0, 0)
        self._grid_error_type_checks_title = QLabel(self._t("grid_tuning.enabled_errors"), types_header)
        self._grid_error_type_checks_title.setWordWrap(True)
        # One switch beside the title shows the settings of every filter right under it.
        self.grid_filter_settings_check = QToolButton(types_header)
        self.grid_filter_settings_check.setCheckable(True)
        self.grid_filter_settings_check.setAutoRaise(True)
        self.grid_filter_settings_check.setText(self._t("grid_filter.settings_toggle"))
        self.grid_filter_settings_check.setToolTip(self._t("grid_filter.settings_toggle_hint"))
        self.grid_filter_settings_check.setChecked(self._settings_service.load_flag("ui/filter_settings_shown", False))
        types_header_layout.addWidget(self._grid_error_type_checks_title, 1)
        types_header_layout.addWidget(self.grid_filter_settings_check)
        grid_tuning_layout.addWidget(types_header)
        self._build_filter_sections()
        for _label_key, error_type in GRID_INSPECTION_ERROR_TYPE_OPTIONS:
            checkbox = self.grid_error_type_checks.get(str(error_type))
            if checkbox is not None:
                checkbox.setParent(self._grid_inspection_tuning_group)
                grid_tuning_layout.addWidget(checkbox)
                section = self._grid_filter_sections.get(str(error_type))
                if section is not None:
                    section.setParent(self._grid_inspection_tuning_group)
                    grid_tuning_layout.addWidget(section)
                checkbox.toggled.connect(lambda _checked=False: self._sync_filter_sections())
        self.grid_filter_settings_check.toggled.connect(self._on_filter_settings_toggled)
        self._sync_filter_sections()
        layout.addWidget(self._matrix_view_group)
        layout.addWidget(self._grid_inspection_tuning_group)
        layout.addWidget(self._analysis_task_group)
        self._matrix_pixel_size_row.setVisible(False)
        self._matrix_frames_per_row_row.setVisible(True)
        layout.addStretch(1)
        return widget

    def _build_metric_settings_widget(self) -> QWidget:
        widget = QWidget(self)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(4)
        for combo in (self.metric_scope_combo, self.metric_combo):
            combo.setMinimumContentsLength(max(12, min(14, METRIC_SETTINGS_COMBO_MIN_CONTENTS_LENGTH + 2)))
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._metric_scope_row = self._build_setting_row(
            self._t("analysis.confidence_model"),
            self.metric_scope_combo,
            label_min_width=METRIC_SETTINGS_LABEL_MIN_WIDTH,
            compact=True,
        )
        layout.addWidget(self._metric_scope_row)
        self._metric_select_row = self._build_setting_row(
            self._t("menu.metric.select"),
            self.metric_combo,
            label_min_width=METRIC_SETTINGS_LABEL_MIN_WIDTH,
            compact=True,
        )
        layout.addWidget(self._metric_select_row)
        return widget

    def _update_language_toggle_button(self) -> None:
        current_language = str(self._i18n.language or "en").lower()
        next_language = "RU" if current_language == "en" else "EN"
        self.language_toggle_button.setText(next_language)
        self.language_toggle_button.setToolTip(self._t("language.toggle_tooltip"))

    def retranslate_ui(self) -> None:
        self._t = self._i18n.tr
        self._setup_menu_bar()
        if hasattr(self, "home_page"):
            self.home_page.retranslate(self._t)
        self._update_language_toggle_button()
        self._populate_app_mode_combo(self.app_mode_combo.currentData())
        self.analysis_settings_group.setTitle(self._t("ui.analysis_setup"))
        self.metric_settings_group.setTitle(self._t("ui.metric_focus"))
        self._analysis_task_group.setTitle(self._t("ui.analysis_task"))
        self._matrix_view_group.setTitle(self._t("ui.matrix_view"))
        if hasattr(self, "_grid_inspection_tuning_group"):
            self._grid_inspection_tuning_group.setTitle(self._t("grid_tuning.group"))
            if hasattr(self, "_grid_error_type_checks_title"):
                self._grid_error_type_checks_title.setText(self._t("grid_tuning.enabled_errors"))
            if hasattr(self, "_grid_layer_compute_title"):
                self._grid_layer_compute_title.setText(self._t("grid_tuning.compute_layers"))
            for layer_key, label_key in (
                ("confidence", "grid_layer.confidence"),
                ("binary", "grid_layer.binary"),
            ):
                checkbox = getattr(self, "grid_layer_compute_checks", {}).get(str(layer_key))
                if checkbox is not None:
                    checkbox.setText(self._t(label_key))
                if hasattr(self, "grid_layer_display_combo"):
                    index = self.grid_layer_display_combo.findData(layer_key)
                    if index >= 0:
                        self.grid_layer_display_combo.setItemText(index, self._t(label_key))
            for label_key, error_type in GRID_INSPECTION_ERROR_TYPE_OPTIONS:
                checkbox = getattr(self, "grid_error_type_checks", {}).get(str(error_type))
                if checkbox is not None:
                    checkbox.setText(self._t(label_key))
            grid_tuning_labels = {
                "_grid_reference_frame_row": "grid_reference.label",
                "_grid_layer_display_row": "grid_tuning.display_layer",
                "_grid_tuning_preset_row": "grid_tuning.preset",
                "_grid_debris_min_area_row": "grid_filter.debris_min_area",
                "_grid_sparse_reach_row": "grid_filter.sparse_area",
                "_grid_conflict_min_area_row": "grid_filter.conflict_min_area",
                "_grid_conflict_min_share_row": "grid_filter.conflict_min_share",
                "_grid_agreement_cover_row": "grid_filter.agreement_cover",
            }
            for row_name, label_key in grid_tuning_labels.items():
                row = getattr(self, row_name, None)
                label = getattr(row, "_title_label", None)
                if label is not None:
                    label.setText(self._t(label_key) + ("  ⓘ" if getattr(row, "_live_hint", False) else ""))
            if hasattr(self, "grid_debris_min_area_control"):
                self.grid_debris_min_area_control.retranslate(self._t)
            if hasattr(self, "grid_tuning_preset_combo"):
                current_preset = self.grid_tuning_preset_combo.currentData()
                for preset_key in ("soft", "balanced", "strict", "custom"):
                    index = self.grid_tuning_preset_combo.findData(preset_key)
                    if index >= 0:
                        self.grid_tuning_preset_combo.setItemText(index, self._t(f"grid_tuning.preset.{preset_key}"))
                if current_preset is not None:
                    restored = self.grid_tuning_preset_combo.findData(current_preset)
                    if restored >= 0:
                        self.grid_tuning_preset_combo.setCurrentIndex(restored)
            if hasattr(self, "grid_reference_frame_select_button"):
                self.grid_reference_frame_select_button.setText(self._t("grid_reference.select_current"))
            if hasattr(self, "grid_reference_frame_folder_button"):
                self.grid_reference_frame_folder_button.setText(self._t("grid_reference.select_folder"))
            if hasattr(self, "grid_reference_frame_clear_button"):
                self.grid_reference_frame_clear_button.setText(self._t("grid_reference.clear"))
        self._populate_matrix_score_view_combo(self.matrix_score_view_combo.currentData() or DEFAULT_MATRIX_SCORE_VIEW_MODE)
        self._populate_gradient_combo(self.matrix_gradient_combo.currentData() or DEFAULT_GRADIENT_NAME)
        self.analysis_setup_panel.retranslate(self._t)
        self.run_history_group.setTitle(self._t("run_history.group"))
        if hasattr(self, "grid_inspection_legend"):
            self.grid_inspection_legend.retranslate()
        if hasattr(self, "_presenter"):
            for state in self._presenter._tab_states.values():
                if state.legend is not None:
                    state.legend.retranslate()
        self._populate_confidence_uncertainty_profile_combo(self.confidence_uncertainty_profile_combo.currentData() or DEFAULT_CONFIDENCE_UNCERTAINTY_PROFILE)
        self._populate_single_result_sensitivity_combo(
            self.single_result_sensitivity_combo.currentData() or DEFAULT_SINGLE_RESULT_SENSITIVITY
        )
        self.folders_empty_hint.setText(self._t("folders.empty_hint"))
        if hasattr(self, "side_rail"):
            self.set_sidebar_collapsed(self.side_rail.isVisibleTo(self), persist=False)
        if hasattr(self, "pair_matrix_group"):
            title = (
                self._presenter._pair_matrix_title()
                if hasattr(self, "_presenter")
                else self._t("pairs.group")
            )
            self.pair_matrix_group.setTitle(title)
        self.btn_add_folder.setToolTip(self._t("folders.add_model"))
        self.btn_clear_folders.setToolTip(self._t("folders.clear_models"))
        self.btn_export_layer.setToolTip(self._t("context.export_result_layer_jpgs_auto"))
        if hasattr(self, "_presenter"):
            self._presenter._sync_run_buttons()
        if hasattr(self, "frame_search_input"):
            self.frame_search_input.setPlaceholderText(self._t("frame_search.placeholder"))
            self.frame_search_input.setToolTip(self._t("frame_search.tooltip"))
        if hasattr(self, "btn_frame_search"):
            self.btn_frame_search.setToolTip(self._t("frame_search.button"))
        if hasattr(self, "validation_matrix_title"):
            self.validation_matrix_title.setText(self._t("validation.matrix.title"))
            self.empty_matrix_title.setText(self._t("empty_matrix.title"))
            self.empty_matrix_text.setText(self._t("empty_matrix.text"))
        if hasattr(self, "grid_inspection_title"):
            self.grid_inspection_title.setText(self._t("grid_inspection.matrix.title"))
        if hasattr(self, "grid_inspection_errors_group"):
            self.grid_inspection_errors_group.setTitle(self._t("grid_errors.group"))
            self._populate_grid_inspection_error_filter(self.grid_inspection_error_filter.currentData())
            self._populate_grid_inspection_error_view()
            self.grid_inspection_error_tree.retranslate(self._t)
        if hasattr(self, "grid_inspection_hide_dirt_errors_check"):
            self.grid_inspection_hide_dirt_errors_check.setText(self._t("dirt.hide_errors_in_dirt"))
            self.grid_inspection_hide_dirt_errors_check.setToolTip(self._t("dirt.hide_errors_in_dirt_hint"))
        current_layout = str(self.layout_mode_combo.currentData() or DEFAULT_MATRIX_LAYOUT_MODE)
        current_analysis_mode = str(self.analysis_mode_combo.currentData() or DEFAULT_ANALYSIS_MODE)
        current_comparison_target = str(self.comparison_target_combo.currentData() or DEFAULT_COMPARISON_TARGET)
        current_geometry = str(self.geometry_mode_combo.currentData() or DEFAULT_GEOMETRY_MODE)
        current_metric_scope = str(self.metric_scope_combo.currentData() or DEFAULT_METRIC_SCOPE)
        current_metric = str(self.metric_combo.currentData() or DEFAULT_MATRIX_METRIC_KEY)
        current_frame_type_filter = str(self.frame_type_filter_combo.currentData() or 'all')
        current_point_extraction_mode = str(self.point_extraction_mode_combo.currentData() or DEFAULT_POINT_EXTRACTION_MODE)
        current_polygon_confidence_summary = str(self.polygon_confidence_summary_combo.currentData() or DEFAULT_POLYGON_CONFIDENCE_SUMMARY)
        self._populate_layout_mode_combo(current_layout)
        self._populate_analysis_mode_combo(current_analysis_mode)
        self._populate_comparison_target_combo(current_comparison_target)
        self._populate_geometry_mode_combo(current_geometry)
        self._populate_polygon_compare_profile_combo(self.polygon_compare_profile_combo.currentData() or DEFAULT_POLYGON_COMPARE_PROFILE)
        self._populate_point_extraction_mode_combo(current_point_extraction_mode)
        self._populate_polygon_confidence_summary_combo(current_polygon_confidence_summary)
        current_state = self._presenter._current_tab_state() if hasattr(self, "_presenter") else None
        if current_state is not None:
            self._presenter._sync_metric_controls(
                current_state.build_result,
                preferred_metric_key=current_metric,
                preferred_scope_key=current_metric_scope,
                context_state=current_state,
            )
        else:
            self._populate_metric_scope_combo(None, current_metric_scope)
            self._populate_metric_combo(current_metric)
        self._populate_frame_type_filter_combo(current_frame_type_filter)
        for row, key in (
            (getattr(self, "_matrix_pixel_size_row", None), "matrix.pixel_size"),
            (getattr(self, "_matrix_analysis_mode_row", None), "analysis.mode"),
            (getattr(self, "_matrix_comparison_target_row", None), "comparison_target.label"),
            (getattr(self, "_matrix_geometry_row", None), "analysis.object_type"),
            (getattr(self, "_matrix_polygon_compare_profile_row", None), "matrix.polygon_compare_profile"),
            (getattr(self, "_matrix_confidence_delta_row", None), "matrix.confidence_delta"),
            (getattr(self, "_matrix_single_result_sensitivity_row", None), "single_result.sensitivity.label"),
            (getattr(self, "_matrix_polygon_confidence_summary_row", None), "matrix.polygon_confidence_summary"),
            (getattr(self, "_matrix_point_radius_row", None), "matrix.point_match_radius"),
            (getattr(self, "_matrix_point_confidence_radius_row", None), "matrix.point_confidence_radius"),
            (getattr(self, "_matrix_point_mode_row", None), "matrix.point_extraction_mode"),
            (getattr(self, "_matrix_layout_row", None), "matrix.layout"),
            (getattr(self, "_matrix_score_view_row", None), "matrix.score_view"),
            (getattr(self, "_matrix_gradient_row", None), "matrix.gradient"),
            (getattr(self, "_matrix_frame_type_filter_row", None), "matrix.frame_type_filter"),
            (getattr(self, "_matrix_total_frames_row", None), "matrix.total_frames"),
            (getattr(self, "_matrix_frames_per_row_row", None), "matrix.frames_per_row"),
            (getattr(self, "_matrix_rows_row", None), "matrix.rows"),
            (getattr(self, "_matrix_columns_row", None), "matrix.columns"),
            (getattr(self, "_metric_scope_row", None), "analysis.confidence_model"),
            (getattr(self, "_metric_select_row", None), "menu.metric.select"),
        ):
            label = getattr(row, "_title_label", None)
            if label is not None:
                label.setText(self._t(key))
        if hasattr(self, "_presenter"):
            current_state = self._presenter._current_tab_state()
            self._presenter._sync_mode_controls(current_state, None if current_state is None else current_state.build_result)
        for state in getattr(self, "_presenter", None)._tab_states.values() if hasattr(getattr(self, "_presenter", None), "_tab_states") else ():
            state.preview.group.setTitle(self._t("matrix.preview.group"))
            state.preview.frame_title.setText(self._t("matrix.preview.frame"))
            if state.preview.overall_group is not None:
                state.preview.overall_group.setTitle(self._t("matrix.preview.score_overall"))
            if state.preview.component_group is not None:
                state.preview.component_group.setTitle(self._t("matrix.preview.score_components"))
            for metric_key, card in state.preview.score_cards.items():
                if hasattr(card, "title_label"):
                    card.title_label.setText(self._metric_text_for_key(metric_key, state.build_result))
            for metric_key, card in state.preview.histogram_cards.items():
                if hasattr(card, "title_label"):
                    card.title_label.setText(self._metric_text_for_key(metric_key, state.build_result))
            if state.percentile_full_matrix_check is not None:
                state.percentile_full_matrix_check.setText(self._t("hist.full_matrix_toggle"))
                state.percentile_full_matrix_check.setToolTip(self._t("hist.full_matrix_toggle_hint"))
            if state.correlation_limit_spin is not None:
                label = getattr(state.correlation_limit_spin, "_label", None)
                if label is not None:
                    label.setText(self._t("hist.correlation_limit"))
                state.correlation_limit_spin.setToolTip(self._t("hist.correlation_limit_hint", count=state.correlation_limit_spin.maximum()))
            if state.content_tabs is not None:
                state.content_tabs.setTabText(0, self._t("tab.matrix"))
                state.content_tabs.setTabText(1, self._t("tab.percentiles"))
            if state.repeated_bad_column is not None:
                state.repeated_bad_column.header_button.setText(self._t("correlation.bad"))
            if state.repeated_good_column is not None:
                state.repeated_good_column.header_button.setText(self._t("correlation.good"))
        if hasattr(self, "grid_inspection_content_tabs"):
            tabs = self.grid_inspection_content_tabs
            tabs.setTabText(0, self._t("tab.matrix"))
            if hasattr(self, "grid_percentiles_page"):
                tabs.setTabText(tabs.indexOf(self.grid_percentiles_page), self._t("tab.percentiles"))
            if hasattr(self, "dirt_controls"):
                self.dirt_controls.retranslate(self._t)
        if hasattr(self, "grid_inspection_layer_tabs"):
            self.grid_inspection_layer_tabs.setTabText(0, self._t("grid_layer.confidence"))
            self.grid_inspection_layer_tabs.setTabText(1, self._t("grid_layer.binary"))
        if hasattr(self, "grid_matrix_layer_label"):
            self.grid_matrix_layer_label.setText(self._t("grid_matrix_layer.label"))
        if hasattr(self, "grid_matrix_fill_label"):
            self.grid_matrix_fill_label.setText(self._t("grid_matrix_fill.label"))
            combo = self.grid_matrix_fill_combo
            current = str(combo.currentData() or "errors")
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(self._t("grid_matrix_fill.errors"), "errors")
            combo.addItem(self._t("grid_matrix_fill.dirt"), "dirt")
            index = combo.findData(current)
            combo.setCurrentIndex(index if index >= 0 else 0)
            combo.setToolTip(self._t("grid_matrix_fill.hint"))
            combo.blockSignals(False)
        if hasattr(self, "grid_filter_settings_check"):
            self.grid_filter_settings_check.setText(self._t("grid_filter.settings_toggle"))
            self.grid_filter_settings_check.setToolTip(self._t("grid_filter.settings_toggle_hint"))
            self._grid_reference_toggle.setText(self._t("grid_reference.toggle"))
        if hasattr(self, "grid_sparse_reach_box"):
            self.grid_sparse_reach_box.setToolTip(self._t("grid_tuning.sparse_reach_hint"))
            self.grid_sparse_reach_auto_check.setText(self._t("grid_tuning.sparse_reach_auto"))
            for label, key in self._grid_sparse_reach_axis_labels:
                label.setText(self._t(key))
            self._presenter._refresh_grid_sparse_reach_hint()
        if hasattr(self, "grid_conflict_min_area_spin"):
            self.grid_conflict_min_area_spin.setToolTip(self._t("grid_tuning.conflict_min_area_hint"))
            self.grid_conflict_min_share_spin.setToolTip(self._t("grid_tuning.conflict_min_share_hint"))
            self.grid_agreement_cover_spin.setToolTip(self._t("grid_tuning.agreement_cover_hint"))
        for metric_key, card in getattr(self, "grid_inspection_histogram_cards", {}).items():
            if hasattr(card, "title_label"):
                card.title_label.setText(self._metric_text_for_key(metric_key, None))
        if hasattr(self, "grid_inspection_percentile_full_matrix_check"):
            self.grid_inspection_percentile_full_matrix_check.setText(self._t("hist.full_matrix_toggle"))
            self.grid_inspection_percentile_full_matrix_check.setToolTip(self._t("hist.full_matrix_toggle_hint"))
        if hasattr(self, "grid_inspection_correlation_limit_spin"):
            label = getattr(self.grid_inspection_correlation_limit_spin, "_label", None)
            if label is not None:
                label.setText(self._t("hist.correlation_limit"))
            self.grid_inspection_correlation_limit_spin.setToolTip(
                self._t("hist.correlation_limit_hint", count=self.grid_inspection_correlation_limit_spin.maximum())
            )
        if hasattr(self, "grid_inspection_repeated_bad_column"):
            self.grid_inspection_repeated_bad_column.header_button.setText(self._t("correlation.bad"))
        if hasattr(self, "grid_inspection_repeated_good_column"):
            self.grid_inspection_repeated_good_column.header_button.setText(self._t("correlation.good"))
        self._apply_build_profile()
        window = self.window()
        if isinstance(window, QMainWindow):
            title = self._t("window.title")
            if released_build():
                title = f"{title} {display_version()}"
            window.setWindowTitle(title)

    def _apply_build_profile(self) -> None:
        if show_other_analysis_profiles():
            return
        panel = self.analysis_setup_panel
        panel.setTitle(self._t("profile.grid_defects.title"))
        if not show_app_mode_switch():
            panel.mode_host.hide()
        if not show_pair_matrices():
            self.pair_matrix_group.hide()
        if not show_reference_frame():
            self._grid_reference_frame_row.hide()
        if not show_confidence_defects():
            confidence = self.grid_layer_compute_checks.get("confidence")
            if confidence is not None:
                confidence.hide()
                confidence.setChecked(False)
            index = self.grid_layer_display_combo.findData("confidence")
            if index >= 0:
                self.grid_layer_display_combo.removeItem(index)
            binary_index = self.grid_layer_display_combo.findData("binary")
            if binary_index >= 0:
                self.grid_layer_display_combo.setCurrentIndex(binary_index)
        if not show_conductor_zone():
            box = self.grid_error_type_checks.get("conductor_zone")
            if box is not None:
                box.hide()
        if not show_other_mode_export() and hasattr(self, "btn_export_layer"):
            self.btn_export_layer.hide()

    def _toggle_language(self) -> None:
        current_language = str(self._i18n.language or "en").lower()
        language = "ru" if current_language == "en" else "en"
        self._i18n.set_language(language)
        self._settings_service.save_language(language)
        self.retranslate_ui()

    def _build_setting_row(
        self,
        title: str,
        control: QWidget,
        *,
        label_min_width: int = SETTINGS_LABEL_MIN_WIDTH,
        compact: bool = False,
    ) -> QWidget:
        row = QWidget(self)
        row.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        layout = QVBoxLayout(row)
        layout.setContentsMargins(0, 0, 4, 0)
        layout.setSpacing(2 if compact else 4)
        label = QLabel(title, row)
        label.setMinimumWidth(0)
        label.setMaximumWidth(int(label_min_width * 3))
        label.setWordWrap(True)
        label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        control.setMinimumWidth(0)
        control.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        layout.addWidget(label)
        layout.addWidget(control)
        row._title_label = label  # type: ignore[attr-defined]
        return row

    def _build_preview_panel(self, parent: QWidget, metric_keys: tuple[str, ...], build_result: BuildResult) -> ExtendPreviewPanel:
        group = QGroupBox(self._t("matrix.preview.group"), parent)
        layout = QVBoxLayout(group)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        frame_row = QWidget(group)
        frame_layout = QHBoxLayout(frame_row)
        frame_layout.setContentsMargins(0, 0, 0, 0)
        frame_layout.setSpacing(8)
        frame_title = QLabel(self._t("matrix.preview.frame"), frame_row)
        frame_value = QLabel("-", frame_row)
        frame_value.setWordWrap(True)
        frame_value.setMinimumWidth(0)
        frame_value.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        frame_layout.addWidget(frame_title)
        frame_layout.addWidget(frame_value, stretch=1)
        layout.addWidget(frame_row)

        score_cards: dict[str, QWidget] = {}
        seen_keys: set[str] = set()
        overall_card_count = 0
        component_card_count = 0
        overall_group = QGroupBox(self._t("matrix.preview.score_overall"), group)
        overall_layout = QVBoxLayout(overall_group)
        overall_layout.setContentsMargins(0, 0, 0, 0)
        overall_layout.setSpacing(8)
        overall_host = QWidget(overall_group)
        overall_host.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        overall_host_layout = QVBoxLayout(overall_host)
        overall_host_layout.setContentsMargins(0, 0, 0, 0)
        overall_host_layout.setSpacing(8)
        overall_layout.addWidget(overall_host)

        component_group = QGroupBox(self._t("matrix.preview.score_components"), group)
        component_layout = QVBoxLayout(component_group)
        component_layout.setContentsMargins(0, 0, 0, 0)
        component_layout.setSpacing(8)
        component_host = QWidget(component_group)
        component_host.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        component_host_layout = QVBoxLayout(component_host)
        component_host_layout.setContentsMargins(0, 0, 0, 0)
        component_host_layout.setSpacing(8)
        component_layout.addWidget(component_host)

        for metric_key in metric_keys:
            if metric_key in seen_keys:
                continue
            seen_keys.add(metric_key)
            target_parent = overall_host if self._is_overall_score_metric(metric_key) else component_host
            card = _ExpandableScoreCard(self._metric_text_for_key(metric_key, build_result), target_parent)
            card.hide()
            card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
            target_layout = overall_host_layout if self._is_overall_score_metric(metric_key) else component_host_layout
            target_layout.addWidget(card)
            score_cards[str(metric_key)] = card
            if self._is_overall_score_metric(metric_key):
                overall_card_count += 1
            else:
                component_card_count += 1
        overall_host_layout.addStretch(1)
        component_host_layout.addStretch(1)
        overall_group.setVisible(overall_card_count > 0)
        component_group.setVisible(component_card_count > 0)
        layout.addWidget(overall_group)
        layout.addWidget(component_group)
        layout.addStretch(1)
        return ExtendPreviewPanel(
            group=group,
            frame_title=frame_title,
            frame_value=frame_value,
            overall_group=overall_group,
            component_group=component_group,
            score_cards=score_cards,
            histogram_cards={},
        )

    def _build_histograms_panel(self, parent: QWidget, metric_keys: tuple[str, ...], build_result: BuildResult | None) -> tuple[QWidget, dict[str, QWidget], QWidget, QWidget, QCheckBox, QSpinBox]:
        panel = QWidget(parent)
        panel_layout = QHBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.setSpacing(10)

        charts_column = QWidget(panel)
        charts_column_layout = QVBoxLayout(charts_column)
        charts_column_layout.setContentsMargins(0, 0, 0, 0)
        charts_column_layout.setSpacing(6)
        full_matrix_check = QCheckBox(self._t("hist.full_matrix_toggle"), charts_column)
        full_matrix_check.setChecked(True)
        full_matrix_check.setToolTip(self._t("hist.full_matrix_toggle_hint"))
        charts_column_layout.addWidget(full_matrix_check)

        charts_scroll = QScrollArea(charts_column)
        charts_scroll.setWidgetResizable(True)
        charts_host = QWidget(charts_scroll)
        charts_layout = QVBoxLayout(charts_host)
        charts_layout.setContentsMargins(8, 8, 8, 8)
        charts_layout.setSpacing(8)
        histogram_cards: dict[str, QWidget] = {}
        seen_keys: set[str] = set()
        for metric_key in metric_keys:
            if metric_key in seen_keys:
                continue
            seen_keys.add(metric_key)
            card = _PercentileHistogramCard(self._metric_text_for_key(metric_key, build_result), metric_key, charts_host)
            card.hide()
            charts_layout.addWidget(card)
            histogram_cards[str(metric_key)] = card
        charts_layout.addStretch(1)
        charts_scroll.setWidget(charts_host)
        charts_column_layout.addWidget(charts_scroll, stretch=1)
        panel_layout.addWidget(charts_column, stretch=3)

        columns_host = QWidget(panel)
        columns_host.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        columns_host_layout = QVBoxLayout(columns_host)
        columns_host_layout.setContentsMargins(0, 0, 0, 0)
        columns_host_layout.setSpacing(8)
        columns_host_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        limit_row = QWidget(columns_host)
        limit_layout = QHBoxLayout(limit_row)
        limit_layout.setContentsMargins(0, 0, 0, 0)
        limit_layout.setSpacing(6)
        limit_label = QLabel(self._t("hist.correlation_limit"), limit_row)
        correlation_limit_spin = _NoWheelSpinBox(limit_row)
        correlation_limit_spin.setRange(1, 1000)
        correlation_limit_spin.setValue(25)
        correlation_limit_spin.set_clamp_to_max_on_edit(True)
        correlation_limit_spin.setMaximumWidth(96)
        correlation_limit_spin.setToolTip(self._t("hist.correlation_limit_hint", count=correlation_limit_spin.maximum()))
        correlation_limit_spin._label = limit_label
        limit_layout.addWidget(limit_label)
        limit_layout.addWidget(correlation_limit_spin)
        limit_layout.addStretch(1)
        columns_host_layout.addWidget(limit_row, 0, Qt.AlignmentFlag.AlignTop)
        columns_layout = QHBoxLayout()
        columns_layout.setContentsMargins(0, 0, 0, 0)
        columns_layout.setSpacing(8)
        repeated_bad_column = _CorrelationColumnWidget(self._t("correlation.bad"), 'bad', columns_host)
        repeated_good_column = _CorrelationColumnWidget(self._t("correlation.good"), 'good', columns_host)
        columns_layout.addWidget(repeated_bad_column, 0, Qt.AlignmentFlag.AlignTop)
        columns_layout.addWidget(repeated_good_column, 0, Qt.AlignmentFlag.AlignTop)
        columns_layout.addStretch(1)
        columns_host_layout.addLayout(columns_layout)
        panel_layout.addWidget(columns_host, stretch=1, alignment=Qt.AlignmentFlag.AlignTop)

        return panel, histogram_cards, repeated_bad_column, repeated_good_column, full_matrix_check, correlation_limit_spin

    def _add_menu_widget(self, menu: QMenu, widget: QWidget) -> None:
        action = QWidgetAction(menu)
        action.setDefaultWidget(widget)
        menu.addAction(action)

    def _connect_signals(self) -> None:
        self.pair_matrix_group.toggled.connect(self.pair_matrix_body.setVisible)
        self.pair_matrix_group.toggled.connect(self._presenter._persist_state)
        self.analysis_settings_group.toggled.connect(self.analysis_settings_body.setVisible)
        self.analysis_settings_group.toggled.connect(self._presenter._persist_state)
        self.grid_inspection_errors_group.toggled.connect(self.set_grid_errors_expanded)
        self.grid_inspection_errors_group.toggled.connect(self._presenter._persist_state)
        self.app_mode_combo.currentIndexChanged.connect(self._presenter._on_app_mode_changed)
        for grid_view in self.grid_inspection_matrix_views.values():
            grid_view.recordSelected.connect(self._presenter._on_grid_inspection_record_selected)
            grid_view.recordActivated.connect(self._presenter._on_grid_inspection_record_activated)
            grid_view.contextMenuRequested.connect(self._presenter._on_grid_inspection_context_menu)
        self.grid_inspection_error_filter.currentIndexChanged.connect(self._presenter._on_grid_inspection_error_filter_changed)
        if hasattr(self, "grid_inspection_hide_dirt_errors_check"):
            self.grid_inspection_hide_dirt_errors_check.toggled.connect(self._presenter._on_hide_dirt_errors_toggled)
        self.grid_inspection_error_view_combo.currentIndexChanged.connect(self._presenter._on_grid_error_view_changed)
        self.grid_inspection_error_tree.errorClicked.connect(self._presenter._on_grid_error_tree_error_clicked)
        self.grid_inspection_error_tree.zoneClicked.connect(self._presenter._on_grid_error_tree_zone_clicked)
        self.grid_inspection_error_list.itemClicked.connect(self._presenter._on_grid_inspection_error_item_clicked)
        self.grid_inspection_error_list.itemActivated.connect(self._presenter._on_grid_inspection_error_item_clicked)
        self.grid_inspection_error_list.customContextMenuRequested.connect(
            self._presenter._on_grid_inspection_error_context
        )
        # Ctrl+Z takes back the last «not an error → normal» or removal of examples (not while a field is edited).
        bank_undo = QShortcut(QKeySequence.StandardKey.Undo, self)
        bank_undo.setContext(Qt.ShortcutContext.WindowShortcut)
        bank_undo.activated.connect(lambda: self._presenter._bank_controller.undo())
        self.bank_undo_shortcut = bank_undo
        self.grid_reference_frame_select_button.clicked.connect(self._presenter._on_grid_reference_select_requested)
        self.grid_reference_frame_folder_button.clicked.connect(self._presenter._on_grid_reference_folder_requested)
        self.grid_reference_frame_clear_button.clicked.connect(self._presenter._on_grid_reference_clear_requested)
        for checkbox in self.grid_layer_compute_checks.values():
            checkbox.toggled.connect(self._presenter._on_grid_layer_compute_selection_changed)
        self.grid_conflict_min_area_spin.valueChanged.connect(self._presenter._on_pair_conflict_thresholds_changed)
        self.grid_conflict_min_share_spin.valueChanged.connect(self._presenter._on_pair_conflict_thresholds_changed)
        self.grid_agreement_cover_spin.valueChanged.connect(self._presenter._on_pair_agreement_cover_changed)
        conflict = self.grid_error_type_checks.get("class_conflict")
        if conflict is not None:
            conflict.toggled.connect(self._presenter._on_class_conflict_checkbox_toggled)
        for error_type, checkbox in self.grid_error_type_checks.items():
            if error_type != "class_conflict":
                # The matrix hides switched-off types at once; switching one on asks for a new run.
                checkbox.toggled.connect(self._presenter._on_grid_error_types_changed)
        self.grid_layer_display_combo.currentIndexChanged.connect(self._presenter._on_grid_layer_display_selection_changed)
        self.grid_matrix_layer_combo.currentIndexChanged.connect(
            self._presenter._on_grid_matrix_layer_selection_changed
        )
        if hasattr(self, "grid_matrix_fill_combo"):
            self.grid_matrix_fill_combo.currentIndexChanged.connect(
                self._presenter._on_grid_matrix_fill_mode_changed
            )
        self.grid_tuning_preset_combo.currentIndexChanged.connect(self._presenter._on_grid_tuning_preset_changed)
        self.grid_debris_min_area_control.valueChanged.connect(self._presenter._on_grid_debris_min_area_changed)
        self.grid_sparse_reach_auto_check.toggled.connect(self._presenter._on_grid_sparse_reach_changed)
        self.grid_sparse_reach_x_spin.valueChanged.connect(self._presenter._on_grid_sparse_reach_changed)
        self.grid_sparse_reach_y_spin.valueChanged.connect(self._presenter._on_grid_sparse_reach_changed)
        self.grid_sparse_free_spin.valueChanged.connect(self._presenter._on_grid_sparse_free_sides_changed)
        self._presenter._refresh_grid_sparse_reach_hint()
        for _metric_key, card in getattr(self, "grid_inspection_histogram_cards", {}).items():
            if hasattr(card, "binClicked"):
                card.binClicked.connect(
                    lambda clicked_metric_key, bin_index: self._presenter._on_grid_inspection_histogram_bin_selected(
                        str(clicked_metric_key),
                        int(bin_index),
                    )
                )
            if hasattr(card, "binDoubleClicked"):
                card.binDoubleClicked.connect(
                    lambda clicked_metric_key, bin_index: self._presenter._on_grid_inspection_histogram_bin_clicked(
                        str(clicked_metric_key),
                        int(bin_index),
                    )
                )
            if hasattr(card, "binContextMenuRequested"):
                card.binContextMenuRequested.connect(
                    lambda clicked_metric_key, bin_index, global_pos: self._presenter._on_grid_inspection_histogram_bin_context_menu(
                        str(clicked_metric_key),
                        int(bin_index),
                        global_pos,
                    )
                )
        if hasattr(self, "grid_inspection_repeated_bad_column"):
            self.grid_inspection_repeated_bad_column.columnClicked.connect(
                lambda band: self._presenter._on_grid_inspection_correlation_column_selected(str(band))
            )
            if hasattr(self.grid_inspection_repeated_bad_column, "columnDoubleClicked"):
                self.grid_inspection_repeated_bad_column.columnDoubleClicked.connect(
                    lambda band: self._presenter._on_grid_inspection_correlation_column_clicked(str(band))
                )
        if hasattr(self, "grid_inspection_repeated_good_column"):
            self.grid_inspection_repeated_good_column.columnClicked.connect(
                lambda band: self._presenter._on_grid_inspection_correlation_column_selected(str(band))
            )
            if hasattr(self.grid_inspection_repeated_good_column, "columnDoubleClicked"):
                self.grid_inspection_repeated_good_column.columnDoubleClicked.connect(
                    lambda band: self._presenter._on_grid_inspection_correlation_column_clicked(str(band))
                )
        if hasattr(self, "grid_inspection_correlation_limit_spin"):
            self.grid_inspection_correlation_limit_spin.valueChanged.connect(
                self._presenter._on_grid_inspection_correlation_limit_changed
            )
        if hasattr(self, "grid_inspection_percentile_full_matrix_check"):
            self.grid_inspection_percentile_full_matrix_check.toggled.connect(
                self._presenter._on_grid_inspection_percentile_display_mode_changed
            )
        self.btn_add_folder.clicked.connect(self._presenter._add_folder)
        self.btn_clear_folders.clicked.connect(self._presenter._clear_folders)
        self.btn_run.clicked.connect(self._presenter._on_run_button_clicked)
        self.btn_pause.clicked.connect(self._presenter._on_pause_button_clicked)
        self.btn_export_layer.clicked.connect(self._presenter._on_export_result_layer_requested)
        self.btn_frame_search.clicked.connect(self._presenter._on_frame_search_requested)
        self.frame_search_input.returnPressed.connect(self._presenter._on_frame_search_requested)
        self.folder_list.itemClicked.connect(self._presenter._on_folder_item_clicked)
        self.folder_list.currentItemChanged.connect(self._presenter._on_folder_current_item_changed)
        self.sidebar_toggle_button.clicked.connect(self.toggle_sidebar)
        self.rail_expand_button.clicked.connect(lambda: self.set_sidebar_collapsed(False))
        self.rail_add_folder_button.clicked.connect(self._presenter._add_folder)
        self.rail_run_button.clicked.connect(self._presenter._on_run_button_clicked)
        self.rail_pause_button.clicked.connect(self._presenter._on_pause_button_clicked)
        sidebar_shortcut = QShortcut(QKeySequence("Ctrl+B"), self)
        sidebar_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        sidebar_shortcut.activated.connect(self.toggle_sidebar)
        self.folder_list.model().rowsMoved.connect(self._presenter._on_folder_rows_moved)
        for sequence, delta in (("Alt+Up", -1), ("Alt+Down", 1)):
            shortcut = QShortcut(QKeySequence(sequence), self.folder_list)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(lambda delta=delta: self._presenter._move_focused_folder_item(delta))
        self.active_pair_list.itemClicked.connect(self._presenter._on_active_pair_item_clicked)
        self.active_pair_list.customContextMenuRequested.connect(self._presenter._on_active_pair_context_menu)

        self.matrix_score_view_combo.currentIndexChanged.connect(self._presenter._on_matrix_score_view_changed)
        self.matrix_gradient_combo.currentIndexChanged.connect(self._presenter._on_matrix_gradient_changed)
        self.analysis_setup_panel.modeChanged.connect(self._presenter._on_app_mode_requested)
        self.persistent_history_button.clicked.connect(self._open_persistent_analysis_history)
        self.run_history_list.itemClicked.connect(self._presenter._on_run_history_selected)
        self.thumbnail_size_spin.valueChanged.connect(self._presenter._on_matrix_visual_parameter_changed)
        self.analysis_mode_combo.currentIndexChanged.connect(self._presenter._on_analysis_mode_changed)
        self.comparison_target_combo.currentIndexChanged.connect(self._presenter._on_comparison_target_changed)
        self.geometry_mode_combo.currentIndexChanged.connect(self._presenter._on_object_type_changed)
        self.polygon_compare_profile_combo.currentIndexChanged.connect(self._presenter._on_polygon_compare_profile_changed)
        self.confidence_uncertainty_profile_combo.currentIndexChanged.connect(self._presenter._sync_action_buttons)
        self.single_result_sensitivity_combo.currentIndexChanged.connect(
            self._presenter._on_single_result_sensitivity_changed
        )
        self.polygon_confidence_summary_combo.currentIndexChanged.connect(self._presenter._sync_action_buttons)
        self.point_match_radius_spin.valueChanged.connect(self._presenter._sync_action_buttons)
        self.point_confidence_radius_spin.valueChanged.connect(self._presenter._sync_action_buttons)
        self.point_extraction_mode_combo.currentIndexChanged.connect(self._presenter._sync_action_buttons)
        self.frames_per_row_spin.valueChanged.connect(self._presenter._on_matrix_visual_parameter_changed)
        self.metric_scope_combo.currentIndexChanged.connect(self._presenter._on_metric_scope_changed)
        self.metric_combo.currentIndexChanged.connect(self._presenter._on_metric_changed)
        self.frame_type_filter_combo.currentIndexChanged.connect(self._presenter._on_frame_type_filter_changed)
        self.language_toggle_button.clicked.connect(self._toggle_language)
        self.matrix_tabs.currentChanged.connect(self._presenter._on_current_tab_changed)
        self.matrix_tabs.tabCloseRequested.connect(self._presenter._close_matrix_tab)

    def _open_persistent_analysis_history(self) -> StandaloneHistoryDialog:
        dialog = StandaloneHistoryDialog(parent=self)
        dialog.repeatRequested.connect(self.standaloneAnalysisRepeatRequested)
        dialog.exec()
        return dialog

    def sidebar_collapsed(self) -> bool:
        return not self.control_scroll.isVisible() and self.side_rail.isVisibleTo(self)

    def toggle_sidebar(self) -> None:
        self.set_sidebar_collapsed(not self.side_rail.isVisibleTo(self))

    def set_sidebar_collapsed(self, collapsed: bool, *, persist: bool = True) -> None:
        """Hide the left panel down to a rail (expand, add folder, run, pause): the matrix gets the width."""

        collapsed = bool(collapsed)
        self.control_scroll.setVisible(not collapsed)
        self.side_rail.setVisible(collapsed)
        self.sidebar_toggle_button.setIcon(toolbar_icon("sidebar_expand" if collapsed else "sidebar_collapse"))
        self.sidebar_toggle_button.setToolTip(self._t("sidebar.expand" if collapsed else "sidebar.collapse"))
        self.rail_expand_button.setToolTip(self._t("sidebar.expand"))
        self.rail_add_folder_button.setToolTip(self._t("folders.add_model"))
        if persist:
            self._settings_service.save_sidebar_collapsed(collapsed)
            self._settings_service.sync()

    def set_analysis_preflight(self, report: AnalysisPreflightReport) -> None:
        self.analysis_setup_panel.set_preflight(report)

    def set_analysis_profile(self, profile: AnalysisProfileKind | str) -> None:
        self.analysis_setup_panel.set_profile(profile)

    def set_analysis_profile_availability(
        self,
        availability: dict[AnalysisProfileKind, tuple[bool, str]],
    ) -> None:
        self.analysis_setup_panel.set_profile_availability(availability)

    def _create_matrix_tab(self, build_result: BuildResult, snapshot: dict[str, object]) -> ExtendMatrixTabState:
        empty_index = self.matrix_tabs.indexOf(self.empty_matrix_page)
        if empty_index >= 0:
            self.matrix_tabs.removeTab(empty_index)
        self.matrix_tabs.setTabsClosable(True)
        self.matrix_tabs.tabBar().show()
        host = QWidget(self.matrix_tabs)
        matrix_layout = QHBoxLayout(host)
        matrix_layout.setContentsMargins(0, 0, 0, 0)

        content_tabs = QTabWidget(host)
        matrix_page = QWidget(content_tabs)
        matrix_page_layout = QVBoxLayout(matrix_page)
        matrix_page_layout.setContentsMargins(0, 0, 0, 0)
        matrix_legend = MatrixLegendWidget(matrix_page)
        matrix_page_layout.addWidget(matrix_legend)
        matrix_view = MatrixListWidget(matrix_page)
        matrix_page_layout.addWidget(matrix_view, stretch=1)
        histogram_metric_keys = tuple(dict.fromkeys(tuple(build_result.available_metric_keys) + (GRID_INSPECTION_DAMAGE_METRIC_KEY,)))
        charts_page, histogram_cards, repeated_bad_column, repeated_good_column, percentile_full_matrix_check, correlation_limit_spin = self._build_histograms_panel(content_tabs, histogram_metric_keys, build_result)
        content_tabs.addTab(matrix_page, self._t("tab.matrix"))
        content_tabs.addTab(charts_page, self._t("tab.percentiles"))
        matrix_layout.addWidget(content_tabs, stretch=1)

        overview_host = QWidget(host)
        overview_layout = QVBoxLayout(overview_host)
        overview_layout.setContentsMargins(0, 0, 0, 0)
        overview_layout.setSpacing(8)
        mini_map = MatrixMiniMapWidget(overview_host)
        overview_layout.addWidget(mini_map)
        preview = self._build_preview_panel(overview_host, tuple(build_result.available_metric_keys), build_result)
        overview_layout.addWidget(preview.group)
        overview_layout.addStretch(1)
        overview_host.setMinimumWidth(max(300, OVERVIEW_PANEL_MAX_WIDTH - 40))
        overview_host.setMaximumWidth(OVERVIEW_PANEL_MAX_WIDTH)
        overview_host.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        matrix_layout.addWidget(overview_host)

        preview.histogram_cards = histogram_cards
        state = ExtendMatrixTabState(
            widget=host,
            matrix_view=matrix_view,
            mini_map=mini_map,
            build_result=build_result,
            legend=matrix_legend,
            content_tabs=content_tabs,
            cell_size=int(snapshot["cell_size"]),
            layout_config=snapshot["layout_config"],
            matrix_score_view_mode=str(snapshot.get("matrix_score_view_mode") or DEFAULT_MATRIX_SCORE_VIEW_MODE),
            gradient_name=str(snapshot.get("gradient_name") or DEFAULT_GRADIENT_NAME),
            metric_key=str(snapshot.get("metric_key") or DEFAULT_MATRIX_METRIC_KEY),
            metric_scope=str(snapshot.get("metric_scope") or ""),
            analysis_mode=str(snapshot.get("analysis_mode") or DEFAULT_ANALYSIS_MODE),
            object_type=str(snapshot.get("object_type") or "polygon"),
            confidence_model_id=str(snapshot.get("confidence_model_id") or snapshot.get("metric_scope") or "") or None,
            single_result_sensitivity=str(
                snapshot.get("single_result_sensitivity") or DEFAULT_SINGLE_RESULT_SENSITIVITY
            ),
            frame_type_filter=str(snapshot.get("frame_type_filter") or snapshot.get("object_type") or "all"),
            preview=preview,
            percentile_filter_full_matrix=bool(percentile_full_matrix_check.isChecked()),
            percentile_full_matrix_check=percentile_full_matrix_check,
            correlation_limit=int(correlation_limit_spin.value()),
            correlation_limit_spin=correlation_limit_spin,
            repeated_bad_column=repeated_bad_column,
            repeated_good_column=repeated_good_column,
            excluded_record_keys={str(key) for key in snapshot.get("excluded_record_keys", ()) if str(key)},
        )
        matrix_view.set_excluded_record_keys(set(state.excluded_record_keys))
        matrix_view.colorScaleChanged.connect(matrix_legend.set_scale_info)
        matrix_legend.set_scale_info(matrix_view.color_scale_info())
        matrix_view.recordSelected.connect(lambda record, s=state: self._presenter._on_record_selected(s, record))
        matrix_view.recordActivated.connect(lambda record, s=state: self._presenter._open_record_details(record, s))
        matrix_view.contextMenuRequested.connect(lambda record, global_pos, s=state: self._presenter._on_matrix_context_menu(s, record, global_pos))
        matrix_view.overviewChanged.connect(lambda image, visible_rect, selected_position, selected_blink_on, processing_positions, reference_position, s=state: self._presenter._on_matrix_overview_changed(s, image, visible_rect, selected_position, selected_blink_on, processing_positions, reference_position))
        return state

    def show_empty_matrix_state(self) -> None:
        if self.matrix_tabs.indexOf(self.empty_matrix_page) < 0:
            self.matrix_tabs.addTab(self.empty_matrix_page, "")
        self.matrix_tabs.setTabsClosable(False)
        self.matrix_tabs.tabBar().hide()

    def shutdown(self) -> None:
        if self._update_manager is not None:
            self._update_manager.stop()
        self._presenter.shutdown()

    def closeEvent(self, event) -> None:
        self._presenter.shutdown()
        super().closeEvent(event)


class KarakalMainWindow(QMainWindow):
    """Standalone host window for the extended widget."""

    def __init__(self, settings: QSettings | None = None) -> None:
        super().__init__()
        apply_karakal_icon(self)
        self._widget = KarakalWidget(self, settings=settings)
        title = self._widget._t("window.title")
        if released_build():
            title = f"{title} {display_version()}"
        self.setWindowTitle(title)
        self.resize(DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT)
        self.setCentralWidget(self._widget)

    def plugin_widget(self) -> KarakalWidget:
        return self._widget

    def closeEvent(self, event) -> None:
        self._widget.shutdown()
        super().closeEvent(event)
