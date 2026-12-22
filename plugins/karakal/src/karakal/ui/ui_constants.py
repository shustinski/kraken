"""UI constants for the extended validation gradient widget."""
from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QIcon, QPixmap

from ..core.analysis_modes import INTER_MODEL_ANALYSIS_MODE
from ..core.domain import ComparisonMode, ComparisonTarget, GeometryMode
from ..core.grid_anomaly import GRID_DAMAGE_REASON_TYPES

SETTINGS_ORG = "Karakal"
SETTINGS_APP = "Karakal"
SETTINGS_FOLDERS_KEY = "ui/model_folders"
SETTINGS_BUILD_KEY = "ui/build_settings"
SETTINGS_DETAILS_VIEW_KEY = "ui/details_view_settings"
SETTINGS_LANGUAGE_KEY = "ui/language"
SETTINGS_GRID_CALIBRATION_KEY = "ui/grid_calibration"
SETTINGS_PERFORMANCE_KEY = "performance/settings_v1"
SETTINGS_VALIDATION_MASK_KEY = "ui/validation_mask"
SETTINGS_ANALYSIS_PROFILE_KEY = "analysis/profile_v1"
SETTINGS_ORIGINAL_FOLDER_KEY = "ui/original_folder"
SETTINGS_ATTENTION_COMPUTE_MODE_KEY = "ui/attention_compute_mode"
SETTINGS_SIDEBAR_COLLAPSED_KEY = "ui/sidebar_collapsed"
SETTINGS_FRAME_NAMING_KEY = "ui/frame_naming"
SETTINGS_GRID_EXPORT_WIZARD_KEY = "ui/grid_export_wizard"

ATTENTION_ISSUE_TYPE_OPTIONS = (
    ("attention.issue.break", "break"),
    ("attention.issue.merge", "merge"),
    ("attention.issue.uncertain_boundary", "uncertain_boundary"),
    ("attention.issue.uncertain_fill", "uncertain_fill"),
    ("attention.issue.artifact", "artifact"),
    ("attention.issue.original_mismatch", "original_mismatch"),
)
ATTENTION_ISSUE_TYPE_COLORS = {
    "break": "#38bdf8",
    "merge": "#a855f7",
    "uncertain_boundary": "#facc15",
    "uncertain_fill": "#eb4052",
    "artifact": "#ec4899",
    "original_mismatch": "#f97316",
}


def attention_issue_type_color(issue_type: str) -> QColor:
    return QColor(ATTENTION_ISSUE_TYPE_COLORS.get(str(issue_type), "#94a3b8"))


def attention_issue_type_icon(issue_type: str, *, size: int = 12) -> QIcon:
    side = max(8, int(size))
    pixmap = QPixmap(side, side)
    pixmap.fill(attention_issue_type_color(issue_type))
    return QIcon(pixmap)

FOLDER_CHECKED_ROLE = int(Qt.ItemDataRole.UserRole) + 1
FOLDER_LABEL_ROLE = int(Qt.ItemDataRole.UserRole) + 2
FOLDER_CONFIDENCE_ROLE = int(Qt.ItemDataRole.UserRole) + 3
FOLDER_CONFIDENCE_EXPANDED_ROLE = int(Qt.ItemDataRole.UserRole) + 4
# Source photos and matrix width of one layer (each layer may be its own project).
FOLDER_ORIGINAL_ROLE = int(Qt.ItemDataRole.UserRole) + 5
FOLDER_FRAMES_PER_ROW_ROLE = int(Qt.ItemDataRole.UserRole) + 6
# Which cells the layer's network paints: "ones", "zeros" or "" (not set); see core/pair_conflict.py.
FOLDER_CELL_CLASS_ROLE = int(Qt.ItemDataRole.UserRole) + 7
# Folder of the operator's masks of the layer: the bank of normal cells comes from them.
FOLDER_MARKUP_ROLE = int(Qt.ItemDataRole.UserRole) + 8
# Cells the operator added to the layer's bank by hand (ManualCell payloads).
FOLDER_MANUAL_CELLS_ROLE = int(Qt.ItemDataRole.UserRole) + 9
# Examples the operator took out of the layer's bank (keys, core/bank_edit.py).
FOLDER_BANK_EXCLUDED_ROLE = int(Qt.ItemDataRole.UserRole) + 10
# Bank file connected to the layer: {"path": ..., "bank_id": ...}, empty when the layer uses its own bank.
FOLDER_BANK_FILE_ROLE = int(Qt.ItemDataRole.UserRole) + 11

DEFAULT_COMPARISON_MODE = ComparisonMode.DISAGREEMENT
DEFAULT_CELL_SIZE = 15
DEFAULT_GRADIENT_NAME = "accessible_blue_amber"
DEFAULT_ERROR_WINDOW = (0.0, 1.0)
DEFAULT_MATRIX_METRIC_KEY = "overall_frame_score"
GRID_INSPECTION_DAMAGE_METRIC_KEY = "grid_inspection_damage_score"
GRID_INSPECTION_TUNING_KEYS = (
    "disagreement_sensitivity",
    "fill_sensitivity",
    "debris_sensitivity",
    "geometry_sensitivity",
    "merge_sensitivity",
)
GRID_INSPECTION_PRESET_VALUES: dict[str, dict[str, int]] = {
    "soft": {
        "fill_sensitivity": 30,
        "debris_sensitivity": 40,
        "geometry_sensitivity": 20,
        "merge_sensitivity": 15,
        "disagreement_sensitivity": 25,
    },
    "balanced": {
        "fill_sensitivity": 60,
        "debris_sensitivity": 75,
        "geometry_sensitivity": 40,
        "merge_sensitivity": 35,
        "disagreement_sensitivity": 50,
    },
    "strict": {
        "fill_sensitivity": 90,
        "debris_sensitivity": 95,
        "geometry_sensitivity": 80,
        "merge_sensitivity": 85,
        "disagreement_sensitivity": 80,
    },
}
GRID_INSPECTION_FIXED_TUNING: tuple[tuple[str, int], ...] = tuple(
    (key, int(GRID_INSPECTION_PRESET_VALUES["balanced"][key])) for key in GRID_INSPECTION_TUNING_KEYS
)
# A cell cut by the frame edge is a flag on the object, not a defect type (decision Н5).
GRID_INSPECTION_ERROR_TYPE_OPTIONS = (
    ("grid_error.small_artifact", "small_artifact"),
    ("grid_error.broken_geometry", "broken_geometry"),
    ("grid_error.merged_contour", "merged_contour"),
    # Split cells and unknown pieces are broken geometry (cell_error_adapter): no boxes of their own.
    # After the classes: a broken cell that is also sparse keeps the colour of its class.
    ("grid_error.sparse_cell", "sparse_cell"),
    ("grid_error.class_conflict", "class_conflict"),
    ("grid_error.network_only", "network_only"),
    ("grid_error.conductor_zone", "conductor_zone"),
)
# A cell with several findings is shown (colour, type in the error list) by the first of them in this
# order. A sparse cell comes first: a lone cell is mostly of a wrong shape too (cut, short), and it is
# its loneliness that makes it suspicious; the other finding stays a reason of it, shown when the
# sparse type is switched off.
GRID_ERROR_DISPLAY_FIRST = ("sparse_cell",)


def grid_error_display_order() -> tuple[str, ...]:
    rest = tuple(str(value) for _label_key, value in GRID_INSPECTION_ERROR_TYPE_OPTIONS if value not in GRID_ERROR_DISPLAY_FIRST)
    return GRID_ERROR_DISPLAY_FIRST + rest


def grid_display_error_type(reasons, enabled=None) -> str | None:
    """The type a cell with these reasons is shown as; ``enabled``: only these types count."""

    present = {str(reason) for reason in reasons or ()}
    for error_type in grid_error_display_order():
        if error_type in present and (enabled is None or error_type in enabled):
            return error_type
    return None


# Shown as a frame over the fill of the cell's other finding (the colour layer of the comparison).
# The exported error picture has its own rule: one picture per layer, several errors of a cell as
# rings (core.grid_error_export.render_grid_error_image).
GRID_ERROR_FRAME_TYPES = ("sparse_cell",)

# The error picture is exported in layers, one picture per layer: what is wrong with the cell itself
# (its shape) and what makes it suspicious around it. A cell with errors of both kinds is in both
# pictures, each with its own colour: no error covers another. (key, folder of the export, types)
GRID_ERROR_LAYER_GEOMETRY = "geometry"
GRID_ERROR_LAYER_SURROUNDINGS = "surroundings"
GRID_ERROR_LAYERS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (GRID_ERROR_LAYER_GEOMETRY, "Геометрия", ("small_artifact", "broken_geometry", "merged_contour")),
    (GRID_ERROR_LAYER_SURROUNDINGS, "Окружение", ("sparse_cell", "class_conflict", "network_only")),
)


def grid_error_layer(error_type: str) -> str:
    """Layer of an error type; a type of no layer (findings of older runs) is of the cell's shape."""

    for key, _folder, types in GRID_ERROR_LAYERS:
        if str(error_type) in types:
            return key
    return GRID_ERROR_LAYER_GEOMETRY


def grid_error_layers_of(types) -> list[tuple[str, str, tuple[str, ...]]]:
    """(key, folder, types) of the layers these types fall into, in the layers' order; only the given
    types, and only layers with at least one of them."""

    chosen = [str(item) for item in types or () if str(item)]
    layers = []
    for key, folder, _types in GRID_ERROR_LAYERS:
        own = tuple(item for item in chosen if grid_error_layer(item) == key)
        if own:
            layers.append((key, folder, own))
    return layers


def sparse_frame_width(width: float, height: float) -> int:
    """Width of the frame of a sparse cell, in image pixels: thick, inside the cell's box."""

    return int(max(3, min(6, round(min(float(width), float(height)) / 6.0))))


def grid_fill_and_frame(reasons, enabled=None) -> tuple[str | None, str | None]:
    """(type that fills the cell, type drawn as its frame); None when there is none of the kind.

    The fill is the first finding of the filter's order that is not a frame type; ``enabled``: only
    these types count.
    """

    present = {str(reason) for reason in reasons or ()}
    if enabled is not None:
        present &= {str(item) for item in enabled}
    frame = next((kind for kind in GRID_ERROR_FRAME_TYPES if kind in present), None)
    fill = next(
        (
            str(value)
            for _label_key, value in GRID_INSPECTION_ERROR_TYPE_OPTIONS
            if str(value) in present and str(value) not in GRID_ERROR_FRAME_TYPES
        ),
        None,
    )
    if fill is None:
        # A reason of older runs outside the filter (filled cells of the lattice analysis) still fills.
        fill = next((reason for reason in sorted(present) if reason not in GRID_ERROR_FRAME_TYPES), None)
    return fill, frame


# Types whose checkbox has a "grid_error.<type>_hint" tooltip.
GRID_ERROR_TYPE_HINTS = frozenset({"small_artifact", "sparse_cell", "conductor_zone"})
# Debris, geometry and merge keep their colours from the first versions; the sparse cell is bright
# lime, a colour no other mark has.
GRID_INSPECTION_ERROR_TYPE_COLORS = {
    "small_artifact": "#ec4899",
    "broken_geometry": "#38bdf8",
    "merged_contour": "#a855f7",
    "sparse_cell": "#a3e635",
    "class_conflict": "#e11d48",
    "network_only": "#14b8a6",
    "conductor_zone": "#64748b",
}


def grid_inspection_error_type_color(error_type: str) -> QColor:
    return QColor(GRID_INSPECTION_ERROR_TYPE_COLORS.get(str(error_type), "#94a3b8"))


_ERROR_TYPE_ICONS: dict[tuple[str, int], QIcon] = {}


def grid_inspection_error_type_icon(error_type: str, *, size: int = 12) -> QIcon:
    """A square of the type's colour. Made once per type and size: the error list sets one on each
    of up to a thousand rows at every refresh."""

    side = max(8, int(size))
    key = (str(error_type), side)
    icon = _ERROR_TYPE_ICONS.get(key)
    if icon is None:
        pixmap = QPixmap(side, side)
        pixmap.fill(grid_inspection_error_type_color(error_type))
        icon = _ERROR_TYPE_ICONS[key] = QIcon(pixmap)
    return icon


def apply_class_conflict_checkbox(checkbox, *, available: bool, user_wants: bool, tooltip: str) -> None:
    """Enable the 1∩0 checkbox only after that operation has a result for this frame."""

    previous = checkbox.blockSignals(True)
    checkbox.setEnabled(bool(available))
    checkbox.setChecked(bool(user_wants) if available else False)
    checkbox.setToolTip("" if available else str(tooltip))
    checkbox.blockSignals(previous)


GRID_INSPECTION_DEFAULT_ERROR_TYPES = tuple(
    reason
    for reason in GRID_DAMAGE_REASON_TYPES
    if reason in {value for _label_key, value in GRID_INSPECTION_ERROR_TYPE_OPTIONS}
    and reason
    not in {
        # A cell cut by the frame edge is not a defect until the operator turns this layer on.
        "edge_clipped_cell",
    }
) + ("network_only",)  # Not a reason of the cell analysis: pairs of one cell class give it.
DEFAULT_ANALYSIS_MODE = INTER_MODEL_ANALYSIS_MODE
DEFAULT_METRIC_SCOPE = ""
DEFAULT_MATRIX_LAYOUT_MODE = "indexed_grid"
DEFAULT_MATRIX_SCORE_VIEW_MODE = "relative"
# Cell-inspection matrix fill: cell-defect damage vs dirt peak (display only).
GRID_MATRIX_FILL_ERRORS = "errors"
GRID_MATRIX_FILL_DIRT = "dirt"
DEFAULT_GRID_MATRIX_FILL_MODE = GRID_MATRIX_FILL_ERRORS
DEFAULT_COMPARISON_TARGET = ComparisonTarget.OUTPUTS.value
DEFAULT_TOTAL_FRAMES = 10000
DEFAULT_FRAMES_PER_ROW = 100
DEFAULT_MATRIX_ROWS = 100
DEFAULT_MATRIX_COLUMNS = 100
DEFAULT_TOP_K_EXPORT = 32
DEFAULT_EXPORT_PERCENT = 10
DEFAULT_EXPORT_PERCENTILE = 90
DEFAULT_EXPORT_NEIGHBOR_RADIUS = 1
DEFAULT_EXPORT_SELECTION_MODE = "count"
DEFAULT_FILTER_TO_EXPORT_CANDIDATES = False
DEFAULT_GEOMETRY_MODE = GeometryMode.MASK.value
DEFAULT_MASK_THRESHOLD = 0.5
DEFAULT_BOUNDARY_RADIUS = 1
DEFAULT_POLYGON_COMPARE_PROFILE = "balanced"
DEFAULT_CONFIDENCE_UNCERTAINTY_DELTA = 0.10
DEFAULT_CONFIDENCE_UNCERTAINTY_PROFILE = "standard"
DEFAULT_SINGLE_RESULT_SENSITIVITY = "balanced"
DEFAULT_POINT_MATCH_RADIUS = 3.0
DEFAULT_POINT_CONFIDENCE_RADIUS = 3
DEFAULT_POINT_EXTRACTION_MODE = 'component_centroids'
DEFAULT_POLYGON_CONFIDENCE_SUMMARY = 'weighted'
DEFAULT_WINDOW_WIDTH = 1500
DEFAULT_WINDOW_HEIGHT = 920
NORMALIZATION_EPSILON = 1e-9

TOTAL_FRAMES_RANGE = (0, 10_000_000)
FRAMES_PER_ROW_RANGE = (0, 100_000)
MATRIX_ROWS_RANGE = (1, 100_000)
MATRIX_COLUMNS_RANGE = (1, 100_000)
THUMBNAIL_SIZE_RANGE = (2, 128)
BOUNDARY_RADIUS_RANGE = (1, 16)
POINT_MATCH_RADIUS_RANGE = (1.0, 64.0)
POINT_CONFIDENCE_RADIUS_RANGE = (1, 16)
MASK_THRESHOLD_RANGE = (0.0, 1.0)
POLYGON_COMPARE_PROFILE_OPTIONS = (
    ("polygon_compare_profile.lenient", "lenient"),
    ("polygon_compare_profile.balanced", "balanced"),
    ("polygon_compare_profile.strict", "strict"),
)
COMPARISON_TARGET_OPTIONS = (
    ("comparison_target.outputs", ComparisonTarget.OUTPUTS.value),
    ("comparison_target.confidence", ComparisonTarget.CONFIDENCE.value),
    ("comparison_target.both", ComparisonTarget.BOTH.value),
)
POLYGON_COMPARE_PROFILE_VALUES = {
    "lenient": (0.45, 1),
    "balanced": (0.50, 1),
    "strict": (0.60, 2),
}
EXPORT_TOP_K_RANGE = (1, 10000)
EXPORT_PERCENT_RANGE = (1, 100)
EXPORT_PERCENTILE_RANGE = (1, 100)
EXPORT_NEIGHBOR_RANGE = (0, 16)
CONTROL_PANEL_SPLITTER_SIZES = (540, 960)
SETTINGS_LABEL_MIN_WIDTH = 120
METRIC_SETTINGS_LABEL_MIN_WIDTH = 140
METRIC_SETTINGS_COMBO_MIN_CONTENTS_LENGTH = 14
OVERVIEW_PANEL_MAX_WIDTH = 380
FOLDER_BUTTON_SIZE = 20
FOLDER_ROW_MIN_HEIGHT = 42
CARD_CONTENT_SPACING = 3
GRADIENT_PREVIEW_MIN_HEIGHT = 22
GRADIENT_RANGE_SELECTOR_MIN_HEIGHT = 60

MATRIX_CELL_GAP = 1
MATRIX_SCENE_PADDING = 4
MATRIX_MIN_CELL_SIZE = 2
MATRIX_MIN_SCALE = 0.05
MATRIX_MAX_SCALE = 64.0
SELECTION_BLINK_INTERVAL_MS = 400
MATRIX_SELECTED_BLEND_RATIO = 0.45
VISIBLE_RECT_MIN_SIZE = 2.0
MATRIX_DEFAULT_PEN_WIDTH = 0.5
MATRIX_HOVER_PEN_WIDTH = 1.2
MATRIX_PROCESSING_PEN_WIDTH = 1.4
MATRIX_REFERENCE_PEN_WIDTH = 1.8

PERCENTILE_BAND_BOUNDS = (
    (0.0, 15.0),
    (15.0, 35.0),
    (35.0, 60.0),
    (60.0, 100.0),
)
PERCENTILE_BAND_LABELS = ("0-15", "15-35", "35-60", "60-100")
PERCENTILE_BAND_TITLES = ("P0-15", "P15-35", "P35-60", "P60-100")
PERCENTILE_BAND_COLORS = ("#8c2f39", "#a75d12", "#6f7a18", "#1f5f3b")

MINIMAP_MIN_SIZE = (160, 160)
MINIMAP_FRAME_MARGIN = 6
MINIMAP_PROCESSING_TRIANGLE_HALF_WIDTH = 2.0
MINIMAP_PROCESSING_TRIANGLE_HEIGHT = 2.0
MINIMAP_REFERENCE_MARKER_SIDE = 3.0
MINIMAP_REFERENCE_PEN_WIDTH = 1.2
MINIMAP_SELECTED_OUTLINE_WIDTH = 1.5
MINIMAP_SELECTED_RADIUS_ON = 4.0
MINIMAP_SELECTED_RADIUS_OFF = 2.5

PANEL_BACKGROUND = QColor(37, 37, 38)
PANEL_TEXT = QColor(235, 235, 235)
SUBDUED_TEXT_COLOR = QColor(120, 120, 120)
MATRIX_BACKGROUND = QColor(30, 30, 30)
MATRIX_BACKGROUND_ALT = QColor(52, 52, 52)
# Frames outside the shown set keep their colour at this strength.
NON_PARTICIPATING_OPACITY = 0.28
PENDING_DROP_PULSE_MS = 450
DEFAULT_BORDER = QColor(70, 70, 70)
HOVER_BORDER = QColor(255, 220, 120)
PROCESSING_BORDER = QColor(255, 170, 0)
PROCESSING_FILL = QColor(255, 170, 0)
REFERENCE_BORDER = QColor(80, 210, 255)
SELECTED_BLINK_COLOR = QColor(255, 255, 255)
MINIMAP_SELECTED_COLOR = QColor(255, 255, 255)

GRADIENT_PRESETS = {
    # Default sequential palette remains readable with common color-vision deficiencies.
    "accessible_blue_amber": (
        (0.0, (77, 45, 115)),
        (0.22, (54, 92, 141)),
        (0.48, (45, 139, 142)),
        (0.72, (132, 171, 103)),
        (1.0, (244, 190, 74)),
    ),
    # Retained for backward-compatible persisted settings.
    "traffic_lights": (
        (0.0, (186, 0, 0)),
        (0.18, (233, 74, 0)),
        (0.42, (255, 196, 0)),
        (0.68, (168, 228, 0)),
        (1.0, (0, 255, 96)),
    ),
    "red_white_blue": (
        (0.0, (142, 30, 45)),
        (0.25, (207, 79, 83)),
        (0.5, (238, 232, 220)),
        (0.75, (86, 151, 197)),
        (1.0, (31, 78, 121)),
    ),
    "grayscale": (
        (0.0, (38, 43, 49)),
        (0.35, (91, 101, 111)),
        (0.7, (173, 181, 189)),
        (1.0, (245, 247, 250)),
    ),
}
GRADIENT_LABELS = {
    "accessible_blue_amber": "matrix.gradient.accessible",
    "traffic_lights": "matrix.gradient.traffic",
    "red_white_blue": "matrix.gradient.diverging",
    "grayscale": "matrix.gradient.grayscale",
}

GEOMETRY_MODE_OPTIONS = (
    (GeometryMode.MASK.label, GeometryMode.MASK.value),
    (GeometryMode.POINT.label, GeometryMode.POINT.value),
    (GeometryMode.AUTO.label, GeometryMode.AUTO.value),
)

POLYGON_CONFIDENCE_SUMMARY_OPTIONS = (
    ('polygon_confidence_summary.weighted', 'weighted'),
    ('polygon_confidence_summary.core', 'core'),
)

CONFIDENCE_UNCERTAINTY_PROFILE_OPTIONS = (
    ("confidence_delta_profile.soft", "soft"),
    ("confidence_delta_profile.standard", "standard"),
    ("confidence_delta_profile.strict", "strict"),
)

CONFIDENCE_UNCERTAINTY_PROFILE_VALUES = {
    "soft": 0.06,
    "standard": 0.10,
    "strict": 0.15,
}

SINGLE_RESULT_SENSITIVITY_OPTIONS = (
    ("single_result.sensitivity.soft", "soft"),
    ("single_result.sensitivity.balanced", "balanced"),
    ("single_result.sensitivity.strict", "strict"),
)

EXPORT_SELECTION_MODE_OPTIONS = (
    ("Worst frame count", "count"),
    ("Worst percent of frames", "percent"),
    ("Badness percentile threshold", "percentile"),
)

MATRIX_METRIC_GROUP_OPTIONS = (
    ("metric.group.overall", "overall"),
    ("metric.group.model_model", "model_model"),
)

MATRIX_METRIC_OPTIONS = (
    ("metric.overall_frame_score", "overall_frame_score", "overall"),
    ("metric.export_priority_score", "export_priority_score", "overall"),
    ("metric.model_model_score", "model_model_score", "model_model"),
    ("metric.disagreement_score", "disagreement_score", "model_model"),
)

MATRIX_SCORE_VIEW_OPTIONS = (
    ("matrix.score_view.relative", "relative"),
    ("matrix.score_view.absolute", "absolute"),
    ("matrix.score_view.percentile", "percentile"),
)

EXTEND_ROOT_OBJECT_NAME = "KarakalRoot"
EXTEND_LANGUAGE_BUTTON_OBJECT_NAME = "extendLanguageToggleButton"
EXTEND_WIDGET_STYLESHEET = """
#KarakalRoot { background-color: #15191f; color: #edf3fb; }
#KarakalRoot QWidget { background-color: #15191f; color: #edf3fb; }
#KarakalRoot QGroupBox { background-color: #1a2028; border: 1px solid #304050; border-radius: 10px; margin-top: 10px; padding: 10px; font-weight: 600; }
#KarakalRoot QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #d7e2ef; }
#KarakalRoot QListWidget, #KarakalRoot QTableWidget, #KarakalRoot QTableView, #KarakalRoot QHeaderView, #KarakalRoot QHeaderView::section, #KarakalRoot QTabWidget::pane, #KarakalRoot QScrollArea, #KarakalRoot QMenu, #KarakalRoot QMenuBar, #KarakalRoot QSplitter::handle { background-color: #11161d; color: #edf3fb; }
#KarakalRoot QListWidget { border: 1px solid #28384b; border-radius: 8px; outline: none; alternate-background-color: #18212b; }
#KarakalRoot QListWidget::item { background-color: #11161d; color: #edf3fb; border-radius: 6px; margin: 1px 0px; padding: 4px 6px; }
#KarakalRoot QListWidget::item:alternate { background-color: #18212b; color: #edf3fb; }
#KarakalRoot QListWidget::item:hover { background-color: #1d2a38; color: #edf3fb; }
#KarakalRoot QListWidget::item:selected { background-color: #275fbb; color: #ffffff; }
#KarakalRoot QListWidget::item:selected:alternate { background-color: #275fbb; color: #ffffff; }
#KarakalRoot QListWidget#folderList::item, #KarakalRoot QListWidget#folderList::item:hover, #KarakalRoot QListWidget#folderList::item:selected { background-color: transparent; padding: 0px; margin: 0px; }
#KarakalRoot QWidget#folderRow { background-color: #161d26; border: 2px solid #232f3c; border-radius: 8px; }
#KarakalRoot QWidget#folderRow:hover { border-color: #3a536d; }
#KarakalRoot QWidget#folderRow[selected="true"] { background-color: #19304d; border: 2px solid #4e90ff; }
#KarakalRoot QWidget#folderRowPart { background-color: transparent; }
#KarakalRoot QLabel#cellClassBadge { background-color: #24364d; color: #cfe2ff; border-radius: 9px; font-weight: 700; }
#KarakalRoot QPushButton[pairCell="true"] { min-height: 22px; padding: 1px 6px; border-radius: 6px; font-weight: 600; }
#KarakalRoot QPushButton[pairCell="true"][selected="true"] { background-color: #19304d; border: 2px solid #4e90ff; }
#KarakalRoot QTableWidget { border: 1px solid #28384b; border-radius: 8px; gridline-color: #30445a; outline: none; selection-background-color: #275fbb; selection-color: #ffffff; alternate-background-color: #11161d; }
#KarakalRoot QTableWidget QTableCornerButton::section { background-color: #18212b; border: 1px solid #30445a; }
#KarakalRoot QHeaderView::section { background-color: #18212b; color: #dfe8f2; border: 1px solid #30445a; padding: 4px; font-weight: 600; }
#KarakalRoot QLineEdit, #KarakalRoot QComboBox, #KarakalRoot QSpinBox, #KarakalRoot QDoubleSpinBox { background-color: #10151c; border: 1px solid #30445a; border-radius: 8px; padding: 6px 10px; min-height: 26px; }
#KarakalRoot QComboBox QAbstractItemView { background-color: #11161d; selection-background-color: #275fbb; selection-color: #ffffff; }
#KarakalRoot QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: center right; width: 22px; border: none; background: transparent; }
#KarakalRoot QSpinBox::up-button, #KarakalRoot QSpinBox::down-button, #KarakalRoot QDoubleSpinBox::up-button, #KarakalRoot QDoubleSpinBox::down-button { width: 18px; border: none; background: transparent; }
#KarakalRoot QLabel, #KarakalRoot QCheckBox, #KarakalRoot QRadioButton { background-color: transparent; }
#KarakalRoot QComboBox QAbstractItemView::item:disabled { color: #6f7a86; background-color: #11161d; }
#KarakalRoot QPushButton { background-color: #111a24; border: 1px solid #30445a; border-radius: 6px; padding: 4px 8px; color: #edf3fb; }
#KarakalRoot QPushButton:hover { background-color: #1d2a38; border-color: #46627f; }
#KarakalRoot QPushButton:checked { background-color: #2767c5; border-color: #4e90ff; color: #ffffff; }
#KarakalRoot QPushButton:disabled { color: #6f7a86; background-color: #161b22; border-color: #283541; }
#KarakalRoot QPushButton[runButton="true"] { min-height: 28px; padding: 3px 12px; border-radius: 8px; font-weight: 600; }
#KarakalRoot QPushButton[runState="go"] { background-color: #1f7a46; border-color: #2fa463; color: #ffffff; }
#KarakalRoot QPushButton[runState="go"]:hover { background-color: #26905a; }
#KarakalRoot QPushButton[runState="stale"] { background-color: #8a6424; border-color: #c08f3a; color: #fff3d6; }
#KarakalRoot QPushButton[runState="stale"]:hover { background-color: #a07530; }
#KarakalRoot QPushButton[runState="stop"] { background-color: #8c2f3c; border-color: #c24a5a; color: #ffffff; }
#KarakalRoot QPushButton[runState="stop"]:hover { background-color: #a33848; }
#KarakalRoot QPushButton[runState="paused"] { background-color: #8a6424; border-color: #c08f3a; color: #fff3d6; }
#KarakalRoot QPushButton[runState="blocked"] { background-color: #161b22; border-color: #283541; color: #6f7a86; }
#KarakalRoot QGroupBox#foldersGroup { margin-top: 0px; padding-top: 6px; }
#KarakalRoot QToolButton[railButton="true"] { min-width: 32px; max-width: 32px; min-height: 32px; max-height: 32px; border-radius: 8px; border: 1px solid #30445a; background-color: #1d2733; }
#KarakalRoot QToolButton[railButton="true"]:hover { background-color: #283342; }
#KarakalRoot QToolButton[runState="go"] { background-color: #1f7a46; border-color: #2fa463; }
#KarakalRoot QToolButton[runState="stale"], #KarakalRoot QToolButton[runState="paused"] { background-color: #8a6424; border-color: #c08f3a; }
#KarakalRoot QToolButton[runState="stop"] { background-color: #8c2f3c; border-color: #c24a5a; }
#KarakalRoot QToolButton[runState="blocked"] { background-color: #161b22; border-color: #283541; }
#KarakalRoot QWidget#sideRail { background-color: #11161d; border-right: 1px solid #28384b; }
#KarakalRoot QToolButton#sidebarToggle { border: none; padding: 2px 6px; background: transparent; }
#KarakalRoot QToolButton#sidebarToggle:hover { background-color: #1d2a38; border-radius: 6px; }
#KarakalRoot QPushButton[runButton="true"]:disabled { background-color: #161b22; border-color: #283541; color: #6f7a86; }
#KarakalRoot QToolButton[toolbarButton="true"] { background-color: #1e2630; border: 1px solid #314355; border-radius: 8px; padding: 4px; min-width: 28px; min-height: 28px; max-width: 28px; max-height: 28px; }
#KarakalRoot QToolButton[toolbarButton="true"]:hover { background-color: #283342; border-color: #46627f; }
#KarakalRoot QToolButton#extendLanguageToggleButton { background-color: #275fbb; border: 1px solid #3f7ee1; border-radius: 10px; padding: 6px 14px; min-width: 40px; font-weight: 700; }
#KarakalRoot QToolButton[folderAction="true"] { background-color: #1d2733; border: 1px solid #30445a; border-radius: 6px; padding: 0px; min-width: 22px; min-height: 22px; max-width: 22px; max-height: 22px; font-size: 11pt; font-weight: 700; color: #dfe8f2; }
#KarakalRoot QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #42607f; border-radius: 4px; background-color: #10151c; }
#KarakalRoot QCheckBox::indicator:checked { background-color: #3270d1; border-color: #4e90ff; }
#KarakalRoot QRadioButton::indicator { width: 14px; height: 14px; border: 1px solid #42607f; border-radius: 8px; background-color: #10151c; }
#KarakalRoot QRadioButton::indicator:checked { background-color: #4e90ff; border: 1px solid #9cc4ff; }
#KarakalRoot QProgressBar { border: 1px solid #30445a; border-radius: 6px; background-color: #10151c; text-align: center; }
#KarakalRoot QProgressBar::chunk { background-color: #3270d1; border-radius: 5px; }
#KarakalRoot QTabBar::tab { background-color: #17202a; color: #dfe8f2; border: 1px solid #30445a; padding: 6px 10px; }
#KarakalRoot QTabBar::tab:selected { background-color: #275fbb; color: #ffffff; border-color: #4e90ff; }
#KarakalRoot QTabBar::tab:!selected { background-color: #11161d; color: #b8c4d1; }
#KarakalRoot QScrollBar:vertical, #KarakalRoot QScrollBar:horizontal { background-color: #10151c; border: 1px solid #28384b; margin: 0px; }
#KarakalRoot QScrollBar:vertical { width: 14px; }
#KarakalRoot QScrollBar:horizontal { height: 14px; }
#KarakalRoot QScrollBar::handle:vertical, #KarakalRoot QScrollBar::handle:horizontal { background-color: #2f455d; border-radius: 5px; min-height: 24px; min-width: 24px; }
#KarakalRoot QScrollBar::handle:vertical:hover, #KarakalRoot QScrollBar::handle:horizontal:hover { background-color: #3f5f80; }
#KarakalRoot QScrollBar::add-line, #KarakalRoot QScrollBar::sub-line { background-color: #18212b; border: 1px solid #30445a; width: 14px; height: 14px; }
#KarakalRoot QScrollBar::add-page, #KarakalRoot QScrollBar::sub-page { background-color: #10151c; }
"""



def widget_stylesheet() -> str:
    """The main widget style sheet with arrow images for combo and spin boxes.

    Under Fusion a styled drop-down has no arrow of its own, so the arrows are bundled images;
    their path is known only at run time.
    """

    from .app_icon import karakal_resource_path

    down = karakal_resource_path("resources/icons/arrow_down.png")
    up = karakal_resource_path("resources/icons/arrow_up.png")
    collapsed = karakal_resource_path("resources/icons/chevron_right.png")
    expanded = karakal_resource_path("resources/icons/chevron_down.png")
    if down is None or up is None:
        return EXTEND_WIDGET_STYLESHEET
    down_url = down.as_posix()
    up_url = up.as_posix()
    root = f"#{EXTEND_ROOT_OBJECT_NAME}"
    sections = ""
    if collapsed is not None and expanded is not None:
        # Collapsible sections: a chevron in the title instead of a checkbox.
        sections = (
            f"{root} QGroupBox::indicator {{ width: 12px; height: 12px; border: none; background: transparent; }}\n"
            f'{root} QGroupBox::indicator:unchecked {{ image: url("{collapsed.as_posix()}"); }}\n'
            f'{root} QGroupBox::indicator:checked {{ image: url("{expanded.as_posix()}"); }}\n'
        )
    return EXTEND_WIDGET_STYLESHEET + sections + (
        f'{root} QComboBox::down-arrow, {root} QSpinBox::down-arrow, {root} QDoubleSpinBox::down-arrow '
        f'{{ image: url("{down_url}"); width: 10px; height: 6px; }}\n'
        f'{root} QSpinBox::up-arrow, {root} QDoubleSpinBox::up-arrow '
        f'{{ image: url("{up_url}"); width: 10px; height: 6px; }}\n'
        f'{root} QComboBox::down-arrow:disabled, {root} QSpinBox::down-arrow:disabled, '
        f'{root} QSpinBox::up-arrow:disabled {{ image: none; }}\n'
    )


# Backward-compatible lite aliases.
LITE_ROOT_OBJECT_NAME = EXTEND_ROOT_OBJECT_NAME
LITE_LANGUAGE_BUTTON_OBJECT_NAME = EXTEND_LANGUAGE_BUTTON_OBJECT_NAME
LITE_WIDGET_STYLESHEET = EXTEND_WIDGET_STYLESHEET
