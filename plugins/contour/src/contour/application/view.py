from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from kraken_core.theme import apply_app_theme, normalize_theme
from PyQt6.QtCore import QSize, Qt, QTimer
from PyQt6.QtGui import QAction, QActionGroup, QCloseEvent, QDragEnterEvent, QDropEvent, QIcon, QKeySequence
from PyQt6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMenuBar,
    QSizePolicy,
    QStatusBar,
    QToolBar,
    QWidget,
)

from ..__version__ import __version__
from ..infrastructure import WidgetAppearanceSettingsStore, WidgetWindowSettingsStore
from ..ui.editor_icons import refresh_editor_icons
from ..ui.preferences_dialog import ContourPreferencesDialog
from ..updater import create_contour_update_controller
from ..widget import PolygonExtractionWidget
from .styles import resolve_style_path

WINDOW_SCREEN_MARGIN_PX = 32
MIN_INITIAL_WINDOW_WIDTH = 640
MIN_INITIAL_WINDOW_HEIGHT = 420
DEFAULT_PANEL_DOCK_MIN_WIDTH = 260
DEFAULT_RIGHT_DOCK_MIN_WIDTH = 240
CONTOUR_ENABLE_WORK_SIMULATION = True


def _should_schedule_startup_update_check() -> bool:
    disabled_flag = str(os.getenv("CONTOUR_DISABLE_AUTO_UPDATE_CHECK", "") or "").strip().lower()
    if disabled_flag in {"1", "true", "yes", "on"}:
        return False
    return not bool(os.getenv("PYTEST_CURRENT_TEST"))


def _required_qt_object[QtObjectT](value: QtObjectT | None, description: str) -> QtObjectT:
    if value is None:
        raise RuntimeError(f"Qt did not create {description}")
    return value


def _try_apply_app_icon(window: QMainWindow) -> None:
    icon_path = resolve_style_path("icons", "icon.png")
    if icon_path.exists():
        window.setWindowIcon(QIcon(str(icon_path)))


def _bounded_initial_window_size(
    width: int,
    height: int,
    available_width: int,
    available_height: int,
) -> QSize:
    max_width = max(320, int(available_width) - WINDOW_SCREEN_MARGIN_PX)
    max_height = max(240, int(available_height) - WINDOW_SCREEN_MARGIN_PX)

    def _clamp(requested: int, preferred_minimum: int, maximum: int) -> int:
        requested = max(1, int(requested))
        if maximum < preferred_minimum:
            return maximum
        return min(max(requested, preferred_minimum), maximum)

    return QSize(
        _clamp(width, MIN_INITIAL_WINDOW_WIDTH, max_width),
        _clamp(height, MIN_INITIAL_WINDOW_HEIGHT, max_height),
    )


def _main_menu_bar(window: QMainWindow) -> QMenuBar:
    return _required_qt_object(window.menuBar(), "main menu bar")


def _status_bar(window: QMainWindow) -> QStatusBar:
    return _required_qt_object(window.statusBar(), "status bar")


def _add_menu(parent: QMenuBar | QMenu, title: str) -> QMenu:
    return _required_qt_object(parent.addMenu(title), "menu")


def _add_action(menu: QMenu, text: str) -> QAction:
    return _required_qt_object(menu.addAction(text), "menu action")


def _dock_toggle_action(dock: QDockWidget) -> QAction:
    return _required_qt_object(dock.toggleViewAction(), "dock toggle action")


class ContourMainView(QMainWindow):
    # Bumped when the default dock layout changes so old saved layouts are ignored.
    WINDOW_STATE_VERSION = 2

    def __init__(
        self,
        appearance_settings_store: WidgetAppearanceSettingsStore | None = None,
        window_settings_store: WidgetWindowSettingsStore | None = None,
    ) -> None:
        super().__init__()
        self._presenter: Any | None = None
        self._theme = "dark"
        self._appearance_settings_store = appearance_settings_store
        self._window_settings_store = window_settings_store or WidgetWindowSettingsStore()
        self._window_layout_restored = False
        self._update_controller = None
        self._update_menu_action = None
        self._widget = PolygonExtractionWidget(self)
        self._widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCentralWidget(self._widget)
        self.setAcceptDrops(True)
        self._selection_status_label = QLabel("")
        _status_bar(self).addPermanentWidget(self._selection_status_label)
        self._widget.selectionStatusChanged.connect(self.set_selection_status)
        menu_bar = _main_menu_bar(self)
        self._file_menu = _add_menu(menu_bar, "")
        self._new_project_action = _add_action(self._file_menu, "")
        self._new_project_action.triggered.connect(lambda _checked=False: self._widget.reset_project())
        self._file_menu.addSeparator()
        self._load_images_folder_action = _add_action(self._file_menu, "")
        self._load_images_folder_action.setObjectName("loadImagesFolderAction")
        self._load_images_folder_action.triggered.connect(lambda _checked=False: self._widget._select_input_directory())
        self._load_image_files_action = _add_action(self._file_menu, "")
        self._load_image_files_action.setObjectName("loadImageFilesAction")
        self._load_image_files_action.triggered.connect(lambda _checked=False: self._widget._select_input_image_files())
        self._load_vectors_folder_action = _add_action(self._file_menu, "")
        self._load_vectors_folder_action.setObjectName("loadVectorsFolderAction")
        self._load_vectors_folder_action.triggered.connect(lambda _checked=False: self._widget._select_cif_directory())
        self._load_vector_files_action = _add_action(self._file_menu, "")
        self._load_vector_files_action.setObjectName("loadVectorFilesAction")
        self._load_vector_files_action.triggered.connect(lambda _checked=False: self._widget._merge_cif_files_dialog())
        self._clear_vectors_action = _add_action(self._file_menu, "")
        self._clear_vectors_action.setObjectName("clearVectorsAction")
        self._clear_vectors_action.triggered.connect(lambda _checked=False: self._widget.clear_all_loaded_vectors())
        self._refresh_files_action = _add_action(self._file_menu, "")
        self._refresh_files_action.setObjectName("refreshFilesAction")
        self._refresh_files_action.triggered.connect(lambda _checked=False: self._widget.refresh_image_list())
        self._file_menu.addSeparator()
        self._select_output_directory_action = _add_action(self._file_menu, "")
        self._select_output_directory_action.setObjectName("selectOutputDirectoryAction")
        self._select_output_directory_action.triggered.connect(
            lambda _checked=False: self._widget._select_output_directory()
        )
        self._select_dataset_directory_action = _add_action(self._file_menu, "")
        self._select_dataset_directory_action.setObjectName("selectDatasetDirectoryAction")
        self._select_dataset_directory_action.triggered.connect(
            lambda _checked=False: self._widget._select_dataset_directory()
        )
        self._refresh_file_menu()
        self._view_menu = _add_menu(menu_bar, "")
        self._files_dock = self._create_panel_dock("filesDock", self._widget._take_files_panel())
        # Apply the initial inspection mode to the tabs remaining after Files is docked.
        self._editor_tools_toolbar = self._create_editor_tools_toolbar()
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self._editor_tools_toolbar)
        paths_panel = self._widget._take_paths_panel()
        paths_panel.setParent(self._widget)
        paths_panel.hide()
        self._pipeline_dock = self._create_panel_dock("pipelineDock", self._widget._take_pipeline_panel())
        self._recognition_dock = self._create_panel_dock("recognitionDock", self._widget._take_recognition_panel())
        self._run_dock = self._create_panel_dock("runDock", self._widget._take_run_panel())
        self._thumbnail_matrix_dock = self._create_panel_dock(
            "thumbnailMatrixDock",
            self._widget._take_thumbnail_matrix_panel(),
        )
        # Left to right follows the workflow: data -> editor -> settings, with
        # "Run & save" always visible under the settings.
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self._files_dock)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self._thumbnail_matrix_dock)
        self.splitDockWidget(self._files_dock, self._thumbnail_matrix_dock, Qt.Orientation.Vertical)
        self._files_dock.raise_()
        # Split first, then tabify: splitting a tabified dock would add a tab.
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self._recognition_dock)
        self.splitDockWidget(self._recognition_dock, self._run_dock, Qt.Orientation.Vertical)
        self.tabifyDockWidget(self._recognition_dock, self._pipeline_dock)
        self._recognition_dock.raise_()
        self._widget._sync_files_panel_minimum_width()
        self._files_toggle_action = _dock_toggle_action(self._files_dock)
        self._pipeline_toggle_action = _dock_toggle_action(self._pipeline_dock)
        self._recognition_toggle_action = _dock_toggle_action(self._recognition_dock)
        self._run_toggle_action = _dock_toggle_action(self._run_dock)
        self._thumbnail_matrix_toggle_action = _dock_toggle_action(self._thumbnail_matrix_dock)
        self._thumbnail_matrix_toggle_action.triggered.connect(self._on_thumbnail_matrix_toggle_triggered)
        if hasattr(self._widget, "show_frame_matrix_checkbox"):
            self._widget.show_frame_matrix_checkbox.stateChanged.connect(self._sync_thumbnail_matrix_dock_visibility)
        self._pipeline_dock.setWindowTitle("Pipeline")
        self._pipeline_toggle_action.setText("Pipeline")
        self._run_dock.setWindowTitle("Run")
        self._run_toggle_action.setText("Run")
        self._view_menu.addAction(self._files_toggle_action)
        self._view_menu.addAction(self._thumbnail_matrix_toggle_action)
        self._view_menu.addAction(self._recognition_toggle_action)
        self._view_menu.addAction(self._pipeline_toggle_action)
        self._view_menu.addAction(self._run_toggle_action)
        self._view_menu.addSeparator()
        self._sync_thumbnail_matrix_dock_visibility()
        self._theme_menu = self._build_theme_menu()
        self._view_menu.addMenu(self._theme_menu)
        self._language_menu = self._build_language_menu()
        self._view_menu.addMenu(self._language_menu)
        self._tools_menu = _add_menu(menu_bar, "")
        self._fix_internal_contours_action = _add_action(self._tools_menu, "")
        self._fix_internal_contours_action.triggered.connect(
            lambda _checked=False: self._widget._fix_internal_contours_all_cifs()
        )
        self._work_simulation_action = _add_action(self._tools_menu, "")
        self._work_simulation_action.setVisible(CONTOUR_ENABLE_WORK_SIMULATION)
        self._work_simulation_action.triggered.connect(lambda _checked=False: self._widget._toggle_work_simulation())
        self._tools_menu.addSeparator()
        self._preferences_dialog = ContourPreferencesDialog(self._widget, self)
        self._preferences_action = _add_action(self._tools_menu, "")
        self._preferences_action.setObjectName("preferencesAction")
        self._preferences_action.setShortcut(QKeySequence("Ctrl+,"))
        self._preferences_action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
        self._preferences_action.setMenuRole(QAction.MenuRole.PreferencesRole)
        self._preferences_action.triggered.connect(lambda _checked=False: self._preferences_dialog.open_preferences())
        self._widget.workSimulationActiveChanged.connect(self._refresh_work_simulation_action)
        self._help_menu = _add_menu(menu_bar, self._widget.help_menu_title())
        self._widget.attach_help_menu(self._help_menu)
        self._update_controller = create_contour_update_controller(self)
        self._attach_update_menu_action()
        self._refresh_view_and_tools_menus()
        _try_apply_app_icon(self)
        self._pending_window_layout_restore = True
        self._pending_persisted_session_restore = False
        self._persisted_session_restore_scheduled = False
        if _should_schedule_startup_update_check():
            QTimer.singleShot(0, lambda: self._update_controller.check_for_updates(manual=False))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if getattr(self, "_pending_window_layout_restore", False):
            self._pending_window_layout_restore = False
            self._window_layout_restored = self._restore_window_layout()
            if not self._window_layout_restored:
                QTimer.singleShot(0, self._apply_default_dock_layout)
        self._schedule_persisted_session_restore_after_show()

    @property
    def widget(self) -> PolygonExtractionWidget:
        return self._widget

    def _create_panel_dock(self, object_name: str, panel: QWidget) -> QDockWidget:
        dock = QDockWidget("", self)
        dock.setObjectName(object_name)
        minimum_width = self._minimum_width_for_panel_dock(object_name)
        dock.setMinimumWidth(minimum_width)
        panel.setMinimumWidth(max(panel.minimumWidth(), minimum_width))
        dock.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
            | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )
        dock.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        dock.setWidget(panel)
        return dock

    def _create_editor_tools_toolbar(self) -> QToolBar:
        toolbar = QToolBar("Инструменты", self)
        toolbar.setObjectName("editorToolsToolbar")
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.setAllowedAreas(Qt.ToolBarArea.TopToolBarArea)
        toolbar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        tools_widget = self._widget.editor_toolbar_scroll
        if self._widget.visual_panel.layout() is not None:
            self._widget.visual_panel.layout().removeWidget(tools_widget)
        tools_widget.setMinimumWidth(0)
        tools_widget.setMaximumWidth(16_777_215)
        tools_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.inspection_tools = QComboBox()
        self.inspection_tools.setAccessibleName("Рабочая панель")
        self.inspection_tools.addItems(["Contour", "Аномалии топологии", "Локальная цепь", "Элементы"])
        row = QWidget(toolbar)
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(6)
        row_layout.addWidget(self.inspection_tools, 0, Qt.AlignmentFlag.AlignTop)
        row_layout.addWidget(tools_widget, 1)
        self.inspection_tools.setFixedHeight(self._widget._toolbar_button_size_px())
        toolbar.addWidget(row)

        def switch(label):
            widget = self._widget
            panel = widget.topology_panel
            tools_widget.setVisible(label == "Contour")
            review = label in ("Аномалии топологии", "Локальная цепь")
            if review:
                panel.trace_mode.setChecked(label == "Локальная цепь")
            else:
                panel.deactivate()
            for name, enabled in (("topology_panel", review), ("elements_panel", label == "Элементы")):
                page = getattr(widget, name, None)
                if page is not None:
                    widget.right_tabs.setTabVisible(widget.right_tabs.indexOf(page), enabled)
            if label != "Contour":
                target = panel if review else widget.elements_panel
                widget.right_tabs.show()
                widget.right_tabs.setCurrentWidget(target)
            else:
                widget.right_tabs.setVisible(any(widget.right_tabs.isTabVisible(i)
                                                 for i in range(widget.right_tabs.count())))
        self.inspection_tools.currentTextChanged.connect(switch)
        def trace_toggled(enabled):
            if self.inspection_tools.currentText() in ("Аномалии топологии", "Локальная цепь"):
                self.inspection_tools.setCurrentText("Локальная цепь" if enabled else "Аномалии топологии")
        self._widget.topology_panel.trace_mode.toggled.connect(trace_toggled)
        switch("Contour")
        return toolbar

    @staticmethod
    def _minimum_width_for_panel_dock(object_name: str) -> int:
        if object_name == "recognitionDock":
            return 420
        if object_name in {"filesDock", "thumbnailMatrixDock", "runDock"}:
            return DEFAULT_RIGHT_DOCK_MIN_WIDTH
        return DEFAULT_PANEL_DOCK_MIN_WIDTH

    def _apply_default_dock_layout(self) -> None:
        horizontal_docks = [
            dock
            for dock in (
                self._pipeline_dock,
                self._recognition_dock,
                self._files_dock,
                self._thumbnail_matrix_dock,
                self._run_dock,
            )
            if dock.isVisible() and not dock.isFloating() and self.dockWidgetArea(dock) != Qt.DockWidgetArea.NoDockWidgetArea
        ]
        if horizontal_docks:
            self.resizeDocks(
                horizontal_docks,
                [max(1, dock.minimumWidth()) for dock in horizontal_docks],
                Qt.Orientation.Horizontal,
            )
        def docked(*docks: QDockWidget) -> list[QDockWidget]:
            return [dock for dock in docks if dock.isVisible() and not dock.isFloating()]

        data_docks = docked(self._files_dock, self._thumbnail_matrix_dock)
        if len(data_docks) > 1:
            self.resizeDocks(data_docks, [3, 2], Qt.Orientation.Vertical)
        settings_dock = self._recognition_dock if self._recognition_dock.isVisible() else self._pipeline_dock
        settings_docks = docked(settings_dock, self._run_dock)
        if len(settings_docks) > 1:
            self.resizeDocks(settings_docks, [2, 1], Qt.Orientation.Vertical)

    def _restore_window_layout(self) -> bool:
        geometry, state = self._window_settings_store.load()
        if geometry.isEmpty() or state.isEmpty():
            return False
        geometry_restored = self.restoreGeometry(geometry)
        state_restored = self.restoreState(state, self.WINDOW_STATE_VERSION)
        return bool(geometry_restored and state_restored)

    def _save_window_layout(self) -> None:
        self._window_settings_store.save(
            self.saveGeometry(),
            self.saveState(self.WINDOW_STATE_VERSION),
        )

    def _on_thumbnail_matrix_toggle_triggered(self, checked: bool) -> None:
        if not self._widget._frame_matrix_enabled():
            self._thumbnail_matrix_dock.hide()
            self._thumbnail_matrix_toggle_action.setChecked(False)
            return
        if checked:
            self._restore_thumbnail_matrix_dock()

    def _restore_thumbnail_matrix_dock(self) -> None:
        if not self._widget._frame_matrix_enabled():
            return
        dock = self._thumbnail_matrix_dock
        files_area = self.dockWidgetArea(self._files_dock)
        if files_area == Qt.DockWidgetArea.NoDockWidgetArea:
            files_area = Qt.DockWidgetArea.LeftDockWidgetArea
        if dock.isFloating():
            dock.setFloating(False)
        self.addDockWidget(files_area, dock)
        self.splitDockWidget(self._files_dock, dock, Qt.Orientation.Vertical)
        dock.show()
        dock.raise_()
        QTimer.singleShot(0, self._apply_default_dock_layout)

    def _sync_thumbnail_matrix_dock_visibility(self, *_args) -> None:
        if self._widget._frame_matrix_enabled():
            self._restore_thumbnail_matrix_dock()
            self._thumbnail_matrix_toggle_action.setEnabled(True)
            self._thumbnail_matrix_toggle_action.setChecked(True)
        else:
            self._thumbnail_matrix_dock.hide()
            self._thumbnail_matrix_toggle_action.setChecked(False)
            self._thumbnail_matrix_toggle_action.setEnabled(False)

    def _build_theme_menu(self) -> QMenu:
        menu = QMenu("", self)
        self._theme_action_group = QActionGroup(self)
        self._theme_action_group.setExclusive(True)
        self._theme_dark_action = QAction("", self)
        self._theme_dark_action.setCheckable(True)
        self._theme_dark_action.setData("dark")
        self._theme_light_action = QAction("", self)
        self._theme_light_action.setCheckable(True)
        self._theme_light_action.setData("light")
        for action in (self._theme_dark_action, self._theme_light_action):
            self._theme_action_group.addAction(action)
            menu.addAction(action)
        self._theme_dark_action.triggered.connect(lambda _checked=False: self.apply_theme("dark"))
        self._theme_light_action.triggered.connect(lambda _checked=False: self.apply_theme("light"))
        self._sync_theme_actions()
        return menu

    def _build_language_menu(self) -> QMenu:
        menu = QMenu("", self)
        self._language_action_group = QActionGroup(self)
        self._language_action_group.setExclusive(True)
        self._language_ru_action = QAction("", self)
        self._language_ru_action.setCheckable(True)
        self._language_ru_action.setData("ru")
        self._language_en_action = QAction("", self)
        self._language_en_action.setCheckable(True)
        self._language_en_action.setData("en")
        for action in (self._language_ru_action, self._language_en_action):
            self._language_action_group.addAction(action)
            menu.addAction(action)
        self._language_ru_action.triggered.connect(lambda _checked=False: self.set_ui_language("ru"))
        self._language_en_action.triggered.connect(lambda _checked=False: self.set_ui_language("en"))
        self._sync_language_actions()
        return menu

    def apply_theme(self, theme: str) -> None:
        self._theme = apply_app_theme(theme)
        self._widget._ui_theme = self._theme
        refresh_editor_icons(self._widget)
        if hasattr(self._widget, "_refresh_image_list_item_states"):
            self._widget._refresh_image_list_item_states()
        if self._appearance_settings_store is not None:
            self._appearance_settings_store.save_theme(self._theme)
        self._sync_theme_actions()

    def _sync_theme_actions(self) -> None:
        theme = normalize_theme(self._theme)
        if hasattr(self, "_theme_dark_action"):
            self._theme_dark_action.setChecked(theme == "dark")
        if hasattr(self, "_theme_light_action"):
            self._theme_light_action.setChecked(theme == "light")

    def _sync_language_actions(self) -> None:
        language = getattr(self._widget, "_ui_language", "ru")
        if hasattr(self, "_language_ru_action"):
            self._language_ru_action.setChecked(language == "ru")
        if hasattr(self, "_language_en_action"):
            self._language_en_action.setChecked(language == "en")

    def set_presenter(self, presenter: Any) -> None:
        self._presenter = presenter

    def set_window_title(self, title: str) -> None:
        versioned_title = f"{title} {__version__}" if __version__ not in title else title
        self.setWindowTitle(versioned_title)

    def resize_window(self, width: int, height: int) -> None:
        if self._window_layout_restored:
            return
        screen = self.screen()
        if screen is None:
            self.resize(width, height)
            return
        available = screen.availableGeometry()
        self.resize(
            _bounded_initial_window_size(
                width,
                height,
                available.width(),
                available.height(),
            )
        )
        QTimer.singleShot(0, self._apply_default_dock_layout)

    def set_ui_language(self, language: str) -> None:
        self._widget.set_ui_language(language)
        if self._appearance_settings_store is not None:
            self._appearance_settings_store.save_language(getattr(self._widget, "_ui_language", language))
        self._attach_update_menu_action()
        self._refresh_file_menu()
        self._refresh_view_and_tools_menus()
        self._help_menu.setTitle(self._widget.help_menu_title())
        self._sync_language_actions()

    def _attach_update_menu_action(self) -> None:
        if self._update_controller is None:
            return
        language = getattr(self._widget, "_ui_language", "ru")
        is_ru = language == "ru"
        check_text = "Проверить обновления" if is_ru else "Check for updates"
        submenu_title = "Обновление" if is_ru else "Update"
        existing_menu = None
        for action in self._help_menu.actions():
            submenu = action.menu()
            if submenu is not None and submenu.objectName() == "contourUpdateMenu":
                existing_menu = submenu
                break
        if existing_menu is not None:
            existing_menu.setTitle(submenu_title)
            existing_action = None
            for action in existing_menu.actions():
                if action.objectName() == "contourCheckUpdatesAction":
                    existing_action = action
                    break
            if existing_action is not None:
                existing_action.setText(check_text)
            self._update_menu_action = existing_action
            return
        self._update_menu_action = self._update_controller.add_menu_action(
            self._help_menu,
            check_text,
            submenu_title=submenu_title,
            submenu_object_name="contourUpdateMenu",
            action_object_name="contourCheckUpdatesAction",
        )

    def _refresh_file_menu(self) -> None:
        language = getattr(self._widget, "_ui_language", "ru")
        self._file_menu.setTitle("Файл" if language == "ru" else "File")
        self._new_project_action.setText(self._widget._tr("menu_new_project", "Новый проект" if language == "ru" else "New project"))
        self._load_images_folder_action.setText(
            self._widget._tr("menu_load_images_folder", "Загрузить кадры из папки…" if language == "ru" else "Load frames from folder…")
        )
        self._load_image_files_action.setText(
            self._widget._tr("menu_load_image_files", "Загрузить кадры…" if language == "ru" else "Load frame files…")
        )
        self._load_vectors_folder_action.setText(
            self._widget._tr("menu_load_vectors_folder", "Загрузить векторы из папки…" if language == "ru" else "Load vectors from folder…")
        )
        self._load_vector_files_action.setText(
            self._widget._tr("menu_load_vector_files", "Загрузить векторные файлы…" if language == "ru" else "Load vector files…")
        )
        self._clear_vectors_action.setText(
            self._widget._tr("menu_clear_vectors", "Убрать вектор" if language == "ru" else "Clear vectors")
        )
        self._refresh_files_action.setText(
            self._widget._tr("menu_refresh_files", "Обновить список" if language == "ru" else "Refresh files")
        )
        self._select_output_directory_action.setText(
            self._widget._tr("menu_select_output_directory", "Папка результата…" if language == "ru" else "Output directory…")
        )
        self._select_dataset_directory_action.setText(
            self._widget._tr("menu_select_dataset_directory", "Папка выборки…" if language == "ru" else "Dataset directory…")
        )

    def _refresh_view_and_tools_menus(self) -> None:
        language = getattr(self._widget, "_ui_language", "ru")
        self._view_menu.setTitle("Вид" if language == "ru" else "View")
        self._files_dock.setWindowTitle("Файлы" if language == "ru" else "Files")
        self._files_toggle_action.setText("Файлы" if language == "ru" else "Files")
        self._pipeline_dock.setWindowTitle("Предобработка" if language == "ru" else "Preprocessing")
        self._pipeline_toggle_action.setText("Предобработка" if language == "ru" else "Preprocessing")
        self._recognition_dock.setWindowTitle("Распознавание" if language == "ru" else "Recognition")
        self._recognition_toggle_action.setText("Распознавание" if language == "ru" else "Recognition")
        self._run_dock.setWindowTitle("Запуск и сохранение" if language == "ru" else "Run & save")
        self._run_toggle_action.setText("Запуск и сохранение" if language == "ru" else "Run & save")
        self._editor_tools_toolbar.setWindowTitle("Инструменты" if language == "ru" else "Tools")
        self._thumbnail_matrix_dock.setWindowTitle("Матрица кадров" if language == "ru" else "Frame matrix")
        self._thumbnail_matrix_toggle_action.setText("Матрица кадров" if language == "ru" else "Frame matrix")
        self._theme_menu.setTitle("Тема" if language == "ru" else "Theme")
        self._theme_dark_action.setText("Темная" if language == "ru" else "Dark")
        self._theme_light_action.setText("Светлая" if language == "ru" else "Light")
        self._language_menu.setTitle("Язык" if language == "ru" else "Language")
        self._language_ru_action.setText("Русский" if language == "ru" else "Russian")
        self._language_en_action.setText("Английский" if language == "ru" else "English")
        self._tools_menu.setTitle("Инструменты" if language == "ru" else "Tools")
        self._fix_internal_contours_action.setText(
            "Исправить внутренние контуры" if language == "ru" else "Fix internal contours"
        )
        self._preferences_action.setText(self._widget._tr("preferences_menu"))
        self._preferences_dialog.retranslate()
        self._refresh_work_simulation_action()

    def _refresh_work_simulation_action(self) -> None:
        language = getattr(self._widget, "_ui_language", "ru")
        running = bool(getattr(self._widget, "_work_simulation_running", False))
        if running:
            self._work_simulation_action.setText("Прекратить симуляцию" if language == "ru" else "Stop simulation")
        else:
            self._work_simulation_action.setText("Симуляция работы" if language == "ru" else "Work simulation")

    def set_input_directory(self, path: str) -> None:
        self._widget.set_input_directory(path)

    def set_output_directory(self, path: str) -> None:
        self._widget.set_output_directory(path)

    def set_dataset_directory(self, path: str) -> None:
        self._widget.set_dataset_directory(path)

    def enable_dataset_mode(self) -> None:
        self._widget.dataset_mode_checkbox.setChecked(True)

    def set_cif_directory(self, path: str) -> None:
        self._widget.set_cif_directory(path)

    def set_pipeline(self, payload: dict) -> None:
        self._widget.set_pipeline(payload)

    def apply_launch_frames_per_row(self, frames_per_row: int) -> None:
        self._widget.apply_launch_frames_per_row(frames_per_row)

    def load_images(self, paths: list[str], *, image_list_mode: str | None = None) -> None:
        self._widget.load_images(paths, image_list_mode=image_list_mode)

    def restore_persisted_session_selection(self) -> None:
        self._widget._restore_persisted_session_selection()

    def defer_persisted_session_selection_restore(self) -> None:
        self._pending_persisted_session_restore = True
        if self.isVisible():
            self._schedule_persisted_session_restore_after_show()

    def _schedule_persisted_session_restore_after_show(self) -> None:
        if (
            not self._pending_persisted_session_restore
            or self._persisted_session_restore_scheduled
            or not self.isVisible()
        ):
            return
        self._persisted_session_restore_scheduled = True
        QTimer.singleShot(0, self._defer_persisted_session_restore_one_event_loop_turn)

    def _defer_persisted_session_restore_one_event_loop_turn(self) -> None:
        QTimer.singleShot(0, self._run_deferred_persisted_session_restore)

    def _run_deferred_persisted_session_restore(self) -> None:
        self._persisted_session_restore_scheduled = False
        if not self._pending_persisted_session_restore or not self.isVisible():
            return
        self._pending_persisted_session_restore = False
        self.restore_persisted_session_selection()

    def show_status_message(self, message: str, timeout_ms: int = 0) -> None:
        _status_bar(self).showMessage(message, timeout_ms)

    def bind_log_message(self, handler: Callable[[str], None]) -> None:
        self._widget.logMessage.connect(handler)

    def bind_image_processed(self, handler: Callable[[str, list], None]) -> None:
        self._widget.imageProcessed.connect(handler)

    def set_selection_status(self, message: str) -> None:
        self._selection_status_label.setText(str(message))

    def dragEnterEvent(self, event: QDragEnterEvent | None) -> None:
        if event is None:
            return
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent | None) -> None:
        if event is None:
            return
        mime = event.mimeData()
        urls = mime.urls() if mime is not None else []
        paths = [url.toLocalFile() for url in urls if url.isLocalFile() and url.toLocalFile()]
        if paths:
            self._widget._ingest_dropped_paths(paths)
            event.acceptProposedAction()
            return
        super().dropEvent(event)

    def closeEvent(self, event: QCloseEvent | None) -> None:
        if event is None:
            return
        if hasattr(self._widget, "confirm_ok_to_leave_current_vectors") and not self._widget.confirm_ok_to_leave_current_vectors():
            event.ignore()
            return
        if not self._widget.close():
            event.ignore()
            if getattr(self._widget, "_closing", False):
                QTimer.singleShot(50, self.close)
            return
        session = getattr(self, "_kraken_session", None)
        publish = getattr(session, "publish_saved_results", None)
        if publish is not None:
            try:
                publish()
            except OSError:
                import logging

                logging.getLogger(__name__).exception("Could not write the Kraken result while closing Contour")
        self._save_window_layout()
        super().closeEvent(event)


class ContourStandaloneWindow(ContourMainView):
    """Backward-compatible alias for the standalone main window."""
