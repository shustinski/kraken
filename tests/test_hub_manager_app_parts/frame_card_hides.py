"""test_hub_manager_app: test frame card hides."""
from __future__ import annotations
from types import SimpleNamespace
from kraken_hub.presentation.qt.manager_app import (
    DesktopController,
)
from kraken_manager.domain.identity import Permission

def test_frame_card_hides_mutating_actions_without_permissions(qtbot) -> None:
    from PyQt6.QtWidgets import QTabWidget
    from kraken_manager.presentation.qt import ObjectPropertiesDialog

    history_reads = []
    detail_reads = []
    class Combo:
        @staticmethod
        def currentData():
            return "image-id"

        @staticmethod
        def currentText():
            return "Selected image"

    class Matrix:
        @staticmethod
        def selected_coordinates(*, maximum):
            assert maximum == 2
            return ((1, 1),)

        @staticmethod
        def cell_data(_x, _y):
            return SimpleNamespace(
                payload={"frame_id": "frame-1"},
                status="ready",
                performer_initials="",
            )

    class Service:
        permissions = frozenset()

        @staticmethod
        def get_project(_project_id, *, as_of=None):
            del as_of
            return SimpleNamespace(name="Project", width=1)

        @classmethod
        def project_permissions(cls, _project_id, _principal):
            return cls.permissions

        @staticmethod
        def history(_project_id, *, scope_id):
            history_reads.append(scope_id)
            return ()

        @staticmethod
        def frame_cells(project_id, layer_id, representation_id, *, as_of, frame_id, bounds):
            assert (project_id, layer_id, representation_id) == ("project-1", "layer-1", "image-id")
            assert frame_id == "frame-1" and bounds == (1, 1, 1, 1)
            assert as_of.year == 2026
            return ()

        @staticmethod
        def list_principals(*, include_inactive):
            assert include_inactive
            return ()

        @staticmethod
        def list_artifact_series(
            _project_id,
            *,
            layer_id,
            frame_id,
            include_archived,
        ):
            assert (layer_id, frame_id) == ("layer-1", "frame-1")
            detail_reads.append("series")
            assert include_archived
            return ()

        @staticmethod
        def list_notes(_project_id, *, layer_id, frame_id):
            detail_reads.append("notes")
            assert (layer_id, frame_id) == ("layer-1", "frame-1")
            return ()

    workspace = SimpleNamespace(
        _selected_layer_id="layer-1",
        layer_model=SimpleNamespace(layer_by_id=lambda _: SimpleNamespace(name="Layer")),
        matrix_view=Matrix(),
        image_representation_combo=Combo(),
        vector_representation_combo=SimpleNamespace(currentData=lambda: None),
    )
    controller = object.__new__(DesktopController)
    controller.service = Service()
    controller.session = SimpleNamespace(principal=SimpleNamespace(id="viewer"))
    controller._workspace = workspace
    controller._project_id = "project-1"
    snapshots = []
    controller._open_properties = snapshots.append

    controller.show_selected_frame()
    viewer_snapshot = snapshots[-1]
    dialog = ObjectPropertiesDialog(viewer_snapshot)
    qtbot.addWidget(dialog)
    tabs = dialog.findChild(QTabWidget, "objectPropertiesTabs")
    assert detail_reads == []
    tabs.setCurrentIndex(2)
    assert detail_reads == ["notes"]
    tabs.setCurrentIndex(3)
    tabs.setCurrentIndex(4)
    tabs.setCurrentIndex(2)
    assert detail_reads == ["notes", "series"]
    assert history_reads == []
    tabs.setCurrentWidget(dialog.history_table)
    tabs.setCurrentIndex(0)
    tabs.setCurrentWidget(dialog.history_table)
    assert history_reads == ["frame-1"]
    assert "Selected image" in dict(viewer_snapshot.properties).values()
    historical = viewer_snapshot.temporal_loader(SimpleNamespace(recorded_at="2026-01-01T00:00:00Z"))
    assert historical.object_kind == "frame-temporal"
    assert viewer_snapshot.actions == ()
    assert viewer_snapshot.file_actions == ()
    assert [label for label, _callback in viewer_snapshot.version_actions] == [
        "Экспортировать / открыть",
        "Проверить внешний файл",
    ]

    Service.permissions = frozenset(
        {Permission.ADD_NOTE, Permission.IMPORT_ARTIFACT}
    )
    controller.show_selected_frame()
    editor_snapshot = snapshots[-1]
    assert len(editor_snapshot.actions) == 2
    assert len(editor_snapshot.file_actions) == 4
    assert [label for label, _callback in editor_snapshot.version_actions] == [
        "Активировать",
        "Экспортировать / открыть",
        "Проверить внешний файл",
    ]
