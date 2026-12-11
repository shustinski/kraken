from threading import Event, current_thread, main_thread
from types import SimpleNamespace

import pytest
from PyQt6.QtWidgets import QMainWindow

from kraken_hub.presentation.qt.manager_app import DesktopController
from kraken_manager.domain.project import RepresentationKind, RepresentationPurpose
from kraken_manager.presentation.qt import ProjectWorkspacePage


def test_remote_tab_switch_keeps_ui_responsive_and_discards_obsolete_reads(qtbot):
    entered, release = Event(), Event()
    painted = []
    calls = []

    class Service:
        def is_remote_project(self, project_id):
            return True

        def list_representations(self, project_id, layer_id, *, kind, **kwargs):
            calls.append((layer_id, kind))
            if current_thread() is main_thread():
                raise AssertionError("Layer metadata was loaded on the UI thread")
            if layer_id == "A" and kind == RepresentationKind.IMAGE:
                entered.set()
                assert release.wait(5)
            if kind == RepresentationKind.IMAGE:
                return (
                    SimpleNamespace(
                        id=layer_id + "-image",
                        active=True,
                        name=layer_id,
                        purpose=RepresentationPurpose.SOURCE,
                        source="linked",
                    ),
                )
            return ()

        def get_project(self, project_id):
            return SimpleNamespace(id=project_id)

        def source_frame_counts(self, *args):
            return 120, 120

    host = object.__new__(DesktopController)
    host.service = Service()
    host.session = SimpleNamespace(principal=object())
    host.shell = QMainWindow()
    host._layer_dialog = None
    page = ProjectWorkspacePage()
    qtbot.addWidget(host.shell)
    qtbot.addWidget(page)
    host._workspace, host._project_id = page, "project"
    host._project_workspaces = {"project": page}
    host._background_workers = set()
    host._error = lambda text: painted.append(text)
    host._refresh_matrix = lambda workspace, project_id, **kwargs: painted.append(
        workspace.image_representation_combo.currentData()
    )
    try:
        host._select_layer(page, "project", SimpleNamespace(layer_id="A"))
        qtbot.waitUntil(entered.is_set)
        host._select_layer(page, "project", SimpleNamespace(layer_id="B"))
        host._select_layer(page, "project", SimpleNamespace(layer_id="C"))
        release.set()
        qtbot.waitUntil(lambda: page.image_representation_combo.currentData() == "C-image")
        qtbot.waitUntil(lambda: not host._background_workers)
        assert painted == ["C-image"]
        assert not any(layer == "B" for layer, _ in calls)
    finally:
        release.set()
        qtbot.waitUntil(lambda: not host._background_workers)


@pytest.mark.parametrize("can_import", [True, False])
def test_incomplete_remote_source_checks_rights_before_preparation(qtbot, can_import):
    from kraken_manager.domain.identity import Permission

    layer = SimpleNamespace(id="linked")
    image = SimpleNamespace(
        id="source", active=True, name="Original", purpose=RepresentationPurpose.SOURCE, source="directory"
    )
    page = ProjectWorkspacePage()
    host = object.__new__(DesktopController)
    host.shell = QMainWindow()
    qtbot.addWidget(page)
    qtbot.addWidget(host.shell)
    host._project_workspaces = {"project": page}
    host._background_workers = set()
    host.session = SimpleNamespace(principal=object())
    page._matrix_project = SimpleNamespace(id="project")
    host.service = SimpleNamespace(
        is_remote_project=lambda _: True,
        list_representations=lambda *args, kind, **kwargs: (image,) if kind == RepresentationKind.IMAGE else (),
        source_frame_counts=lambda *_: (5, 8),
        project_permissions=lambda *_: {Permission.IMPORT_ARTIFACT} if can_import else set(),
        get_layer=lambda *_: layer,
    )
    prepared = []
    host._error = pytest.fail
    host._refresh_matrix = lambda *_, **kwargs: None
    host._prepare_agent_source = lambda project, chosen, source, retry: prepared.append((chosen.id, source.id))
    host._select_layer(page, "project", SimpleNamespace(layer_id=layer.id))
    qtbot.waitUntil(lambda: not host._background_workers)
    assert page.image_representation_combo.currentData() == image.id
    assert prepared == ([(layer.id, image.id)] if can_import else [])


def test_server_readiness_counts_include_registered_frames_without_returning_paths():
    from fastapi.testclient import TestClient
    from kraken_server.app import create_app
    from kraken_server.services import InMemoryServerServices

    class Service(InMemoryServerServices):
        def representation_frame_count(self, *args):
            return 528

        def registered_layer_frame_count(self, *args):
            return 530

        def frame_cells(self, *args, **kwargs):
            raise AssertionError("The readiness check must not fetch cell records")

    with TestClient(create_app(services=Service(), development=True)) as client:
        response = client.get(
            "/api/v1/projects/test/frames",
            params={"layer_id": "A", "representation_id": "R", "count_only": True, "include_registered_count": True},
            headers={"Authorization": "Bearer developer"},
        )
    assert response.status_code == 200
    assert response.json() == {"count": 528, "registered_count": 530}
