from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kraken_hub.composition.catalog import DualCatalogService
from kraken_hub.infrastructure.remote.client import RemoteServerProjectService
from kraken_manager.domain.identity import Principal, ProjectRole
from kraken_manager.presentation.qt.layer_creation import LayerCreationDialog
from kraken_server.app import create_app
from kraken_server.services import CommandContext, ForbiddenError, InMemoryServerServices

from test_server_workspace_inputs import _server_layer


def test_server_scan_requires_structure_permission_and_uses_project_limit(tmp_path):
    server, local, session, project, _layer, binding, _representation, _context = _server_layer(tmp_path)
    server.profiles, server.identities = local.profiles, local.identities
    result = server.scan_layer_source(
        str(project.id), binding.image_directory, CommandContext(str(session.principal.id), "scan", None)
    )
    assert result["total_files"] == 2
    assert result["frame_positions"] == {"0000.jpg": 1, "0002.jpg": 3}
    viewer = Principal.local(subject="viewer", display_name="Viewer")
    local.identities.save(viewer)
    server._actor = lambda _id: viewer
    local.assign_project_role(
        principal=session.principal,
        project=project,
        target_principal_id=viewer.id,
        role=ProjectRole.VIEWER,
        expected_revision=0,
        idempotency_key="viewer",
    )
    with pytest.raises(ForbiddenError):
        server.scan_layer_source(
            str(project.id), binding.image_directory, CommandContext(str(viewer.id), "denied", None)
        )


def test_scan_api_requires_authentication_and_valid_directory():
    class Services(InMemoryServerServices):
        def scan_layer_source(self, project_id, directory, context):
            return {"project_id": project_id, "directory": directory, "actor": context.actor_id}

    client = TestClient(create_app(services=Services(), development=True))
    url = "/api/v1/projects/project/layers/scan"
    assert client.post(url, json={"directory": "source"}).status_code == 401
    headers = {"Authorization": "Bearer developer"}
    for directory in (None, "", [], 42):
        assert client.post(url, json={"directory": directory}, headers=headers).status_code == 422
    result = client.post(url, json={"directory": "server-only-source"}, headers=headers)
    assert result.status_code == 200
    assert result.json()["directory"] == "server-only-source"
    streamed = client.post(
        url, json={"directory": "server-only-source"}, headers={**headers, "Accept": "application/x-ndjson"}
    )
    assert streamed.headers["content-type"].startswith("application/x-ndjson")
    assert json.loads(streamed.text.splitlines()[-1])["result"] == result.json()


def test_remote_scan_never_falls_back_to_local_scanner(tmp_path, monkeypatch):
    server, local, session, project, _layer, binding, _representation, _context = _server_layer(tmp_path)
    server.profiles, server.identities = local.profiles, local.identities
    remote = object.__new__(RemoteServerProjectService)
    calls = []

    def call(method, path, **kwargs):
        assert kwargs["accept"] == "application/x-ndjson"
        assert kwargs["timeout"] == 600
        calls.append((method, path))
        return server.scan_layer_source(
            str(project.id), kwargs["payload"]["directory"], CommandContext(str(session.principal.id), "scan", None)
        )

    remote._call = call
    dual = object.__new__(DualCatalogService)
    dual.local, dual.remote = local, remote
    dual._remote_ids = {str(project.id)}
    monkeypatch.setattr(
        local, "scan_layer_source", lambda *_args, **_kwargs: pytest.fail("Scanned server files locally")
    )
    result = dual.scan_layer_source(binding.image_directory, maximum_frames=999, project_id=project.id)
    assert result.ready and len(result.jpg_files) == 2
    assert calls == [("POST", f"/api/v1/projects/{project.id}/layers/scan")]


@pytest.mark.parametrize("source_location", ["local", "server"])
def test_layer_link_dialog_defers_server_path_validation(qtbot, monkeypatch, source_location):
    from PyQt6.QtWidgets import QLabel

    dialog = LayerCreationDialog(maximum_frames=100, scanner=lambda *_args: None, source_location=source_location)
    qtbot.addWidget(dialog)
    dialog.name_edit.setText("Metal")
    dialog.tabs.setCurrentWidget(dialog.manual_tab)

    hints = " ".join(label.text() for label in dialog.manual_tab.findChildren(QLabel))
    assert ("копирует" in hints) == (source_location == "server")
    dialog.manual_images.edit.setText("server-only-images")
    calls = []

    def is_dir(path):
        calls.append(str(path))
        return False

    monkeypatch.setattr(Path, "is_dir", is_dir)
    dialog.ok_button.click()
    if source_location == "server":
        assert not calls
        assert dialog.result() == dialog.DialogCode.Accepted
    else:
        assert calls == ["server-only-images"]
        assert dialog.result() == dialog.DialogCode.Rejected
        assert dialog.validation_label.text()


def test_external_layer_keeps_connection_alive_during_server_copy():
    import time

    class Services(InMemoryServerServices):
        def create_external_layer(self, project_id, payload, context):
            time.sleep(0.3)
            return {"layer": payload["name"], "key": context.idempotency_key}

    client = TestClient(create_app(services=Services(), development=True))
    headers = {"Authorization": "Bearer developer", "Idempotency-Key": "attach"}
    url = "/api/v1/projects/project/layers/external"
    response = client.post(url, json={"name": "M1"}, headers={**headers, "Accept": "application/x-ndjson"})
    assert response.status_code == 201
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in response.text.splitlines()]
    assert "progress" in events[0]
    assert events[-1] == {"result": {"layer": "M1", "key": "attach"}}
    assert client.post(url, json={"name": "M1"}, headers=headers).json() == events[-1]["result"]


def test_manual_server_copy_returns_to_qt_before_completion(qtbot, monkeypatch):
    from threading import Event, get_ident
    from types import SimpleNamespace

    from PyQt6.QtWidgets import QDialog, QMessageBox, QProgressDialog, QWidget

    from kraken_hub.presentation.qt.parts.add_layer import AddLayerMixin

    shell = QWidget()
    qtbot.addWidget(shell)
    shell.show()
    entered, release = Event(), Event()
    finished, failures = [], []
    gui_thread = get_ident()
    project = SimpleNamespace(id="project", frame_count=2)

    def attach(**kwargs):
        assert get_ident() != gui_thread
        assert kwargs["image_directory"] == "server-only"
        entered.set()
        assert release.wait(5)
        return "M1", None, None

    def fill(dialog):
        dialog.tabs.setCurrentWidget(dialog.manual_tab)
        dialog.name_edit.setText("M1")
        dialog.manual_images.edit.setText("server-only")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(LayerCreationDialog, "exec", fill)
    monkeypatch.setattr(QMessageBox, "information", lambda *_: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: failures.append(args[-1]))
    controller = SimpleNamespace(
        service=SimpleNamespace(
            get_project=lambda _: project,
            project_workspace=lambda _: object(),
            is_remote_project=lambda _: True,
            list_layers=lambda _: (),
            create_external_layer=attach,
        ),
        session=SimpleNamespace(principal=object()),
        shell=shell,
        _background_workers=set(),
        _show_created_layer=lambda *args: finished.append((args[-1], get_ident())),
    )
    try:
        AddLayerMixin._add_layer(controller, object(), project.id)
        qtbot.waitUntil(entered.is_set, timeout=2000)
        assert shell.findChild(QProgressDialog, "layerImportProgress").isVisible()
        assert not finished
    finally:
        release.set()
        qtbot.waitUntil(lambda: not controller._background_workers)
    assert not failures
    assert finished == [("M1", gui_thread)]


def test_layer_import_stream_reports_processing_and_final_result():
    import json
    import time

    class Services(InMemoryServerServices):
        def import_workspace_layer(self, project_id, payload, context, *, progress=None, cancelled=None):
            if progress:
                progress(1, 2, "frame_0.bmp")
                time.sleep(0.25)
                progress(2, 2, "frame_1.bmp")
            return {"layer": "imported"}

    client = TestClient(create_app(services=Services(), development=True))
    headers = {"Authorization": "Bearer developer", "Idempotency-Key": "import"}
    url = "/api/v1/projects/project/layers/import"
    response = client.post(url, json={}, headers={**headers, "Accept": "application/x-ndjson"})
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in response.text.splitlines()]
    assert {"progress": [1, 2, "frame_0.bmp"]} in events
    assert events[-1] == {"result": {"layer": "imported"}}
    assert client.post(url, json={}, headers=headers).json() == {"layer": "imported"}


def test_disconnect_waits_for_import_worker_to_release_staging():
    import asyncio
    from threading import Event
    import anyio

    from kraken_server.interface.http.progress import progress_lines

    released = Event()

    def copy_files(progress, cancelled):
        progress(1, 10, "frame_0.bmp")
        if not cancelled.wait(3):
            raise TimeoutError("Disconnect did not cancel the import")
        released.set()

    async def disconnect():
        records = progress_lines(copy_files, anyio.CapacityLimiter(1), initial="Импорт")
        assert b"progress" in await anext(records)
        await records.aclose()
        assert released.is_set()

    asyncio.run(disconnect())


def test_queued_import_can_disconnect_while_server_slot_is_busy():
    import asyncio
    import anyio

    from kraken_server.interface.http.progress import progress_lines

    async def disconnect():
        limiter = anyio.CapacityLimiter(1)
        async with limiter:
            def unexpected(*_args):
                pytest.fail("Disconnected operation should not start")

            records = progress_lines(unexpected, limiter, initial="Импорт")
            await anext(records)
            await asyncio.wait_for(records.aclose(), timeout=1)

    asyncio.run(disconnect())
