"""File work packages use their work-order lifecycle instead of Agent controls."""

from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from PyQt6.QtWidgets import QMainWindow, QTableWidget, QWidget

from kraken_hub.presentation.qt.parts.gateway_job import GatewayJobMixin
from kraken_hub.presentation.qt.parts.my_work_panel import _my_work_panel
from kraken_hub.presentation.qt.parts.poll_agent_jobs import PollAgentJobsMixin


def _order():
    return SimpleNamespace(
        id="work",
        related_job_id="work",
        related_batch_id=None,
        transport="files",
        launch_mode="vectorize",
        placement=SimpleNamespace(value="local"),
        project_id="project",
        layer_id="layer",
        assignee_id="performer",
        created_by="owner",
        kind=SimpleNamespace(title="Vectorization", value="vectorize"),
        state=SimpleNamespace(value="issued"),
        due_at=None,
        frame_count=2,
    )


def _job(state="queued"):
    return SimpleNamespace(
        id="work",
        project_id="project",
        layer_id="layer",
        state=SimpleNamespace(value=state),
        progress=0,
        updated_at=datetime.now(UTC),
        error=None,
    )


def test_file_work_is_not_resumed_by_agent():
    calls = []
    controller = SimpleNamespace(
        service=SimpleNamespace(
            plugin_jobs=lambda: (_job(),), file_work_job_ids=lambda project, ids: set(ids) & {_order().related_job_id}, is_remote_project=lambda _id: False
        ),
        _gateway_for_job=lambda job: calls.append(job),
        _poll_agent_jobs=lambda: calls.append("poll"),
        shell=SimpleNamespace(statusBar=lambda: SimpleNamespace(showMessage=lambda *args: calls.append(args))),
    )
    PollAgentJobsMixin._resume_agent_jobs(controller)
    assert calls == []


def test_poll_does_not_fetch_results_for_file_work():
    controller = SimpleNamespace(
        service=SimpleNamespace(
            synchronize_plugin_jobs=lambda **kwargs: (_job("importing"),), file_work_job_ids=lambda project, ids: set(ids) & {_order().related_job_id}
        ),
        session=SimpleNamespace(principal=None),
        _agent_gateway=SimpleNamespace(get_publications=lambda _id: pytest.fail("File work queried through Agent")),
        my_work_refresh=None,
        _agent_poll_error="",
        shell=SimpleNamespace(statusBar=lambda: SimpleNamespace(showMessage=lambda *args: pytest.fail(str(args)))),
    )
    PollAgentJobsMixin._poll_agent_jobs(controller)


def test_result_import_does_not_block_qt_or_start_twice(qtbot):
    started, release = Event(), Event()
    calls = []
    shell = QWidget()
    qtbot.addWidget(shell)
    job = SimpleNamespace(id="job", project_id="project", state=SimpleNamespace(value="importing"), progress=0.5)

    def get_result(_job_id):
        started.set()
        assert release.wait(5)
        return {"result": True}

    gateway = SimpleNamespace(
        get_publications=lambda _id: (),
        get_result=get_result,
        complete_import=lambda _id: calls.append("complete"),
    )
    service = SimpleNamespace(
        data_dir=Path("unused"),
        file_work_job_ids=lambda project, ids: (),
        is_remote_project=lambda _id: False,
        synchronize_plugin_jobs=lambda **_kwargs: calls.append("sync") or (job,),
        import_agent_result=lambda **_kwargs: (
            calls.append("import") or SimpleNamespace(requires_partial_confirmation=False)
        ),
    )
    controller = PollAgentJobsMixin()
    controller.service = service
    controller.session = SimpleNamespace(principal=None)
    controller._agent_gateway = gateway
    controller._agent_poll_error = ""
    controller._background_workers = set()
    controller.my_work_refresh = lambda: calls.append("refresh")
    controller._refresh_current_matrix = lambda: calls.append("matrix")
    controller.shell = shell
    try:
        controller._poll_agent_jobs()
        assert started.wait(5)
        controller._poll_agent_jobs()
        assert calls.count("sync") == 1
    finally:
        release.set()
    qtbot.waitUntil(lambda: "matrix" in calls and controller._agent_import_worker is None)
    assert calls.count("import") == 1
    assert calls.count("complete") == 1


def test_result_import_failure_remains_visible(qtbot):
    shell = QMainWindow()
    qtbot.addWidget(shell)
    job = SimpleNamespace(id="job", project_id="project", state=SimpleNamespace(value="importing"), progress=0.5)
    controller = PollAgentJobsMixin()
    controller.service = SimpleNamespace(
        data_dir=Path("unused"),
        file_work_job_ids=lambda project, ids: (),
        is_remote_project=lambda _id: False,
        synchronize_plugin_jobs=lambda **_kwargs: (job,),
        import_agent_result=lambda **_kwargs: pytest.fail("Invalid result was imported"),
    )
    controller.session = SimpleNamespace(principal=None)
    controller._agent_gateway = SimpleNamespace(
        get_publications=lambda _id: (),
        get_result=lambda _id: (_ for _ in ()).throw(ValueError("invalid result")),
    )
    controller._agent_poll_error = ""
    controller._background_workers = set()
    controller.my_work_refresh = None
    controller.shell = shell

    controller._poll_agent_jobs()
    qtbot.waitUntil(lambda: controller._agent_import_worker is None)
    assert shell.statusBar().currentMessage() == "Kraken Agent: invalid result"


def test_file_work_cannot_open_agent_gateway():
    controller = SimpleNamespace(service=SimpleNamespace(file_work_job_ids=lambda project, ids: set(ids) & {_order().related_job_id}))
    with pytest.raises(ValueError, match="выданной работы"):
        GatewayJobMixin._gateway_for_job(controller, _job())


@pytest.mark.parametrize("operation", ["cancel_agent_job", "retry_agent_job", "import_partial_agent_job"])
@pytest.mark.parametrize("remote", [False, True])
def test_file_work_cannot_use_agent_lifecycle(operation, remote):
    controller = SimpleNamespace(
        service=SimpleNamespace(file_work_job_ids=lambda project, ids: set(ids) & {_order().related_job_id}, is_remote_project=lambda _id: remote),
    )
    controller._gateway_for_job = lambda job: GatewayJobMixin._gateway_for_job(controller, job)
    with pytest.raises(ValueError, match="выданной работы"):
        getattr(GatewayJobMixin, operation)(controller, _job())


def test_file_work_is_listed_once_with_work_order_controls(qtbot):
    project = SimpleNamespace(id="project", name="Project")

    class Service:
        def list_projects(self, **_kwargs):
            return (project,)

        def list_performers(self, **_kwargs):
            return ()

        def project_permissions(self, project_id, principal):
            return frozenset()

        def list_layers(self, project_id, *, include_archived):
            return ()

        def review_batches(self, **_kwargs):
            return ()

        def plugin_jobs(self, **_kwargs):
            return (_job(),)

        def work_orders(self, **_kwargs):
            return (_order(),)

    panel = _my_work_panel(Service(), SimpleNamespace(principal=None), SimpleNamespace())
    qtbot.addWidget(panel)
    panel.show()
    table = panel.findChild(QTableWidget)
    # File work carries both a plugin job and a work order. It must be listed once,
    # as its work order (the kind title with work-order controls), not as a plugin job.
    assert table.rowCount() == 1
    assert table.item(0, 0).text() == "Vectorization"
