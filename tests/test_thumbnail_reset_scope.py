"""Matrix session revision must reflect only the displayed scope.

Unrelated project edits (CIF upload, pipeline-step delete) rotate the global
project revision. The session revision consumed by
``FrameMatrixWidget.set_session`` therefore used to force a full reset (blank
cells, RAM-cache generation bump, dropped work) even though the displayed
thumbnails had not changed. Per-cell freshness is already content-addressed, so
the session revision has to be limited to ``layer + representations``.
"""

from __future__ import annotations

import os
from uuid import uuid4

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QBuffer, QIODevice, Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QApplication

from kraken_core.frame_matrix import (
    MatrixAssetRef,
    MatrixItem,
    MatrixSession,
    MatrixViewportResult,
)
from kraken_core.frame_matrix.adapters.memory import MemoryThumbnailStore
from kraken_hub.application.notifications import ProjectEventWake
from kraken_hub.composition import EmbeddedProjectService
from kraken_hub.presentation.qt import manager_app
from kraken_hub.presentation.qt.manager_app import DesktopController
from kraken_hub.presentation.qt.matrix_source import matrix_session_scope
from kraken_manager.domain.project import GridOrientation, RepresentationKind
from kraken_manager.presentation.qt import (
    FrameCellData,
    FrameMatrixWidget,
    ProjectListItem,
    ProjectManagerShell,
)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


# --- (a) helper unit tests --------------------------------------------------


def test_session_scope_depends_only_on_displayed_layer_and_representations():
    first = matrix_session_scope("layer-1", ("images",))
    again = matrix_session_scope("layer-1", ("images",))
    assert first == again
    assert first  # never empty: an empty revision always forces a reset
    # A different layer is a different display scope.
    assert matrix_session_scope("layer-2", ("images",)) != first
    # Activating another representation changes what is displayed.
    assert matrix_session_scope("layer-1", ("images", "cif")) != first


def test_session_scope_ignores_unrelated_project_revision():
    # The helper does not accept a project revision at all, so two consecutive
    # refreshes that only bumped the global project revision produce equal scopes.
    scope_before_edit = matrix_session_scope("layer-1", ("images", "cif"))
    project_revision_after_edit = 99  # CIF commit / pipeline-step delete
    del project_revision_after_edit
    scope_after_edit = matrix_session_scope("layer-1", ("images", "cif"))
    assert scope_before_edit == scope_after_edit


def test_session_scope_placeholders_are_non_empty_without_layer():
    assert matrix_session_scope(None, ()) == "none:"
    assert matrix_session_scope("", ()) == "none:"


# --- (c) widget behavior ----------------------------------------------------


def test_set_session_keeps_thumbnails_for_same_scope_and_clears_on_scope_change(qapp):
    view = FrameMatrixWidget(2, 2)
    scope = matrix_session_scope("layer-1", ("images",))
    view.set_session(MatrixSession("project", 2, 2, source_revision=scope, generation=1))
    thumbnail = QPixmap(8, 8)
    thumbnail.fill(Qt.GlobalColor.red)
    view.set_cells((FrameCellData(1, 1, thumbnail=thumbnail),))

    # Same display scope (an unrelated project edit would not change it): keep.
    view.set_session(MatrixSession("project", 2, 2, source_revision=scope, generation=2))
    assert view.cell_data(1, 1).thumbnail is thumbnail

    # Activating a representation is a real scope change: reset is still correct.
    new_scope = matrix_session_scope("layer-1", ("images", "cif"))
    view.set_session(MatrixSession("project", 2, 2, source_revision=new_scope, generation=3))
    assert view.cell_data(1, 1).thumbnail is None
    view.close()


def test_viewport_update_refetches_changed_frame_only_without_session_reset(qapp):
    image = QImage(8, 8, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.red)
    second = QImage(8, 8, QImage.Format.Format_RGB32)
    second.fill(Qt.GlobalColor.blue)
    png_v1 = QBuffer()
    png_v1.open(QIODevice.OpenModeFlag.WriteOnly)
    assert image.save(png_v1, "PNG")
    png_v2 = QBuffer()
    png_v2.open(QIODevice.OpenModeFlag.WriteOnly)
    assert second.save(png_v2, "PNG")
    loaded: list[tuple[str, str]] = []

    class Assets:
        def load_asset(self, reference, *, width, height, cancellation=None):
            loaded.append((reference.source_key, reference.source_revision))
            return bytes(png_v2.data() if reference.source_revision == "v2" else png_v1.data())

    scope = matrix_session_scope("layer-1", ("images",))
    view = FrameMatrixWidget(4, 1, asset_source=Assets(), thumbnail_store=MemoryThumbnailStore())
    view.set_session(MatrixSession("project", 4, 1, source_revision=scope))
    request = view._current_viewport_request()

    def item(x: int, revision: str) -> MatrixItem:
        return MatrixItem(f"frame-{x}", x, 1, asset=MatrixAssetRef(f"asset-{x}", revision))

    view._apply_viewport_result(
        MatrixViewportResult(request, items=(item(1, "v1"), item(2, "v1")))
    )
    for _, future in list(view._asset_futures.values()):
        future.result(timeout=3)
    view._poll_background_results()
    a_first = view.cell_data(1, 1).thumbnail
    b_first = view.cell_data(2, 1).thumbnail
    assert a_first is not None and b_first is not None

    # Frame A gets a new content version; frame B is untouched.
    view._apply_viewport_result(
        MatrixViewportResult(request, items=(item(1, "v2"), item(2, "v1")))
    )
    # B's content-addressed key is unchanged: its thumbnail is reused immediately.
    assert view.cell_data(2, 1).thumbnail is b_first
    # A's key changed, so it is queued for a fresh fetch (no session reset needed).
    assert (1, 1) in view._asset_futures
    for _, future in list(view._asset_futures.values()):
        future.result(timeout=3)
    view._poll_background_results()
    assert view.cell_data(1, 1).thumbnail is not a_first
    assert ("asset-1", "v2") in loaded
    assert loaded.count(("asset-2", "v1")) == 1
    view.close()


# --- (b) controller-level artifacts wake ------------------------------------


@pytest.fixture()
def environment(qapp, tmp_path, monkeypatch):
    class FakeRuntime:
        def __init__(self, *_args, **_kwargs) -> None:
            self.process = None
            self.base_url = ""
            self.token = ""

        def ensure_started(self):
            return frozenset()

        def shutdown(self) -> None:
            return None

        def detach(self) -> None:
            return None

    monkeypatch.setattr(manager_app, "LocalAgentRuntime", FakeRuntime)
    service = EmbeddedProjectService(tmp_path)
    session = service.create_initial_account("admin", "Administrator", "")
    shell = ProjectManagerShell()
    controller = DesktopController(shell, service, session, thumbnail_store_uri="memory://", plugin_items=[])
    controller._agent_timer.stop()
    yield controller, shell, service, session
    controller._sync_timer.stop()
    for workspace in list(getattr(controller, "_project_workspaces", {}).values()):
        timer = getattr(workspace, "_analysis_timer", None)
        if timer is not None:
            timer.stop()
    controller.shell.close_guard = None
    shell.close()


def _create_project(service, session, name, root):
    sources = root / f"src-{name}"
    derived = root / f"der-{name}"
    sources.mkdir()
    derived.mkdir()
    return service.create_project(
        principal=session.principal,
        name=name,
        width=4,
        height=3,
        orientation=GridOrientation.Y_DOWN,
        idempotency_key=str(uuid4()),
        layer_template=True,
        source_root=sources,
        derived_root=derived,
    )


def _item(project) -> ProjectListItem:
    return ProjectListItem(str(project.id), project.name, project.width, project.height, "local")


def test_artifacts_wake_keeps_non_empty_stable_scope(environment, tmp_path):
    controller, _, service, session = environment
    project = _create_project(service, session, "WakeScope", tmp_path)
    layer = service.list_layers(project.id)[0]
    service.create_representation(
        principal=session.principal,
        project=service.get_project(project.id),
        layer=layer,
        name="Images",
        kind=RepresentationKind.IMAGE,
        active=True,
        idempotency_key="wake-images",
    )
    controller.open_project(_item(project))
    workspace = controller._workspace
    controller._select_layer(workspace, str(project.id), workspace.layer_model.layer_by_id(str(layer.id)))

    def deliver(name):
        controller._on_remote_wake(ProjectEventWake(project_id=str(project.id), event_type=name, event_id=name))
        controller._sync_timer.stop()
        controller._drain_live_wakes()

    deliver("ArtifactVersionAdded")
    scope = workspace.matrix_view.session().source_revision
    generation = workspace.matrix_view.session().generation
    # The artifacts wake must not collapse the revision to an empty string,
    # which previously always forced a full reset.
    assert scope == matrix_session_scope(
        str(layer.id),
        tuple(
            str(value)
            for value in (
                workspace.image_representation_combo.currentData(),
                workspace.vector_representation_combo.currentData(),
            )
            if value
        ),
    )

    deliver("ArtifactVersionAdded")
    second = workspace.matrix_view.session()
    assert second.source_revision == scope
    assert second.generation > generation
