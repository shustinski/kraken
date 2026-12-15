"""Storage-agnostic workspace façade used by the desktop UI."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Protocol, runtime_checkable

from kraken_hub.application.desktop_operations import DesktopOperations
from kraken_hub.application.notifications import ProjectEventWake, ServerConnectionSummary
from kraken_manager.application.dto import StorageBackendKind, StorageScope
from kraken_manager.application.ports import StorageCapabilities, StorageProfile
from kraken_manager.application.project_operations import ProjectOperations
from kraken_manager.domain.identity import Principal

REMOTE_STORAGE_PROFILE = StorageProfile(
    id="server-postgres",
    name="Kraken Server PostgreSQL",
    metadata_backend=StorageBackendKind.POSTGRESQL,
    blob_backend="filesystem",
    scope=StorageScope.SHARED,
    capabilities=StorageCapabilities(
        multi_writer=True,
        transactions=True,
        snapshots=True,
        streaming=True,
        external_references=True,
        max_frames=None,
    ),
)


@runtime_checkable
class ProjectWorkspaceService(ProjectOperations, DesktopOperations, Protocol):
    """Desktop configuration plus the complete application operation contract."""

    profile: StorageProfile
    data_dir: Path

    @property
    def local_administration(self) -> ProjectWorkspaceService: ...

    @property
    def supports_server_connection(self) -> bool: ...

    @property
    def server_connection(self) -> ServerConnectionSummary | None: ...

    @property
    def supports_workspace_roots(self) -> bool: ...

    @property
    def supports_live_sync(self) -> bool: ...

    # Desktop operations the UI invokes on the workspace service. Each must exist
    # here so the architecture guard (test_qt_calls_are_declared_by_the_application_port)
    # proves every service.<operation> call is part of the declared application contract.
    def matrix_mosaic(
        self,
        project_id: object,
        *,
        layer_id: object,
        representation_ids: Iterable[object] = (),
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        orientation: str = "y_down",
    ) -> bytes: ...

    def regenerate_matrix_tiles(self, project_id: object, *, layer_id: object | None = None) -> int: ...

    def source_version_preview(self, project_id: object, layer_id: object, representation_id: object) -> object: ...

    def project_session_principal(self, project_id: object, principal: Principal) -> Principal: ...

    def list_shared_work_views(self, project_id: object) -> tuple[object, ...]: ...

    def save_shared_work_view(self, project_id: object, view_id: object, payload: object, **command: object) -> object: ...

    def delete_shared_work_view(self, project_id: object, view_id: object, **command: object) -> object: ...

    def recent_audit_rows(self, projects: Iterable[object], *, limit: int = 500) -> tuple[object, ...]: ...

    def analysis_frame_versions(
        self, project_id: object, layer_id: object, representation_id: object, coordinates: object
    ) -> object: ...

    def plugin_job(self, project_id: object, job_id: object) -> object | None: ...

    def local_pipeline_workflows(self, project_id: object) -> tuple[dict[str, object], ...]: ...

    def download_issued_review_package(self, order: object, destination: Path | str, *, progress: object = None) -> Path: ...


__all__ = [
    "ProjectEventWake",
    "ProjectWorkspaceService",
    "REMOTE_STORAGE_PROFILE",
]
