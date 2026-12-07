"""composition: plugin jobs."""
from __future__ import annotations
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from kraken_manager.domain.artifacts import (
    ArtifactVersion,
)
from kraken_manager.domain.common import (
    ArtifactVersionId,
    ProjectId,
)
from kraken_manager.domain.workflows import (
    ReviewBatch,
)
from kraken_manager.infrastructure.filesystem import (
    FilesystemEventStore,
)
from kraken_manager.infrastructure.blob.filesystem import FilesystemBlobStore
from kraken_manager.infrastructure.filesystem.event_store import StoredEvent
from kraken_manager.infrastructure.filesystem.history import GenericHistoryEvent
from kraken_manager.application.reporting import ActivityRecord


class PluginJobsMixin:
    def read_project_blob(self, project_id: ProjectId | str, sha256: str) -> bytes:
        return FilesystemBlobStore.for_project(self.catalog_root, str(project_id)).read(sha256)

    def get_artifact_version(
        self,
        project_id: ProjectId | str,
        artifact_version_id: ArtifactVersionId | str,
    ) -> ArtifactVersion | None:
        return self._projection(project_id).get_artifact_version(ArtifactVersionId(str(artifact_version_id)))

    def artifact_source_path(
        self,
        project_id: ProjectId | str,
        artifact_version_id: ArtifactVersionId | str,
    ) -> Path:
        """Resolve a managed artifact for read-only staging into the local Agent."""

        version = self.get_artifact_version(project_id, artifact_version_id)
        if version is None:
            raise KeyError(f"Unknown artifact version: {artifact_version_id}")
        if version.blob is None:
            raise ValueError("Analysis v1 requires managed model outputs in Kraken BlobStore")
        blob_store = FilesystemBlobStore.for_project(self.catalog_root, str(project_id))
        blob_store.verify(version.blob)
        return blob_store.path_for_read(version.blob)

    def recent_own_history(self, project_id, principal) -> tuple[object, ...]:
        from kraken_manager.domain.identity import Permission
        from kraken_manager.application.authorization import AuthorizationPolicy

        AuthorizationPolicy().require(principal=principal, storage=self.profile, permission=Permission.VIEW_PROJECT,
                                      roles=self.project_roles(project_id, principal.id))
        store = FilesystemEventStore(self.catalog_root, str(project_id))
        events = []
        for stored in store.recent_actor_events(str(principal.id)):
            event = store._decode(stored)
            events.append(GenericHistoryEvent.from_stored(event) if isinstance(event, StoredEvent) else event)
        return tuple(events)

    def history(
        self, project_id: ProjectId | str, *, as_of: datetime | None = None,
        event_types: Iterable[str] | None = None,
        scope_id: str | None = None,
    ) -> tuple[object, ...]:
        from kraken_manager.domain.history_scope import scoped_history

        store = FilesystemEventStore(self.catalog_root, str(project_id))
        selected = None if event_types is None else tuple(event_types)
        query_types = selected
        if scope_id and selected is not None:
            query_types = tuple(dict.fromkeys((*selected, "ReviewBatchCreated", "ArtifactVersionCreated")))
        events = []
        for stored in store.iter_project(event_types=query_types, as_of=as_of):
            event = store._decode(stored)
            if isinstance(event, StoredEvent):
                event = GenericHistoryEvent.from_stored(event)
            events.append(event)
        scoped = tuple(events) if scope_id is None else scoped_history(events, scope_id)
        allowed = None if selected is None else frozenset(selected)
        return tuple(event for event in scoped if allowed is None or event.event_type in allowed)

    def activity_records(
        self, *, project_id: ProjectId | str | None = None, as_of: datetime | None = None,
    ) -> tuple[ActivityRecord, ...]:
        identifiers = (project_id,) if project_id is not None else (
            project.id for project in self.list_projects(include_archived=True)
        )
        records = [
            ActivityRecord.from_event(event)
            for identifier in identifiers
            for event in self.history(identifier, as_of=as_of)
        ]
        return tuple(sorted(records, key=lambda item: (item.recorded_at, item.event_id)))

    def recent_audit_rows(self, projects, *, limit=500):
        from heapq import nlargest

        rows = ((project.name, timestamp, kind, actor)
                for project in projects
                for timestamp, kind, actor in FilesystemEventStore(
                    self.catalog_root, str(project.id),
                ).recent_audit_rows(limit))
        return nlargest(limit, rows, key=lambda row: row[1])

    def active_review_batches(self) -> tuple[ReviewBatch, ...]:
        batches: dict[str, ReviewBatch] = {}
        for project in self.list_projects(include_archived=True):
            projection = self._projection(project.id)
            for batch in projection.list_project_active_review_batches(project.id, include_archived_layers=True):
                batches[str(batch.id)] = batch
        return tuple(sorted(batches.values(), key=lambda item: (item.due_at is None, item.due_at, str(item.id))))

    def review_batches(self, *, projects: Iterable[object] | None = None) -> tuple[ReviewBatch, ...]:
        batches: dict[str, ReviewBatch] = {}
        selected = self.list_projects(include_archived=True) if projects is None else projects
        for project in selected:
            projection = self._projection(project.id)
            for batch in projection.list_review_batches(project.id):
                batches[str(batch.id)] = batch
        return tuple(
            sorted(
                batches.values(),
                key=lambda item: (item.updated_at, str(item.id)),
                reverse=True,
            )
        )

    def plugin_jobs(self, *, projects: Iterable[object] | None = None) -> tuple[object, ...]:
        jobs: dict[str, object] = {}
        selected = self.list_projects(include_archived=True) if projects is None else projects
        for project in selected:
            removed = {
                str(event.payload.get("plugin_job_id", ""))
                for event in self.history(project.id, event_types=("LayerPipelineActionRemoved",))
                if event.payload.get("remove_task")
            }
            for job in self._projection(project.id).list_plugin_jobs(project.id):
                if str(job.id) not in removed:
                    jobs[str(job.id)] = job
        return tuple(
            sorted(
                jobs.values(),
                key=lambda item: (getattr(item, "updated_at", None), str(item.id)),
                reverse=True,
            )
        )

    def plugin_job(self, project_id: object, job_id: object) -> object | None:
        from kraken_manager.domain.common import PluginJobId, validate_uuid

        try:
            identifier = PluginJobId(validate_uuid(str(job_id), field="job_id"))
        except (TypeError, ValueError):
            return None
        job = self._projection(project_id).get_plugin_job(identifier)
        if job is None or str(job.project_id) != str(project_id):
            return None
        removed = any(
            event.payload.get("remove_task") and str(event.payload.get("plugin_job_id", "")) == str(job.id)
            for event in self.history(project_id, event_types=("LayerPipelineActionRemoved",), scope_id=str(job.id))
        )
        if removed:
            return None
        return job
