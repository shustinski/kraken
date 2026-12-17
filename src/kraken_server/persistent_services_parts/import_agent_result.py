"""persistent_services: import agent result."""
from __future__ import annotations
import base64
import json
import logging
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any
from kraken_manager.application.dto import (
    CancelPluginJobCommand,
    ImportPluginResultCommand,
)
from kraken_manager.application.dto import (
    CommandContext as ApplicationCommandContext,
)
from kraken_manager.application.errors import (
    ApplicationError,
    AuthorizationError as ApplicationAuthorizationError,
    NotFoundError as ApplicationNotFoundError,
)
from kraken_manager.application.plugin_jobs import (
    ImportPluginResultHandler,
)
from kraken_manager.domain.common import (
    PluginJobId,
    validate_uuid,
)
from kraken_manager.domain.workflows import (
    PluginResultManifestV1,
    PluginResultOutcome,
)
from kraken_core.plugin_protocol import PluginResultManifest
from kraken_manager.infrastructure.plugin.result_reader import ImportedResultContentReader, domain_result_from_transport
from kraken_manager.infrastructure.filesystem._codec import encode_model
from kraken_manager.infrastructure.plugin.result_workspace import MATERIALIZED_RESULT_CAPABILITIES, materialize_plugin_result
from kraken_manager.domain.layer_board import DATASET_PREPARE_CAPABILITY
from kraken_manager.domain.project import StructureState
from kraken_server.services import CommandContext, ConflictError, ForbiddenError, NotFoundError, ValidationError

from kraken_server.persistent_services_parts.layer_source_scan import (
    SystemClock,
    _AgentBlobResultReader,
    _project_id,
)

LOGGER = logging.getLogger(__name__)


def _history_item(position: int, event: Any) -> dict[str, Any]:
    return {
        "position": position,
        "event_id": event.event_id,
        "stream_id": event.stream_id,
        "revision": event.revision,
        "event_type": event.event_type,
        "schema_version": event.schema_version,
        "recorded_at": event.recorded_at.isoformat(),
        "effective_at": None if event.effective_at is None else event.effective_at.isoformat(),
        "actor": {
            "principal_id": str(event.actor.principal_id),
            "provider": event.actor.provider.value,
            "subject": event.actor.subject,
            "display_name": event.actor.display_name,
        },
        "performer_id": None if event.performer_id is None else str(event.performer_id),
        "payload": encode_model(event.payload),
    }


class ImportAgentResultMixin:
    def retry_plugin_job(self, project_id: str, job_id: str, context: CommandContext) -> dict[str, Any]:
        from kraken_manager.application.dto import RetryPluginJobCommand
        from kraken_manager.application.plugin_jobs import RetryPluginJobHandler

        if self.agent_gateway is None:
            raise ConflictError("Server agent queue is not configured")
        try:
            value = RetryPluginJobHandler(
                self.uow_factory, self.profiles, SystemClock(), self.agent_gateway,
            )(
                RetryPluginJobCommand(
                    context=self._application_context(context), project_id=_project_id(project_id),
                    job_id=PluginJobId(validate_uuid(job_id, field="job_id")),
                    expected_revision=self._require_revision(context),
                )
            )
            return encode_model(value)
        except Exception as exc:
            self._translate_lifecycle_error(exc)
            raise AssertionError("unreachable")

    def cancel_plugin_job(
        self,
        project_id: str,
        job_id: str,
        context: CommandContext,
    ) -> dict[str, Any]:
        if self._cancel_plugin_job is None:
            raise ConflictError("Server agent queue is not configured")
        try:
            value = self._cancel_plugin_job(
                CancelPluginJobCommand(
                    context=self._application_context(context),
                    project_id=_project_id(project_id),
                    job_id=PluginJobId(validate_uuid(job_id, field="job_id")),
                    expected_revision=self._require_revision(context),
                )
            )
            return encode_model(value)
        except Exception as exc:
            if isinstance(exc, RuntimeError) and not isinstance(exc, ApplicationError):
                raise ConflictError(str(exc)) from exc
            self._translate_lifecycle_error(exc)
            raise AssertionError("unreachable")

    def import_agent_result(self, job_id: str, agent: Any) -> dict[str, Any]:
        if self.agent_gateway is None:
            raise ConflictError("Server agent queue is not configured")
        publications = self.agent_gateway.publications_for(job_id, agent)
        return self._import_agent_publications(job_id, publications)

    def confirm_partial_plugin_job(
        self, project_id: str, job_id: str, context: CommandContext,
    ) -> dict[str, Any]:
        if self.agent_gateway is None:
            raise ConflictError("Server agent queue is not configured")
        job = self.projections.get_plugin_job(PluginJobId(validate_uuid(job_id, field="job_id")))
        if job is None or str(job.project_id) != project_id:
            raise NotFoundError("Plugin job was not found in the project")
        if str(job.actor_principal_id) != context.actor_id:
            raise ForbiddenError("Only the initiating principal may authorize plugin result import")
        if job.state.value != "partial":
            raise ConflictError("The plugin job has no partial result to confirm")
        application_context = self._application_context(context)
        try:
            publications = self.agent_gateway.completed_publications_for(job_id)
        except RuntimeError as exc:
            raise ConflictError(str(exc)) from exc
        return self._import_agent_publications(
            job_id, publications, context=application_context, confirm_partial=True,
        )

    def _import_agent_publications(
        self, job_id: str, publications: Sequence[Mapping[str, Any]], *,
        context: ApplicationCommandContext | None = None, confirm_partial: bool = False,
    ) -> dict[str, Any]:
        if len(publications) != 1:
            raise ConflictError("Exactly one final V1 publication is required")
        try:
            transport = PluginResultManifest.from_dict(publications[0])
            result_manifest = domain_result_from_transport(transport)
            job = self.projections.get_plugin_job(
                PluginJobId(validate_uuid(job_id, field="job_id"))
            )
            if job is None:
                raise ApplicationNotFoundError("Plugin job was not found")
            actor = self.identities.get(job.actor_principal_id)
            if actor is None or not actor.active:
                raise ApplicationAuthorizationError("Initiating principal is inactive")
            def references():
                if "compute_batches" in transport.applied_parameters and hasattr(self.agent_gateway, "output_blobs"):
                    stored = self.agent_gateway.output_blobs(job_id)
                    return {output.relative_path: stored[output.output_id] for output in transport.outputs}
                return {
                    output.relative_path: self.agent_gateway.output_blob(job_id, output.output_id)
                    for output in transport.outputs
                }
            reader = _AgentBlobResultReader(self.uow_factory.blobs, references)
            imported = ImportPluginResultHandler(
                self.uow_factory,
                self.profiles,
                SystemClock(),
                reader,
            )(
                ImportPluginResultCommand(
                    context=context or ApplicationCommandContext(
                        actor=actor,
                        idempotency_key=f"server-agent-import:{job_id}:{transport.completed_at}",
                        gitlab_identity_verified=True,
                    ),
                    manifest=result_manifest,
                    confirm_partial=confirm_partial,
                )
            )
            if (
                job.capability in MATERIALIZED_RESULT_CAPABILITIES
                and imported.versions
                and not imported.requires_partial_confirmation
                and not imported.awaiting_authorization
            ):
                layer = self.projections.get_layer(job.layer_id)
                if layer is None:
                    raise ApplicationNotFoundError("Plugin job layer was not found")
                if layer.state is not StructureState.ARCHIVED:
                    materialize_plugin_result(
                        self.workspace_files, job=job, layer_name=layer.name,
                        manifest=result_manifest,
                        reader=ImportedResultContentReader(self.uow_factory.blobs, result_manifest, imported.versions),
                    )
                    if job.capability == "frames.vectorize.v1":
                        from kraken_server.vector_sets import synchronize_vector_layer

                        synchronize_vector_layer(self, str(job.project_id), str(job.layer_id),
                                                 representation_id=str(job.target_representation_id))
            if job.capability == DATASET_PREPARE_CAPABILITY and imported.versions:
                self._record_dataset_membership(job, imported)
            return {
                "job": encode_model(imported.job),
                "versions": [encode_model(item) for item in imported.versions],
                "requires_partial_confirmation": imported.requires_partial_confirmation,
                "already_imported": imported.already_imported,
            }
        except Exception as exc:
            self._translate_lifecycle_error(exc)
            raise AssertionError("unreachable")

    def _record_dataset_membership(self, job: Any, imported: Any) -> None:
        """Record which job frames the published выборка contains.

        Membership is derived catalog data: a failure here must not undo the
        committed publication import, so problems are logged, never raised.
        """
        from kraken_server.dataset_members import record_dataset_members

        dataset_version = next(
            (
                item for item in imported.versions
                if str(item.parameters.get("plugin_output_role") or "") == "dataset"
            ),
            None,
        )
        if dataset_version is None:
            return
        try:
            with self.uow_factory() as uow:
                # Reuse the authoritative submit manifest (it lists every job input frame).
                original = ImportPluginResultHandler._created_manifest(uow, job)
            known_frame_ids = {str(item.frame_id) for item in original.inputs}
            with self.uow_factory.blobs.open(dataset_version.blob) as stream:
                record_dataset_members(
                    self.engine, str(dataset_version.id), stream, known_frame_ids=known_frame_ids,
                )
        except Exception:
            LOGGER.warning("Failed to record dataset membership for job %s", job.id, exc_info=True)

    def fail_agent_job(self, job_id: str, error: str) -> dict[str, Any]:
        try:
            job = self.projections.get_plugin_job(
                PluginJobId(validate_uuid(job_id, field="job_id"))
            )
            if job is None:
                raise ApplicationNotFoundError("Plugin job was not found")
            actor = self.identities.get(job.actor_principal_id)
            if actor is None or not actor.active:
                raise ApplicationAuthorizationError("Initiating principal is inactive")
            manifest = PluginResultManifestV1(
                job_id=job.id,
                plugin_name="kraken-agent",
                plugin_version="1",
                results=(),
                parameters_applied={"error": error},
                protocol_version="1.0",
                outcome=PluginResultOutcome.FAILED,
            )
            imported = ImportPluginResultHandler(
                self.uow_factory,
                self.profiles,
                SystemClock(),
                _AgentBlobResultReader(self.uow_factory.blobs, {}),
            )(
                ImportPluginResultCommand(
                    context=ApplicationCommandContext(
                        actor=actor,
                        idempotency_key=f"server-agent-failed:{job_id}:{job.revision}",
                        gitlab_identity_verified=True,
                    ),
                    manifest=manifest,
                    confirm_partial=False,
                )
            )
            return {"job": encode_model(imported.job)}
        except Exception as exc:
            self._translate_lifecycle_error(exc)
            raise AssertionError("unreachable")

    @staticmethod
    def _decode_cursor(cursor: str | None) -> int:
        if not cursor:
            return 0
        try:
            raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
            value = int(json.loads(raw)["position"])
        except Exception as exc:
            raise ValidationError("Invalid history cursor") from exc
        if value < 0:
            raise ValidationError("Invalid history cursor")
        return value

    @staticmethod
    def _encode_cursor(position: int) -> str:
        raw = json.dumps({"position": position}, separators=(",", ":")).encode()
        return base64.urlsafe_b64encode(raw).decode().rstrip("=")

    def recent_own_history(self, project_id: str, principal_id: str) -> dict[str, Any]:
        self.get_project(project_id)
        rows = self.events.recent_actor_events(_project_id(project_id), principal_id)
        return {"items": [_history_item(position, event) for position, event in rows]}

    def history(
        self,
        project_id: str,
        *,
        cursor: str | None,
        limit: int,
        event_types: Sequence[str] | None = None,
        scope_id: str | None = None,
        as_of: datetime | None = None,
    ) -> dict[str, Any]:
        from kraken_manager.domain.history_scope import require_scope_id

        self.get_project(project_id)
        if limit < 1 or limit > 500:
            raise ValidationError("History limit must be between 1 and 500")
        if scope_id is not None:
            try:
                scope_id = require_scope_id(scope_id)
            except ValueError as exc:
                raise ValidationError(str(exc)) from exc
        after = self._decode_cursor(cursor)
        rows = self.events.list_project_events(
            _project_id(project_id),
            after_position=after,
            limit=limit + 1,
            as_of=as_of,
            event_types=event_types,
            scope_id=scope_id,
        )
        has_more = len(rows) > limit
        page = rows[:limit]
        items = [_history_item(position, event) for position, event in page]
        next_cursor = self._encode_cursor(page[-1][0]) if has_more and page else None
        return {"items": items, "next_cursor": next_cursor}

    def stream_revision(self, project_id: str, stream_id: str) -> int:
        self.get_project(project_id)
        if not isinstance(stream_id, str) or not stream_id or len(stream_id) > 300 or "/" in stream_id:
            raise ValidationError("Invalid stream id")
        return self.events.project_stream_revision(_project_id(project_id), stream_id)

    def project_event(self, project_id: str, event_id: str) -> dict[str, Any]:
        self.get_project(project_id)
        found = self.events.get_project_event(_project_id(project_id), event_id)
        if found is None:
            raise NotFoundError("Event was not found")
        position, event = found
        return _history_item(position, event)
