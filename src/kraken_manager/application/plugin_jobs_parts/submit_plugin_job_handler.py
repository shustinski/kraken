"""plugin_jobs: submit plugin job handler."""
from __future__ import annotations
from collections.abc import Mapping
from contextlib import nullcontext
from kraken_manager.application.authorization import AuthorizationPolicy
from kraken_manager.application.plugin_jobs_parts.archive_outputs import removed_output_version_ids
from kraken_manager.application.dto import (
    SubmitPluginJobCommand,
)
from kraken_manager.application.errors import ConflictError, NotFoundError
from kraken_manager.application.ports import (
    Clock,
    PluginJobGateway,
    StorageProfileCatalog,
    UnitOfWorkFactory,
)
from kraken_manager.domain.artifacts import (
    ArtifactScope,
    deterministic_frame_series_id,
    is_training_dataset_artifact,
)
from kraken_manager.domain.common import ArtifactVersionId, PluginJobId, RepresentationId, validate_uuid
from kraken_manager.domain.events import ActorSnapshot, EventEnvelope
from kraken_manager.domain.identity import Permission
from kraken_manager.domain.project import ProjectState, RepresentationKind, StructureState
from kraken_manager.domain.workflows import (
    PluginJob,
    PluginJobManifestV1,
)

from kraken_manager.application.plugin_jobs_parts.manifest_payload import (
    _manifest_from_payload,
    _manifest_payload,
)

from kraken_manager.application.plugin_jobs_parts.plain import _job_stream

from kraken_manager.application.plugin_jobs_parts.result_payload import (
    _canonical_fingerprint,
    _job_payload,
    _submission_fingerprint,
)

class SubmitPluginJobHandler:
    """Persist the authoritative job first, then idempotently enqueue it in Agent."""

    @staticmethod
    def _versions_by_ids(projections, version_ids) -> dict:
        """Load artifact versions in one batch when the store supports it.

        Per-id lookups turn a full-layer submission (thousands of frames) into
        thousands of database round trips and time out the HTTP request. The
        staged local store keeps per-id reads only.
        """
        identifiers = tuple(dict.fromkeys(str(version_id) for version_id in version_ids))
        batch = getattr(projections, "list_artifact_versions_by_ids", None)
        if batch is not None:
            return batch(identifiers)
        return {
            identifier: version
            for identifier in identifiers
            if (version := projections.get_artifact_version(identifier)) is not None
        }

    @staticmethod
    def _series_by_ids(projections, project_id, series_ids) -> dict:
        identifiers = tuple(dict.fromkeys(str(series_id) for series_id in series_ids))
        if hasattr(projections, "list_artifact_series"):
            return {
                str(series.id): series
                for series in projections.list_artifact_series(
                    project_id, series_ids=identifiers, include_archived=True
                )
            }
        return {
            identifier: series
            for identifier in identifiers
            if (series := projections.get_artifact_series(identifier)) is not None
        }

    @staticmethod
    def _active_versions_by_series(projections, series_ids) -> dict:
        identifiers = tuple(dict.fromkeys(str(series_id) for series_id in series_ids))
        batch = getattr(projections, "list_active_artifact_versions", None)
        if batch is not None:
            return batch(identifiers)
        return {
            identifier: version
            for identifier in identifiers
            if (version := projections.get_active_artifact_version(identifier)) is not None
        }

    def __init__(
        self,
        uow_factory: UnitOfWorkFactory,
        storage_profiles: StorageProfileCatalog,
        clock: Clock,
        gateway: PluginJobGateway,
        authorization: AuthorizationPolicy | None = None,
    ) -> None:
        self._uow_factory = uow_factory
        self._storage_profiles = storage_profiles
        self._clock = clock
        self._gateway = gateway
        self._authorization = authorization or AuthorizationPolicy()

    def __call__(self, command: SubmitPluginJobCommand, *, planned_issue=None, performers=None, unit=None) -> PluginJob:
        if "compute_host_ids" in command.parameters or "compute_batch_size" in command.parameters:
            validator = getattr(self._gateway, "validate_compute_request", None)
            if validator is None:
                raise ConflictError("Distributed compute requires the persistent server queue")
            validator(command.capability, command.parameters)
        if not self._gateway.is_available(command.capability, command.protocol_version):
            raise ConflictError("No compatible Kraken Agent/plugin capability is available")
        manifest: PluginJobManifestV1 | None = None
        job: PluginJob | None = None
        with (self._uow_factory() if unit is None else nullcontext(unit)) as uow:
            project = uow.projections.get_project(command.project_id)
            if project is None:
                raise NotFoundError("Project was not found")
            if project.state is ProjectState.ARCHIVED:
                raise ConflictError("Archived project is read-only")
            profile = self._storage_profiles.get(project.storage_profile)
            if profile is None:
                raise NotFoundError("Project storage profile was not found")
            if planned_issue is None:
                self._authorization.require(
                    principal=command.context.actor,
                    storage=profile,
                    permission=Permission.RUN_PLUGIN,
                    roles=uow.acl.roles_for(project.id, command.context.actor.id),
                    gitlab_identity_verified=command.context.gitlab_identity_verified,
                )
            else:
                from kraken_manager.application.planned_work_issue import authorize_planned_issue
                from kraken_manager.domain.work_orders import WorkKind, WorkPlacement

                order = uow.projections.get_work_order(command.job_id)
                if (order is None or order.kind != WorkKind.VECTORIZE or order.transport != "files"
                        or order.placement != WorkPlacement.EXTERNAL or order.project_id != project.id
                        or order.created_by != command.context.actor.id or command.capability != "frames.vectorize.v1"
                        or order.vector_representation_id != command.target_representation_id
                        or order.selection != command.selection or order.layer_id != command.layer_id):
                    raise ConflictError("Файловое задание не соответствует карточке работы")
                _, item = authorize_planned_issue(
                    uow, project, planned_issue, principal=command.context.actor, storage=profile,
                    performers=performers, idempotency_key=order.idempotency_key,
                    gitlab_identity_verified=command.context.gitlab_identity_verified,
                )
                if order.id not in item.work_order_ids:
                    raise ConflictError("Файловое задание не связано с этой карточкой")
                planned_issue.validate_selection(layer_id=order.layer_id, kind=order.kind,
                                                 assignee_id=order.assignee_id, selection=order.selection)
            layer = uow.projections.get_layer(command.layer_id)
            if layer is None or layer.project_id != project.id or layer.state is StructureState.ARCHIVED:
                raise NotFoundError("Active layer was not found in the project")
            target = uow.projections.get_representation(command.target_representation_id)
            if (
                target is None
                or target.project_id != project.id
                or target.layer_id != layer.id
                or target.state is StructureState.ARCHIVED
            ):
                raise NotFoundError("Active target representation was not found in the layer")
            required_kind = {
                "frames.vectorize.v1": RepresentationKind.VECTOR,
                "frames.binary-segment.v1": RepresentationKind.IMAGE,
                "frames.binary-segment.v2": RepresentationKind.IMAGE,
                "frames.confidence.v1": RepresentationKind.IMAGE,
            }.get(command.capability)
            if required_kind is not None and target.kind is not required_kind:
                raise ConflictError(f"Plugin capability requires a {required_kind.value} target representation")
            command.selection.validate_bounds(width=project.width, height=project.height)
            parameters = dict(command.parameters)
            if "vector_inputs" in parameters:
                raise ConflictError("Vector input versions are pinned by Kraken, not by the client")
            vector_id = parameters.get("vector_representation_id")
            if vector_id:
                if command.capability != "frames.dataset.prepare.v1":
                    raise ConflictError("This capability has no vector input port")
                vectors = uow.projections.get_representation(RepresentationId(str(vector_id)))
                if (vectors is None or vectors.kind is not RepresentationKind.VECTOR
                    or vectors.project_id != project.id or vectors.layer_id != layer.id
                    or vectors.state is StructureState.ARCHIVED):
                    raise ConflictError("Vector representation was not found in this layer")
                pinned = []
                removed_versions = removed_output_version_ids(uow, layer.id)
                image_versions = self._versions_by_ids(
                    uow.projections, (image.artifact_version_id for image in command.inputs)
                )
                image_source_series = self._series_by_ids(
                    uow.projections, project.id, (version.series_id for version in image_versions.values())
                )
                vector_series_ids = tuple(dict.fromkeys(
                    str(deterministic_frame_series_id(vectors.id, image.frame_id)) for image in command.inputs
                ))
                vector_series = self._series_by_ids(uow.projections, project.id, vector_series_ids)
                vector_active_versions = self._active_versions_by_series(uow.projections, vector_series_ids)
                for image in command.inputs:
                    image_version = image_versions.get(str(image.artifact_version_id))
                    image_series = (
                        None if image_version is None
                        else image_source_series.get(str(image_version.series_id))
                    )
                    if (image_series is None or image_series.representation_id != vectors.source_image_representation_id):
                        raise ConflictError("Vector representation belongs to different source images")
                    series_id = str(deterministic_frame_series_id(vectors.id, image.frame_id))
                    series = vector_series.get(series_id)
                    if series is None or series.archived:
                        continue
                    version = vector_active_versions.get(series_id)
                    if version is None or version.id in removed_versions:
                        continue
                    if version.blob is None or version.media_type != "application/x-cif":
                        raise ConflictError("Dataset preparation requires managed CIF inputs")
                    stem = image.relative_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
                    pinned.append({
                        "frame_id": str(image.frame_id), "artifact_version_id": str(version.id),
                        "sha256": version.sha256, "relative_path": f"inputs/vectors/{stem}.cif",
                    })
                if not pinned:
                    raise ConflictError("No published CIF versions are available; accept the returned vector result first")
                parameters["vector_inputs"] = pinned
            edit_of = parameters.get("edit_of") if command.capability == "frames.dataset.prepare.v1" else None
            if edit_of is not None:
                # Editing a published выборка: the result must land in the edited
                # dataset's artifact series, so the target is validated here and
                # normalized for the result-import stage in the stored manifest.
                if (
                    not isinstance(edit_of, Mapping)
                    or not edit_of.get("artifact_version_id")
                    or not edit_of.get("artifact_series_id")
                ):
                    raise ConflictError("edit_of must name the dataset version and its artifact series")
                try:
                    edit_version_id = validate_uuid(
                        str(edit_of["artifact_version_id"]), field="edit_of.artifact_version_id"
                    )
                    edit_series_id = validate_uuid(
                        str(edit_of["artifact_series_id"]), field="edit_of.artifact_series_id"
                    )
                except ValueError as exc:
                    raise ConflictError("edit_of must contain valid artifact identifiers") from exc
                edited_version = uow.projections.get_artifact_version(ArtifactVersionId(edit_version_id))
                if edited_version is None or not is_training_dataset_artifact(edited_version):
                    raise ConflictError("edit_of must reference a published dataset version")
                edited_series = uow.projections.get_artifact_series(edited_version.series_id)
                if (
                    edited_series is None
                    or edited_series.archived
                    or edited_series.project_id != project.id
                    or edited_series.layer_id != layer.id
                    or str(edited_series.id) != edit_series_id
                ):
                    raise ConflictError("The edited dataset does not belong to this project layer")
                parameters["edit_of"] = {
                    "artifact_version_id": edit_version_id,
                    "artifact_series_id": edit_series_id,
                }
            if "model_version_id" in parameters:
                from kraken_manager.application.model_inputs import resolve_model_input
                from kraken_manager.application.quality import QualityService
                if command.capability not in {"frames.binary-segment.v2", "frames.confidence.v1"}:
                    raise ConflictError("This capability has no managed model input port")
                model, _, metadata = resolve_model_input(uow.projections, project.id, layer.id, parameters)
                QualityService.require_clear_inputs(uow.event_store, project.id, (model.id,), projections=uow.projections)
                parameters.update(metadata)
            manifest = PluginJobManifestV1(
                job_id=command.job_id,
                project_id=project.id,
                layer_id=layer.id,
                target_representation_id=target.id,
                selection=command.selection,
                actor_principal_id=command.context.actor.id,
                capability=command.capability,
                inputs=command.inputs,
                parameters=parameters,
                protocol_version=command.protocol_version,
            )
            if manifest.selection.cardinality() != len(manifest.inputs):
                raise ConflictError("Plugin inputs must cover the frame selection exactly")
            remaining = {item.frame_id for item in manifest.inputs}
            for coordinate in manifest.selection.iter_coordinates():
                remaining.discard(coordinate.frame_id(project.id))
                if not remaining:
                    break
            if remaining:
                raise ConflictError("Plugin input contains a frame outside the immutable selection")
            input_versions = self._versions_by_ids(
                uow.projections, (item.artifact_version_id for item in manifest.inputs)
            )
            input_series = self._series_by_ids(
                uow.projections, project.id, (version.series_id for version in input_versions.values())
            )
            for item in manifest.inputs:
                version = input_versions.get(str(item.artifact_version_id))
                if version is None or version.sha256 != item.sha256:
                    raise ConflictError("Plugin input version/hash does not match Kraken state")
                series = input_series.get(str(version.series_id))
                if (
                    series is None
                    or series.archived
                    or series.project_id != project.id
                    or series.layer_id != layer.id
                    or (
                        series.frame_id != item.frame_id
                        and not (
                            command.capability == "dataset.model.train.v1"
                            and series.scope is ArtifactScope.LAYER_ATTACHMENT
                            and is_training_dataset_artifact(version)
                        )
                    )
                ):
                    raise ConflictError("Plugin input artifact does not belong to the declared layer/frame")

            payload = _manifest_payload(manifest)
            fingerprint = _canonical_fingerprint(payload)
            request_fingerprint = _submission_fingerprint(payload)
            prior = [
                event
                for event in uow.event_store.find_by_idempotency_key(project.id, command.context.idempotency_key)
                if event.event_type == "PluginJobCreated"
            ]
            if prior:
                stored_payload = prior[-1].payload.get("manifest")
                if not isinstance(stored_payload, Mapping):
                    raise ConflictError("Stored plugin job manifest is damaged")
                if _submission_fingerprint(stored_payload) != request_fingerprint:
                    raise ConflictError("Idempotency key was reused with a different plugin manifest")
                manifest = _manifest_from_payload(stored_payload)
                job = uow.projections.get_plugin_job(PluginJobId(str(prior[-1].payload["plugin_job_id"])))
                if job is None:
                    raise ConflictError("Plugin job projection is missing and must be rebuilt")
            else:
                if uow.projections.get_plugin_job(command.job_id) is not None:
                    raise ConflictError("Plugin job ID already exists")
                now = self._clock.now()
                job = PluginJob.create(
                    job_id=command.job_id,
                    project_id=project.id,
                    layer_id=layer.id,
                    selection=manifest.selection,
                    actor_principal_id=manifest.actor_principal_id,
                    target_representation_id=target.id,
                    capability=manifest.capability,
                    created_at=now,
                )
                event = EventEnvelope.create(
                    stream_id=_job_stream(job.id),
                    project_id=project.id,
                    revision=1,
                    event_type="PluginJobCreated",
                    payload={
                        "plugin_job_id": str(job.id),
                        "manifest": payload,
                        "manifest_fingerprint": fingerprint,
                        "request_fingerprint": request_fingerprint,
                        "job": _job_payload(job),
                    },
                    actor=ActorSnapshot.from_principal(command.context.actor),
                    recorded_at=now,
                    effective_at=command.context.effective_at,
                    performer_id=command.context.performer_id,
                    correlation_id=command.context.correlation_id,
                    idempotency_key=command.context.idempotency_key,
                )
                uow.event_store.append(_job_stream(job.id), expected_revision=0, events=(event,))
                uow.projections.save_plugin_job(job)
                if unit is None:
                    uow.commit()
        assert manifest is not None and job is not None
        # Agent enqueue is itself idempotent. If the process dies between the
        # commit and this call, replaying the same command repairs the handoff.
        self._gateway.submit(manifest)
        return job
