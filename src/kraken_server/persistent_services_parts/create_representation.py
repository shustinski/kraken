"""persistent_services: create representation."""
from __future__ import annotations
from datetime import datetime
from collections.abc import Mapping
from typing import Any
from kraken_manager.application.dto import (
    CreateRepresentationCommand,
)
from kraken_manager.application.dto import (
    CommandContext as ApplicationCommandContext,
)
from kraken_manager.application.errors import (
    AuthorizationError as ApplicationAuthorizationError,
)
from kraken_manager.application.errors import (
    ConcurrencyError as ApplicationConcurrencyError,
)
from kraken_manager.application.errors import (
    ConflictError as ApplicationConflictError,
)
from kraken_manager.application.errors import (
    NotFoundError as ApplicationNotFoundError,
)
from kraken_manager.application.errors import (
    StorageCapabilityError,
)
from kraken_manager.domain.common import (
    RepresentationId,
    validate_uuid,
)
from kraken_manager.domain.project import (
    RepresentationKind,
    RepresentationPurpose,
)
from kraken_server.services import CommandContext, ConflictError, ForbiddenError, NotFoundError, ValidationError

from kraken_server.persistent_services_parts.layer_source_scan import (
    _layer_id,
    _project_id,
    _representation_dict,
)


class CreateRepresentationMixin:
    def _authorize_representation_import(self, project_id, context):
        from kraken_manager.application.authorization import AuthorizationPolicy
        from kraken_manager.domain.identity import Permission

        project = self.projections.get_project(_project_id(project_id))
        if project is None:
            raise NotFoundError(project_id)
        actor = self._actor(context.actor_id)
        AuthorizationPolicy().require(
            principal=actor, storage=self.profiles.get(project.storage_profile),
            permission=Permission.MANAGE_STRUCTURE,
            roles=self.identities.roles_for(project.id, actor.id), gitlab_identity_verified=True,
        )
        if project.state.value == "archived":
            raise ConflictError("Archived project is read-only")
        return project, actor

    def plan_import_directory(self, project_id, payload, context):
        from dataclasses import replace
        from kraken_core.safe_files import ensure_regular_directory, open_regular_read
        from kraken_manager.application.imports import (
            ImportIssue,
            ImportMappingMode,
            ImportPlan,
            ImportPlanner,
            ImportSource,
            import_source_suffixes,
        )
        from kraken_manager.domain.project import RepresentationKind
        from kraken_manager.infrastructure.filesystem._codec import encode_model
        import hashlib

        try:
            project, _actor = self._authorize_representation_import(project_id, context)
            root = ensure_regular_directory(self.resolve_storage_path(payload["directory"]))
            kind = RepresentationKind(payload.get("kind", "image"))
            suffixes = import_source_suffixes(kind)
            mode = ImportMappingMode(payload.get("mode", "xy_filename"))
            bdt_mapping = None
            if mode is ImportMappingMode.BDT:
                from kraken_manager.domain.bdt import parse_bdt

                bdt_path_value = payload.get("bdt_path")
                if not isinstance(bdt_path_value, str) or not bdt_path_value.strip():
                    raise ValidationError("Файл раскладки BDT не указан")
                with open_regular_read(self.resolve_storage_path(bdt_path_value)) as bdt_stream:
                    bdt_document = parse_bdt(bdt_stream.read())
                if not bdt_document.valid:
                    plan = ImportPlan(
                        width=project.width,
                        height=project.height,
                        items=(),
                        issues=tuple(
                            ImportIssue("bdt_parse", f"Строка {error.line}: {error.message}", True)
                            for error in bdt_document.errors
                        ),
                        total_bytes=0,
                        missing_coordinates=0,
                    )
                    return encode_model(plan)
                bdt_mapping = bdt_document.mapping()
            sources = []
            ignored = 0
            for path in sorted(root.iterdir(), key=lambda item: item.name.casefold()):
                if not path.is_file():
                    continue
                if path.suffix.casefold() not in suffixes:
                    ignored += 1
                    continue
                digest = hashlib.sha256()
                with open_regular_read(path, root=root) as stream:
                    while chunk := stream.read(1024 * 1024):
                        digest.update(chunk)
                sources.append(ImportSource(str(path), path.name, path.stat().st_size, digest.hexdigest()))
            plan = ImportPlanner().plan(
                width=project.width, height=project.height, sources=tuple(sources),
                mode=mode, regex=payload.get("regex"), bdt=bdt_mapping,
            )
            label = (
                "vector files (CIF)"
                if kind is RepresentationKind.VECTOR
                else "frame images (JPG, JPEG, PNG or BMP)"
            )
            issues = list(plan.issues)
            if not sources:
                issues.append(
                    ImportIssue("no_import_sources", f"No {label} were found in the folder", True)
                )
            elif ignored:
                issues.append(
                    ImportIssue("ignored_files", f"Ignored {ignored} file(s) that are not {label}", False)
                )
            if issues != list(plan.issues):
                plan = replace(plan, issues=tuple(issues))
            return encode_model(plan)
        except Exception as exc:
            self._translate_lifecycle_error(exc)
            raise AssertionError("unreachable")

    def commit_managed_import(self, project_id, layer_id, representation_id, payload, context):
        from dataclasses import replace
        from kraken_manager.application.imports import ImportPlan
        from kraken_manager.application.managed_import import commit_managed_import
        from kraken_manager.infrastructure.import_content import FilesystemImportContentReader
        from kraken_manager.infrastructure.filesystem._codec import decode_model, encode_model
        from kraken_manager.infrastructure.blob.filesystem import BlobIntegrityError
        from kraken_server.persistent_services_parts.layer_source_scan import SystemClock

        try:
            project, actor = self._authorize_representation_import(project_id, context)
            layer = self.projections.get_layer(_layer_id(layer_id))
            representation = self.projections.get_representation(RepresentationId(str(representation_id)))
            if layer is None or representation is None or layer.project_id != project.id or representation.layer_id != layer.id:
                raise NotFoundError("Representation was not found in the project and layer")
            plan = decode_model(ImportPlan, payload["plan"])
            plan = replace(plan, items=tuple(
                replace(item, source=replace(item.source, source_key=str(self.resolve_storage_path(item.source.source_key))))
                for item in plan.items
            ))
            versions = commit_managed_import(
                principal=actor, project=project, layer=layer, representation=representation,
                plan=plan, idempotency_key=context.idempotency_key, projections=self.projections,
                events=self.events, uow_factory=self.uow_factory, profiles=self.profiles,
                clock=SystemClock(), content_reader=FilesystemImportContentReader(), gitlab_identity_verified=True,
            )
            if representation.kind is RepresentationKind.VECTOR:
                from kraken_server.vector_sets import synchronize_vector_layer

                synchronize_vector_layer(self, project_id, layer_id, representation_id=representation_id)
            return {"versions": [encode_model(version) for version in versions]}
        except (KeyError, BlobIntegrityError, FileNotFoundError) as exc:
            raise ValidationError(str(exc)) from exc
        except Exception as exc:
            self._translate_lifecycle_error(exc)
            raise AssertionError("unreachable")

    def representation_frame_count(self, project_id, layer_id, representation_id):
        return self.projections.representation_frame_count(_project_id(project_id), _layer_id(layer_id),
                                                          validate_uuid(str(representation_id)))

    def apply_stitching_layout(self, project_id, layer_id, representation_id, payload, context):
        """Reapply a BDT stitch-layout to the frames of one image representation."""
        from kraken_manager.application.bdt_layout import apply_bdt_layout
        from kraken_manager.domain.common import ArtifactVersionId
        from kraken_manager.domain.stitching import StitchingKind, validate_stitching_file
        from kraken_server.persistent_services_parts.layer_source_scan import SystemClock

        try:
            project, actor = self._authorize_representation_import(project_id, context)
            layer = self.projections.get_layer(_layer_id(layer_id))
            representation = self.projections.get_representation(RepresentationId(str(representation_id)))
            if (
                layer is None or representation is None
                or layer.project_id != project.id or representation.layer_id != layer.id
            ):
                raise NotFoundError("Representation was not found in the project and layer")
            if representation.state.value == "archived":
                raise ConflictError("Archived representation is read-only")
            if layer.state.value == "archived":
                raise ConflictError("Archived layer is read-only")
            if not isinstance(payload.get("dry_run", False), bool):
                raise ValidationError("dry_run must be a boolean")
            version = self.projections.get_artifact_version(
                ArtifactVersionId(str(payload.get("stitching_version_id", "")))
            )
            series = None if version is None else self.projections.get_artifact_series(version.series_id)
            validate_stitching_file(project.id, layer.id, StitchingKind.INTRA_LAYER, version, series)
            return apply_bdt_layout(
                principal=actor, project=project, layer=layer, representation=representation,
                stitching_version_id=str(payload.get("stitching_version_id", "")),
                stitching_bytes=self.uow_factory.blobs.read(version.blob),
                idempotency_key=context.idempotency_key,
                dry_run=bool(payload.get("dry_run", False)),
                expected_stream_revision=context.expected_revision,
                projections=self.projections, events=self.events, uow_factory=self.uow_factory,
                profiles=self.profiles, clock=SystemClock(),
                gitlab_identity_verified=True,
            )
        except Exception as exc:
            self._translate_lifecycle_error(exc)
            raise AssertionError("unreachable")

    def get_representation(
        self, project_id: str, representation_id: str,
        *, layer_id: str | None = None, include_archived: bool = False, as_of: datetime | None = None,
    ) -> dict[str, Any]:
        self.get_project(project_id)
        if layer_id is not None:
            self.get_layer(project_id, layer_id, include_archived=True, as_of=as_of)
        try:
            value = self.projections.get_representation(RepresentationId(representation_id), as_of=as_of)
        except (TypeError, ValueError) as exc:
            raise ValidationError("Invalid representation id") from exc
        if value is None or str(value.project_id) != project_id:
            raise NotFoundError(representation_id)
        if layer_id is not None and str(value.layer_id) != layer_id:
            raise NotFoundError(representation_id)
        if not include_archived and value.state.value == "archived":
            raise NotFoundError(representation_id)
        return _representation_dict(value)

    def list_representations(
        self, project_id: str, layer_id: str, *, include_archived: bool = False, as_of=None,
        kind: str | None = None, source_image_representation_id: str | None = None, purpose: str | None = None,
    ) -> list[dict[str, Any]]:
        self.get_project(project_id)
        try:
            layer = self.projections.get_layer(_layer_id(layer_id), as_of=as_of)
        except (TypeError, ValueError) as exc:
            raise ValidationError("Invalid layer id") from exc
        if layer is None or str(layer.project_id) != project_id:
            raise NotFoundError(layer_id)
        return [
            _representation_dict(representation)
            for representation in self.projections.list_representations(
                layer.id, include_archived=include_archived, as_of=as_of,
                kind=kind, source_image_representation_id=source_image_representation_id, purpose=purpose,
            )
        ]

    def create_representation(
        self,
        project_id: str,
        layer_id: str,
        payload: Mapping[str, Any],
        context: CommandContext,
    ) -> dict[str, Any]:
        actor = self._actor(context.actor_id)
        try:
            representation = self._create_representation(
                CreateRepresentationCommand(
                    context=ApplicationCommandContext(
                        actor=actor,
                        idempotency_key=context.idempotency_key,
                        gitlab_identity_verified=True,
                    ),
                    project_id=_project_id(project_id),
                    layer_id=_layer_id(layer_id),
                    name=str(payload.get("name", "")),
                    kind=RepresentationKind(str(payload.get("kind", ""))),
                    purpose=RepresentationPurpose(
                        str(
                            payload.get(
                                "purpose",
                                "vector" if str(payload.get("kind", "")) == "vector" else "source",
                            )
                        )
                    ),
                    expected_layer_revision=self._require_revision(context),
                    note=str(payload.get("note", "")),
                    source=None if payload.get("source") is None else str(payload["source"]),
                    source_image_representation_id=(
                        None
                        if payload.get("source_image_representation_id") is None
                        else RepresentationId(str(payload["source_image_representation_id"]))
                    ),
                    active=bool(payload.get("active", False)),
                )
            )
            if representation.kind is RepresentationKind.VECTOR and representation.active:
                from kraken_server.vector_sets import synchronize_vector_layer

                synchronize_vector_layer(self, project_id, layer_id)
            return _representation_dict(representation)
        except ApplicationNotFoundError as exc:
            raise NotFoundError(str(exc)) from exc
        except (ApplicationConcurrencyError, ApplicationConflictError) as exc:
            raise ConflictError(str(exc)) from exc
        except ApplicationAuthorizationError as exc:
            raise ForbiddenError(str(exc)) from exc
        except (StorageCapabilityError, ValueError, TypeError) as exc:
            raise ValidationError(str(exc)) from exc
