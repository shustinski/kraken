"""composition: apply a BDT stitch-layout to a local representation's frames."""
from __future__ import annotations
from typing import Any

from kraken_manager.domain.common import (
    ArtifactVersionId,
    LayerId,
    ProjectId,
    RepresentationId,
)
from kraken_manager.domain.identity import (
    Principal,
    Permission,
)


class BdtLayoutMixin:
    def apply_stitching_layout(
        self,
        *,
        principal: Principal,
        project_id: object,
        layer_id: object,
        representation_id: object,
        stitching_version_id: str,
        dry_run: bool = False,
        idempotency_key: str,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        from kraken_manager.application.authorization import AuthorizationPolicy
        from kraken_manager.application.bdt_layout import apply_bdt_layout
        from kraken_manager.application.errors import ConflictError, NotFoundError
        from kraken_manager.domain.stitching import StitchingKind, validate_stitching_file
        from kraken_manager.infrastructure.blob.filesystem import FilesystemBlobStore
        from kraken_manager.infrastructure.filesystem import FilesystemEventStore

        if not isinstance(dry_run, bool):
            raise ValueError("dry_run must be a boolean")
        identifier = str(project_id)
        with self._uow(identifier)() as uow:
            project = uow.projections.get_project(ProjectId(identifier))
            if project is None:
                raise NotFoundError(f"Project {identifier} was not found")
            AuthorizationPolicy().require(
                principal=principal, storage=self.profiles.get(project.storage_profile),
                permission=Permission.MANAGE_STRUCTURE, roles=uow.acl.roles_for(project.id, principal.id),
            )
            if project.state.value == "archived":
                raise ConflictError("Archived project is read-only")
            layer = uow.projections.get_layer(LayerId(str(layer_id)))
            representation = uow.projections.get_representation(RepresentationId(str(representation_id)))
            if (
                layer is None or representation is None
                or str(layer.project_id) != identifier or str(representation.layer_id) != str(layer.id)
            ):
                raise NotFoundError("Representation was not found in the project and layer")
            if representation.state.value == "archived":
                raise ConflictError("Archived representation is read-only")
            version = uow.projections.get_artifact_version(ArtifactVersionId(str(stitching_version_id)))
            series = None if version is None else uow.projections.get_artifact_series(version.series_id)
            validate_stitching_file(project.id, layer.id, StitchingKind.INTRA_LAYER, version, series)
            stitching_bytes = uow.blobs.read(version.blob)
        return apply_bdt_layout(
            principal=principal, project=project, layer=layer, representation=representation,
            stitching_version_id=str(stitching_version_id),
            stitching_bytes=stitching_bytes,
            idempotency_key=idempotency_key,
            dry_run=dry_run,
            expected_stream_revision=expected_revision,
            projections=self._projection(project.id),
            events=FilesystemEventStore(self.catalog_root, identifier),
            uow_factory=self._uow(identifier), profiles=self.profiles, clock=self.clock,
            blobs=FilesystemBlobStore.for_project(self.catalog_root, identifier),
        )
