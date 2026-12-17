"""remote_client: create representation."""
from __future__ import annotations
from collections.abc import Mapping
from datetime import datetime
from urllib.parse import urlencode
from kraken_manager.domain.identity import (
    Principal,
)
from kraken_manager.domain.project import (
    Layer,
    Project,
    Representation,
    RepresentationKind,
    RepresentationPurpose,
    StructureState,
)


from kraken_hub.infrastructure.remote.parts.extract_review_archive import RemoteServerError


class CreateRepresentationMixin:
    def reorder_layer(
        self, *, principal: Principal, project: Project, layer: Layer,
        order: int, idempotency_key: str,
    ) -> Layer:
        del principal
        payload = self._call(
            "POST", f"/api/v1/projects/{project.id}/layers/{layer.id}/reorder",
            payload={"order": order}, idempotency_key=idempotency_key,
            if_match=layer.revision,
        )
        if not isinstance(payload, Mapping):
            raise TypeError("Server returned an invalid layer")
        return self._layer(project.id, payload)

    def delete_layer(
        self,
        *,
        principal: Principal,
        project: Project,
        layer: Layer,
        confirmation_name: str,
        idempotency_key: str,
    ) -> Layer:
        from typing import cast
        from kraken_manager.application.dto import CommandContext, DeleteLayerCommand

        return cast(Layer, self.execute_project_command(DeleteLayerCommand(
            context=CommandContext(actor=principal, idempotency_key=idempotency_key),
            project_id=project.id, layer_id=layer.id, confirmation_name=confirmation_name, expected_revision=layer.revision,
        )))

    def reorder_layers(
        self,
        *,
        principal: Principal,
        project: Project,
        layers: tuple[Layer, ...] | list[Layer],
        layer_ids: tuple[str, ...],
        idempotency_key: str,
    ) -> tuple[Layer, ...]:
        del principal
        payload = self._call(
            "POST",
            f"/api/v1/projects/{project.id}/layers/reorder",
            payload={
                "layer_ids": list(layer_ids),
                "expected_revisions": {
                    str(layer.id): layer.revision for layer in layers
                },
            },
            idempotency_key=idempotency_key,
        )
        values = payload.get("items", ()) if isinstance(payload, Mapping) else ()
        return tuple(
            self._layer(project.id, item)
            for item in values
            if isinstance(item, Mapping)
        )

    def archive_layer(
        self,
        *,
        principal: Principal,
        project: Project,
        layer: Layer,
        idempotency_key: str,
        reason: str = "",
    ) -> Layer:
        del principal
        payload = self._call(
            "POST",
            f"/api/v1/projects/{project.id}/layers/{layer.id}/archive",
            payload={"reason": reason},
            idempotency_key=idempotency_key,
            if_match=layer.revision,
        )
        if not isinstance(payload, Mapping):
            raise TypeError("Server returned an invalid layer")
        return self._layer(project.id, payload)

    def restore_layer(
        self,
        *,
        principal: Principal,
        project: Project,
        layer: Layer,
        idempotency_key: str,
    ) -> Layer:
        del principal
        payload = self._call(
            "POST",
            f"/api/v1/projects/{project.id}/layers/{layer.id}/restore",
            payload={},
            idempotency_key=idempotency_key,
            if_match=layer.revision,
        )
        if not isinstance(payload, Mapping):
            raise TypeError("Server returned an invalid layer")
        return self._layer(project.id, payload)

    def get_representation(
        self, project_id: object, representation_id: object,
        *, layer_id: object | None = None, include_archived: bool = False, as_of: datetime | None = None,
    ) -> Representation | None:
        params = {}
        if include_archived:
            params["include_archived"] = "true"
        if as_of is not None:
            params["as_of"] = as_of.isoformat()
        suffix = "?" + urlencode(params) if params else ""
        scope = f"/layers/{layer_id}" if layer_id is not None else ""
        try:
            payload = self._call("GET", f"/api/v1/projects/{project_id}{scope}/representations/{representation_id}{suffix}")
        except RemoteServerError as exc:
            if exc.status == 404:
                return None
            raise
        if not isinstance(payload, Mapping):
            raise TypeError("Server returned an invalid representation")
        return self._representation(project_id, payload["layer_id"] if layer_id is None else layer_id, payload)

    def list_representations(
        self,
        project_id: object,
        layer_id: object,
        *,
        include_archived: bool = False,
        as_of: datetime | None = None,
        kind: str | None = None, source_image_representation_id: str | None = None, purpose: str | None = None,
    ) -> tuple[Representation, ...]:
        suffix = "?include_archived=true" if include_archived else ""
        if as_of is not None:
            suffix += ("&" if suffix else "?") + urlencode({"as_of": as_of.isoformat()})
        for key, value in (("kind", kind), ("source_image_representation_id", source_image_representation_id),
                           ("purpose", purpose)):
            if value is not None:
                suffix += ("&" if suffix else "?") + urlencode({key: str(value)})
        payload = self._call(
            "GET",
            f"/api/v1/projects/{project_id}/layers/{layer_id}/representations"
            + suffix,
        )
        values = payload.get("items", ()) if isinstance(payload, Mapping) else ()
        representations = tuple(
            self._representation(project_id, layer_id, item)
            for item in values
            if isinstance(item, Mapping)
        )
        return tuple(
            item
            for item in representations
            if (include_archived or item.state is not StructureState.ARCHIVED)
            and (kind is None or item.kind == kind)
            and (purpose is None or item.purpose == purpose)
            and (source_image_representation_id is None
                 or str(item.source_image_representation_id) == str(source_image_representation_id))
        )

    def create_representation(
        self,
        *,
        principal: Principal,
        project: Project,
        layer: Layer,
        name: str,
        kind: RepresentationKind,
        idempotency_key: str,
        note: str = "",
        source: str | None = None,
        source_image_representation_id: object | None = None,
        active: bool = False,
        purpose: RepresentationPurpose = RepresentationPurpose.SOURCE,
        planned_issue=None,
    ) -> Representation:
        # ``planned_issue`` keeps the remote signature aligned with the embedded service. Creating
        # a representation as part of a planned vector-issue is only wired into the embedded
        # (workstation) backend today; the server command pipeline has no planned-issue path yet,
        # so request it explicitly rather than silently ignoring it and creating the wrong thing.
        if planned_issue is not None:
            raise NotImplementedError(
                "Planned-issue representation creation is not available against a Kraken Server."
            )
        del principal
        payload = self._call(
            "POST",
            f"/api/v1/projects/{project.id}/layers/{layer.id}/representations",
            payload={
                "name": name,
                "kind": kind.value,
                "purpose": (
                    RepresentationPurpose.VECTOR.value
                    if kind is RepresentationKind.VECTOR
                    else purpose.value
                ),
                "note": note,
                "source": source,
                "source_image_representation_id": (
                    None
                    if source_image_representation_id is None
                    else str(source_image_representation_id)
                ),
                "active": active,
            },
            idempotency_key=idempotency_key,
            if_match=layer.revision,
        )
        if not isinstance(payload, Mapping):
            raise TypeError("Server returned an invalid representation")
        return self._representation(project.id, layer.id, payload)

    def _update_representation(
        self,
        *,
        project: Project,
        layer: Layer,
        representation: Representation,
        operation: Mapping[str, object],
        idempotency_key: str,
    ) -> Representation:
        payload = self._call(
            "PATCH",
            f"/api/v1/projects/{project.id}/layers/{layer.id}/representations/{representation.id}",
            payload={
                **operation,
                "expected_representation_revision": representation.revision,
            },
            idempotency_key=idempotency_key,
            if_match=layer.revision,
        )
        if not isinstance(payload, Mapping):
            raise TypeError("Server returned an invalid representation")
        return self._representation(project.id, layer.id, payload)

    def rename_representation(
        self,
        *,
        principal: Principal,
        project: Project,
        layer: Layer,
        representation: Representation,
        name: str,
        idempotency_key: str,
    ) -> Representation:
        del principal
        return self._update_representation(
            project=project,
            layer=layer,
            representation=representation,
            operation={"name": name},
            idempotency_key=idempotency_key,
        )

    def update_representation_note(
        self,
        *,
        principal: Principal,
        project: Project,
        layer: Layer,
        representation: Representation,
        note: str,
        idempotency_key: str,
    ) -> Representation:
        del principal
        return self._update_representation(
            project=project,
            layer=layer,
            representation=representation,
            operation={"note": note},
            idempotency_key=idempotency_key,
        )
