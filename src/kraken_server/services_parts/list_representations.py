"""services: list representations."""
from __future__ import annotations
from datetime import datetime
from typing import TYPE_CHECKING
from typing import Any

from kraken_server.services_parts.command_context import NotFoundError, ValidationError


class ListRepresentationsMixin:
    def assign_project_role(
        self, project_id: str, principal_id: str, role: str, context: CommandContext
    ) -> dict[str, Any]:
        return self._change_project_role(project_id, principal_id, role, context, revoke=False)

    def revoke_project_role(
        self, project_id: str, principal_id: str, role: str, context: CommandContext
    ) -> dict[str, Any]:
        return self._change_project_role(project_id, principal_id, role, context, revoke=True)

    def get_representation(
        self, project_id: str, representation_id: str,
        *, layer_id: str | None = None, include_archived: bool = False, as_of: datetime | None = None,
    ) -> dict[str, Any]:
        self.get_project(project_id)
        if as_of is not None:
            raise ValidationError("Historical reads are unavailable in the in-memory backend")
        with self._lock:
            layers = self._layers[project_id]
            for layer in layers:
                if layer_id is not None and layer["layer_id"] != layer_id:
                    continue
                for value in self._representations.get(layer["layer_id"], ()):
                    if value["representation_id"] == representation_id:
                        if not include_archived and value["state"] == "archived":
                            raise NotFoundError(representation_id)
                        return dict(value)
        raise NotFoundError(representation_id)

    def list_representations(
        self, project_id: str, layer_id: str, *, include_archived: bool = False,
        kind: str | None = None, source_image_representation_id: str | None = None, purpose: str | None = None,
    ) -> list[dict[str, Any]]:
        self.get_project(project_id)
        if layer_id not in self._representations:
            raise NotFoundError(layer_id)
        with self._lock:
            return [
                dict(item)
                for item in self._representations[layer_id]
                if (include_archived or item["state"] != "archived")
                and (kind is None or item["kind"] == kind)
                and (purpose is None or ("vector" if item["kind"] == "vector"
                                        else item.get("purpose", "source")) == purpose)
                and (source_image_representation_id is None
                     or item.get("source_image_representation_id") == source_image_representation_id)
            ]

if TYPE_CHECKING:
    from kraken_server.services_parts.command_context import CommandContext
