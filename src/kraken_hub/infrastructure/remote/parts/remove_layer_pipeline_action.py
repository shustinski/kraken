"""remote_client: remove layer pipeline action."""
from __future__ import annotations
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from uuid import uuid4
from kraken_manager.domain.identity import (
    Principal,
)
from kraken_manager.domain.project import (
    Layer,
    Project,
    Representation,
)

from kraken_hub.infrastructure.remote.parts.remote_history_event import _RemoteHistoryEvent


class RemoveLayerPipelineActionMixin:
    def publish_karakal_analysis(
        self,
        *,
        principal: Principal,
        project_id: object,
        layer_id: object,
        frame_confidence: dict[str, float],
        report: dict[str, object],
        parameters: dict[str, object],
        plugin_version: str,
        idempotency_key: str,
    ) -> object:
        del principal
        stream_id = f"karakal:{layer_id}"
        payload = self._call(
            "POST",
            f"/api/v1/projects/{project_id}/analyses/karakal",
            payload={
                "layer_id": str(layer_id),
                "frame_confidence": frame_confidence,
                "report": report,
                "parameters": parameters,
                "plugin_version": plugin_version,
            },
            idempotency_key=idempotency_key,
            if_match=self._stream_revision(project_id, stream_id),
        )
        return self._karakal_run(project_id, payload)

    def latest_karakal_analysis(self, project_id, layer_id, *, as_of=None):
        from kraken_manager.application.frame_queries import latest_karakal_analysis

        return latest_karakal_analysis(self.history, project_id, layer_id, as_of=as_of)

    @staticmethod
    def _karakal_run(project_id: object, event: Mapping[str, object]):
        from kraken_manager.application.frame_queries import karakal_analysis_from_event
        from kraken_hub.infrastructure.remote.parts.remote_history_event import _RemoteHistoryEvent

        return karakal_analysis_from_event(_RemoteHistoryEvent(event, project_id=str(project_id)))

    def record_layer_pipeline_action(
        self,
        *,
        principal: Principal,
        project_id: object,
        layer_id: object,
        action: str,
        node_id: str,
        plugin_id: str,
        capability: str,
        mode: str,
        parameters: dict[str, object] | None = None,
    ) -> object:
        del principal
        stream_id = f"layer-pipeline:{layer_id}"
        payload = self._call(
            "POST",
            f"/api/v1/projects/{project_id}/pipeline-actions",
            payload={
                "event_type": "LayerPipelineActionRequested",
                "layer_id": str(layer_id),
                "action": action,
                "node_id": node_id,
                "plugin_id": plugin_id,
                "capability": capability,
                "mode": mode,
                "parameters": dict(parameters or {}),
                "state": "launched",
            },
            idempotency_key=f"pipeline:{layer_id}:{uuid4()}",
            if_match=self._stream_revision(project_id, stream_id),
        )
        return _RemoteHistoryEvent(payload, project_id=str(project_id))

    def set_layer_stitching_status(
        self, *, principal, project_id, layer_id, kind: str, completed: bool, version_id: str = "",
    ):
        del principal
        payload = self._call(
            "POST", f"/api/v1/projects/{project_id}/pipeline-actions",
            payload={"event_type": "LayerStitchingStatusChangedV1", "layer_id": str(layer_id),
                "kind": kind, "completed": completed, "version_id": version_id},
            idempotency_key=f"stitching:{uuid4()}",
            if_match=self._stream_revision(project_id, f"layer-pipeline:{layer_id}"),
        )
        return _RemoteHistoryEvent(payload, project_id=str(project_id))

    def remove_layer_pipeline_action(
        self,
        *,
        principal: Principal,
        project_id: object,
        layer_id: object,
        action_event_id: str,
        remove_task: bool = False,
    ) -> object:
        del principal
        target = self._project_event(project_id, str(action_event_id))
        layer_matches = (
            target is not None
            and target.event_type in {"LayerPipelineActionRequested", "PluginJobCreated"}
            and str(target.payload.get("layer_id", target.payload.get("manifest", {}).get("layer_id", "")))
            == str(layer_id)
        )
        target = target if layer_matches else None
        if target is None:
            raise ValueError("Pipeline step does not exist in this layer")
        stream_id = f"layer-pipeline:{layer_id}"
        payload = self._call(
            "POST",
            f"/api/v1/projects/{project_id}/pipeline-actions",
            payload={
                "event_type": "LayerPipelineActionRemoved",
                "layer_id": str(layer_id),
                "action_event_id": target.event_id,
                "remove_task": remove_task,
                "plugin_job_id": str(target.payload.get("plugin_job_id", "")),
                "action": str(target.payload.get("action", "")),
            },
            idempotency_key=f"pipeline-remove:{target.event_id}:{'task' if remove_task else 'step'}",
            if_match=self._stream_revision(project_id, stream_id),
        )
        return _RemoteHistoryEvent(payload, project_id=str(project_id))

    def matrix_viewport(
        self,
        project_id: object,
        *,
        layer_id: object,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        lod: int = 0,
        representation_ids: object = (),
        include_missing: bool = True,
    ) -> Mapping[str, object]:
        query = urllib.parse.urlencode(
            [
                ("layer_id", str(layer_id)),
                ("x1", str(x1)),
                ("y1", str(y1)),
                ("x2", str(x2)),
                ("y2", str(y2)),
                ("lod", str(lod)),
                ("include_missing", "true" if include_missing else "false"),
                *[("representation_id", str(value)) for value in representation_ids],
            ]
        )
        return self._call(
            "GET",
            f"/api/v1/projects/{project_id}/viewport?{query}",
        )

    def matrix_mosaic(
        self,
        project_id: object,
        *,
        layer_id: object,
        representation_ids: object = (),
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        orientation: str = "y_down",
    ) -> bytes:
        query = urllib.parse.urlencode(
            [
                ("layer_id", str(layer_id)),
                ("x1", str(x1)),
                ("y1", str(y1)),
                ("x2", str(x2)),
                ("y2", str(y2)),
                ("orientation", str(orientation)),
                ("pending", "accepted"),
                *[("representation_id", str(value)) for value in representation_ids],
            ]
        )
        from kraken_core.frame_matrix.prepared_tiles import MatrixTileNotReady
        from kraken_hub.application.remote_error import RemoteServerError

        try:
            payload = b"".join(
                self._http.iter_bytes(
                    f"/api/v1/projects/{project_id}/viewport-mosaic?{query}",
                    token=self.auth.access_token,
                )
            )
            if not payload:
                raise MatrixTileNotReady("matrix tile is not prepared")
            return payload
        except RemoteServerError as exc:
            if exc.status == 404 and "not prepared" in str(exc).lower():
                raise MatrixTileNotReady("matrix tile is not prepared") from exc
            raise

    def regenerate_matrix_tiles(self, project_id: object, *, layer_id: object | None = None) -> int:
        query = "" if layer_id is None else "?" + urllib.parse.urlencode({"layer_id": str(layer_id)})
        result = self._call("POST", f"/api/v1/projects/{project_id}/thumbnails/regenerate{query}")
        return int(result["layers"])

    def materialize_representation_inputs(
        self, *, principal: Principal, project: Project, layer: Layer, representation: Representation
    ) -> tuple[object, ...]:
        del principal
        self._call(
            "POST",
            f"/api/v1/projects/{project.id}/layers/{layer.id}/representations/{representation.id}/prepare-inputs",
            payload={},
            idempotency_key=f"workspace-inputs:{representation.id}",
            timeout=600,
        )
        return self.frame_cells(project.id, layer.id, representation.id)
