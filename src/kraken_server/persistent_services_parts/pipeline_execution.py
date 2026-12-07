"""Persistent layer graph orchestration using existing server job handlers."""

import logging

from kraken_manager.infrastructure.pipeline_runtime import PipelineRuntime
from kraken_manager.domain.project import ProjectState, StructureState
from .layer_source_scan import SystemClock


class PipelineExecutionMixin:
    def _layer_runtime(self):
        return PipelineRuntime(
            self.uow_factory,
            self.profiles,
            SystemClock(),
            self._submit_plugin_job,
            self._cancel_plugin_job,
            verified=True,
            stitch_dispatch=lambda project_id, job_id, principal: self.dispatch_stitch_project(project_id),
            stitch_cancel=lambda project_id, job_id, principal: self.agent_gateway.cancel(job_id) if self.agent_gateway is not None else None,
        )

    def get_layer_pipeline(self, project_id, layer_id):
        try:
            return self._layer_runtime().get(project_id, layer_id)
        except Exception as exc:
            self._translate_planning_error(exc)
            raise

    def transport_layer_pipeline(self, project_id, layer_id, payload, context, *, define=False):
        try:
            actor = self._actor(context.actor_id)
            runtime = self._layer_runtime()
            common = dict(
                principal=actor, expected_revision=context.expected_revision, idempotency_key=context.idempotency_key
            )
            if define:
                return runtime.define(project_id, layer_id, payload, **common)
            if set(payload) - {"operation", "node_id"}:
                raise ValueError("Invalid pipeline command fields")
            return runtime.command(project_id, layer_id, payload["operation"], node_id=payload.get("node_id"), **common)
        except Exception as exc:
            self._translate_planning_error(exc)
            raise

    def run_pipeline_cycle(self):
        if getattr(self, "_submit_plugin_job", None) is None and not hasattr(getattr(self, "agent_gateway", None), "submit_stitch"):
            return 0
        gateway = getattr(self, "agent_gateway", None)
        if gateway is not None and hasattr(gateway, "_insert_queue_payload"):
            from kraken_server.plugin_batch_queue import reconcile_batches
            reconcile_batches(gateway, self._import_agent_publications)
        count = 0
        for event in self.events.latest_pipeline_workflows():
            project_id = str(event.project_id)
            layer_id = event.stream_id.removeprefix("layer-pipeline:")
            try:
                project = self.projections.get_project(project_id)
                if project is None or project.state is not ProjectState.ACTIVE:
                    continue
                layer = self.projections.get_layer(layer_id)
                if (layer is None or str(layer.project_id) != project_id
                        or layer.state is StructureState.ARCHIVED):
                    continue
                state = event.payload["workflow"]
                actor = self._actor(state["actor_id"])
                self._layer_runtime().tick(project_id, layer_id, principal=actor)
                count += 1
            except Exception:
                logging.getLogger(__name__).exception("Pipeline cycle failed for layer %s", layer_id)
        return count
