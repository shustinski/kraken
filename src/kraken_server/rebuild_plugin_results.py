"""Restore imported training datasets, model weights and binary images in a server project."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from uuid import UUID

from kraken_manager.domain.workflows import PluginFrameOutcome, PluginJob, PluginResultManifestV1
from kraken_manager.infrastructure.filesystem._codec import decode_model
from kraken_manager.infrastructure.plugin.result_workspace import (
    MATERIALIZED_RESULT_CAPABILITIES,
    materialize_plugin_result,
)

from .configuration import ServerConfig
from .persistent_services import PostgresServerServices
from .persistent_services_parts.layer_source_scan import _AgentBlobResultReader
from .project_deletion import operation


def _publish_receipt(service: PostgresServerServices, job: PluginJob, layer_name: str, receipt: Mapping) -> Path | None:
    manifest = decode_model(PluginResultManifestV1, receipt["result"])
    if manifest.job_id != job.id:
        raise ValueError("Манифест результата относится к другому заданию")
    outputs = [item for item in manifest.results if item.outcome is PluginFrameOutcome.SUCCEEDED]
    if {item.output_id for item in outputs} != set(receipt["artifact_version_ids"]):
        raise ValueError("Версии файлов в манифесте расходятся с версиями в журнале импорта")
    # The import receipt records the immutable blob digest even if the active version changed.
    references = {item.relative_path: item.sha256 for item in outputs}
    return materialize_plugin_result(
        service.workspace_files,
        job=job,
        layer_name=layer_name,
        manifest=manifest,
        reader=_AgentBlobResultReader(service.uow_factory.blobs, references),
    )


def rebuild_plugin_results(service: PostgresServerServices, project_id: str) -> list[Path]:
    """Replay import receipts without requiring the original agent, an active model or a new job."""
    store = service.projections
    if store.get_project(project_id) is None:
        raise ValueError(f"Проект {project_id} не найден")
    files = service.workspace_files
    if files is None or files.registry.get_project(project_id) is None:
        raise ValueError("Для проекта не настроена папка результатов")
    jobs_by_layer = defaultdict(list)
    for job in store.list_plugin_jobs(project_id):
        if job.capability in MATERIALIZED_RESULT_CAPABILITIES and job.capability != "frames.vectorize.v1":
            jobs_by_layer[str(job.layer_id)].append(job)
    published = []
    for layer in store.list_layers(project_id, include_archived=True):
        if service.events.load_stream(f"layer-files:{layer.id}", event_types=("LayerDeletedV1",)):
            continue
        removed = {
            str(event.payload["plugin_job_id"])
            for event in service.events.load_stream(
                f"layer-pipeline:{layer.id}", event_types=("LayerPipelineActionRemoved",)
            )
            if event.payload.get("plugin_job_id")
        }
        for job in jobs_by_layer.get(str(layer.id), ()):
            if str(job.id) in removed:
                continue
            for event in service.events.load_stream(f"plugin-job:{job.id}", event_types=("PluginResultImported",)):
                directory = _publish_receipt(service, job, layer.name, event.payload)
                if directory is not None:
                    published.append(directory)
    return published


def main() -> None:
    from .composition import postgresql_composition

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-id", type=UUID, required=True)
    args = parser.parse_args()
    ServerConfig.load(args.config).apply_to_environment()
    service = postgresql_composition()["services"]
    project_id = str(args.project_id)
    try:
        with operation(service.engine, project_id):
            for directory in rebuild_plugin_results(service, project_id):
                print(directory)
    finally:
        service.engine.dispose()


if __name__ == "__main__":
    main()
