"""Replay existing project CIF versions and reviews into its vectors directory."""

from __future__ import annotations

import argparse
from pathlib import Path
from uuid import UUID

from kraken_manager.domain.project import StructureState
from .configuration import ServerConfig
from .persistent_services import PostgresServerServices
from .project_deletion import operation
from .review_archive import sync_review_archive
from .vector_sets import synchronize_vector_layer


def rebuild_project_vectors(service: PostgresServerServices, project_id: str) -> list[dict[str, object]]:
    store = service.projections
    project = store.get_project(project_id)
    if project is None:
        raise ValueError(f"Проект {project_id} не найден")
    if service.workspace_files is None or service.workspace_files.registry.get_project(project_id) is None:
        raise ValueError("Для проекта не настроена папка результатов")
    layers = {
        str(layer.id): layer
        for layer in store.list_layers(project.id, include_archived=True)
        if layer.state is not StructureState.ARCHIVED
        or not service.events.load_stream(f"layer-files:{layer.id}", event_types=("LayerDeletedV1",))
    }
    for batch in store.list_review_batches(project.id):
        if str(batch.layer_id) in layers:
            sync_review_archive(service, project_id, str(batch.id), synchronize_layer=False)
    return [synchronize_vector_layer(service, project_id, layer_id, include_all_sets=True) for layer_id in layers]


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
            for result in rebuild_project_vectors(service, project_id):
                print(
                    f"{result['directory']} — наборов CIF: {result['sets']}, текущих файлов: {result['current_files']}"
                )
    finally:
        service.engine.dispose()


if __name__ == "__main__":
    main()
