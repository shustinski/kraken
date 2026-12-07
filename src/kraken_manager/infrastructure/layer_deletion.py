"""Workspace filesystem mechanics for the layer-deletion application port."""

from threading import Thread
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

from kraken_core.safe_files import contained_path
from kraken_manager.application.layer_deletion import StagedLayerDeletion
from kraken_manager.workspace import DerivedRunKind


class WorkspaceLayerDeletionStorage:
    def __init__(self, files):
        self._files = files

    def lock(self, project_id):
        return nullcontext() if self._files is None else self._files.registry.mutation_lock(project_id)

    def is_bound(self, project_id, layer_id, layer_name):
        if self._files is None:
            return False
        if self._files.registry.get_layer(project_id, layer_id) is not None:
            return True
        workspace = self._files.registry.get_project(project_id)
        return workspace is not None and any(
            contained_path(workspace.derived_project_dir, (category, layer_name)).is_dir()
            for category in ("vectors", *(kind.value for kind in DerivedRunKind))
        )

    def has_running_runs(self, project_id, layer_id):
        return self._files is not None and self._files.registry.has_running_runs(project_id, layer_id)

    def stage(self, project_id, layer_id, delete_id, layer_name):
        files = self._files
        workspace = None if files is None else files.registry.get_project(project_id)
        binding = None if files is None else files.registry.get_layer(project_id, layer_id)
        if workspace is None:
            raise ValueError("Layer has no two-root file binding")
        token = files.stage_layer_deletion(project=workspace, binding=binding, delete_id=delete_id, layer_name=layer_name)
        return StagedLayerDeletion(token, binding is None or binding.mode.value == "managed_copy")

    def rollback(self, stage):
        self._files.rollback_layer_deletion(stage.token)

    def complete(self, project_id, layer_id, stage):
        workspace = self._files.registry.get_project(project_id)
        if workspace is not None:
            for job_id, relative in self._files.registry.plugin_result_directories(project_id).items():
                path = contained_path(workspace.derived_project_dir, Path(relative).parts)
                if any(path.is_relative_to(source) for source, _trash in stage.token.moves):
                    self._files.registry.mark_plugin_result_removed(project_id, job_id)
                    self._files.registry.forget_plugin_result_directory(project_id, job_id)
        self._files.registry.remove_layer(project_id, layer_id)

        def purge():
            with self._files.registry.mutation_lock(project_id):
                current = self._files.registry.get_project(project_id)
                token = stage.token
                if current is not None:
                    token = replace(
                        token,
                        trash_roots=tuple(
                            Path(root) / "_trash" / token.delete_id
                            for root in (current.source_project_dir, current.derived_project_dir)
                        ),
                    )
                self._files.purge_layer_deletion(token)

        Thread(
            target=purge,
            name=f"kraken-layer-trash-{stage.token.delete_id}",
            daemon=True,
        ).start()
