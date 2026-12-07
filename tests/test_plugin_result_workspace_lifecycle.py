from pathlib import Path

import pytest

from kraken_manager.infrastructure.layer_deletion import WorkspaceLayerDeletionStorage
from kraken_manager.infrastructure.workspace_files import WorkspaceFileService, WorkspaceRegistry
from kraken_manager.infrastructure.workspace_rename import FilesystemWorkspaceRenameStorage


@pytest.fixture
def workspace(tmp_path):
    source, derived = tmp_path / "source", tmp_path / "derived"
    source.mkdir()
    derived.mkdir()
    files = WorkspaceFileService(WorkspaceRegistry(tmp_path / "registry"))
    binding = files.create_project(
        project_id="project", project_name="Project", source_root=source, derived_root=derived
    )
    return files, binding


def _result(files, binding, category):
    relative = Path(category) / "Metal" / "Run 1"
    destination = Path(binding.derived_project_dir) / relative
    destination.mkdir(parents=True)
    (destination / "artifact.bin").write_bytes(category.encode())
    files.registry.save_plugin_result_directory("project", category, str(relative))
    return destination


def test_catalog_layer_rename_remaps_all_result_paths_and_rollback(workspace):
    files, binding = workspace
    originals = [_result(files, binding, category) for category in ("dataset", "result", "vector")]
    rename = FilesystemWorkspaceRenameStorage(files)
    stage = rename.stage_layer("project", "layer", "Renamed", previous_name="Metal")
    for source in originals:
        relative = Path(files.registry.plugin_result_directories("project")[source.parent.parent.name])
        assert relative.parts[1] == "Renamed"
        assert (
            Path(binding.derived_project_dir) / relative / "artifact.bin"
        ).read_bytes() == source.parent.parent.name.encode()
        assert not source.exists()
    rename.rollback(stage)
    for source in originals:
        assert source.is_dir()
    assert {Path(value).parts[1] for value in files.registry.plugin_result_directories("project").values()} == {"Metal"}


def test_catalog_layer_deletion_removes_result_and_blocks_delayed_publication(workspace):
    files, binding = workspace
    destination = _result(files, binding, "result")
    deletion = WorkspaceLayerDeletionStorage(files)
    assert deletion.is_bound("project", "layer", "Metal")
    stage = deletion.stage("project", "layer", "delete", "Metal")
    assert not destination.exists()
    deletion.rollback(stage)
    assert destination.exists()
    stage = deletion.stage("project", "layer", "delete-again", "Metal")
    deletion.complete("project", "layer", stage)
    assert files.registry.plugin_result_removed("project", "result")
    assert files.registry.plugin_result_directories("project") == {}


def test_result_name_collision_rolls_back_earlier_folder_moves(workspace):
    files, binding = workspace
    first = _result(files, binding, "dataset")
    _result(files, binding, "result")
    conflict = Path(binding.derived_project_dir) / "result" / "Renamed"
    conflict.mkdir()
    (conflict / "keep").write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        FilesystemWorkspaceRenameStorage(files).stage_layer("project", "layer", "Renamed", previous_name="Metal")
    assert first.exists()
    assert (conflict / "keep").read_bytes() == b"existing"
