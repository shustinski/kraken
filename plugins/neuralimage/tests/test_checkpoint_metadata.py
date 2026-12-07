from __future__ import annotations

import threading

import pytest
from PyQt6.QtCore import QObject

from neuralimage.infrastructure.checkpoint_metadata import (
    CheckpointMetadata,
    read_checkpoint_metadata,
)
from neuralimage.view.checkpoint_metadata import CheckpointMetadataReader


def test_reads_real_saved_model_artifact_and_invalidates_cache(tmp_path, monkeypatch):
    import torch
    from neuralimage.model.NeuralNetwork.model_io import save_model_artifact

    path = tmp_path / "model.pth"
    model = torch.nn.Conv2d(1, 2, 1)
    save_model_artifact(model, path, model_name="Conv2d", input_channels=1)
    original = torch.load
    calls = []

    def counted(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "load", counted)
    first = read_checkpoint_metadata(str(path))
    assert first.status == "known"
    assert first.architecture == "Conv2d"
    assert first.input_channels == 1
    assert read_checkpoint_metadata(str(path)) == first
    assert len(calls) == 1
    assert calls[0] == {"map_location": "meta", "weights_only": True, "mmap": True}
    save_model_artifact(model, path, model_name="Changed architecture", input_channels=1)
    assert read_checkpoint_metadata(str(path)).architecture == "Changed architecture"
    assert len(calls) == 2


def test_old_artifact_and_missing_metadata_are_unknown(tmp_path):
    import torch

    bare = tmp_path / "bare.pth"
    torch.save(torch.nn.Linear(2, 1).state_dict(), bare)
    assert read_checkpoint_metadata(str(bare)).status == "unknown"
    legacy = tmp_path / "legacy.pth"
    torch.save(torch.nn.Linear(2, 1), legacy)
    assert read_checkpoint_metadata(str(legacy)).status == "unreadable"
    assert read_checkpoint_metadata(str(tmp_path / "absent.pth")).status == "unavailable"


def test_optional_torch_dependency_is_reported_without_import_failure(tmp_path, monkeypatch):
    import builtins

    path = tmp_path / "remote-model.pth"
    path.write_bytes(b"not downloaded model metadata")
    original = builtins.__import__

    def no_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("Torch is not installed in remote-only UI")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_torch)
    result = read_checkpoint_metadata(str(path))
    assert result.status == "reader_unavailable"
    assert not result.architecture


def test_worker_runs_off_gui_thread_and_discards_old_selection(qtbot, monkeypatch):
    import neuralimage.view.checkpoint_metadata as module

    entered = threading.Event()
    release = threading.Event()
    gui_thread = threading.get_ident()
    worker_threads = []

    def inspect(filename):
        worker_threads.append(threading.get_ident())
        if filename == "first.pth":
            entered.set()
            assert release.wait(5)
        return CheckpointMetadata(architecture=filename, status="known")

    monkeypatch.setattr(module, "read_checkpoint_metadata", inspect)
    parent = QObject()
    reader = CheckpointMetadataReader(parent)
    results = []
    reader.changed.connect(lambda path, result: results.append((path, result)))
    reader.request("first.pth")
    qtbot.waitUntil(entered.is_set, timeout=3000)
    reader.request("second.pth")
    release.set()
    qtbot.waitUntil(lambda: any(result is not None for _, result in results), timeout=3000)
    assert [(path, result.architecture) for path, result in results if result is not None] == [
        ("second.pth", "second.pth")
    ]
    assert all(thread != gui_thread for thread in worker_threads)


@pytest.mark.parametrize("mode", ["recognition_only", "continue_training"])
def test_checkpoint_stage_displays_actual_architecture_and_unknown(qtbot, tmp_path, monkeypatch, mode):
    import torch
    from neuralimage.model.NeuralNetwork.model_io import save_model_artifact
    from neuralimage.view.main_window import MainView
    from neuralimage.view.settings_panel import SettingsPanel

    monkeypatch.setenv("NEURALIMAGE_SETTINGS_DIR", str(tmp_path / "settings"))
    artifact = tmp_path / "selected.pth"
    save_model_artifact(torch.nn.Conv2d(1, 2, 1), artifact, model_name="Conv2d", input_channels=1)
    view = MainView(SettingsPanel())
    qtbot.addWidget(view)
    view.model_path.setText(str(artifact))
    view.apply_work_mode(mode)
    view.show_workflow_stage("training")
    view.show()
    qtbot.waitUntil(lambda: "Conv2d" in view.checkpoint_metadata_label.text(), timeout=5000)
    assert str(artifact) in view.checkpoint_metadata_label.text()
    assert view.checkpoint_metadata_label.isVisible()
    bare = tmp_path / "bare.pth"
    torch.save({"weight": torch.ones(1)}, bare)
    view.model_path.setText(str(bare))
    view.show_workflow_stage("training")
    qtbot.waitUntil(lambda: view._checkpoint_metadata is not None, timeout=5000)
    assert "Conv2d" not in view.checkpoint_metadata_label.text()
    assert view._checkpoint_metadata.status == "unknown"
    view.allow_close()
