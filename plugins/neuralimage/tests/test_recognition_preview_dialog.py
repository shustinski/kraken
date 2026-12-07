import os
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pytest
from neuralimage.application.dto import SettingsState
from neuralimage.infrastructure.local_preview_session import LocalPreviewSession
from neuralimage.view.recognition_preview import RecognitionPreviewDialog
from PIL import Image
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication, QWidget


def test_preview_runs_one_frame_and_displays_the_actual_result(tmp_path: Path, monkeypatch, request):
    pytest.importorskip("torch")
    from neuralimage.model.NeuralNetwork import create_model
    from neuralimage.model.NeuralNetwork.model_io import save_model_artifact

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    model_path = tmp_path / "preview.pth"
    model = create_model("S 660k", 1)
    save_model_artifact(model, model_path, model_name="S 660k", input_channels=1)
    frame = tmp_path / "one.png"
    Image.fromarray(np.arange(128 * 128, dtype=np.uint8).reshape(128, 128)).save(frame)
    parent = QWidget()
    dialog = RecognitionPreviewDialog(frame, model_path, parent)
    settings = SettingsState(
        recognition_use_auto_threshold=False,
        recognition_threshold=1.0,
        recognition_patch_size=(64, 64),
        sync_patch_sizes=False,
        overlap=8,
    )
    session = LocalPreviewSession()
    request.addfinalizer(session.close)
    assert dialog.run_frame(frame, model_path, settings, url=None, session=session), dialog.status.text()
    assert not dialog.error, dialog.error
    assert dialog.output is not None, dialog.status.text()
    assert dialog.source.size == dialog.output.size == (128, 128)
    assert not np.asarray(dialog.output).any()
    assert {p.name for p in tmp_path.iterdir()} == {"one.png", "preview.pth"}
    assert settings.sem_segmentation_config == {}
    initial = dialog.status.text()
    dialog.mark_stale()
    assert dialog.status.text() != initial
    app.processEvents()

    pool = session._executor
    settings.recognition_threshold = 0
    repeated = RecognitionPreviewDialog(frame, model_path, parent)
    assert repeated.run_frame(frame, model_path, settings, url=None, session=session)
    assert repeated.output is not None, repeated.error
    assert np.all(np.asarray(repeated.output) == 255)
    assert session._executor is pool

    # Recover after the cached worker has died between user requests.
    with pytest.raises(BrokenProcessPool):
        pool.submit(os._exit, 1).result(timeout=30)
    recovered = RecognitionPreviewDialog(frame, model_path, parent)
    assert recovered.run_frame(frame, model_path, settings, url=None, session=session)
    assert np.array_equal(np.asarray(recovered.output), np.asarray(repeated.output))
    assert session._executor is not pool

    # Replacing the weights at the same path must invalidate the previously loaded model.
    model_path.write_bytes(b"invalid model")
    replaced = RecognitionPreviewDialog(frame, model_path, parent)
    replaced.run_frame(frame, model_path, settings, url=None, session=session)
    assert replaced.error
    assert replaced.output is None
    assert session._executor is None

    save_model_artifact(model, model_path, model_name="S 660k", input_channels=1)
    cancelled = RecognitionPreviewDialog(frame, model_path, parent)
    QTimer.singleShot(0, cancelled.reject)
    assert not cancelled.run_frame(frame, model_path, settings, url=None, session=session)
    assert cancelled.cancelled and cancelled.output is None
    assert session._executor is None
