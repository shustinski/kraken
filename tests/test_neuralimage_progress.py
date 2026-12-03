"""Managed inference reports frames only after the native result exists."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image


def test_managed_inference_publishes_confirmed_frame_progress(tmp_path, monkeypatch):
    from neuralimage.kraken_bridge import _run_recognition
    from neuralimage.model.NeuralNetwork import model_train_and_recognition

    sources = []
    for index in (1, 2):
        source = tmp_path / f"{index}.jpg"
        source.write_bytes(b"source")
        sources.append(source)
    output_directory = tmp_path / "outputs"
    output_directory.mkdir()
    seen = []

    class Recognizer:
        def __init__(self, parameters, bus):
            self.parameters = parameters
            self.bus = bus
            self._resolved_output_threshold = 0.5

        def run(self, *, multithreading):
            assert multithreading is False
            for source in self.parameters.source_files:
                native = self.parameters.result_folder / f"{source.stem}.png"
                Image.new("L", (4, 4), 255).save(native)
                self.bus.publish("metrics", {
                    "type": "recognition_completed", "source_path": str(source),
                    "output_path": str(native),
                    "timings_ms": {"prepare": 10, "predict": 20, "save": 5},
                })
                progress = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
                seen.append((progress["completed"], progress["total"]))

    monkeypatch.setattr(model_train_and_recognition, "NeuralRecognizer", Recognizer)
    session = SimpleNamespace(
        manifest=SimpleNamespace(job_id="job", operation="frames.binary-segment.v1", parameters={}),
        frame_inputs=tuple(SimpleNamespace(frame_id=str(index), x=index, y=1) for index in (1, 2)),
        input_paths=tuple(sources), staging_root=tmp_path, output_directory=output_directory,
        server_source=None,
    )
    options = SimpleNamespace(
        model_path=Path("model.pth"), patch_size=(32, 32), batch_size=1, overlap=0,
        use_auto_threshold=False, threshold=0.5, postprocess_enabled=False,
        postprocess_kernel_size=3, tta=False, confidence_tta=False,
    )
    outputs, threshold = _run_recognition(session, options)
    assert seen == [(1, 2), (2, 2)]
    assert len(outputs) == 2 and threshold == 0.5
    assert json.loads((tmp_path / "progress.json").read_text())["fraction"] == 0.99
    assert json.loads((tmp_path / "progress.json").read_text())["average_phase_ms"] == {
        "prepare": 10.0, "predict": 20.0, "save": 5.0,
    }
