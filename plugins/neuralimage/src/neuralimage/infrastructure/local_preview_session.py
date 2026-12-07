"""One isolated, reusable model process for the desktop single-frame preview."""

from __future__ import annotations

import multiprocessing
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch.nn import Module

    from neuralimage.lib.data_interfaces import RecognitionParameters

# Each preview process serves exactly one model artifact, one request at a time.
_prepared_model: Module | None = None


def _recognize_frame(parameters: RecognitionParameters) -> dict[str, Any]:
    global _prepared_model
    from neuralimage.lib.message_bus import MessageBus
    from neuralimage.model.NeuralNetwork.model_train_and_recognition import NeuralRecognizer

    preview = {}

    def capture(metrics: dict[str, Any]) -> None:
        if metrics.get("type") == "recognition_preview":
            preview.update(metrics)

    bus = MessageBus()
    bus.subscribe("metrics", capture)
    recognizer = NeuralRecognizer(parameters, bus)
    if _prepared_model is None:
        recognizer.prepare_model()
        _prepared_model = recognizer.model
    else:
        recognizer.use_prepared_model(_prepared_model)
    recognizer.devices_list, _ = recognizer._resolve_devices()
    recognizer.run_one_thread()
    if not preview:
        raise RuntimeError("Recognition produced no preview.")
    return preview


class LocalPreviewSession:
    """Owned by the presenter. All pool lifecycle calls happen on the GUI thread."""

    def __init__(self) -> None:
        self._executor: ProcessPoolExecutor | None = None
        self._artifact: tuple[Path, int, int, int] | None = None

    def submit(self, parameters: RecognitionParameters) -> Future[dict[str, Any]]:
        path = Path(parameters.model).resolve(strict=True)
        stat = path.stat()
        artifact = path, stat.st_ino, stat.st_size, stat.st_mtime_ns
        if artifact != self._artifact:
            self.close()
        if self._executor is not None:
            try:
                return self._executor.submit(_recognize_frame, parameters)
            except BrokenProcessPool:
                # An idle worker can exit between requests; rebuild it before submission.
                self.close()
        self._executor = ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        )
        self._artifact = artifact
        return self._executor.submit(_recognize_frame, parameters)

    def close(self) -> None:
        if self._executor is not None:
            self._executor.kill_workers()
            self._executor = None
            self._artifact = None
