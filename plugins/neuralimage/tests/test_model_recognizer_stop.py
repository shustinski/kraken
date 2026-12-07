import multiprocessing as mp
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from neuralimage.lib.data_interfaces import RecognitionParameters
from neuralimage.model.NeuralNetwork.model_train_and_recognition import ModelRecognizer
from neuralimage_test_helpers import make_test_dir


class _StubBus:
    def __init__(self):
        self.messages: list[tuple[str, object]] = []

    def publish(self, topic: str, payload):
        self.messages.append((topic, payload))


def _build_params(base_dir: Path) -> RecognitionParameters:
    return RecognitionParameters(
        source_files=[Path("frame_001.jpg")],
        result_folder=base_dir / "result",
        model="dummy_model_path.pth",
        part_size=(16, 16),
        batch_size=4,
        overlap=2,
    )


def test_model_recognizer_stop_kills_child_process(monkeypatch):
    import neuralimage.model.NeuralNetwork.model_train_and_recognition as target
    events = {"killed": 0}

    during_wait = threading.Event()
    exit_receiver, exit_sender = mp.Pipe(duplex=False)

    class _FakeRecognizerProcess:
        def __init__(self, recognition_parameters, message_bus, stop_event, multithreading=False):
            self.exitcode = None
            self._alive = False

        @property
        def sentinel(self):
            during_wait.set()
            return exit_receiver

        def start(self):
            self._alive = True

        def is_alive(self):
            return self._alive

        def join(self, timeout=None):
            return

        def kill(self):
            events["killed"] += 1
            self._alive = False
            self.exitcode = -9

    monkeypatch.setattr(target, "RecognizerProcess", _FakeRecognizerProcess)

    base_dir = make_test_dir("model_recognizer_stop")
    recognizer = ModelRecognizer(_build_params(base_dir), _StubBus())
    try:
        recognizer.start()
        assert during_wait.wait(timeout=2)
    finally:
        recognizer.stop()
        recognizer.join(timeout=2)
        exit_sender.close()
        exit_receiver.close()

    assert recognizer.is_alive() is False
    assert events["killed"] == 1
    assert recognizer.succeeded is False


def _send_messages_until_acknowledged(queue, acknowledged):
    for frame in range(3):
        queue.put(['metrics', frame])
        if not acknowledged.wait(timeout=0.8):
            raise RuntimeError('Parent did not publish the message promptly.')
        acknowledged.clear()
    queue.put(['error', 'child error'])
    raise SystemExit(13)


def test_recognizer_streams_events_and_delivers_child_error_before_return(monkeypatch, tmp_path):
    import neuralimage.model.NeuralNetwork.model_train_and_recognition as target

    acknowledged = mp.Event()

    class AcknowledgingBus(_StubBus):
        def publish(self, topic, payload):
            super().publish(topic, payload)
            if topic == 'metrics':
                acknowledged.set()

    def create_process(parameters, queue, stop_event, *, multithreading):
        return mp.Process(target=_send_messages_until_acknowledged, args=(queue, acknowledged))

    monkeypatch.setattr(target, 'RecognizerProcess', create_process)
    bus = AcknowledgingBus()
    recognizer = ModelRecognizer(_build_params(tmp_path), bus)
    recognizer.run()

    assert bus.messages == [('metrics', 0), ('metrics', 1), ('metrics', 2), ('error', 'child error')]
    assert recognizer.error_message == 'child error'
    assert not recognizer.succeeded


def test_recognition_manifest_skips_completed_files_on_resume(tmp_path):
    first = tmp_path / 'first.png'
    second = tmp_path / 'second.png'
    first.touch()
    second.touch()
    manifest = tmp_path / '.neuralimage-recognition-progress.json'
    bus = _StubBus()

    initial = SimpleNamespace(
        result_folder=tmp_path,
        source_folder=tmp_path,
        source_files=[first, second],
        recursive_file_search=False,
        recognition_multiprocessing_enabled=False,
        resume_manifest_path=manifest,
        resume_from_manifest=False,
    )
    recognizer = ModelRecognizer(initial, bus)
    recognizer._load_or_reset_manifest()
    recognizer._record_completed_file(str(first), str(tmp_path / 'first.jpg'))

    resumed = SimpleNamespace(**vars(initial))
    resumed.source_files = [first, second]
    resumed.resume_from_manifest = True
    resumed_recognizer = ModelRecognizer(resumed, bus)
    resumed_recognizer._load_or_reset_manifest()

    assert resumed.source_files == [second]
    assert manifest.exists()
