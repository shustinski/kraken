"""Frame progress from a running plugin reaches the Hub progress callback."""
import hashlib
import sys
import textwrap
import threading
import time

from dataclasses import replace

from kraken_agent.jobs import StagingWorkspace
from kraken_agent.runner import PluginProcessSpec, PluginRegistry
from kraken_agent.server_worker import ServerAgentWorker
from tests.test_agent_execution_safety import manifest

_RECOGNIZE_LABEL = "Распознавание NeuralImage"


def test_headless_frame_progress_streams_to_callback_before_result(tmp_path, monkeypatch):
    script = textwrap.dedent("""
        import hashlib, json, os, time
        from pathlib import Path
        from kraken_core.plugin_protocol import PluginResultManifest, PluginFrameOutput
        root = Path(os.environ['KRAKEN_STAGING_ROOT'])
        progress = Path(os.environ['KRAKEN_PROGRESS_PATH'])
        data = (root / 'inputs/1.png').read_bytes()
        progress.write_text(json.dumps({'job_id': 'job-1', 'completed': 1, 'total': 1, 'fraction': 1.0}))
        while not (root / 'continue').exists():
            time.sleep(0.05)
        output = root / 'outputs/out.png'
        output.write_bytes(data)
        result = PluginResultManifest(job_id='job-1', outcome='succeeded', plugin_id='progress-probe',
                                      plugin_version='1', outputs=(PluginFrameOutput(
                                          output_id='out-1', frame_id='frame-1', relative_path='outputs/out.png',
                                          sha256=hashlib.sha256(data).hexdigest(),
                                          media_type='image/png', role='binary-image'),))
        Path(os.environ['KRAKEN_RESULT_MANIFEST']).write_text(result.to_json())
    """)
    events: list[tuple[int, int, str]] = []
    worker = ServerAgentWorker(
        server_url="http://127.0.0.1:9", token="test", data_dir=tmp_path,
        registry=PluginRegistry({
            "frames.binary-segment.v2": PluginProcessSpec(
                "frames.binary-segment.v2", (sys.executable, "-c", script)
            )
        }),
        progress=lambda done, total, label: events.append((done, total, label)),
    )
    monkeypatch.setattr(worker, "_heartbeat", lambda *args: None)
    monkeypatch.setattr(worker, "_request", lambda *args, **kwargs: {"accepted": True})
    monkeypatch.setattr(worker, "_upload", lambda url, path, **kwargs: None)

    job = replace(manifest(), operation="frames.binary-segment.v2")
    attempt = hashlib.sha256(b"claim").hexdigest()
    workspace = StagingWorkspace(tmp_path / "staging" / attempt, job.job_id)
    workspace.create()
    (workspace.path / "inputs/1.png").write_bytes(b"data")

    outcome: list[object] = []
    execution = threading.Thread(
        target=lambda: outcome.append(
            worker.run_leased_job({"job_id": job.job_id, "lease_claim": "claim", "manifest": job.to_dict()})
        ),
        daemon=True,
    )
    execution.start()
    try:
        deadline = time.monotonic() + 20
        while (1, 1, _RECOGNIZE_LABEL) not in events and time.monotonic() < deadline:
            assert execution.is_alive() or (1, 1, _RECOGNIZE_LABEL) in events
            time.sleep(0.05)
        assert (1, 1, _RECOGNIZE_LABEL) in events, events
        (workspace.path / "continue").touch()
        execution.join(30)
    finally:
        worker.stop()
    assert not execution.is_alive()

    compute = [(done, total, label) for done, total, label in events if label == _RECOGNIZE_LABEL]
    transfer = [index for index, (_, _, label) in enumerate(events) if label == "Передача результатов на сервер"]
    assert compute[0] == (0, 1, _RECOGNIZE_LABEL)  # the dialog appears before any frame is done
    assert compute[-1] == (1, 1, _RECOGNIZE_LABEL)
    assert transfer and events.index((1, 1, _RECOGNIZE_LABEL)) < transfer[0]
    assert events[-1] == (0, 0, "Сохранение результатов в проекте")
