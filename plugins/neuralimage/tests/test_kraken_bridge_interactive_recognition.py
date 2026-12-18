"""Interactive recognition returns per-frame binary masks to the Kraken job protocol.

The desktop session collects ``recognition_completed`` metrics while the person
works in the NeuralImage window; returning results must validate every frame
before the first copy and then publish canonical output names.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from kraken_core.plugin_protocol import PluginAsset, PluginJobManifest, PluginJobManifestV2
from neuralimage.kraken_bridge import KrakenBridgeError, NeuralImageKrakenSession


def _binary_png(path: Path, *, value: int = 255) -> bytes:
    image = Image.new("L", (4, 4), 0)
    image.putpixel((0, 0), value)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")
    return path.read_bytes()


def _session(tmp_path: Path, *, v2: bool = False) -> NeuralImageKrakenSession:
    root = tmp_path / "staging"
    root.mkdir()
    parameters = {"model_relative_path": "inputs/model/model.onnx", "model_sha256": hashlib.sha256(b"test").hexdigest()}
    if v2:
        assets = []
        for frame_id, name, x, y in (("frame-1", "1_1.png", 1, 1), ("frame-2", "2_1.png", 2, 1)):
            digest = hashlib.sha256(_binary_png(root / "inputs" / name)).hexdigest()
            assets.append(
                PluginAsset(
                    asset_id=f"version-{frame_id}",
                    role="source",
                    scope="frame",
                    relative_path=f"inputs/{name}",
                    sha256=digest,
                    media_type="image/png",
                    frame_id=frame_id,
                    x=x,
                    y=y,
                )
            )
        manifest = PluginJobManifestV2(
            job_id="job-1",
            operation="frames.binary-segment.v2",
            project_id="project-1",
            layer_id="layer-1",
            actor_id="actor-1",
            inputs=tuple(assets),
            parameters=parameters,
            target_representation_ids=("target-1",),
        )
    else:
        from kraken_core.plugin_protocol import PluginFrameInput

        inputs = tuple(
            PluginFrameInput(
                frame_id=frame_id,
                x=x,
                y=y,
                artifact_version_id=f"version-{frame_id}",
                sha256=hashlib.sha256(_binary_png(root / "inputs" / name)).hexdigest(),
                media_type="image/png",
                relative_path=f"inputs/{name}",
            )
            for frame_id, name, x, y in (("frame-1", "1_1.png", 1, 1), ("frame-2", "2_1.png", 2, 1))
        )
        manifest = PluginJobManifest(
            job_id="job-1",
            operation="frames.binary-segment.v2",
            project_id="project-1",
            layer_id="layer-1",
            actor_id="actor-1",
            target_representation_id="target-1",
            inputs=inputs,
            parameters=parameters,
        )
    (root / "job.json").write_text(manifest.to_json(), encoding="utf-8")
    return NeuralImageKrakenSession.load(
        job_manifest=root / "job.json",
        result_manifest=root / "result.json",
        staging_root=root,
    )


def _completed(session: NeuralImageKrakenSession, tmp_path: Path) -> dict[Path, Path]:
    masks_directory = session.output_directory / "masks"
    completed: dict[Path, Path] = {}
    for index, source in enumerate(session.input_paths, start=1):
        mask = masks_directory / f"mask-{index}.png"
        _binary_png(mask)
        completed[source.resolve(strict=True)] = mask.resolve(strict=True)
    return completed


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_interactive_return_publishes_one_output_per_frame(tmp_path, version):
    session = _session(tmp_path, v2=version == "v2")
    result = session._collect_interactive_result(_completed(session, tmp_path))

    assert result.job_id == "job-1"
    outputs = result.outputs
    assert [str(item.frame_id) for item in outputs] == ["frame-1", "frame-2"]
    assert [item.relative_path for item in outputs] == ["outputs/000001_1_1_0.png", "outputs/000002_2_1_1.png"]
    for item in outputs:
        staged = session.staging_root / item.relative_path
        assert staged.is_file()
        assert hashlib.sha256(staged.read_bytes()).hexdigest() == item.sha256


def test_interactive_return_refuses_until_every_frame_is_done(tmp_path):
    session = _session(tmp_path)
    completed = _completed(session, tmp_path)
    remaining = next(iter(completed))
    completed.pop(remaining)

    with pytest.raises(KrakenBridgeError, match="1 кадр"):
        session._collect_interactive_result(completed)
    assert not list((session.staging_root / "outputs").glob("0*.png"))


def test_interactive_return_rejects_non_binary_mask(tmp_path):
    session = _session(tmp_path)
    completed = _completed(session, tmp_path)
    gray = session.output_directory / "masks" / "gray.png"
    Image.new("L", (4, 4), 127).save(gray, format="PNG")
    completed[next(iter(completed))] = gray.resolve(strict=True)

    with pytest.raises(KrakenBridgeError, match="0 and 255"):
        session._collect_interactive_result(completed)


def test_interactive_return_rejects_output_outside_staging(tmp_path):
    session = _session(tmp_path)
    completed = _completed(session, tmp_path)
    outside = tmp_path / "elsewhere.png"
    _binary_png(outside)
    completed[next(iter(completed))] = outside.resolve(strict=True)

    with pytest.raises(KrakenBridgeError, match="вне рабочей папки"):
        session._collect_interactive_result(completed)


def test_interactive_return_cannot_replace_published_outputs(tmp_path):
    session = _session(tmp_path)
    completed = _completed(session, tmp_path)
    result = session.write_result(session._collect_interactive_result(completed))
    _binary_png(next(iter(completed.values())), value=0)
    with pytest.raises(KrakenBridgeError):
        session._collect_interactive_result(completed)
    for output in result.outputs:
        assert hashlib.sha256((session.staging_root / output.relative_path).read_bytes()).hexdigest() == output.sha256


def test_interactive_return_rejects_reused_mask(tmp_path):
    session = _session(tmp_path)
    completed = _completed(session, tmp_path)
    completed[session.input_paths[1]] = completed[session.input_paths[0]]
    with pytest.raises(KrakenBridgeError):
        session._collect_interactive_result(completed)
    assert not list(session.output_directory.glob("*.png"))


def test_interactive_model_must_match_job_before_opening_window(tmp_path):
    session = _session(tmp_path)
    model = session.staging_root / "inputs/model/model.onnx"
    model.parent.mkdir()
    model.write_bytes(b"wrong model")
    with pytest.raises(KrakenBridgeError, match="checksum"):
        session._verified_model()


def test_server_frame_cache_requires_matching_checksum(tmp_path):
    from dataclasses import replace

    session = replace(_session(tmp_path), server_source=object())
    session.input_paths[0].write_bytes(b"stale frame")
    with pytest.raises(KrakenBridgeError, match="checksum"):
        session._materialize_server_frames()


def test_interactive_return_writes_result_manifest_atomically(tmp_path):
    session = _session(tmp_path)
    result = session._collect_interactive_result(_completed(session, tmp_path))
    written = session.write_result(result)
    assert session.result_manifest_path.is_file()
    assert written.job_id == "job-1"


def _run_main(monkeypatch, parameters: dict[str, object]) -> list[str]:
    calls: list[str] = []

    class FakeSession:
        manifest = SimpleNamespace(operation="frames.binary-segment.v2", parameters=parameters)

        def run_interactive(self) -> None:
            calls.append("interactive")

        def run_headless(self) -> None:
            calls.append("headless")

    session = FakeSession()
    import neuralimage.kraken_bridge as bridge
    import neuralimage.main as entry

    monkeypatch.setattr(bridge, "load_session_from_values", lambda **kwargs: session)
    monkeypatch.delenv("KRAKEN_COMPUTE_VRAM_MB", raising=False)
    entry.main(
        [
            "--kraken-job-manifest",
            "job.json",
            "--kraken-result-manifest",
            "result.json",
            "--kraken-staging-root",
            "staging",
        ]
    )
    return calls


def test_main_routes_interactive_recognition_to_the_window(monkeypatch):
    assert _run_main(monkeypatch, {"execution_mode": "interactive"}) == ["interactive"]


def test_main_keeps_recognition_headless_by_default(monkeypatch):
    assert _run_main(monkeypatch, {}) == ["headless"]
