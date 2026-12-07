"""Large quality regression: fingerprints stay bit-exact across two passes.

Default unit coverage uses a small slice of perf20k (or synthetic fallback).
Full ~10k–20k scale: ``pytest -m large`` or
``python benchmarks/regression_large_quality.py ...``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
import numpy as np

from karakal.core.synthetic_chip import LayerStyle
from karakal.core.synthetic_validation import make_case

PERF20K = Path(r"D:\WORK\karakal_synthetic\perf20k")
PERF_20KFRAMES = Path(r"D:\WORK\karakal_synthetic\perf_20kframes")
BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"


def _write_pair(folder: Path, index: int, ones, zeros) -> None:
    ones_dir = folder / "ones" / "Весь прогон" / "Маски"
    zeros_dir = folder / "zeros" / "Весь прогон" / "Маски"
    ones_dir.mkdir(parents=True, exist_ok=True)
    zeros_dir.mkdir(parents=True, exist_ok=True)
    ones_path = ones_dir / f"TEST_{index:05d}.jpg"
    zeros_path = zeros_dir / f"TEST_inv_{index:05d}.jpg"
    cv2.imencode(".jpg", (ones.astype(np.uint8) * 255))[1].tofile(str(ones_path))
    cv2.imencode(".jpg", (zeros.astype(np.uint8) * 255))[1].tofile(str(zeros_path))


@pytest.fixture
def tiny_dataset(tmp_path: Path) -> Path:
    for index, case in enumerate(("clean", "open", "bridge", "extra_blob", "edge_shift") * 4):
        frame = make_case(case, index, LayerStyle())
        _write_pair(tmp_path, index, frame.masks["a"] > 0, frame.masks["b"] > 0)
    return tmp_path


def _load_regression_module():
    import importlib.util
    import sys

    # Register under a stable name so ProcessPoolExecutor can pickle _analyze_pair.
    name = "karakal_regression_large_quality"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, BENCHMARKS / "regression_large_quality.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _run_regression(dataset: Path, output: Path, *, limit: int = 0, workers: int = 1) -> dict:
    module = _load_regression_module()
    report = module.run(dataset, limit=limit, stride=1, offset=0, use_cache=False, workers=workers)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def test_large_quality_fingerprint_is_stable(tiny_dataset: Path, tmp_path: Path) -> None:
    first = _run_regression(tiny_dataset, tmp_path / "a.json", limit=20)
    second = _run_regression(tiny_dataset, tmp_path / "b.json", limit=20)
    assert first["frames"] == second["frames"] == 20
    assert first["fingerprint"] == second["fingerprint"]
    assert first["fingerprint"]["topology_findings_total"] >= 0
    assert "phases" in first
    assert set(first["phases"]["share_of_worker_compute"]) >= {"decode", "grid", "conflict", "topology"}
    assert "phases" in first
    assert set(first["phases"]["share_of_worker_compute"]) >= {"decode", "grid", "conflict", "topology"}


def test_large_quality_fingerprint_matches_across_workers(tiny_dataset: Path, tmp_path: Path) -> None:
    """Sorted fold keeps process workers bit-exact with the sequential path.

    Runs the harness as a real script so ProcessPoolExecutor can pickle workers
    (importlib-loaded copies are not importable in child processes).
    """

    import subprocess
    import sys

    script = BENCHMARKS / "regression_large_quality.py"
    sequential_path = tmp_path / "seq.json"
    parallel_path = tmp_path / "par.json"
    for output, workers in ((sequential_path, 1), (parallel_path, 2)):
        completed = subprocess.run(
            [
                sys.executable,
                str(script),
                str(tiny_dataset),
                str(output),
                "--limit",
                "20",
                "--workers",
                str(workers),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0
    sequential = json.loads(sequential_path.read_text(encoding="utf-8"))
    parallel = json.loads(parallel_path.read_text(encoding="utf-8"))
    assert sequential["fingerprint"] == parallel["fingerprint"]
    assert sequential["frames"] == parallel["frames"] == 20


@pytest.mark.large
def test_perf20k_quality_fingerprint_stable_on_2k_slice(tmp_path: Path) -> None:
    if not PERF20K.is_dir():
        pytest.skip("perf20k dataset not present")
    first = _run_regression(PERF20K, tmp_path / "p1.json", limit=2000)
    second = _run_regression(PERF20K, tmp_path / "p2.json", limit=2000)
    assert first["frames"] == second["frames"] == 2000
    assert first["fingerprint"] == second["fingerprint"]


@pytest.mark.large
@pytest.mark.skipif(os.environ.get("KARAKAL_RUN_20K_REGRESSION") != "1", reason="set KARAKAL_RUN_20K_REGRESSION=1")
def test_perf_20kframes_quality_fingerprint_two_passes(tmp_path: Path) -> None:
    """Full ~20 000 frame pairs. Opt-in overnight: two passes must match bit-exact."""

    dataset = PERF_20KFRAMES if PERF_20KFRAMES.is_dir() else PERF20K
    if not dataset.is_dir():
        pytest.skip("20k-frame dataset not present")
    first = _run_regression(dataset, tmp_path / "p1.json", limit=0)
    second = _run_regression(dataset, tmp_path / "p2.json", limit=0)
    assert first["frames"] >= 10_000
    assert first["frames"] == second["frames"]
    assert first["fingerprint"] == second["fingerprint"]
    assert first["fingerprint"]["grid_sha256"]
    assert first["fingerprint"]["topology_sha256"]
