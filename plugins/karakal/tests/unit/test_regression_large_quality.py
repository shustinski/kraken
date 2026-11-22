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


def _run_regression(dataset: Path, output: Path, *, limit: int = 0) -> dict:
    import importlib.util

    spec = importlib.util.spec_from_file_location("regression_large_quality", BENCHMARKS / "regression_large_quality.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = module.run(dataset, limit=limit, stride=1, offset=0, use_cache=False)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def test_large_quality_fingerprint_is_stable(tiny_dataset: Path, tmp_path: Path) -> None:
    first = _run_regression(tiny_dataset, tmp_path / "a.json", limit=20)
    second = _run_regression(tiny_dataset, tmp_path / "b.json", limit=20)
    assert first["frames"] == second["frames"] == 20
    assert first["fingerprint"] == second["fingerprint"]
    assert first["fingerprint"]["topology_findings_total"] >= 0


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
def test_perf20k_full_10k_quality_fingerprint(tmp_path: Path) -> None:
    """Full dataset (~10k frames / 20k masks). Opt-in: slow, uses real disk set."""

    if not PERF20K.is_dir():
        pytest.skip("perf20k dataset not present")
    report = _run_regression(PERF20K, tmp_path / "full.json", limit=0)
    assert report["frames"] >= 10_000
    assert report["fingerprint"]["grid_sha256"]
    assert report["fingerprint"]["topology_sha256"]
