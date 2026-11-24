"""Large-scale quality regression for Karakal cell check + two-model validation.

Walks a synthetic/real dataset (perf_20kframes = 20 000 frames/layer, or perf20k = 10 000)
and builds a compact fingerprint of:

- grid (binary) digests per frame
- pair_conflict digests per frame
- topology_risk / findings count per frame (two-model)

No Qt UI. Digests are folded into a rolling SHA in **sorted frame-id order** so parallel
workers stay bit-exact. Optional checkpoint JSON is light (no per-frame dumps).

Usage:
    python benchmarks/regression_large_quality.py DATASET OUT.json [--limit N] [--workers N]
    python benchmarks/regression_large_quality.py --compare BEFORE.json AFTER.json

Exit 0 when fingerprints match (compare) or when OUT is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN_ROOT / "src"))
sys.path.insert(0, str(PLUGIN_ROOT.parents[1] / "src"))

import cv2
import numpy as np

from karakal.core.grid_anomaly import analyze_grid_frame_path
from karakal.core.pair_conflict import analyze_class_conflict_images
from karakal.core.topology_events import topology_findings, topology_metrics


def _read_gray(path: Path) -> np.ndarray | None:
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if encoded.size <= 0:
        return None
    return cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)


def _digest(value) -> str:
    payload = repr(value).encode("utf-8", errors="replace")
    return hashlib.sha256(payload).hexdigest()[:16]


def _fold(hasher: hashlib._hashlib.HASH, key: str, digest: str) -> None:
    hasher.update(key.encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(digest.encode("utf-8"))
    hasher.update(b"\n")


def _frame_index(name: str) -> int | None:
    match = re.search(r"(\d+)", name)
    return int(match.group(1)) if match else None


def _pair_paths(dataset: Path, limit: int, stride: int, offset: int) -> list[tuple[str, Path, Path]]:
    ones = sorted((dataset / "ones" / "Весь прогон" / "Маски").glob("*.jpg"))
    zeros_dir = dataset / "zeros" / "Весь прогон" / "Маски"
    chosen = ones[max(0, offset) :: max(1, stride)]
    if limit > 0:
        chosen = chosen[:limit]
    pairs: list[tuple[str, Path, Path]] = []
    for ones_path in chosen:
        idx = _frame_index(ones_path.name)
        if idx is None:
            continue
        zeros_path = zeros_dir / f"TEST_inv_{idx:05d}.jpg"
        if not zeros_path.is_file():
            continue
        pairs.append((f"{idx:05d}", ones_path, zeros_path))
    return pairs


def _analyze_pair(args: tuple[str, str, str, bool]) -> dict:
    """One frame pair → compact digests/counts (picklable for process workers).

    Decodes each mask once, then reuses the arrays for grid / conflict / topology.
    """

    frame_id, ones_text, zeros_text, use_cache = args
    ones_path = Path(ones_text)
    zeros_path = Path(zeros_text)

    t0 = time.perf_counter()
    ga = _read_gray(ones_path)
    gb = _read_gray(zeros_path)
    decode_s = time.perf_counter() - t0

    grid_broken = 0
    ones_digest = ""
    zeros_digest = ""
    t1 = time.perf_counter()
    ones_result = analyze_grid_frame_path(
        ones_path, frame_id=frame_id, use_cache=use_cache, image=ga
    )
    zeros_result = analyze_grid_frame_path(
        zeros_path, frame_id=frame_id, use_cache=use_cache, image=gb
    )
    grid_s = time.perf_counter() - t1
    if ones_result is not None:
        ones_digest = _digest(ones_result)
        grid_broken += int(getattr(ones_result, "broken_cells", 0) or 0)
    if zeros_result is not None:
        zeros_digest = _digest(zeros_result)
        grid_broken += int(getattr(zeros_result, "broken_cells", 0) or 0)

    conflict_digest = ""
    conflict_cells = 0
    t2 = time.perf_counter()
    if ga is not None and gb is not None:
        conflict = analyze_class_conflict_images(
            ga,
            gb,
            frame_id=frame_id,
            frame_path=f"{ones_path.name}|{zeros_path.name}",
            ones_path=ones_path,
            zeros_path=zeros_path,
            use_cache=use_cache,
        )
        if conflict is not None:
            conflict_digest = _digest(conflict)
            conflict_cells = len(getattr(conflict, "per_cell_results", ()) or ())
    conflict_s = time.perf_counter() - t2

    topology_digest = ""
    topology_findings_count = 0
    topology_risk = 0.0
    t3 = time.perf_counter()
    if ga is not None and gb is not None and ga.shape == gb.shape:
        findings = topology_findings({"ones": ga > 0, "zeros": gb > 0})
        metrics = topology_metrics(findings, model_count=2)
        topology_findings_count = len(findings)
        topology_risk = float(metrics.get("topology_risk", 0.0))
        topology_digest = _digest(
            (
                round(topology_risk, 6),
                round(float(metrics.get("topology_events", 0.0)), 6),
                tuple(sorted((f.kind, f.model_id, round(f.severity, 6)) for f in findings)),
            )
        )
    topology_s = time.perf_counter() - t3
    return {
        "frame_id": frame_id,
        "ones_digest": ones_digest,
        "zeros_digest": zeros_digest,
        "grid_broken": grid_broken,
        "conflict_digest": conflict_digest,
        "conflict_cells": conflict_cells,
        "topology_digest": topology_digest,
        "topology_findings": topology_findings_count,
        "topology_risk": topology_risk,
        "decode_s": decode_s,
        "grid_s": grid_s,
        "conflict_s": conflict_s,
        "topology_s": topology_s,
    }


def _fold_rows(rows: list[dict]) -> dict:
    """Bit-exact fingerprint from per-frame rows (must be sorted by frame_id)."""

    grid_hash = hashlib.sha256()
    conflict_hash = hashlib.sha256()
    topology_hash = hashlib.sha256()
    grid_broken = 0
    conflict_cells = 0
    topology_findings_total = 0
    topology_risk_sum = 0.0
    for row in rows:
        frame_id = str(row["frame_id"])
        if row.get("ones_digest"):
            _fold(grid_hash, f"ones:{frame_id}", str(row["ones_digest"]))
        if row.get("zeros_digest"):
            _fold(grid_hash, f"zeros:{frame_id}", str(row["zeros_digest"]))
        grid_broken += int(row.get("grid_broken") or 0)
        if row.get("conflict_digest"):
            _fold(conflict_hash, frame_id, str(row["conflict_digest"]))
            conflict_cells += int(row.get("conflict_cells") or 0)
        if row.get("topology_digest"):
            _fold(topology_hash, frame_id, str(row["topology_digest"]))
            topology_findings_total += int(row.get("topology_findings") or 0)
            topology_risk_sum += float(row.get("topology_risk") or 0.0)
    scored = len(rows)
    return {
        "grid_sha256": grid_hash.hexdigest(),
        "pair_conflict_sha256": conflict_hash.hexdigest(),
        "topology_sha256": topology_hash.hexdigest(),
        "grid_broken_cells": grid_broken,
        "pair_conflict_cells": conflict_cells,
        "topology_findings_total": topology_findings_total,
        "topology_risk_sum": round(topology_risk_sum, 6),
        "topology_risk_mean": round(topology_risk_sum / scored, 6) if scored else None,
    }


def _phase_profile(rows: list[dict], wall_s: float) -> dict:
    decode_s = sum(float(row.get("decode_s") or 0.0) for row in rows)
    grid_s = sum(float(row.get("grid_s") or 0.0) for row in rows)
    conflict_s = sum(float(row.get("conflict_s") or 0.0) for row in rows)
    topology_s = sum(float(row.get("topology_s") or 0.0) for row in rows)
    compute_s = decode_s + grid_s + conflict_s + topology_s
    denom = compute_s if compute_s > 0 else 1.0
    return {
        "decode_s": round(decode_s, 3),
        "grid_s": round(grid_s, 3),
        "conflict_s": round(conflict_s, 3),
        "topology_s": round(topology_s, 3),
        "worker_compute_s": round(compute_s, 3),
        "wall_s": round(wall_s, 3),
        "share_of_worker_compute": {
            "decode": round(decode_s / denom, 4),
            "grid": round(grid_s / denom, 4),
            "conflict": round(conflict_s / denom, 4),
            "topology": round(topology_s / denom, 4),
        },
    }


def run(
    dataset: Path,
    *,
    limit: int,
    stride: int,
    offset: int,
    use_cache: bool,
    workers: int = 1,
    chunksize: int = 16,
    checkpoint: Path | None = None,
) -> dict:
    pairs = _pair_paths(dataset, limit=limit, stride=stride, offset=offset)
    if not pairs:
        raise SystemExit(f"No frame pairs under {dataset}")

    started = time.perf_counter()
    tasks = [(frame_id, str(ones), str(zeros), bool(use_cache)) for frame_id, ones, zeros in pairs]
    rows: list[dict] = []
    worker_count = max(1, int(workers))
    map_chunksize = max(1, int(chunksize))

    def _emit_progress(done: int) -> None:
        elapsed = time.perf_counter() - started
        print(f"progress {done}/{len(tasks)} {elapsed:.1f}s workers={worker_count}", flush=True)
        if checkpoint is not None and rows:
            partial = {
                "harness": "regression_large_quality",
                "dataset": str(dataset),
                "frames_done": done,
                "frames_total": len(tasks),
                "partial": True,
                "fingerprint_partial": _fold_rows(sorted(rows, key=lambda item: str(item["frame_id"]))),
                "phases_partial": _phase_profile(rows, elapsed),
                "wall_s": round(elapsed, 2),
            }
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_text(json.dumps(partial, ensure_ascii=False, indent=2), encoding="utf-8")

    def _run_sequential() -> None:
        for index, task in enumerate(tasks, start=1):
            rows.append(_analyze_pair(task))
            if index % 200 == 0 or index == len(tasks):
                _emit_progress(index)

    if worker_count <= 1:
        _run_sequential()
    else:
        try:
            with ProcessPoolExecutor(max_workers=worker_count) as pool:
                for index, row in enumerate(
                    pool.map(_analyze_pair, tasks, chunksize=map_chunksize), start=1
                ):
                    rows.append(row)
                    if index % 200 == 0 or index == len(tasks):
                        _emit_progress(index)
        except (OSError, PermissionError, pickle.PicklingError) as error:
            # importlib-loaded copies are not importable in child processes; fall back.
            print(f"process workers unavailable ({error}); falling back to sequential", flush=True)
            rows.clear()
            worker_count = 1
            _run_sequential()

    rows.sort(key=lambda item: str(item["frame_id"]))
    wall = time.perf_counter() - started
    scored = len(rows)
    return {
        "harness": "regression_large_quality",
        "dataset": str(dataset),
        "frames": scored,
        "limit": limit,
        "stride": stride,
        "offset": offset,
        "workers": worker_count,
        "chunksize": map_chunksize,
        "use_cache": bool(use_cache),
        "wall_s": round(wall, 2),
        "fps": round(scored / wall, 3) if wall > 0 else None,
        "phases": _phase_profile(rows, wall),
        "fingerprint": _fold_rows(rows),
    }


def compare(before_path: Path, after_path: Path) -> int:
    before = json.loads(before_path.read_text(encoding="utf-8"))
    after = json.loads(after_path.read_text(encoding="utf-8"))
    a = before.get("fingerprint") or {}
    b = after.get("fingerprint") or {}
    keys = sorted(set(a) | set(b))
    problems = 0
    for key in keys:
        same = a.get(key) == b.get(key)
        problems += not same
        print(f"{key}: {a.get(key)!r} -> {b.get(key)!r} {'OK' if same else 'DIFF'}")
    print(
        f"frames {before.get('frames')} -> {after.get('frames')}; "
        f"wall {before.get('wall_s')} -> {after.get('wall_s')} s"
    )
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--limit", type=int, default=0, help="frames (0 = all paired frames)")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--use-cache", action="store_true", help="allow grid/conflict disk cache")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument(
        "--chunksize",
        type=int,
        default=16,
        help="ProcessPool map chunksize (align with KARAKAL_BATCH_SIZE)",
    )
    parser.add_argument("--checkpoint", type=Path, help="light partial JSON while running")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args(argv)
    if args.compare:
        return compare(*args.compare)
    if args.dataset is None or args.output is None:
        parser.error("DATASET and OUT.json are required")
    checkpoint = args.checkpoint or Path(str(args.output) + ".partial.json")
    report = run(
        args.dataset.resolve(),
        limit=int(args.limit),
        stride=int(args.stride),
        offset=int(args.offset),
        use_cache=bool(args.use_cache),
        workers=int(args.workers),
        chunksize=int(args.chunksize),
        checkpoint=checkpoint,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", args.output, flush=True)
    print("fingerprint", json.dumps(report["fingerprint"], ensure_ascii=False), flush=True)
    print("phases", json.dumps(report["phases"], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
