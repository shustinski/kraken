"""Large-scale quality regression for Karakal cell check + two-model validation.

Walks a synthetic/real dataset (default: perf20k, 10 000 frames/layer ≈ 20 000 masks) and
builds a compact fingerprint of:

- grid (binary) digests per frame
- pair_conflict digests per frame
- topology_risk / findings count per frame (two-model)

No Qt UI. Digests are folded into a rolling SHA so a full 10k–20k run stays memory-light.

Usage:
    python benchmarks/regression_large_quality.py DATASET OUT.json [--limit N] [--stride N]
    python benchmarks/regression_large_quality.py --compare BEFORE.json AFTER.json

Exit 0 when fingerprints match (compare) or when OUT is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN_ROOT / "src"))

import cv2
import numpy as np

from karakal.core.grid_anomaly import analyze_grid_frame_path
from karakal.core.pair_conflict import analyze_class_conflict_frame_paths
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
            # Fall back to same-index sorted zip if naming differs.
            continue
        pairs.append((f"{idx:05d}", ones_path, zeros_path))
    return pairs


def run(dataset: Path, *, limit: int, stride: int, offset: int, use_cache: bool) -> dict:
    pairs = _pair_paths(dataset, limit=limit, stride=stride, offset=offset)
    if not pairs:
        raise SystemExit(f"No frame pairs under {dataset}")

    grid_hash = hashlib.sha256()
    conflict_hash = hashlib.sha256()
    topology_hash = hashlib.sha256()
    grid_broken = 0
    conflict_cells = 0
    topology_findings_total = 0
    topology_risk_sum = 0.0
    started = time.perf_counter()

    for index, (frame_id, ones_path, zeros_path) in enumerate(pairs, start=1):
        ones_result = analyze_grid_frame_path(ones_path, frame_id=frame_id, use_cache=use_cache)
        zeros_result = analyze_grid_frame_path(zeros_path, frame_id=frame_id, use_cache=use_cache)
        if ones_result is not None:
            _fold(grid_hash, f"ones:{frame_id}", _digest(ones_result))
            grid_broken += int(getattr(ones_result, "broken_cells", 0) or 0)
        if zeros_result is not None:
            _fold(grid_hash, f"zeros:{frame_id}", _digest(zeros_result))
            grid_broken += int(getattr(zeros_result, "broken_cells", 0) or 0)

        conflict = analyze_class_conflict_frame_paths(
            ones_path, zeros_path, frame_id=frame_id, use_cache=use_cache
        )
        if conflict is not None:
            _fold(conflict_hash, frame_id, _digest(conflict))
            conflict_cells += len(getattr(conflict, "per_cell_results", ()) or ())

        ga = _read_gray(ones_path)
        gb = _read_gray(zeros_path)
        if ga is not None and gb is not None and ga.shape == gb.shape:
            findings = topology_findings({"ones": ga > 0, "zeros": gb > 0})
            metrics = topology_metrics(findings, model_count=2)
            topology_findings_total += len(findings)
            topology_risk_sum += float(metrics.get("topology_risk", 0.0))
            _fold(
                topology_hash,
                frame_id,
                _digest(
                    (
                        round(float(metrics.get("topology_risk", 0.0)), 6),
                        round(float(metrics.get("topology_events", 0.0)), 6),
                        tuple(sorted((f.kind, f.model_id, round(f.severity, 6)) for f in findings)),
                    )
                ),
            )

        if index % 200 == 0 or index == len(pairs):
            elapsed = time.perf_counter() - started
            print(
                f"progress {index}/{len(pairs)} "
                f"{elapsed:.1f}s grid_broken={grid_broken} conflicts={conflict_cells} "
                f"topo_findings={topology_findings_total}",
                flush=True,
            )

    wall = time.perf_counter() - started
    scored = len(pairs)
    return {
        "harness": "regression_large_quality",
        "dataset": str(dataset),
        "frames": scored,
        "limit": limit,
        "stride": stride,
        "offset": offset,
        "wall_s": round(wall, 2),
        "fps": round(scored / wall, 3) if wall > 0 else None,
        "fingerprint": {
            "grid_sha256": grid_hash.hexdigest(),
            "pair_conflict_sha256": conflict_hash.hexdigest(),
            "topology_sha256": topology_hash.hexdigest(),
            "grid_broken_cells": grid_broken,
            "pair_conflict_cells": conflict_cells,
            "topology_findings_total": topology_findings_total,
            "topology_risk_sum": round(topology_risk_sum, 6),
            "topology_risk_mean": round(topology_risk_sum / scored, 6) if scored else None,
        },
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
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args(argv)
    if args.compare:
        return compare(*args.compare)
    if args.dataset is None or args.output is None:
        parser.error("DATASET and OUT.json are required")
    report = run(
        args.dataset.resolve(),
        limit=int(args.limit),
        stride=int(args.stride),
        offset=int(args.offset),
        use_cache=bool(args.use_cache),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", args.output, flush=True)
    print("fingerprint", json.dumps(report["fingerprint"], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
