"""Benchmark distinct, ordered engineering frames with the shipping batch worker.

Use the same interpreter, PYTHONPATH, dataset, profile and worker count for
each run. Set PYTHONPATH to the original plugin's src for the baseline run.
The report records file digests for equivalence, never recognition quality.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import psutil

from contour.application.processing import ContourExtractionSettings, DisplaySettings, SaveOptions
from contour.batch_worker import BatchChunkRequest, process_batch_chunk


def _sample_memory(stop: threading.Event, peaks: list[int]) -> None:
    owner = psutil.Process()
    while not stop.wait(0.1):
        total = 0
        for process in [owner, *owner.children(recursive=True)]:
            try:
                total += process.memory_info().rss
            except psutil.NoSuchProcess:
                continue
        peaks[0] = max(peaks[0], total)


def _process(request: BatchChunkRequest) -> list[tuple[str, str | None, int]]:
    return [(row.image_path, row.error, row.polygon_count) for row in process_batch_chunk(request).metadata]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int)
    parser.add_argument("--structural", action="store_true")
    parser.add_argument("--compare", type=Path, help="Baseline report.json")
    args = parser.parse_args()
    if args.workers < 1 or args.start < 0 or (args.count is not None and args.count < 1):
        parser.error("Use a nonnegative start and positive worker and frame counts")
    paths = sorted(str(p.resolve()) for p in args.directory.glob("*.jpg"))[args.start :][: args.count]
    if not paths or (args.count is not None and len(paths) != args.count):
        parser.error("Requested input range is unavailable")
    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    settings = (
        ContourExtractionSettings(metal_structural_pipeline=True) if args.structural else ContourExtractionSettings()
    )
    params = settings.to_dict()
    pipeline = {
        "steps": []
        if args.structural
        else [
            {"operation": "gaussian_blur", "parameters": {"kernel_size": 5, "sigma_x": 0.8}},
            {"operation": "otsu_threshold", "parameters": {}},
        ]
    }
    requests = (
        BatchChunkRequest(
            i,
            tuple(paths[i : i + 2]),
            pipeline,
            params,
            str(destination),
            SaveOptions().to_dict(),
            DisplaySettings().to_dict(),
        )
        for i in range(0, len(paths), 2)
    )
    peak = [0]
    stop = threading.Event()
    sampler = threading.Thread(target=_sample_memory, args=(stop, peak))
    sampler.start()
    started = time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = [row for chunk in pool.map(_process, requests, buffersize=2 * args.workers) for row in chunk]
    finally:
        stop.set()
        sampler.join()
    elapsed = time.perf_counter() - started
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(destination.glob("*.cif"))}
    metrics = {
        "workers": args.workers,
        "seconds": elapsed,
        "peak_rss": peak[0],
        "frames_per_second": len(results) / elapsed,
    }
    contract = {"pipeline": pipeline, "settings": params, "frames": results, "cifs": hashes}
    report = destination / "report.json"
    report.write_text(json.dumps({"measurements": metrics, "contract": contract}, indent=2), encoding="utf-8")
    print(json.dumps(metrics))
    if [row[0] for row in results] != paths or any(row[1] for row in results) or len(hashes) != len(paths):
        raise SystemExit(f"Frame order, execution or CIF publication failed. See {report}")
    if args.compare:
        reference = json.loads(args.compare.read_text(encoding="utf-8"))
        actual = json.loads(report.read_text(encoding="utf-8"))
        if reference["contract"] != actual["contract"]:
            raise SystemExit(f"Settings, frame results or CIF bytes differ. See {report}")
        print(f"Matched all {len(results)} frames and CIFs.")


if __name__ == "__main__":
    main()
