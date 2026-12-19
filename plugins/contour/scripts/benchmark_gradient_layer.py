"""Check every ordered gradient mask with the settings captured by profile_gradient.py."""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import psutil

from contour._native import backend
from contour.batch_worker import configure_worker_runtime
from contour.vision.metal_recovery.gradient_watershed import GradientWatershedConfig


def process(request):
    path, settings = request
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode {path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    del image
    before = hashlib.sha256(gray).hexdigest()
    cfg = GradientWatershedConfig(**settings["config"])
    start = time.perf_counter()
    mask = backend.gradient_mask(gray, cfg, settings["check_presence"], settings["refine"])
    seconds = time.perf_counter() - start
    if mask.shape != gray.shape or str(mask.dtype) != "uint8":
        raise ValueError(f"Invalid gradient output for {path}")
    return (path.name, before, hashlib.sha256(mask).hexdigest()), seconds


def sample(stop, peak):
    owner = psutil.Process()
    while not stop.wait(0.1):
        total = 0
        for p in [owner, *owner.children(recursive=True)]:
            try:
                total += p.memory_info().rss
            except psutil.NoSuchProcess:
                continue
        peak[0] = max(total, peak[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    source = json.loads(args.profile.read_text(encoding="utf8"))["contract"]

    def settings(row):
        return {key: row[key] for key in ("config", "check_presence", "refine")}

    variants = source["records"]
    if (
        not variants
        or len(variants) != len(source["paths"])
        or any(settings(r) != settings(variants[0]) for r in variants)
    ):
        parser.error("Expected exactly one mask per profiled image and a fixed configuration")
    options = settings(variants[0])
    check = {Path(name).name: (r["input"], r["mask"]) for name, r in zip(source["paths"], variants, strict=True)}
    files = sorted(args.directory.glob("*.jpg"))
    if not files or args.workers < 1 or not set(check).issubset(f.name for f in files):
        parser.error("Use a positive worker count and the complete profiled layer")
    expected = json.loads(args.compare.read_text(encoding="utf8"))["contract"] if args.compare else None
    if expected and (expected["settings"] != options or [r[0] for r in expected["frames"]] != [f.name for f in files]):
        parser.error("Input list or settings differ")
    args.output.mkdir(parents=True)
    frames = []
    times = []
    peak = [0]
    stop = threading.Event()
    monitor = threading.Thread(target=sample, args=(stop, peak))
    monitor.start()
    start = time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=configure_worker_runtime) as pool:
            jobs = ((path, options) for path in files)
            for row, seconds in pool.map(process, jobs, buffersize=args.workers * 2):
                name = row[0]
                if name in check and row[1:] != check[name]:
                    raise ValueError(f"Captured worker input or output differs for {name}")
                if expected and list(row) != expected["frames"][len(frames)]:
                    raise ValueError(f"Source or mask digest differs for {name}")
                frames.append(row)
                times.append(seconds)
                if len(frames) % 200 == 0:
                    print(len(frames), round(time.perf_counter() - start, 1), flush=True)
    finally:
        stop.set()
        monitor.join()
    elapsed = time.perf_counter() - start
    if [r[0] for r in frames] != [path.name for path in files]:
        raise RuntimeError("Missing or reordered frames")
    metrics = dict(
        workers=args.workers,
        frames=len(frames),
        seconds=elapsed,
        frames_per_second=len(frames) / elapsed,
        peak_rss=peak[0],
    )
    report = dict(contract=dict(settings=options, frames=frames), measurements=metrics, worker_seconds=times)
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
