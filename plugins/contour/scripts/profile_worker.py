"""Measure CPU call paths inside the real batch worker on an ordered frame range."""

from __future__ import annotations

import argparse
import cProfile
import json
import pstats
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import shapely

from contour._native import backend
from contour.application.processing import ContourExtractionSettings, DisplaySettings, SaveOptions
from contour.batch_worker import BatchChunkRequest, process_batch_chunk
from contour.domain import PolygonData


@contextmanager
def probe_calls() -> Iterator[dict[str, dict[str, int]]]:
    """Count calls normally hidden inside PyO3. Never run in a live GUI.

    Measurements include native computation and any nested calls. They must
    not be added together or interpreted as pure binding time.
    """
    stats: dict[str, dict[str, int]] = {}
    targets = [
        (
            cv2,
            (
                "calcHist",
                "findContours",
                "contourArea",
                "arcLength",
                "approxPolyDP",
                "convexHull",
                "GaussianBlur",
                "watershed",
                "connectedComponents",
                "connectedComponentsWithStats",
            ),
        ),
        (np, ("asarray", "ascontiguousarray", "median")),
        (shapely, ("polygons", "is_valid")),
        (PolygonData, ("clone",)),
        (backend, ("integer_points", "vector_extract", "cif_body", "gradient_mask", "smoothed_presence")),
    ]

    def measure(original, row):
        def wrapper(*args, **kwargs):
            start = time.perf_counter_ns()
            try:
                return original(*args, **kwargs)
            finally:
                row["inclusive_ns"] += time.perf_counter_ns() - start
                row["calls"] += 1

        return wrapper

    with ExitStack() as stack:
        for owner, names in targets:
            for name in names:
                key = f"{owner.__name__}.{name}"
                stats[key] = {"calls": 0, "inclusive_ns": 0}
                stack.enter_context(patch.object(owner, name, measure(getattr(owner, name), stats[key])))
        yield stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--start", type=int, default=1793)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--structural", action="store_true")
    parser.add_argument(
        "--probe", action="store_true", help="Count selected library and adapter calls instead of running cProfile"
    )
    args = parser.parse_args()
    paths = sorted(str(p.resolve()) for p in args.directory.glob("*.jpg"))[args.start :][: args.count]
    if args.start < 0 or args.count < 1 or len(paths) != args.count:
        parser.error("Invalid or incomplete input range")
    output = args.destination.resolve()
    output.mkdir(parents=True, exist_ok=False)
    settings = (
        ContourExtractionSettings(metal_structural_pipeline=True) if args.structural else ContourExtractionSettings()
    )
    pipeline = {
        "steps": []
        if args.structural
        else [
            {"operation": "gaussian_blur", "parameters": {"kernel_size": 5, "sigma_x": 0.8}},
            {"operation": "otsu_threshold", "parameters": {}},
        ]
    }
    requests = [
        BatchChunkRequest(
            i,
            tuple(paths[i : i + 2]),
            pipeline,
            settings.to_dict(),
            str(output),
            SaveOptions().to_dict(),
            DisplaySettings().to_dict(),
        )
        for i in range(0, len(paths), 2)
    ]
    prof = cProfile.Profile()
    start = time.perf_counter()
    with probe_calls() if args.probe else prof as capture:
        rows = [item for request in requests for item in process_batch_chunk(request).metadata]
    elapsed = time.perf_counter() - start
    if [m.image_path for m in rows] != paths or any(m.error for m in rows):
        raise RuntimeError([(m.image_path, m.error) for m in rows if m.error])
    if {p.stem for p in output.glob("*.cif")} != {Path(path).stem for path in paths}:
        raise RuntimeError("Incomplete CIF publication")
    if args.probe:
        probe_result = {"seconds": elapsed, "frames": len(rows), "functions": capture}
        (output / "probe.json").write_text(json.dumps(probe_result, indent=2), encoding="utf8")
        print(json.dumps(probe_result, indent=2))
        return
    prof.dump_stats(str(output / "worker.prof"))
    stats = pstats.Stats(prof)
    functions = [
        dict(file=Path(file).name, line=line, name=name, calls=n, own=own, total=total)
        for (file, line, name), (_, n, own, total, _) in vars(stats)["stats"].items()
    ]
    summary = dict(
        seconds=elapsed,
        polygons=sum(m.polygon_count for m in rows),
        frames=len(rows),
        functions=sorted(functions, key=lambda r: -r["own"]),
    )
    (output / "profile.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(f"{len(rows)} frames, {summary['polygons']} polygons, {elapsed:.3f} profiled seconds")
    stats.strip_dirs().sort_stats("tottime").print_stats(22)


if __name__ == "__main__":
    main()
