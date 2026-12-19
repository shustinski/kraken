"""Measure native gradient masks on the exact inputs of a structural worker."""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from contour._native import backend
from contour.application.processing import ContourExtractionSettings, DisplaySettings, SaveOptions
from contour.batch_worker import BatchChunkRequest, process_batch_chunk


def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a))).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--start", type=int, default=1793)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--capture", action="store_true", help="Save exact inputs for independent native replay")
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    paths = sorted(str(p.resolve()) for p in args.directory.glob("*.jpg"))[args.start :][: args.count]
    if args.start < 0 or args.count < 1 or len(paths) != args.count:
        parser.error("Invalid input range")
    output = args.destination.resolve()
    output.mkdir(parents=True)
    lock = threading.Lock()
    timings = {}
    calls = []
    records = []
    original = backend.gradient_mask

    def instrument(func, name):
        def timed(*a, **kw):
            tag = name
            if name == "GaussianBlur":
                tag = f"blur/{a[0].dtype}/{a[2]}"
            start = time.perf_counter_ns()
            try:
                return func(*a, **kw)
            finally:
                elapsed = time.perf_counter_ns() - start
                with lock:
                    row = timings.setdefault(tag, [0, 0])
                    row[0] += 1
                    row[1] += elapsed

        return timed

    def trace(image, config, check_presence, refine):
        if args.capture:
            np.save(output / f"input-{len(calls):04}.npy", image, allow_pickle=False)
        params = dict(input=digest(image), config=asdict(config), check_presence=check_presence, refine=refine)
        with ExitStack() as stack:
            for mod, names in [
                (
                    cv2,
                    (
                        "GaussianBlur",
                        "compare",
                        "threshold",
                        "watershed",
                        "morphologyEx",
                        "dilate",
                        "distanceTransform",
                        "connectedComponentsWithStats",
                        "connectedComponents",
                        "cvtColor",
                        "bitwise_and",
                        "bitwise_or",
                    ),
                ),
                (np, ("median",)),
            ]:
                for name in names:
                    stack.enter_context(patch.object(mod, name, instrument(getattr(mod, name), name)))
            start = time.perf_counter_ns()
            result = original(image, config, check_presence, refine)
            elapsed = time.perf_counter_ns() - start
        calls.append(elapsed)
        records.append(dict(**params, mask=digest(result)))
        return result

    settings = ContourExtractionSettings(metal_structural_pipeline=True).to_dict()
    with patch.object(backend, "gradient_mask", trace):
        for i in range(0, len(paths), 2):
            chunk = process_batch_chunk(
                BatchChunkRequest(
                    i,
                    tuple(paths[i : i + 2]),
                    {"steps": []},
                    settings,
                    str(output),
                    SaveOptions().to_dict(),
                    DisplaySettings().to_dict(),
                )
            )
            if any(m.error for m in chunk.metadata):
                raise RuntimeError([(m.image_path, m.error) for m in chunk.metadata if m.error])
            if i == 0 and records:
                print(records[0], flush=True)
    if not records:
        raise RuntimeError("No gradient masks were processed")
    cifs = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in output.glob("*.cif")}
    if set(cifs) != {Path(path).with_suffix(".cif").name for path in paths}:
        raise RuntimeError("Incomplete CIF output")
    contract = dict(paths=paths, records=records, cifs=cifs)
    data = dict(contract=contract, mask_ns=calls, operations=timings)
    (output / "gradient.json").write_text(json.dumps(data, indent=2), encoding="utf8")
    if args.compare and json.loads(args.compare.read_text(encoding="utf8"))["contract"] != contract:
        raise RuntimeError("Gradient input, mask or CIF mismatch")
    print(len(calls), "calls", sum(calls) / 1e9, "seconds")
    for name, (n, elapsed) in sorted(timings.items(), key=lambda t: -t[1][1]):
        print(name, n, round(elapsed / 1e9, 4))


if __name__ == "__main__":
    main()
