"""Headless Agent entry point using Contour's normal image processing pipeline."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def run(job_manifest, result_manifest, staging_root):
    from contour.kraken_bridge import ContourKrakenSession

    session = ContourKrakenSession.load(
        job_manifest=job_manifest, result_manifest=result_manifest, staging_root=staging_root
    )
    if session.manifest.operation == "frames.dataset.prepare.v1":
        _write_dataset_samples(session)
        return session.write_result()
    if session.manifest.operation != "frames.vectorize.v1":
        raise ValueError("Headless Contour currently supports frame vectorization")
    from concurrent.futures import ProcessPoolExecutor
    from dataclasses import replace
    from functools import partial
    from multiprocessing import get_context

    from contour._native.backend import process_inputs
    from contour.batch_processor import (
        _available_memory_bytes,
        limit_worker_native_threads,
        memory_limited_worker_count,
    )

    parameters = session.manifest.parameters
    pipeline_config = parameters.get("pipeline_config", {})
    settings_data = parameters.get("contour_settings", {})
    if not isinstance(pipeline_config, dict) or not isinstance(settings_data, dict):
        raise ValueError("Contour processing parameters must be objects")
    workers = min(len(session.input_paths), int(os.environ.get("KRAKEN_COMPUTE_WORKERS", "1")))
    if workers > 1:
        workers = memory_limited_worker_count(workers, available_bytes=_available_memory_bytes())
    # Send each worker just its own immutable input binding.
    frames = (
        (
            source,
            item.relative_path,
            None
            if session.server_source is None
            else replace(session.server_source, inputs={item.relative_path: item}),
        )
        for item, source in zip(session.manifest.inputs, session.input_paths, strict=True)
    )
    process = partial(
        _vectorize, pipeline=pipeline_config, settings=settings_data, output_directory=session.output_directory
    )
    if workers > 1:
        limit_worker_native_threads()
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as executor:
            process_inputs(frames, workers, process, executor)
    else:
        process_inputs(frames, 1, process, None)
    return session.write_result()


def _vectorize(frame, *, pipeline, settings, output_directory) -> None:
    import cv2
    import numpy as np

    from contour.application.processing import ContourExtractionSettings, SaveOptions
    from contour.application.use_cases.processing import process_image_path

    source, relative_path, server_source = frame
    cv2.setNumThreads(int(os.environ.get("OMP_NUM_THREADS", "1")) if "KRAKEN_COMPUTE_WORKERS" in os.environ else 1)
    image = None
    if server_source is not None:
        with server_source.open(relative_path) as stream:
            image = cv2.imdecode(np.frombuffer(stream.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode immutable input: {relative_path}")
    result = process_image_path(
        str(source),
        pipeline,
        ContourExtractionSettings.from_dict(settings),
        output_directory=str(output_directory),
        save_options=SaveOptions(save_cif=True),
        source_image=image,
        include_images_in_result=False,
        retain_recognition_base=False,
    )
    if result.error:
        raise RuntimeError(f"Contour failed for {source.name}: {result.error}")


def _write_dataset_samples(session) -> None:
    """Place each frame and its paired CIF where the dataset archive expects them."""
    images = session.output_directory / "images"
    labels = session.output_directory / "cif"
    images.mkdir()
    labels.mkdir()
    vectors = {path.stem.casefold(): path for path in session.vector_paths}
    for item, source in zip(session.manifest.inputs, session.input_paths, strict=True):
        label = vectors.get(Path(item.relative_path).stem.casefold())
        if label is None:
            raise ValueError(f"Dataset frame has no CIF: {item.relative_path}")
        destination = images / Path(item.relative_path).name
        if session.server_source is not None:
            with session.server_source.open(item.relative_path) as stream:
                destination.write_bytes(stream.read())
            # CIF labels are streamed too; only the produced dataset hits disk.
            label_relative = label.relative_to(session.staging_root).as_posix()
            with session.server_source.open(label_relative) as stream:
                (labels / f"{destination.stem}.cif").write_bytes(stream.read())
        else:
            destination.write_bytes(Path(source).read_bytes())
            (labels / f"{destination.stem}.cif").write_bytes(label.read_bytes())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kraken-job-manifest", default=os.environ.get("KRAKEN_JOB_MANIFEST"))
    parser.add_argument("--kraken-result-manifest", default=os.environ.get("KRAKEN_RESULT_MANIFEST"))
    parser.add_argument("--kraken-staging-root", default=os.environ.get("KRAKEN_STAGING_ROOT"))
    args = parser.parse_args(argv)
    if not all((args.kraken_job_manifest, args.kraken_result_manifest, args.kraken_staging_root)):
        parser.error("Job manifest, result manifest and staging root are required")
    run(Path(args.kraken_job_manifest), Path(args.kraken_result_manifest), Path(args.kraken_staging_root))


if __name__ == "__main__":
    from kraken_core.process_lifetime import bind_child_process_lifetime

    bind_child_process_lifetime()
    main()
