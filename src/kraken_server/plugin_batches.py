"""Frame partitions of one immutable project plugin job."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import batched
from pathlib import PurePosixPath
from uuid import UUID, uuid5

from kraken_core.plugin_protocol import PluginResultManifest
from kraken_manager.domain.selection import FrameRowRange, FrameSelectionV1
from kraken_manager.domain.workflows import PluginJobManifestV1

FRAME_OPERATIONS = {
    "frames.vectorize.v1": ("application/x-cif", "vector"),
    "frames.binary-segment.v1": ("image/png", "binary-image"),
    "frames.binary-segment.v2": ("image/png", "binary-image"),
    "frames.confidence.v1": ("image/jpeg", "confidence"),
}

# Operations that select compute computers but publish a single artifact for the
# whole selection, so they are never partitioned into per-frame batches.
UNBATCHED_COMPUTE_OPERATIONS = frozenset({"dataset.model.train.v1", "frames.dataset.prepare.v1"})


def compute_batch_size(capability: str, parameters: Mapping) -> int | None:
    if "compute_host_ids" not in parameters:
        if "compute_batch_size" in parameters:
            raise ValueError("Distributed batches require selected computers")
        return None
    from .agent_resources import requested_resources
    from .compute_hosts import validate_host_selection

    validate_host_selection(parameters["compute_host_ids"])
    requested_resources(parameters)
    if capability not in FRAME_OPERATIONS and capability not in UNBATCHED_COMPUTE_OPERATIONS:
        raise ValueError("This operation cannot run on selected computers")
    if parameters.get("execution_host") == "desktop" or parameters.get("execution_mode") != "headless":
        raise ValueError("Selected computers require headless execution")
    size = parameters.get("compute_batch_size", 8)
    if type(size) is not int or not 1 <= size <= 1024:
        raise ValueError("compute_batch_size must be an integer between 1 and 1024")
    return None if capability in UNBATCHED_COMPUTE_OPERATIONS else size


def unique_input_stems(manifest: PluginJobManifestV1) -> PluginJobManifestV1:
    """Both plugins derive output names from input stems, even for HTTP-backed inputs."""
    stems = {PurePosixPath(item.relative_path).stem.casefold() for item in manifest.inputs}
    if len(stems) == len(manifest.inputs):
        return manifest
    return replace(
        manifest,
        inputs=tuple(
            replace(item, relative_path=f"inputs/{item.frame_id}{PurePosixPath(item.relative_path).suffix}")
            for item in manifest.inputs
        ),
    )


def build_batches(parent: PluginJobManifestV1, batch_size: int) -> tuple[PluginJobManifestV1, ...]:
    points = {point.frame_id(parent.project_id): point for point in parent.selection.iter_coordinates()}
    children = []
    for index, inputs in enumerate(batched(parent.inputs, batch_size)):
        coordinates = [points[item.frame_id] for item in inputs]
        parameters = dict(parent.parameters)
        if "input_media_types" in parameters:
            media = parameters["input_media_types"]
            parameters["input_media_types"] = {
                item.artifact_version_id: media[item.artifact_version_id]
                for item in inputs
                if item.artifact_version_id in media
            }
        children.append(
            replace(
                parent,
                inputs=inputs,
                job_id=str(uuid5(UUID(parent.job_id), f"compute-batch:{index}")),
                selection=FrameSelectionV1(row_ranges=tuple(FrameRowRange(p.y, p.x, p.x) for p in coordinates)),
                parameters=parameters,
            )
        )
    return tuple(children)


def ordered_batch_outputs(child: PluginJobManifestV1, result: PluginResultManifest):
    if result.job_id != child.job_id:
        raise ValueError("Publication belongs to another compute batch")
    by_frame = {output.frame_id: output for output in result.outputs}
    frames = {item.frame_id for item in child.inputs}
    if len(by_frame) != len(result.outputs) or by_frame.keys() - frames:
        raise ValueError("Repeated or foreign frame in compute batch result")
    if result.outcome == "succeeded" and frames != by_frame.keys():
        raise ValueError("Successful compute batch omitted frames")
    for output in result.outputs:
        if (output.media_type, output.role) != FRAME_OPERATIONS[child.capability]:
            raise ValueError("Invalid compute batch output format")
        if not output.relative_path.startswith("outputs/"):
            raise ValueError("Compute output must be under outputs/")
    return [by_frame[item.frame_id] for item in child.inputs if item.frame_id in by_frame]


def combine_results(
    parent_id: str, rows: Sequence[tuple[PluginJobManifestV1, PluginResultManifest]]
) -> PluginResultManifest:
    outputs, errors, settings = [], [], {}
    identity = None
    complete = True
    for child, result in rows:
        ordered = ordered_batch_outputs(child, result)
        complete &= result.outcome == "succeeded"
        errors.extend(result.errors)
        if result.outcome in {"failed", "cancelled"}:
            continue
        current = result.plugin_id, result.plugin_version
        if identity is not None and current != identity:
            raise ValueError("Compute batches used different plugin versions")
        identity = current
        settings[str(child.job_id)] = dict(result.applied_parameters)
        for output in ordered:
            outputs.append(
                replace(
                    output,
                    output_id=f"{child.job_id}:{output.output_id}",
                    relative_path=f"outputs/{child.job_id}/{output.relative_path.removeprefix('outputs/')}",
                )
            )
    # The materialized project directory is flat. Independent workers can use
    # identical local basenames, especially for numbered outputs.
    names = [PurePosixPath(output.relative_path).name.casefold() for output in outputs]
    if len(set(names)) != len(names):
        outputs = [
            replace(
                output,
                relative_path=str(
                    PurePosixPath(output.relative_path).with_name(
                        output.frame_id + PurePosixPath(output.relative_path).suffix
                    )
                ),
            )
            for output in outputs
        ]
    plugin, version = identity or ("kraken-agent", "1")
    return PluginResultManifest(
        job_id=parent_id,
        plugin_id=plugin,
        plugin_version=version,
        outcome="succeeded" if complete else "partial" if outputs else "failed",
        outputs=tuple(outputs),
        applied_parameters={"compute_batches": settings},
        errors=tuple(errors),
        completed_at=max(result.completed_at for _, result in rows),
    )
