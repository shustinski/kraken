"""Read descriptive checkpoint fields without constructing a model or allowing pickle globals."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class CheckpointMetadata:
    architecture: str = ""
    input_channels: int | None = None
    context: tuple[str, ...] = ()
    status: str = "unknown"
    detail: str = ""


def read_checkpoint_metadata(filename: str) -> CheckpointMetadata:
    """Call off the GUI thread, including the stat needed for cache invalidation."""
    path = Path(filename)
    try:
        stat = path.stat()
        key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
        result = _read_cached(*key)
        final_stat = path.stat()
        if (final_stat.st_size, final_stat.st_mtime_ns) != key[1:]:
            return CheckpointMetadata(status="changed", detail="The checkpoint changed while metadata was read.")
        return result
    except OSError as error:
        return CheckpointMetadata(status="unavailable", detail=str(error))


@lru_cache(maxsize=32)
def _read_cached(filename: str, _size: int, _modified_ns: int) -> CheckpointMetadata:
    try:
        import torch
    except (ImportError, OSError) as error:
        return CheckpointMetadata(status="reader_unavailable", detail=str(error))
    try:
        # No model registration, safe-global expansion, unsafe fallback, or GPU
        # allocation. mmap avoids reading all weight storage just for metadata.
        payload = torch.load(filename, map_location="meta", weights_only=True, mmap=True)
    except Exception as error:
        # This is a read-only inspection boundary. Report unsupported legacy or
        # corrupt artifacts as unknown instead of trying a less safe loader.
        return CheckpointMetadata(status="unreadable", detail=str(error))
    if not isinstance(payload, Mapping):
        return CheckpointMetadata(status="unknown")
    if payload.get("format") != "neuralimage_model_artifact" and "model_state_dict" not in payload:
        return CheckpointMetadata(status="unknown")
    architecture = payload.get("model_name")
    if not isinstance(architecture, str) or not architecture.strip():
        return CheckpointMetadata(status="unknown")
    channels = payload.get("input_channels")
    if isinstance(channels, bool) or not isinstance(channels, int) or channels <= 0:
        channels = None
    kwargs = payload.get("model_kwargs")
    context: list[str] = []
    if isinstance(kwargs, Mapping):
        for key in (
            "local_crop_size",
            "context_input_size",
            "context_size",
            "context_patch_size",
            "local_patch_size",
            "input_size",
        ):
            value = kwargs.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                context.append(f"{key}: {value}")
            elif (
                isinstance(value, (list, tuple))
                and 1 <= len(value) <= 3
                and all(isinstance(item, int) and not isinstance(item, bool) and item > 0 for item in value)
            ):
                context.append(f"{key}: " + " × ".join(str(item) for item in value))
    return CheckpointMetadata(architecture.strip(), channels, tuple(context), "known")
