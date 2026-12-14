"""Per-machine limits for a headless plugin invocation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from collections.abc import Mapping


@dataclass(frozen=True)
class ComputeResources:
    cpu_threads: int
    workers: int
    memory_mb: int
    device: str
    vram_mb: int

    @classmethod
    def parse(cls, value: object, plugin_id: str) -> ComputeResources:
        if not isinstance(value, Mapping) or set(value) != set(cls.__dataclass_fields__):
            raise ValueError("resources requires cpu_threads, workers, memory_mb, device and vram_mb")
        resources = cls(**value)
        for name in ("cpu_threads", "memory_mb", "workers", "vram_mb"):
            item = getattr(resources, name)
            if type(item) is not int or not (0 if name == "vram_mb" else 1) <= item <= 2**31 - 1:
                raise ValueError(f"Invalid resource limit: {name}")
        if resources.workers > resources.cpu_threads or (plugin_id == "neuralimage" and resources.workers != 1):
            raise ValueError("Worker count must fit the CPU budget; NeuralImage uses one worker")
        if not isinstance(resources.device, str) or not re.fullmatch(r"cpu|cuda:(0|[1-9][0-9]*)", resources.device):
            raise ValueError("Device must be cpu or cuda:<index>")
        if (resources.device == "cpu") != (resources.vram_mb == 0):
            raise ValueError("GPU computation requires a positive VRAM budget; CPU uses zero")
        if plugin_id == "contour" and resources.device != "cpu":
            raise ValueError("Contour uses CPU resources")
        return resources

    def payload(self):
        return asdict(self)

    def environment(self):
        threads = str(self.cpu_threads // self.workers)
        return {
            "OMP_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "OPENBLAS_NUM_THREADS": threads,
            "CUDA_VISIBLE_DEVICES": "" if self.device == "cpu" else self.device.partition(":")[2],
            "KRAKEN_COMPUTE_WORKERS": str(self.workers),
            "KRAKEN_COMPUTE_VRAM_MB": str(self.vram_mb),
        }


PLUGIN_OPERATIONS = {
    "contour": ("frames.vectorize.v1", "frames.dataset.prepare.v1"),
    "neuralimage": (
        "frames.binary-segment.v1",
        "frames.binary-segment.v2",
        "frames.confidence.v1",
        "dataset.model.train.v1",
    ),
}
