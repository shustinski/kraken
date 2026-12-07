"""Apply the local daemon budget before constructing models or datasets."""

import os


def apply_torch_budget() -> None:
    import torch

    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    budget = int(os.environ["KRAKEN_COMPUTE_VRAM_MB"]) * 1024**2
    if budget:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("The GPU selected by the NeuralImage daemon is unavailable")
        total = torch.cuda.get_device_properties(0).total_memory
        if not 0 < budget <= total:
            raise ValueError("NeuralImage VRAM budget exceeds the selected GPU's memory")
        torch.cuda.set_per_process_memory_fraction(budget / total, device=0)
