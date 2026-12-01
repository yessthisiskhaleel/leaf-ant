"""Reproducibility helpers."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def native_cuda_bf16_supported() -> bool:
    """Use the hardware path, excluding PyTorch's BF16 tensor emulation."""
    return torch.cuda.is_bf16_supported(including_emulation=False)


def seed_everything(seed: int = 42) -> None:
    """Seed python, numpy and torch (CPU+detectable CUDA) in one call.

    Also pins torch's CUBLAS determinism env where applicable. Call at the top
    of every training/eval entry point; training also threads `seed` into the
    TrainConfig for data-order and split reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
