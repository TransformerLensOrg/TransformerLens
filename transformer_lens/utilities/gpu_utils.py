"""gpu_utils.

This module contains varied utility functions related to GPUs.
"""

from __future__ import annotations

import numpy as np
import torch


def print_gpu_mem(step_name=""):
    """Print the memory torch has allocated on CUDA, or on MPS when CUDA is unavailable.

    With neither backend available it prints 0.0 GiB for the GPU.
    """
    if not torch.cuda.is_available() and torch.backends.mps.is_available():
        gib_allocated = torch.mps.current_allocated_memory() / 2**30
        print(f"{step_name} ~ {np.round(gib_allocated, 2)} GiB allocated on MPS.")
        return
    gib_allocated = torch.cuda.memory_allocated() / 2**30
    print(f"{step_name} ~ {np.round(gib_allocated, 2)} GiB allocated on GPU.")
