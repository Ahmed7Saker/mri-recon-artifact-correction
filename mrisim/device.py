"""Where everything runs. The full study needs a CUDA GPU.

Without a GPU the scripts stop with a clear message, so nobody waits hours on a CPU by accident. Every script
takes --cpu to run there anyway; it sets the environment variable MRISIM_ALLOW_CPU=1, which works too.
"""
import os

import torch

# A100/H100 GPUs can run float32 matrix products in reduced precision (TF32, ~3 decimal digits).
# Phases 2*pi*k.r reach ~200 rad in the simulator, so TF32 would add ~0.2 rad errors: keep full precision.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def allow_cpu():
    """Let get_device() fall back to the CPU, in this process and in the ones it starts."""
    os.environ["MRISIM_ALLOW_CPU"] = "1"


def get_device():
    """"cuda" if there is a GPU, "cpu" if that was allowed, else a RuntimeError that says what to do."""
    if torch.cuda.is_available():
        return "cuda"
    if os.environ.get("MRISIM_ALLOW_CPU") == "1":
        return "cpu"
    raise RuntimeError(
        "No CUDA GPU found. In Colab, choose Runtime > Change runtime type > GPU. "
        "To run on the CPU anyway (slow), add --cpu or set MRISIM_ALLOW_CPU=1.")


def free_gpu_bytes(device):
    """Free memory on the GPU [bytes], or None on the CPU."""
    if device != "cuda":
        return None
    free, _ = torch.cuda.mem_get_info()
    return free
