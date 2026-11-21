"""Where everything runs. The project is set up for a CUDA GPU.

If no GPU is present the scripts stop with a clear message, so nobody waits an hour on a CPU by accident.
Set the environment variable MRISIM_ALLOW_CPU=1 to run on the CPU anyway (slow; for testing only).
"""
import os
import torch

# A100/H100 GPUs can run float32 matrix products in reduced precision (TF32, ~3 decimal digits).
# Phases 2*pi*k.r reach ~200 rad in the simulator, so TF32 would add ~0.2 rad errors: keep full precision.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if os.environ.get("MRISIM_ALLOW_CPU") == "1":
        return "cpu"
    raise RuntimeError(
        "No CUDA GPU found. This project runs on a GPU: in Colab choose Runtime > Change runtime type > "
        "GPU (A100 recommended). To force the slow CPU path for testing, set MRISIM_ALLOW_CPU=1.")


def free_gpu_bytes(device):
    """Free memory on the GPU (bytes), or None on the CPU."""
    if device != "cuda":
        return None
    free, _ = torch.cuda.mem_get_info()
    return free
