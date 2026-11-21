"""MRzero as the simulation engine (CPU or GPU).

  build_data(...)  -> the BrainWeb slice as MRzero data, with exactly the same spin positions as our own engine
  point_data(...)  -> a single spin at the centre (for PSF measurements)
  simulate(...)    -> run a .seq file through MRzero on "cpu" or "cuda", return the signal and timings

Two MRzero simulators:
  mode="pdg" : phase distribution graph (default). Realistic RF spoiling, fast.
  mode="iso" : isochromat simulation with perfect spoiling (the same assumption as our Ernst ground truth).
"""
import time
from unittest import mock
import numpy as np
import torch
import MRzeroCore as mr0

_real_rand = torch.rand


def _centre_rand(*size, **kw):
    """torch.rand replacement used only inside isochromat_sim: every value 0.5 (= voxel centre)."""
    return torch.full_like(_real_rand(*size, **kw), 0.5)


def _voxel_phantom(pd, t1, t2, voxel_mm, shift_vox):
    pd, t1, t2 = (np.asarray(a, dtype=float) for a in (pd, t1, t2))
    n0, n1 = pd.shape
    P = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)[..., None]
    aff = torch.zeros(3, 4)
    aff[0, 0] = aff[1, 1] = voxel_mm
    aff[2, 2] = 5.0
    aff[0, 3] = -shift_vox[0] * voxel_mm                        # voxel i sits at (i - shift) * voxel size
    aff[1, 3] = -shift_vox[1] * voxel_mm
    return mr0.VoxelGridPhantom(P(pd), P(t1), P(t2),
                                T2dash=torch.full((n0, n1, 1), 1e3), D=torch.zeros(n0, n1, 1),
                                B0=torch.zeros(n0, n1, 1), B1=torch.ones(1, n0, n1, 1),
                                coil_sens=torch.ones(1, n0, n1, 1), affine=aff).build(voxel_shape="point")


def build_data(cfg, pd, t1, t2):
    """BrainWeb slice -> MRzero SimData. Positions (i - N/2) * dx, identical to phantom.spin_arrays."""
    n = cfg.sim_N
    return _voxel_phantom(pd, t1, t2, cfg.fov / n * 1000, (n // 2, n // 2))


def point_data(T1, T2, PD=1.0):
    """One spin at the origin, for the point-spread function."""
    return _voxel_phantom([[PD]], [[T1]], [[T2]], 1.0, (0, 0))


def available_devices():
    """The GPU (the project runs CUDA-only; see mrisim.device). ["cpu"] only when MRISIM_ALLOW_CPU=1."""
    from mrisim.device import get_device
    return [get_device()]


def simulate(seq_file, data, device=None, mode="pdg"):
    """Run one .seq file. Returns (complex signal as numpy, {"graph_s", "execute_s", "total_s"}).

    graph_s   : building the phase distribution graph (always on CPU; 0 for mode="iso")
    execute_s : the simulation itself, on `device`
    """
    if device is None:
        device = available_devices()[0]
    seq0 = mr0.Sequence.import_file(seq_file)
    t = {"graph_s": 0.0}
    if mode == "pdg":
        t0 = time.time()
        graph = mr0.compute_graph(seq0, data, 200, 1e-4)
        t["graph_s"] = time.time() - t0

    seq_d, data_d = (seq0.cuda(), data.cuda()) if device == "cuda" else (seq0, data)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    if mode == "pdg":
        sig = mr0.execute_graph(graph, seq_d, data_d, print_progress=False)
    else:
        # One spin per voxel, pinned to the voxel centre. MRzero draws the sub-voxel spin position with
        # torch.rand (shared by all voxels), which shifts the whole image by a random fraction of a voxel
        # and changes from run to run. Its deterministic "r2" option is broken in MRzeroCore 1.6.0
        # (positions stacked on the wrong axis: 1 spin becomes 3). So during this call only, torch.rand
        # returns 0.5, which MRzero maps to an offset of exactly zero.
        with mock.patch.object(torch, "rand", _centre_rand):
            sig = mr0.isochromat_sim(seq_d, data_d, 1, perfect_spoiling=True, print_progress=False)
    if device == "cuda":
        torch.cuda.synchronize()
    t["execute_s"] = time.time() - t0
    t["total_s"] = t["graph_s"] + t["execute_s"]
    sig = sig[:, 0] if sig.ndim > 1 else sig
    return sig.detach().cpu().numpy(), t
