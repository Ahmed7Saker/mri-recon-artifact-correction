"""MRzero Core adapter for the project's perfectly spoiled, single-coil gradient-echo scans."""
import MRzeroCore as mr0
import numpy as np
import torch

from mrisim.device import free_gpu_bytes, get_device


def build_sequence(k_adc, t_adc, t_exc, flips):
    """Translate the trajectory and timing of a .seq file (or a perturbed one) to MRzero events, in SI units."""
    k_adc, t_adc, t_exc, flips = map(np.asarray, (k_adc, t_adc, t_exc, flips))
    if not len(t_exc) or flips.shape != t_exc.shape or k_adc.shape != (len(t_adc), 2):
        raise ValueError("Expected one flip per RF pulse and one 2D position per ADC sample")
    if np.any(np.diff(t_exc) <= 0) or np.any(np.diff(t_adc) < 0) or np.any(t_adc < t_exc[0]):
        raise ValueError("Expected ordered RF and ADC times, starting with an excitation")

    seq = mr0.Sequence(normalized_grads=False)
    edges = np.append(np.searchsorted(t_adc, t_exc), len(t_adc))
    # The silent tail of a repetition keeps the RF-to-RF timing, also in TRs without ADC.
    # The last repetition can end right after the last measurement.
    ends = np.append(t_exc[1:], max(t_exc[-1], t_adc[-1]) if len(t_adc) else t_exc[-1])
    for i, (start, stop) in enumerate(zip(edges, edges[1:])):
        rep = seq.new_rep(int(stop - start + 1))
        rep.pulse.usage = mr0.PulseUsage.EXCIT
        rep.pulse.angle.fill_(float(flips[i]))
        rep.event_time[:] = torch.from_numpy(np.diff(t_adc[start:stop], prepend=t_exc[i], append=ends[i]))
        if stop > start:
            # MRzero integrates k-space steps. Each excitation starts a new FID at k = 0.
            steps = np.diff(k_adc[start:stop], axis=0, prepend=np.zeros((1, 2)))
            rep.gradm[:-1, :2] = torch.from_numpy(steps)
            rep.adc_usage[:-1] = 1
            # RF and receiver spoiling phases match in our .seq files, so only the -i of the
            # excitation is left. Remove it, as the inverse FFT expects.
            rep.adc_phase[:-1] = np.pi / 2
    return seq


def _point_spins(pos, PD, T1, T2, df, device):
    """One point per occupied voxel: uniform transmit and receive fields, no extra T2' or diffusion."""
    xy, pd, t1, t2 = (torch.as_tensor(a, device=device, dtype=torch.float32) for a in (pos, PD, T1, T2))
    xyz = torch.nn.functional.pad(xy, (0, 1))
    coil = torch.ones_like(pd)[None, :]
    data = mr0.SimData(
        PD=pd, T1=t1, T2=t2, T2dash=torch.full_like(pd, torch.inf), D=torch.zeros_like(pd),
        B0=torch.zeros_like(pd) if df is None else torch.as_tensor(df, device=device, dtype=pd.dtype),
        B1=coil, coil_sens=coil, voxel_pos=xyz, size=xyz.amax(0) - xyz.amin(0),
        affine=torch.eye(3, 4, device=device), nyquist=pd.new_full((3,), torch.inf),
        dephasing_func=lambda k, nyquist: k.new_ones(len(k)),
    )
    data.D.zero_()                                       # SimData clamps D to a small positive value
    return data


@torch.inference_mode()
def simulate(pos, PD, T1, T2, k_adc, t_adc, t_exc, flips, device=None, df=None):
    """One complex sample per ADC sample, in acquisition order (navigators included), as a NumPy array."""
    device = device or get_device()
    seq = build_sequence(k_adc, t_adc, t_exc, flips)
    if device == "cuda":
        seq = seq.cuda()

    # MRzero builds event x spin arrays for every repetition. The spins are independent, so smaller
    # GPUs process them in chunks, each with the complete RF history.
    free = free_gpu_bytes(device)
    budget = free // 2 if free is not None else 512 * 1024**2
    chunk = max(1, budget // (64 * max(len(rep.event_time) for rep in seq)))
    signal = torch.zeros(len(t_adc), device=device, dtype=torch.complex64)
    for start in range(0, len(PD), chunk):
        s = slice(start, start + chunk)
        data = _point_spins(pos[s], PD[s], T1[s], T2[s], None if df is None else df[s], device)
        signal += mr0.execute_graph(mr0.fid_graph(seq), seq, data, print_progress=False)[:, 0]
    return signal.cpu().numpy()


@torch.inference_mode()
def voxel_magnitudes(cfg, PD, T1, T2, TE, *, trace=False, device=None):
    """Signal magnitude of every voxel at TE, without spatial encoding: (shots, voxels).

    The first imaging excitation only, or with trace=True every excitation from the first dummy on.
    """
    device = device or get_device()
    n = cfg.n_dummy + (cfg.N if trace else 1)
    t_exc = np.arange(n) * cfg.TR
    t_adc = (t_exc if trace else t_exc[-1:]) + TE
    seq = build_sequence(np.zeros((len(t_adc), 2)), t_adc, t_exc, np.full(n, np.deg2rad(cfg.flip_deg)))
    if device == "cuda":
        seq = seq.cuda()
    data = _point_spins(np.zeros((len(PD), 2)), PD, T1, T2, None, device)
    _, mags = mr0.execute_graph(mr0.fid_graph(seq), seq, data, print_progress=False, return_mag_adc=True)
    # the FID graph has a single transverse state per repetition
    return torch.cat([states[0] for states in mags]).abs().cpu().numpy()
