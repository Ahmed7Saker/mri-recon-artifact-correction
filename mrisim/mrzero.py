"""MRzero Core adapter for the project's perfectly spoiled, single-coil GRE acquisitions."""
import MRzeroCore as mr0
import numpy as np
import torch

from mrisim.device import free_gpu_bytes, get_device


def build_sequence(k_adc, t_adc, t_exc, flips):
    """Translate the Pulseq readback (or a perturbed trajectory) to MRzero events in SI units."""
    k_adc, t_adc, t_exc, flips = map(np.asarray, (k_adc, t_adc, t_exc, flips))
    if not len(t_exc) or flips.shape != t_exc.shape or k_adc.shape != (len(t_adc), 2):
        raise ValueError("Expected one flip per RF pulse and one 2D position per ADC sample")
    if np.any(np.diff(t_exc) <= 0) or np.any(np.diff(t_adc) < 0) or np.any(t_adc < t_exc[0]):
        raise ValueError("Expected ordered RF and ADC times, starting with an excitation")

    seq = mr0.Sequence(normalized_grads=False)
    edges = np.append(np.searchsorted(t_adc, t_exc), len(t_adc))
    # The silent tail preserves RF-to-RF timing, including TRs without ADC.
    # The final repetition can end immediately after the last measurement.
    ends = np.append(t_exc[1:], max(t_exc[-1], t_adc[-1]) if len(t_adc) else t_exc[-1])
    for i, (start, stop) in enumerate(zip(edges, edges[1:])):
        rep = seq.new_rep(int(stop - start + 1))
        rep.pulse.usage = mr0.PulseUsage.EXCIT
        rep.pulse.angle.fill_(float(flips[i]))
        rep.event_time[:] = torch.from_numpy(np.diff(t_adc[start:stop], prepend=t_exc[i], append=ends[i]))
        if stop > start:
            # MRzero integrates increments. Each excitation starts a new FID at k=0.
            delta = np.diff(k_adc[start:stop], axis=0, prepend=np.zeros((1, 2)))
            rep.gradm[:-1, :2] = torch.from_numpy(delta)
            rep.adc_usage[:-1] = 1
            # RF and receiver spoiling phases match in our .seq files. Remove
            # the remaining -i excitation phase for the existing inverse FFT.
            rep.adc_phase[:-1] = np.pi / 2
    return seq


def _point_spins(pos, PD, T1, T2, df, device):
    """One point per occupied voxel, uniform transmit/receive, no extra T2' or diffusion."""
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
    data.D.zero_()  # SimData clamps D to a positive minimum on construction.
    return data


@torch.inference_mode()
def simulate(pos, PD, T1, T2, k_adc, t_adc, t_exc, flips, device=None, df=None):
    """Return one complex sample per ADC, in acquisition order (including navigators)."""
    device = device or get_device()
    seq = build_sequence(k_adc, t_adc, t_exc, flips)
    if device == "cuda":
        seq = seq.cuda()

    # MRzero materializes event x spin arrays per repetition. Split independent
    # spins on smaller GPUs, keeping the complete RF history for every chunk.
    free = free_gpu_bytes(device)
    budget = free // 2 if free is not None else 512 * 1024**2
    chunk = max(1, budget // (64 * max(len(rep.event_time) for rep in seq)))
    signal = torch.zeros(len(t_adc), device=device, dtype=torch.complex64)
    for start in range(0, len(PD), chunk):
        s = slice(start, start + chunk)
        data = _point_spins(pos[s], PD[s], T1[s], T2[s], None if df is None else df[s], device)
        signal += mr0.execute_graph(mr0.fid_graph(seq), seq, data, print_progress=False)[:, 0]
    return signal.cpu()


@torch.inference_mode()
def voxel_magnitudes(cfg, PD, T1, T2, TE, *, trace=False, device=None):
    """Unencoded MRzero measurement at TE after the dummy train, or at every TR for the viewer."""
    device = device or get_device()
    n = cfg.n_dummy + (cfg.N if trace else 1)
    t_exc = np.arange(n) * cfg.TR
    t_adc = (t_exc if trace else t_exc[-1:]) + TE
    seq = build_sequence(np.zeros((len(t_adc), 2)), t_adc, t_exc, np.full(n, np.deg2rad(cfg.flip_deg)))
    if device == "cuda":
        seq = seq.cuda()
    data = _point_spins(np.zeros((len(PD), 2)), PD, T1, T2, None, device)
    _, mags = mr0.execute_graph(mr0.fid_graph(seq), seq, data, print_progress=False, return_mag_adc=True)
    # The FID graph has a single transverse state per repetition.
    return torch.cat([states[0] for states in mags]).abs().cpu().numpy()
