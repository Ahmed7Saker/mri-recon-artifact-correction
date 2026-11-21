"""Bloch simulation with B0 off-resonance (Exp E).

Same exact-per-TR solution as mrisim.bloch.simulate (perfect spoiling, GPU batches), plus a per-spin
off-resonance frequency df: during the readout every spin also gains the phase -2 pi df t, with t the
time since the excitation (spoiling removes all earlier coherence). With df=None it is mrisim.bloch.simulate.
"""
import numpy as np
import torch

from mrisim import bloch
from mrisim.device import get_device, free_gpu_bytes

BYTES_PER_ENTRY = bloch.BYTES_PER_ENTRY


@torch.inference_mode()
def simulate(pos, PD, T1, T2, k_adc, t_adc, t_exc, flips, device=None, batch=None, df=None):
    """Arguments as mrisim.bloch.simulate, plus df: optional (n_spins,) off-resonance frequency [Hz]."""
    if df is None:
        return bloch.simulate(pos, PD, T1, T2, k_adc, t_adc, t_exc, flips, device=device, batch=batch)
    device = device or get_device()
    f32 = dict(dtype=torch.float32, device=device)
    pos, PD, T1, T2 = (torch.as_tensor(np.asarray(a), **f32) for a in (pos, PD, T1, T2))
    df_t = torch.as_tensor(np.asarray(df), **f32)
    k_adc = torch.as_tensor(np.asarray(k_adc), **f32)
    t_adc, t_exc, flips = np.asarray(t_adc), np.asarray(t_exc), np.asarray(flips)
    n_spins = pos.shape[0]

    Mxy_after = torch.empty((len(t_exc), n_spins), **f32)
    Mz = PD.clone()
    for i in range(len(t_exc)):
        Mxy_after[i] = Mz * np.sin(flips[i])
        Mz = Mz * np.cos(flips[i])
        dt = t_exc[i + 1] - t_exc[i] if i + 1 < len(t_exc) else 0.0
        Mz = PD + (Mz - PD) * torch.exp(-dt / T1)

    pulse = np.searchsorted(t_exc, t_adc, side="right") - 1
    t_since = torch.as_tensor(t_adc - t_exc[pulse], **f32)
    pulse = torch.as_tensor(pulse, device=device)
    if batch is None:
        free = free_gpu_bytes(device)
        batch = 4096 if free is None else max(256, int(0.5 * free / (BYTES_PER_ENTRY * n_spins)))
    two_pi_pos = 2 * np.pi * pos.T
    rate2 = 1.0 / T2
    signal = torch.empty(len(t_adc), dtype=torch.complex64, device=device)
    for a in range(0, len(t_adc), batch):
        b = min(a + batch, len(t_adc))
        weight = Mxy_after[pulse[a:b]] * torch.exp(-t_since[a:b, None] * rate2)
        phase = -(k_adc[a:b] @ two_pi_pos) - 2 * np.pi * t_since[a:b, None] * df_t[None, :]
        signal[a:b] = torch.complex((weight * torch.cos(phase)).sum(1), (weight * torch.sin(phase)).sum(1))
    return signal.cpu()
