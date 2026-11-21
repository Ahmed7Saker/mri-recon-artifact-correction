"""Bloch simulation: exact solution per TR for a spoiled gradient echo (hard pulses, ideal spoiling).

Between RF pulses the Bloch equation has a closed-form solution, so each TR is:
  1) RF pulse:  Mxy = Mz * sin(a),   Mz = Mz * cos(a)
  2) Readout:   s(t) = sum over spins of Mxy * exp(-t/T2) * exp(-i 2 pi k(t).r)
  3) Spoiling:  Mxy -> 0, then Mz recovers towards PD with T1 until the next pulse.

GPU layout: steps 1 and 3 touch one number per spin, so they are run for every pulse first and the
transverse magnetisation after each pulse is stored (pulses x spins, a few tens of MB). Step 2, the
expensive part, then runs for ALL samples of ALL TRs together, in batches sized to the free GPU memory,
instead of one small batch per TR.
"""
import numpy as np
import torch

from mrisim.device import get_device, free_gpu_bytes

BYTES_PER_ENTRY = 40          # working memory per (sample, spin) pair in one batch: weights, phase, complex


@torch.inference_mode()
def simulate(pos, PD, T1, T2, k_adc, t_adc, t_exc, flips, device=None, batch=None, df=None):
    """
    pos   : (n_spins, 2) spin positions [m]
    PD, T1, T2 : (n_spins,) proton density, T1 [s], T2 [s]
    k_adc : (n_samples, 2) k-space position of every ADC sample [1/m]
    t_adc : (n_samples,) time of every ADC sample [s]
    t_exc : (n_pulses,) time of every excitation [s]
    flips : (n_pulses,) flip angle of every excitation [rad]
    device: "cuda" / "cpu" (default: the GPU, see mrisim.device)
    batch : samples per batch (default: as many as fit in about half of the free GPU memory)
    df    : optional (n_spins,) B0 off-resonance [Hz] per spin (step 7). During the readout a spin then also
            gains the phase -2 pi df t, t = time since the excitation (spoiling removes older coherence).
    returns the complex signal, one value per ADC sample, as a CPU tensor (n_samples,)
    """
    device = device or get_device()
    f32 = dict(dtype=torch.float32, device=device)
    pos, PD, T1, T2 = (torch.as_tensor(np.asarray(a), **f32) for a in (pos, PD, T1, T2))
    k_adc = torch.as_tensor(np.asarray(k_adc), **f32)
    df = None if df is None else torch.as_tensor(np.asarray(df), **f32)
    t_adc, t_exc, flips = np.asarray(t_adc), np.asarray(t_exc), np.asarray(flips)
    n_spins = pos.shape[0]

    # ---- steps 1 + 3 for every pulse: transverse magnetisation right after each pulse
    Mxy_after = torch.empty((len(t_exc), n_spins), **f32)
    Mz = PD.clone()
    for i in range(len(t_exc)):
        Mxy_after[i] = Mz * np.sin(flips[i])
        Mz = Mz * np.cos(flips[i])
        dt = t_exc[i + 1] - t_exc[i] if i + 1 < len(t_exc) else 0.0
        Mz = PD + (Mz - PD) * torch.exp(-dt / T1)

    # ---- step 2 for all samples at once, in large batches
    pulse = np.searchsorted(t_exc, t_adc, side="right") - 1          # the pulse each sample follows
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
        weight = Mxy_after[pulse[a:b]] * torch.exp(-t_since[a:b, None] * rate2)   # (batch, spins)
        phase = -(k_adc[a:b] @ two_pi_pos)                                        # (batch, spins)
        if df is not None:
            phase = phase - 2 * np.pi * t_since[a:b, None] * df[None, :]
        signal[a:b] = torch.complex((weight * torch.cos(phase)).sum(1), (weight * torch.sin(phase)).sum(1))
    return signal.cpu()
