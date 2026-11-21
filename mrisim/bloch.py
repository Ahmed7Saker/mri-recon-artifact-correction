"""Bloch simulation: exact solution per TR for a spoiled gradient echo (hard pulses, ideal spoiling).

Between RF pulses the Bloch equation has a closed-form solution, so each TR is:
  1) RF pulse:  Mxy = Mz * sin(a),   Mz = Mz * cos(a)
  2) Readout:   s(t) = sum over spins of Mxy * exp(-t/T2) * exp(-i 2 pi k(t).r)
  3) Spoiling:  Mxy -> 0, then Mz recovers towards PD with T1 until the next pulse.
"""
import numpy as np
import torch

# A100/H100 GPUs can run float32 matrix products in reduced precision (TF32, ~3 decimal digits).
# The phase 2*pi*k.r reaches ~200 rad here, so TF32 would add ~0.2 rad phase errors. Keep full precision.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def simulate(pos, PD, T1, T2, k_adc, t_adc, t_exc, flips, device=None, chunk=4096):
    """
    pos   : (n_spins, 2) spin positions [m]
    PD, T1, T2 : (n_spins,) proton density, T1 [s], T2 [s]
    k_adc : (n_samples, 2) k-space position of every ADC sample [1/m]
    t_adc : (n_samples,) time of every ADC sample [s]
    t_exc : (n_pulses,) time of every excitation [s]
    flips : (n_pulses,) flip angle of every excitation [rad]
    returns the complex signal, one value per ADC sample (n_samples,)
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    f32 = dict(dtype=torch.float32, device=device)
    pos, PD, T1, T2 = (torch.as_tensor(np.asarray(a), **f32) for a in (pos, PD, T1, T2))
    k_adc = torch.as_tensor(np.asarray(k_adc), **f32)
    t_adc, t_exc, flips = np.asarray(t_adc), np.asarray(t_exc), np.asarray(flips)

    tr_of_sample = np.searchsorted(t_exc, t_adc, side="right") - 1   # which pulse each sample follows
    signal = torch.zeros(len(t_adc), dtype=torch.complex64, device=device)

    Mz = PD.clone()
    for i in range(len(t_exc)):
        Mxy = Mz * np.sin(flips[i])                                     # 1) RF pulse
        Mz = Mz * np.cos(flips[i])

        idx = np.nonzero(tr_of_sample == i)[0]                          # 2) readout of this TR
        for c in range(0, len(idx), chunk):
            sel = idx[c:c + chunk]
            t = torch.as_tensor(t_adc[sel] - t_exc[i], **f32)            # time since the pulse
            phase = -2 * np.pi * (k_adc[sel] @ pos.T)                    # (samples, spins)
            weight = Mxy * torch.exp(-t[:, None] / T2)                    # T2 decay
            signal[sel] = torch.sum(weight * torch.exp(1j * phase), dim=1)

        dt = t_exc[i + 1] - t_exc[i] if i + 1 < len(t_exc) else 0.0      # 3) spoil + T1 recovery
        Mz = PD + (Mz - PD) * torch.exp(-dt / T1)
    return signal.cpu()
