"""Gradient imperfections (phase B).

Pipeline:  .seq file -> gradient waveforms on a fine time grid -> distort them -> integrate
           -> the ACTUAL k-space position at every ADC sample.

Each distortion is a function  G (n, 2) [Hz/m] -> G_actual (n, 2), applied on the fine grid t (step DT):
  delay(tau)                  G(t - tau): the hardware plays every gradient tau seconds late
  eddy([(alpha, tau_e), ...]) G + g_eddy,  g_eddy = -sum alpha * (dG/dt convolved with exp(-t/tau_e))
  slew_limit(s_max)           the amplifier cannot change faster than s_max: it lags behind the demand
"""
import numpy as np
import pypulseq as pp
from scipy.signal import lfilter

from mrisim.config import GAMMA_BAR

DT = 1e-6                                                      # fine time step [s]


def fine_waveforms(seq_file, dt=DT):
    """Gx, Gy of the whole sequence on a regular grid. Returns t (n,), G (n, 2) in Hz/m."""
    seq = pp.Sequence()
    seq.read(seq_file)
    wave = seq.waveforms_and_times()[0]                       # per channel: (2, m) breakpoints (time, amplitude)
    t_end = float(sum(seq.block_durations.values()))
    t = np.arange(0.0, t_end + dt, dt)
    G = np.zeros((len(t), 2))
    for ax in (0, 1):
        if wave[ax].shape[1]:
            G[:, ax] = np.interp(t, wave[ax][0], wave[ax][1], left=0.0, right=0.0)
    return t, G


def k_at_samples(t, G, t_adc, t_exc):
    """Integrate G from each excitation to each ADC sample: k [1/m] at every sample, shape (n_adc, 2)."""
    dt = t[1] - t[0]
    C = np.vstack([np.zeros((1, 2)), np.cumsum(0.5 * (G[1:] + G[:-1]) * dt, axis=0)])  # running integral
    exc = t_exc[np.searchsorted(t_exc, t_adc, side="right") - 1]                       # pulse before each sample
    k_adc = np.stack([np.interp(t_adc, t, C[:, a]) for a in (0, 1)], 1)
    k_exc = np.stack([np.interp(exc, t, C[:, a]) for a in (0, 1)], 1)
    return k_adc - k_exc


# ------------------------------------------------------------------ distortions
def delay(tau):
    """Every gradient arrives tau seconds late."""
    def f(t, G):
        return np.stack([np.interp(t - tau, t, G[:, a], left=0.0) for a in (0, 1)], 1)
    return f


def eddy(terms):
    """Eddy currents: terms = [(alpha, tau_e), ...], alpha as a fraction (0.005 = 0.5 %), tau_e in s.

    Every change of the gradient (dG) induces an opposing field that decays as exp(-t/tau_e).
    Summing dG through a decaying exponential is a one-pole filter: y[n] = a*y[n-1] + dG[n], a = exp(-dt/tau_e).
    """
    def f(t, G):
        dt = t[1] - t[0]
        dG = np.diff(G, axis=0, prepend=np.zeros((1, 2)))
        out = G.copy()
        for alpha, tau_e in terms:
            out -= alpha * lfilter([1.0], [1.0, -np.exp(-dt / tau_e)], dG, axis=0)
        return out
    return f


def slew_limit(s_max_Tms):
    """Amplifier slew limit per axis: the played gradient follows the demand at most s_max fast."""
    def f(t, G):
        dt = t[1] - t[0]
        step = s_max_Tms * GAMMA_BAR * dt                       # largest change per time step [Hz/m]
        out = np.empty_like(G)
        for a in (0, 1):
            g, prev = G[:, a], 0.0
            col = np.empty(len(g))
            for n in range(len(g)):                             # follow the demand, never faster than step
                d = g[n] - prev
                prev += step if d > step else (-step if d < -step else d)
                col[n] = prev
            out[:, a] = col
        return out
    return f


def amp_limit(g_max_mTm):
    """Hardware gradient amplitude limit per axis [mT/m]."""
    g_lim = g_max_mTm * 1e-3 * GAMMA_BAR                        # [Hz/m]
    def f(t, G):
        return np.clip(G, -g_lim, g_lim)
    return f


def hw_limit(g_max_mTm, s_max_Tms):
    """Combined hardware amplitude + slew-rate limit."""
    clip = amp_limit(g_max_mTm)
    slew = slew_limit(s_max_Tms)
    def f(t, G):
        return slew(t, clip(t, G))
    return f


def actual_trajectory(seq_file, t_adc, t_exc, distortion=None):
    """k at every ADC sample after applying `distortion` to the gradients (None = nominal)."""
    t, G = fine_waveforms(seq_file)
    if distortion is not None:
        G = distortion(t, G)
    return k_at_samples(t, G, t_adc, t_exc)
