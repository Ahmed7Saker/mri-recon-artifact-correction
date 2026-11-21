"""Phase C: estimate the actual trajectory and reconstruct with it.

Fast trial trajectories
    Every correction tries many candidate trajectories, so they are built from quantities prepared once:
      delay tau : G(t - tau) integrates to C(t - tau), so k = C(t_adc - tau) - C(t_exc - tau)  (two interpolations)
      eddy alpha: the eddy-current gradient is linear in alpha:  k(alpha) = k_nominal - alpha * k_unit
                  where k_unit is the trajectory error of a 100 % eddy current (computed once per time constant)

Estimators
    radial_delay_phase_slope : delay from the data, no calibration. A shift d along a spoke multiplies the
                               spoke's projection by exp(-i 2 pi d x): a linear phase ramp; its slope gives d.
    autofocus                : try candidate values, reconstruct, score each image by three criteria
                               (entropy, gradient energy, data consistency); see autofocus().

B0 off-resonance (step 7, bonus)
    b0_frequency_segmented   : with a known field map, reconstruct at several demodulation frequencies and
                               let every pixel take the image made at its own off-resonance.
"""
import numpy as np
from scipy.signal import lfilter

from mrisim import imperfections as imp
from mrisim import dcf
from mrisim.gridding import KBGridder


class TrialTrajectories:
    """Precomputed gradient integrals of one .seq file, for fast delay / eddy trial trajectories."""

    def __init__(self, seq_file, t_adc, t_exc):
        self.t, G = imp.fine_waveforms(seq_file)
        self.dt = self.t[1] - self.t[0]
        self.G = G
        self.C = self._cumulative(G)
        self.t_adc, self.t_exc = np.asarray(t_adc), np.asarray(t_exc)
        self.t_pulse = self.t_exc[np.searchsorted(self.t_exc, self.t_adc, side="right") - 1]
        self.k_nominal = self.delayed(0.0)
        self._eddy_unit = {}

    def _cumulative(self, G):
        return np.vstack([np.zeros((1, 2)), np.cumsum(0.5 * (G[1:] + G[:-1]) * self.dt, axis=0)])

    def _k(self, C, shift=0.0):
        at = lambda times: np.stack([np.interp(times - shift, self.t, C[:, a]) for a in (0, 1)], 1)
        return at(self.t_adc) - at(self.t_pulse)

    def delayed(self, tau):
        """Trajectory if every gradient were tau seconds late."""
        return self._k(self.C, tau)

    def eddy(self, alpha, tau_e):
        """Trajectory with an eddy current of strength alpha (fraction) and time constant tau_e."""
        if tau_e not in self._eddy_unit:
            dG = np.diff(self.G, axis=0, prepend=np.zeros((1, 2)))
            y = lfilter([1.0], [1.0, -np.exp(-self.dt / tau_e)], dG, axis=0)
            self._eddy_unit[tau_e] = self._k(self._cumulative(y))
        return self.k_nominal - alpha * self._eddy_unit[tau_e]


def reconstruct(k, signal, cfg):
    """Pipe-Menon + Kaiser-Bessel gridding with trajectory k (magnitude image)."""
    g = KBGridder(k, cfg)
    return np.abs(g.recon(signal, dcf.pipe_menon(g)))


def entropy(img):
    """Image entropy: lower = sharper (blur spreads intensity over more pixels)."""
    b = np.abs(img).ravel()
    b = b / np.sqrt(np.sum(b ** 2))
    b = b[b > 0]
    return float(-np.sum(b * np.log(b)))


def sharpness_cost(img):
    """Minus the normalised gradient energy: lower = stronger edges = sharper image."""
    gx, gy = np.gradient(np.abs(img))
    return -float(np.sum(gx ** 2 + gy ** 2) / np.sum(np.abs(img) ** 2))


def autofocus(make_k, signal, cfg, lo, hi, n_coarse=25, n_fine=21):
    """Search a trajectory parameter by three image/data criteria, sharing the reconstructions.

    For every trial value v: trajectory make_k(v) -> Pipe-Menon + gridding -> image, scored by
      entropy     : image entropy, lower = sharper (classic autofocus criterion)
      gradient    : minus the normalised gradient energy, lower = stronger edges
      consistency : mismatch between the data and the data predicted from the image along the same
                    trajectory, lower = the trajectory explains the data better
    Coarse grid over [lo, hi], then a fine grid around each criterion's best coarse value.
    Returns {criterion: best value}. Which criterion to trust is decided per experiment beforehand.
    """
    s = np.asarray(signal)
    cache = {}

    def evaluate(v):
        v = float(v)
        if v not in cache:
            g = KBGridder(make_k(v), cfg)
            img = g.recon(s, dcf.pipe_menon(g))
            pred = g.forward(img)
            c = np.vdot(pred, s) / np.vdot(pred, pred)
            cache[v] = {"entropy": entropy(img), "gradient": sharpness_cost(img),
                        "consistency": float(np.linalg.norm(s - c * pred) / np.linalg.norm(s))}
        return cache[v]

    coarse = np.linspace(lo, hi, n_coarse)
    step = (hi - lo) / (n_coarse - 1)
    best = {}
    for crit in ("entropy", "gradient", "consistency"):
        b = coarse[int(np.argmin([evaluate(v)[crit] for v in coarse]))]
        fine = np.linspace(b - step, b + step, n_fine)
        best[crit] = float(fine[int(np.argmin([evaluate(v)[crit] for v in fine]))])
    return best


def radial_delay_phase_slope(signal, k_nominal, t_adc, n_spokes, fov):
    """Delay estimated from radial data alone (no calibration, no reconstruction loop).

    For each spoke: project the object along the spoke with the PLANNED k positions,
        p(x) = sum_j s_j exp(+i 2 pi k_j x),
    A delay makes every sample sit d = -v*tau further along the spoke than planned, which turns into
    a phase ramp exp(-i 2 pi d x) across the projection. The ramp's slope (from the phase difference of
    neighbouring points, weighted by |p|^2, so no phase unwrapping is needed) gives d; tau = -d / v,
    with v the k-space speed along the spoke. Returns (tau estimate, per-spoke estimates).
    """
    s = np.asarray(signal).reshape(n_spokes, -1)
    k = np.asarray(k_nominal).reshape(n_spokes, -1, 2)
    t = np.asarray(t_adc).reshape(n_spokes, -1)
    u = k[:, -1] - k[:, 0]
    u = u / np.linalg.norm(u, axis=1, keepdims=True)              # spoke direction
    kpar = np.einsum("snd,sd->sn", k, u)                          # position along the spoke [1/m]
    v = np.median(np.diff(kpar, axis=1) / np.diff(t, axis=1), axis=1)   # k-space speed [1/m/s]
    x = np.linspace(-fov / 2, fov / 2, 256)
    p = np.einsum("sn,snx->sx", s, np.exp(2j * np.pi * kpar[:, :, None] * x[None, None, :]))
    w = np.abs(p[:, 1:] * p[:, :-1])
    w = np.where(w > 0.05 * w.max(axis=1, keepdims=True), w, 0.0)
    dphi = np.angle(p[:, 1:] * np.conj(p[:, :-1]))                 # phase step between neighbours
    slope = np.sum(w * dphi, axis=1) / np.sum(w, axis=1) / (x[1] - x[0])   # rad per metre
    d = -slope / (2 * np.pi)                                       # shift along the spoke [1/m]
    tau_spoke = -d / v
    return float(np.median(tau_spoke)), tau_spoke


def b0_frequency_segmented(recon_at, signal, t_since, df_map, step_hz=10.0):
    """Off-resonance correction with a known field map (multi-frequency reconstruction).

    A spin at off-resonance f gains the phase exp(-i 2 pi f t) during the readout (t = time since its
    excitation). Multiplying the data by exp(+i 2 pi f t) removes it exactly for every spin at f, so the
    image reconstructed from that demodulated data is sharp wherever the field map equals f. We do this
    for frequencies every step_hz across the map's range, then give each pixel the image made at its own
    frequency (linear interpolation between the two nearest).

    recon_at : function signal -> complex N x N image (Cartesian FFT or gridding)
    df_map   : (N, N) off-resonance on the reconstruction grid [Hz]
    """
    s, t = np.asarray(signal), np.asarray(t_since)
    lo, hi = float(df_map.min()), float(df_map.max())
    if hi - lo < 1e-6:
        return recon_at(s * np.exp(2j * np.pi * lo * t))
    n = int(np.ceil((hi - lo) / step_hz)) + 1
    freqs = np.linspace(lo, hi, n)
    stack = np.stack([recon_at(s * np.exp(2j * np.pi * f * t)) for f in freqs])
    pos = (df_map - lo) / (freqs[1] - freqs[0])
    i0 = np.clip(np.floor(pos).astype(int), 0, n - 2)
    frac = pos - i0
    ii, jj = np.indices(df_map.shape)
    return (1 - frac) * stack[i0, ii, jj] + frac * stack[i0 + 1, ii, jj]
