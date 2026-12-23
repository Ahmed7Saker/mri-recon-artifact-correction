"""Gradient delay + eddy currents together (one imperfect gradient system), and two ways to correct it.

The true system (what the simulation uses)
    On a real scanner the played gradient is the demanded one passed through the gradient chain. We model
    the chain per axis (x and y differ, as on real hardware) as one linear system:
        delay      the whole waveform arrives tau_axis later
        eddy       every change dG induces an opposing field  -alpha * dG convolved with exp(-t / tau_e),
                   with two terms: a short one (0.1 ms) and a long one (1 ms)
    Gradients are handled on a 1 us grid; the actual k-space path is the integral from each excitation.

Correction A: calibration scan (measured gradient response, done once per scanner)
    Test gradients (4 triangles and 3 trapezoids) are played on each axis and the played gradient is
    measured, as with a field camera or the thin-slice method, with measurement noise (0.05 mT/m per 1 us
    sample). A delay + two-exponential eddy-current model is fitted to these measurements per axis
    (nonlinear least squares, several starting points). This is the standard way eddy currents are
    characterised for pre-emphasis. The fitted model then predicts the played gradient, and so the actual
    k-space path, of any sequence. The fix never sees the true parameters, only the noisy measurement.
    (The model fit is used instead of a non-parametric impulse response: there the measurement noise
    integrates into a k-space drift.)

Correction B: data only (no calibration scan)
    The parameters are estimated from the image data itself, with a SIMPLER model than the truth
    (per-axis delays + ONE eddy term with an assumed time constant of 1 ms):
        radial            per-spoke delay from the phase slope of its projection, fitted per axis
                          (tau(phi) = tau_x cos^2 phi + tau_y sin^2 phi), then autofocus for the eddy strength
        Cartesian/spiral  autofocus: reconstruct with trial trajectories and keep the sharpest image (lowest
                          entropy), first over (one delay, eddy strength), then over the two delays separately
    The model is simpler than the truth on purpose: without a calibration scan the short / long eddy
    terms and the axis differences cannot all be told apart, so this shows what data alone can do.
"""
from dataclasses import dataclass

import numpy as np
import pypulseq as pp
from scipy.optimize import least_squares
from scipy.signal import lfilter

from mrisim.config import GAMMA_BAR
from mrisim.metrics import entropy
from mrisim.recon import Gridded

DT = 1e-6                                       # fine time step [s]
ASSUMED_TAU_E = 1e-3                            # eddy time constant assumed by the data-only correction [s]


# ------------------------------------------------------------------ the true system
@dataclass(frozen=True)
class GradientSystem:
    delay_us: tuple = (0.0, 0.0)                # per axis (x, y) [us]
    eddy: tuple = ()                            # ((alpha_x, alpha_y), tau_e) terms; alpha as a fraction,
                                                # tau_e [s] one value or (tau_x, tau_y)

    def axis_terms(self, a):
        """[(alpha, tau_e), ...] of axis a (0 = x, 1 = y)."""
        return [(alpha[a], tau if np.isscalar(tau) else tau[a]) for alpha, tau in self.eddy]

    def apply(self, t, G):
        """Played gradient (n, 2) for the demanded gradient G (n, 2) on the grid t."""
        return np.stack([apply_axis(t, G[:, a], self.delay_us[a], self.axis_terms(a)) for a in (0, 1)], 1)

    def describe(self):
        parts = []
        for a, axis in enumerate("xy"):
            eddy = " + ".join(f"{100 * alpha:.3g} % @ {tau * 1e3:.3g} ms" for alpha, tau in self.axis_terms(a))
            parts.append(f"{axis}: delay {self.delay_us[a]:.3g} us, eddy {eddy or 'none'}")
        return "; ".join(parts)


def apply_axis(t, g, delay_us, terms):
    """One axis of the gradient chain: delay, then the eddy terms [(alpha, tau_e), ...]."""
    if delay_us:
        g = np.interp(t - delay_us * 1e-6, t, g, left=0.0)
    dg = np.diff(g, prepend=0.0)
    y = np.array(g, dtype=float)
    for alpha, tau in terms:
        y -= alpha * lfilter([1.0], [1.0, -np.exp(-DT / tau)], dg)
    return y


LEVELS = {
    "none": GradientSystem(),
    "mild": GradientSystem((1.0, 0.6), (((0.002, 0.0015), 0.1e-3), ((0.001, 0.0008), 1e-3))),
    "moderate": GradientSystem((2.5, 1.5), (((0.004, 0.003), 0.1e-3), ((0.0025, 0.002), 1e-3))),
    "strong": GradientSystem((5.0, 3.0), (((0.008, 0.006), 0.1e-3), ((0.005, 0.004), 1e-3))),
}


# ------------------------------------------------------------------ waveforms of one design
class Waveforms:
    """The demanded gradients of one .seq file on the 1 us grid, and fast trajectories from them."""

    def __init__(self, design):
        seq = pp.Sequence()
        seq.read(design.seq_file)
        wave = seq.waveforms_and_times()[0]
        t_end = float(sum(seq.block_durations.values()))
        self.t = np.arange(0.0, t_end + DT, DT)
        self.G = np.zeros((len(self.t), 2))
        for a in (0, 1):
            if wave[a].shape[1]:
                self.G[:, a] = np.interp(self.t, wave[a][0], wave[a][1], left=0.0, right=0.0)
        self.t_adc = design.t_adc
        self.t_pulse = design.t_adc - design.t_since
        self.C = self._cumulative(self.G)
        self._eddy_unit = None

    def _cumulative(self, G):
        return np.vstack([np.zeros((1, 2)), np.cumsum(0.5 * (G[1:] + G[:-1]) * DT, axis=0)])

    def _k(self, C, shifts=(0.0, 0.0)):
        """k at every ADC sample from a running integral C, each axis read tau_axis late."""
        return np.stack([np.interp(self.t_adc - shifts[a], self.t, C[:, a])
                         - np.interp(self.t_pulse - shifts[a], self.t, C[:, a]) for a in (0, 1)], 1)

    def k_played(self, system):
        """Trajectory that a GradientSystem really plays."""
        return self._k(self._cumulative(system.apply(self.t, self.G)))

    def k_trial(self, delays_s, alpha):
        """Data-only model: per-axis delays + one eddy term (strength alpha, time constant ASSUMED_TAU_E)."""
        if self._eddy_unit is None:
            dG = np.diff(self.G, axis=0, prepend=np.zeros((1, 2)))
            y = lfilter([1.0], [1.0, -np.exp(-DT / ASSUMED_TAU_E)], dG, axis=0)
            self._eddy_unit = self._cumulative(y)
        return self._k(self.C, delays_s) - alpha * self._k(self._eddy_unit, delays_s)


# ------------------------------------------------------------------ correction A: calibration scan
def calibrate(system, seed, noise_mTm=0.05):
    """Simulated calibration measurement of the true `system` -> fitted GradientSystem."""
    rng = np.random.default_rng(seed)
    n = int(round(20e-3 / DT))
    t = np.arange(n) * DT
    slew, noise = 100.0 * GAMMA_BAR, noise_mTm * 1e-3 * GAMMA_BAR          # [Hz/m/s], [Hz/m]
    inputs = _calibration_waveforms(t - 1e-3, slew)
    fits = []
    for a in (0, 1):
        measured = []
        for g in inputs:
            G = np.zeros((n, 2))
            G[:, a] = g
            measured.append(system.apply(t, G)[:, a] + noise * rng.standard_normal(n))

        def residual(p, measured=measured):     # p = delay [us], alpha1 [%], tau1 [ms], alpha2 [%], tau2 [ms]
            terms = [(p[1] / 100, p[2] * 1e-3), (p[3] / 100, p[4] * 1e-3)]
            return np.concatenate([(apply_axis(t, g, p[0], terms) - m) / noise for g, m in zip(inputs, measured)])

        starts = ([0, 0.1, 0.05, 0.1, 0.5], [0, 0.1, 0.2, 0.1, 3.0], [0, 0.3, 0.1, 0.3, 1.0])
        results = [least_squares(residual, x0, bounds=([-20, -5, 0.005, -5, 0.005], [20, 5, 20, 5, 20]),
                                 x_scale=[1, 0.1, 0.1, 0.1, 1]) for x0 in starts]
        fits.append(min(results, key=lambda r: r.cost).x)
    fx, fy = fits
    return GradientSystem((fx[0], fy[0]), (((fx[1] / 100, fy[1] / 100), (fx[2] * 1e-3, fy[2] * 1e-3)),
                                           ((fx[3] / 100, fy[3] / 100), (fx[4] * 1e-3, fy[4] * 1e-3))))


def _calibration_waveforms(t, slew):
    """4 triangles (rise times 20-160 us) and 3 trapezoids (20 mT/m, flat tops 0.5-2 ms), starting at t = 0."""
    waves = [np.clip(slew * np.minimum(t, 2 * rise - t), 0, None) for rise in (20e-6, 40e-6, 80e-6, 160e-6)]
    top = 20e-3 * GAMMA_BAR
    rise = top / slew
    for flat in (0.5e-3, 1e-3, 2e-3):
        waves.append(np.clip(np.minimum(np.minimum(slew * t, top), slew * (2 * rise + flat - t)), 0, None))
    return waves


# ------------------------------------------------------------------ correction B: data only
def radial_phase_slope(signal, k_nominal, t_adc, n_spokes, fov):
    """Delay of every spoke from its own data (no calibration).

    A shift d along a spoke multiplies the spoke's projection p(x) by exp(-i 2 pi d x): a linear phase ramp
    across the projection, whose slope (from neighbouring points, weighted by |p|^2) gives d; the delay is
    tau = -d / v, with v the k-space speed along the spoke. Returns (tau per spoke [s], spoke angles [rad]).
    """
    s = np.asarray(signal).reshape(n_spokes, -1)
    k = np.asarray(k_nominal).reshape(n_spokes, -1, 2)
    t = np.asarray(t_adc).reshape(n_spokes, -1)
    u = k[:, -1] - k[:, 0]
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    kpar = np.einsum("snd,sd->sn", k, u)
    v = np.median(np.diff(kpar, axis=1) / np.diff(t, axis=1), axis=1)
    x = np.linspace(-fov / 2, fov / 2, 256)
    p = np.einsum("sn,snx->sx", s, np.exp(2j * np.pi * kpar[:, :, None] * x[None, None, :]))
    w = np.abs(p[:, 1:] * p[:, :-1])
    w = np.where(w > 0.05 * w.max(axis=1, keepdims=True), w, 0.0)
    dphi = np.angle(p[:, 1:] * np.conj(p[:, :-1]))
    slope = np.sum(w * dphi, axis=1) / np.sum(w, axis=1) / (x[1] - x[0])
    d = -slope / (2 * np.pi)
    return -d / v, np.arctan2(u[:, 1], u[:, 0])


def fit_axis_delays(tau, phi):
    """tau(phi) = tau_x cos^2 phi + tau_y sin^2 phi, least squares -> (tau_x, tau_y) [s]."""
    A = np.stack([np.cos(phi) ** 2, np.sin(phi) ** 2], 1)
    return tuple(np.linalg.lstsq(A, tau, rcond=None)[0])


def autofocus(cost, ranges, n=7, rounds=2):
    """Minimise cost(*params) on a grid over `ranges` [(lo, hi), ...], then refine around the best point.

    Returns (best parameters, number of cost evaluations).
    """
    centre = [0.5 * (lo + hi) for lo, hi in ranges]
    half = [0.5 * (hi - lo) for lo, hi in ranges]
    cache = {}
    for _ in range(rounds + 1):
        axes = [np.unique(np.clip(np.linspace(c - h, c + h, n), lo, hi))     # never leave the search range
                for c, h, (lo, hi) in zip(centre, half, ranges)]
        best, best_val = None, np.inf
        for p in np.array(np.meshgrid(*axes, indexing="ij")).reshape(len(ranges), -1).T:
            key = tuple(np.round(p, 12))
            if key not in cache:
                cache[key] = cost(*p)
            if cache[key] < best_val:
                best, best_val = p, cache[key]
        centre = list(best)
        half = [2 * h / (n - 1) for h in half]                      # next round: +- one old grid step
    return tuple(centre), len(cache)


def estimate_from_data(design, waveforms, signal, cfg, n=7, rounds=2):
    """Correction B: trajectory from this scan's own imaging signal.

    n and rounds set the autofocus grid. Every trial trajectory gets its own Pipe-Menon weights: with the
    planned path's weights for all trials, the entropy search prefers a wrong delay for spiral. Returns
    (trajectory of every ADC sample, estimated parameters, number of trial reconstructions).
    """
    def entropy_at(delay_x_us, delay_y_us, eddy_pct):
        k = waveforms.k_trial((delay_x_us * 1e-6, delay_y_us * 1e-6), eddy_pct / 100)
        return entropy(Gridded(k[design.img], cfg)(signal))

    eddy_range = (0.0, 1.5)                                          # [%]
    if design.name == "radial":
        tau, phi = radial_phase_slope(signal, design.k_img, design.t_adc[design.img], cfg.n_spokes, cfg.fov)
        x, y = (1e6 * delay for delay in fit_axis_delays(tau, phi))
        (eddy,), trials = autofocus(lambda e: entropy_at(x, y, e), [eddy_range], 2 * n, rounds)
    else:
        (both, eddy), first = autofocus(lambda d, e: entropy_at(d, d, e), [(-2.0, 8.0), eddy_range], n, rounds)
        around = (both - 3.0, both + 3.0)
        (x, y), second = autofocus(lambda dx, dy: entropy_at(dx, dy, eddy), [around, around], n, rounds)
        trials = first + second
    k = waveforms.k_trial((x * 1e-6, y * 1e-6), eddy / 100)
    return k, {"delay_x_us": x, "delay_y_us": y, "eddy_pct": eddy}, trials
