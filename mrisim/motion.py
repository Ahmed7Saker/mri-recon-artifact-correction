"""Rigid in-plane head motion: simulation, estimation from the data, and correction (physics only, no ML).

Simulation (exact for rigid in-plane motion)
    During excitation p the head is rotated by theta_p about the isocentre and shifted by d_p:
    r -> R_p r + d_p. The signal of that excitation is then
        s(k) = sum m(r) exp(-i 2 pi k.(R_p r + d_p)) = O(R_p^T k) * exp(-i 2 pi k.d_p)
    so the MRzero simulation is run with the rotated trajectory R_p^T k and the result is multiplied by the
    phase exp(-i 2 pi k.d_p). The pose is constant within one TR (10 ms) and changes between TRs.
    Motion path: a slow drift plus one sudden head movement at 55 % of the scan (see path()). The same path
    is stretched over each design's scan, so the designs are compared by how they order k-space, not by
    how long they scan (spiral's 0.2 s scan would really see less motion: an advantage on top of this).

Correction (the same for all designs once the motion is known)
    data  s * exp(+i 2 pi k.d_p)     undoes the shift
    path  R_p^T k                     the true place where each sample was taken
    then Pipe-Menon gridding on the corrected path (also for Cartesian: the rotated lines are off the grid).

Estimation: nothing but the measured data (the true motion is never used to fix)
    Main: orbital navigator, the same for all three designs. Every TR also reads a circle of radius 6 dk
        around the k-space centre. |navigator| does not change with a shift and rotates with the head:
        comparing it with the first TR's navigator over trial angles gives theta_p; the remaining phase
        difference is -2 pi k.d_p, and a weighted least-squares fit gives d_p. Relative to the first TR, so
        the image ends up where the head was at the start of the scan.
    Comparison for radial / spiral: self-navigation (no extra readout). Every spoke / interleave passes
        through the k-space centre, so it is compared with a reference image's k-space at trial rotations
        (magnitude) -> theta_p, then the phase at low |k| -> d_p (a spoke only sees the shift along its own
        direction, which is all its correction needs); anchored to the start of the scan, the data are
        corrected, the reference is rebuilt, 3 times. With a sudden movement and these orderings (radial
        spokes in angle order, 20 spiral interleaves) the first reference mixes the two head positions,
        so this converges slowly: it shows why navigators (or golden-angle radial) are used in practice.
"""
import numpy as np
from scipy import ndimage
from scipy.ndimage import map_coordinates


# ------------------------------------------------------------------ the motion
def path(n_shots, amp):
    """Pose of every excitation: theta [rad] (n,), d [m] (n, 2). amp = peak shift [mm] = peak rotation [deg]."""
    u = np.linspace(0, 1, n_shots)
    jump = 1 / (1 + np.exp(-(u - 0.55) / 0.02))                    # sudden movement at 55 % of the scan
    theta = np.deg2rad(amp * (0.2 * u + 0.8 * jump))
    d = 1e-3 * amp * np.stack([0.25 * u + 0.75 * jump, -0.15 * u + 0.5 * jump], 1)
    return theta, d


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def per_sample(design, values):
    """Spread one value per excitation to every ADC sample of that excitation (imaging + navigator)."""
    values = np.asarray(values)
    out = np.zeros((len(design.k),) + values.shape[1:])
    for i, idx in enumerate(design.shots):
        out[idx] = values[i]
    if design.nav is not None:
        for i, idx in enumerate(design.info["nav_shots"]):
            out[idx] = values[i]
    return out


def rotate_k(k, theta):
    """R(theta)^T k for every sample (theta per sample)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([c * k[:, 0] + s * k[:, 1], -s * k[:, 0] + c * k[:, 1]], 1)


def simulate(ph, design, theta, d):
    """Signal of every ADC sample with the head moving (theta, d per excitation)."""
    th, dd = per_sample(design, theta), per_sample(design, d)
    sig = ph.simulate(design, k=rotate_k(design.k, th))
    return sig * np.exp(-2j * np.pi * np.sum(design.k * dd, axis=1))


def correct(k, sig, theta_s, d_s):
    """Undo the motion (per-sample theta, d): corrected path and data."""
    return rotate_k(k, theta_s), sig * np.exp(2j * np.pi * np.sum(k * d_s, axis=1))


# ------------------------------------------------------------------ main: orbital navigator
def navigator_estimate(design, signal, search_deg=10.0):
    """theta (n,), d (n, 2) of every TR from its navigator, relative to the first TR."""
    shots = design.info["nav_shots"]
    k = design.k[shots[0]]
    phi = np.arctan2(k[:, 1], k[:, 0])
    order = np.argsort(phi)
    phi_s = phi[order]
    s0 = signal[shots[0]][order]
    ref = lambda ang: (np.interp(ang, phi_s, s0.real, period=2 * np.pi)
                       + 1j * np.interp(ang, phi_s, s0.imag, period=2 * np.pi))
    trial = np.deg2rad(np.arange(-search_deg, search_deg + 1e-9, 0.1))
    theta, d = np.zeros(len(shots)), np.zeros((len(shots), 2))
    for p, idx in enumerate(shots):
        sp = signal[idx]
        cost = [np.sum((np.abs(sp) - np.abs(ref(phi - t))) ** 2) for t in trial]
        theta[p] = _parabola(trial, np.array(cost))
        r = ref(phi - theta[p])
        w = np.abs(sp) * np.abs(r)
        A, b = -2 * np.pi * k, np.angle(sp * np.conj(r))
        d[p] = np.linalg.lstsq(A * np.sqrt(w)[:, None], b * np.sqrt(w), rcond=None)[0]
    return theta, d


def _parabola(x, y):
    """x at the minimum of y, refined with a parabola through the three points around the grid minimum."""
    i = int(np.argmin(y))
    if 0 < i < len(y) - 1:
        den = y[i - 1] - 2 * y[i] + y[i + 1]
        if den > 0:
            return float(x[i] + 0.5 * (y[i - 1] - y[i + 1]) / den * (x[1] - x[0]))
    return float(x[i])


# ------------------------------------------------------------------ comparison: self-navigation
class ReferenceKspace:
    """k-space of a reference image at any k (4x zero-padded FFT + linear interpolation)."""

    def __init__(self, img, cfg, pad=4):
        N = img.shape[0]
        big = np.zeros((pad * N, pad * N), complex)
        c = pad * N // 2
        big[c - N // 2:c + N // 2, c - N // 2:c + N // 2] = img
        self.F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(big)))
        self.step, self.c = cfg.dk / pad, c

    def __call__(self, k):
        idx = (k / self.step + self.c).T
        return (map_coordinates(self.F.real, idx, order=1, mode="constant")
                + 1j * map_coordinates(self.F.imag, idx, order=1, mode="constant"))


def selfnav_estimate(shots_k, shots_s, ref, cfg, search_deg=8.0, k_phase=50.0):
    """Per-shot (theta, d) relative to the reference image's pose, plus the phase equations for anchoring."""
    trial = np.deg2rad(np.arange(-search_deg, search_deg + 1e-9, 0.5))
    theta, d, eqs = np.zeros(len(shots_k)), np.zeros((len(shots_k), 2)), []
    for p, (k, s) in enumerate(zip(shots_k, shots_s)):
        r = np.linalg.norm(k, axis=1)
        use = r <= 0.8 * cfg.kmax
        wk = (r / cfg.kmax)[use]
        cost = []
        for t in trial:
            m = np.abs(ref(rotate_k(k[use], np.full(use.sum(), t))))
            a = np.abs(s[use])
            c = np.sum(wk * a * m) / max(np.sum(wk * m * m), 1e-30)
            cost.append(np.sum(wk * (a - c * m) ** 2))
        theta[p] = _parabola(trial, np.array(cost))
        low = r <= k_phase
        rk = ref(rotate_k(k[low], np.full(low.sum(), theta[p])))
        w = np.sqrt(np.abs(s[low]) * np.abs(rk))
        A, b = -2 * np.pi * k[low] * w[:, None], np.angle(s[low] * np.conj(rk)) * w
        d[p] = np.linalg.lstsq(A, b, rcond=1e-3)[0]
        eqs.append((A, b))
    return theta, d, eqs


def anchor(theta_hat, d_hat, eqs, n_first):
    """Re-express poses relative to the start of the scan (the first n_first shots are taken as unmoved).

    With F the (unknown) pose of the reference image: theta_p = theta_hat_p + theta_F and
    d_p = d_hat_p + R(theta_hat_p) d_F, where theta_F = -median(theta_hat of the first shots) and d_F is
    fitted to the phase equations of the first shots (d_hat = -R(theta_hat) d_F there).
    """
    theta_F = -np.median(theta_hat[:n_first])
    M = [A @ rot(theta_hat[p]) for p, (A, b) in enumerate(eqs[:n_first])]
    d_F = np.linalg.lstsq(np.vstack(M), -np.concatenate([b for A, b in eqs[:n_first]]), rcond=1e-3)[0]
    d = d_hat + np.stack([rot(t) @ d_F for t in theta_hat])
    return theta_hat + theta_F, d


def selfnav(design, sig, cfg, recon_k, n_iter=3, n_first=1, median=1):
    """Iterative self-navigated estimation. recon_k(k, s) -> complex image. Returns theta, d per shot."""
    k_all = design.k_img
    ref_img = recon_k(k_all, sig)
    local = [np.searchsorted(design.img, idx) for idx in design.shots]   # shot -> positions in sig
    for _ in range(n_iter):
        ref = ReferenceKspace(ref_img, cfg)
        th, dh, eqs = selfnav_estimate([k_all[i] for i in local], [sig[i] for i in local], ref, cfg)
        if median > 1:
            th = ndimage.median_filter(th, median, mode="nearest")
            dh = np.stack([ndimage.median_filter(dh[:, a], median, mode="nearest") for a in (0, 1)], 1)
        theta, d = anchor(th, dh, eqs, n_first)
        th_s = np.concatenate([np.full(len(i), theta[p]) for p, i in enumerate(local)])
        d_s = np.concatenate([np.repeat(d[p][None], len(i), 0) for p, i in enumerate(local)])
        kc, sc = correct(k_all, sig, th_s, d_s)
        ref_img = recon_k(kc, sc)
    return theta, d
