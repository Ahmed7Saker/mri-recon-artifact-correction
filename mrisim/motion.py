"""Rigid in-plane head motion: simulation, estimation from the data, and correction (physics only, no ML).

A pose is (theta, d): the head rotated by theta about the isocentre and shifted by d. There is one pose per shot.

Simulation (exact for rigid in-plane motion)
    During shot p every spin moves from r to R_p r + d_p. The signal of that shot is then
        s(k) = sum m(r) exp(-i 2 pi k.(R_p r + d_p)) = O(R_p^T k) * exp(-i 2 pi k.d_p)
    so the MRzero simulation is run with the rotated trajectory R_p^T k and the result is multiplied by the
    phase exp(-i 2 pi k.d_p). The pose is constant within one TR (10 ms) and changes between TRs.
    Motion path: a slow drift plus one sudden head movement at 55 % of the scan (see path()). The same path
    is stretched over each design's scan, so the designs are compared by how they order k-space, not by
    how long they scan (spiral's 0.2 s scan would really see less motion: an advantage on top of this).

Correction (the same for all designs once the motion is known)
    data  s * exp(+i 2 pi k.d_p)     undoes the shift
    path  R_p^T k                    the true place where each sample was taken
    then Pipe-Menon gridding on the corrected path (also for Cartesian: the rotated lines are off the grid).

Estimation: nothing but the measured data (the true motion is never used to fix)
    Orbital navigator, the same for all three designs. Every TR also reads a circle of radius 6 dk around the
        k-space centre. |navigator| does not change with a shift and rotates with the head: comparing it with
        the first TR's navigator over trial angles gives theta_p; the remaining phase difference is
        -2 pi k.d_p, and a weighted least-squares fit gives d_p. Poses are relative to the first TR, so the
        image ends up where the head was at the start of the scan.
    Self-navigation for radial / spiral (no extra readout). Every spoke / interleave passes through the
        k-space centre, so it is compared with a reference image's k-space at trial rotations (magnitude)
        -> theta_p, then the phase at low |k| -> d_p (a spoke only sees the shift along its own direction,
        which is all its correction needs). The poses are anchored to the start of the scan, the data are
        corrected, the reference is rebuilt, and so on.
        In angle order this stays stuck: each spoke / interleave is the only data at its angle, so the
        reference rebuilt from the moved data always agrees with every shot at "no motion".
    Golden-angle self-navigation. The same spokes / interleaves are acquired in golden-angle order, so every
        stretch of time covers all angles and the reference no longer locks onto each shot. Neighbouring
        shots in time then point in very different directions, so the median filter acts on the rotation only
        (their shift components cannot be mixed). The shift is fitted over a wider low-k disc, and the
        iterations keep the sharpest reference (lowest image entropy), a data-only stopping rule.
"""
import numpy as np
from scipy import ndimage

from mrisim.metrics import entropy
from mrisim.recon import Gridded


# ------------------------------------------------------------------ the motion
def path(n_shots, amp, order=None):
    """Pose of every shot: theta (n,) [rad] and d (n, 2) [m]. amp = peak shift [mm] = peak rotation [deg].

    order: acquisition order (order[j] = the shot acquired j-th; default: one after the other).
    """
    u = np.linspace(0, 1, n_shots)                                 # time, as a fraction of the scan
    jump = 1 / (1 + np.exp(-(u - 0.55) / 0.02))                    # sudden movement at 55 % of the scan
    theta = np.deg2rad(amp * (0.2 * u + 0.8 * jump))
    d = 1e-3 * amp * np.stack([0.25 * u + 0.75 * jump, -0.15 * u + 0.5 * jump], 1)
    return (theta, d) if order is None else _to_shot_order(theta, d, order)


def golden_order(n):
    """Golden-angle acquisition order: element j = the shot (in angle order) that is acquired j-th.

    The shot angles stay the same; only the time at which each one is acquired changes.
    """
    return np.argsort(np.mod(np.arange(n) / ((1 + 5 ** 0.5) / 2), 1.0), kind="stable")


def _to_shot_order(theta, d, order):
    """Poses listed in time order -> poses per shot."""
    theta_shot, d_shot = np.empty_like(theta), np.empty_like(d)
    theta_shot[order], d_shot[order] = theta, d
    return theta_shot, d_shot


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def rotate_k(k, theta):
    """R(theta)^T k for every sample (theta per sample)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([c * k[:, 0] + s * k[:, 1], -s * k[:, 0] + c * k[:, 1]], 1)


def per_sample(design, values):
    """Spread one value per shot to every ADC sample of that shot (imaging and navigator)."""
    values = np.asarray(values)
    out = np.zeros((len(design.k),) + values.shape[1:])
    for shots in (design.shots, design.nav_shots or []):
        for value, idx in zip(values, shots):
            out[idx] = value
    return out


def simulate(phantom, design, theta, d):
    """Signal of every ADC sample while the head moves."""
    signal = phantom.simulate(design, k=rotate_k(design.k, per_sample(design, theta)))
    return signal * np.exp(-2j * np.pi * np.sum(design.k * per_sample(design, d), axis=1))


def correct(design, signal, theta, d):
    """Undo the motion in the imaging signal: (corrected trajectory, corrected signal), ready for gridding."""
    k, theta, d = design.k_img, per_sample(design, theta)[design.img], per_sample(design, d)[design.img]
    return rotate_k(k, theta), signal * np.exp(2j * np.pi * np.sum(k * d, axis=1))


def pose_errors(design, theta, d, theta_true, d_true):
    """RMS error of the rotation [deg] and of the shift [mm] over the scan.

    For radial only the shift along each spoke counts: the rest does not change the spoke's data.
    """
    rotation = np.rad2deg(np.sqrt(np.mean((theta - theta_true) ** 2)))
    e = d - d_true
    if design.name == "radial":
        ends = np.array([design.k[shot][-1] - design.k[shot][0] for shot in design.shots])
        e = np.sum(e * ends / np.linalg.norm(ends, axis=1, keepdims=True), axis=1, keepdims=True)
    return float(rotation), float(1e3 * np.sqrt(np.mean(np.sum(e ** 2, axis=1))))


# ------------------------------------------------------------------ orbital navigator
def navigator_estimate(design, signal, search_deg=10.0):
    """Pose of every shot from its navigator, relative to the first TR (signal: every ADC sample)."""
    k = design.k[design.nav_shots[0]]
    phi = np.arctan2(k[:, 1], k[:, 0])
    order = np.argsort(phi)
    first = signal[design.nav_shots[0]][order]

    def reference(angle):
        """The first navigator, read at any angle."""
        return (np.interp(angle, phi[order], first.real, period=2 * np.pi)
                + 1j * np.interp(angle, phi[order], first.imag, period=2 * np.pi))

    trial = np.deg2rad(np.arange(-search_deg, search_deg + 1e-9, 0.1))
    theta, d = np.zeros(len(design.shots)), np.zeros((len(design.shots), 2))
    for p, idx in enumerate(design.nav_shots):
        s = signal[idx]
        cost = [np.sum((np.abs(s) - np.abs(reference(phi - t))) ** 2) for t in trial]
        theta[p] = _parabola(trial, np.array(cost))
        r = reference(phi - theta[p])
        w = np.sqrt(np.abs(s) * np.abs(r))
        d[p] = np.linalg.lstsq(-2 * np.pi * k * w[:, None], np.angle(s * np.conj(r)) * w, rcond=None)[0]
    return theta, d


def _parabola(x, y):
    """x at the minimum of y, refined with a parabola through the three points around the grid minimum."""
    i = int(np.argmin(y))
    if 0 < i < len(y) - 1:
        curvature = y[i - 1] - 2 * y[i] + y[i + 1]
        if curvature > 0:
            return float(x[i] + 0.5 * (y[i - 1] - y[i + 1]) / curvature * (x[1] - x[0]))
    return float(x[i])


# ------------------------------------------------------------------ self-navigation
class ReferenceKspace:
    """k-space of a reference image at any k (4x zero-padded FFT + linear interpolation)."""

    def __init__(self, img, cfg, pad=4):
        N = img.shape[0]
        c = pad * N // 2
        padded = np.zeros((pad * N, pad * N), complex)
        padded[c - N // 2:c + N // 2, c - N // 2:c + N // 2] = img
        self.F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(padded)))
        self.step, self.c = cfg.dk / pad, c

    def __call__(self, k):
        idx = (k / self.step + self.c).T
        return (ndimage.map_coordinates(self.F.real, idx, order=1, mode="constant")
                + 1j * ndimage.map_coordinates(self.F.imag, idx, order=1, mode="constant"))


def selfnav_estimate(shots_k, shots_s, reference, cfg, search_deg=8.0, k_phase=50.0):
    """Pose of every shot relative to the reference image, plus the phase equations (A, b) used to anchor it.

    k_phase: radius of the low-k disc used for the shift [1/m].
    """
    trial = np.deg2rad(np.arange(-search_deg, search_deg + 1e-9, 0.5))
    theta, d, equations = np.zeros(len(shots_k)), np.zeros((len(shots_k), 2)), []
    for p, (k, s) in enumerate(zip(shots_k, shots_s)):
        r = np.linalg.norm(k, axis=1)
        use = r <= 0.8 * cfg.kmax
        weight, a = (r / cfg.kmax)[use], np.abs(s[use])
        cost = []
        for t in trial:
            m = np.abs(reference(rotate_k(k[use], np.full(use.sum(), t))))
            scale = np.sum(weight * a * m) / max(np.sum(weight * m * m), 1e-30)
            cost.append(np.sum(weight * (a - scale * m) ** 2))
        theta[p] = _parabola(trial, np.array(cost))

        low = r <= k_phase
        ref = reference(rotate_k(k[low], np.full(low.sum(), theta[p])))
        w = np.sqrt(np.abs(s[low]) * np.abs(ref))
        A, b = -2 * np.pi * k[low] * w[:, None], np.angle(s[low] * np.conj(ref)) * w
        d[p] = np.linalg.lstsq(A, b, rcond=1e-3)[0]
        equations.append((A, b))
    return theta, d, equations


def anchor(theta_hat, d_hat, equations, n_first):
    """Re-express poses relative to the start of the scan (the first n_first shots are taken as unmoved).

    With F the (unknown) pose of the reference image: theta_p = theta_hat_p + theta_F and
    d_p = d_hat_p + R(theta_hat_p) d_F, where theta_F = -median(theta_hat of the first shots) and d_F is
    fitted to the phase equations of the first shots (d_hat = -R(theta_hat) d_F there).
    """
    theta_F = -np.median(theta_hat[:n_first])
    A = np.vstack([A @ rot(t) for t, (A, _) in zip(theta_hat, equations[:n_first])])
    b = np.concatenate([b for _, b in equations[:n_first]])
    d_F = np.linalg.lstsq(A, -b, rcond=1e-3)[0]
    return theta_hat + theta_F, d_hat + np.stack([rot(t) @ d_F for t in theta_hat])


def selfnav(design, signal, cfg, n_iter=3, n_first=1, median=1, order=None, median_shift=True,
            k_phase=50.0, keep_sharpest=False):
    """Pose of every shot from the imaging signal alone, refined over n_iter reference images.

    order         : acquisition order (order[j] = the shot acquired j-th; default: one after the other).
                    Medians and anchoring work in time order; the returned poses are per shot.
    n_first       : shots at the start of the scan taken as unmoved
    median        : length of the median filter over neighbouring shots in time (1 = off)
    median_shift  : filter the shift too (only sensible when neighbours in time point the same way)
    k_phase       : radius of the low-k disc used for the shift [1/m]
    keep_sharpest : return the iteration whose corrected image has the lowest entropy (else the last one)
    """
    order = np.arange(len(design.shots)) if order is None else np.asarray(order)
    positions = design.shots_in_img()
    shots_k = [design.k_img[positions[i]] for i in order]
    shots_s = [signal[positions[i]] for i in order]
    image = Gridded(design.k_img, cfg)(signal)
    pose, lowest = None, np.inf
    for _ in range(n_iter):
        theta, d, equations = selfnav_estimate(shots_k, shots_s, ReferenceKspace(image, cfg), cfg, k_phase=k_phase)
        if median > 1:
            theta = ndimage.median_filter(theta, median, mode="nearest")
            if median_shift:
                d = np.stack([ndimage.median_filter(d[:, a], median, mode="nearest") for a in (0, 1)], 1)
        theta, d = _to_shot_order(*anchor(theta, d, equations, n_first), order)
        k_corrected, s_corrected = correct(design, signal, theta, d)
        image = Gridded(k_corrected, cfg)(s_corrected)
        if keep_sharpest:
            h = entropy(image)
            if h >= lowest:
                continue
            lowest = h
        pose = theta, d
    return pose
