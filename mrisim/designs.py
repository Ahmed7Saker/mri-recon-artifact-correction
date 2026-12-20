"""The three designs (Cartesian, radial, spiral) in one place: build, simulate, add noise, reconstruct.

A Design holds everything read back from its .seq file plus the bookkeeping the later steps need:
    k, t_adc        k-space position and time of every ADC sample (imaging and navigator samples)
    img             indices of the imaging samples (all samples, except the Cartesian navigator ones)
    nav             indices of the navigator samples (designs built with navigator=True, else None)
    shots           one index array per excitation: the imaging samples of that line / spoke / interleave
    t_since         time of every sample since its excitation [s]
    dwell           time between imaging samples [s] (sets the noise per sample)

Reconstruction (the "old way", no iterative methods):
    Cartesian, planned trajectory  : reshape + inverse FFT
    everything else                : Pipe-Menon density compensation + Kaiser-Bessel gridding + FFT
    smoothing (optional)           : a window on |k| applied to the data before the FFT / gridding, the same
                                     window for all three designs:
                                       "none"     no window
                                       "mild"     flat to 0.7 kmax, then a cosine taper to 0 at kmax (Tukey 0.3)
                                       "hamming"  the classic Hamming window over all of k-space (strong)
"""
import os
import zlib
from dataclasses import dataclass, field

import numpy as np

from mrisim import sequences, seq_io, mrzero, recon, dcf, phantom
from mrisim.gridding import KBGridder

NAMES = ("cartesian", "radial", "spiral")


@dataclass
class Design:
    name: str
    seq_file: str
    k: np.ndarray
    t_adc: np.ndarray
    t_exc: np.ndarray
    flips: np.ndarray
    TE: float
    img: np.ndarray
    nav: np.ndarray
    shots: list
    t_since: np.ndarray
    dwell: float
    info: dict = field(default_factory=dict)

    @property
    def k_img(self):
        return self.k[self.img]


def build(name, cfg, out_dir="outputs/seq", tag="", te_extra=0.0, navigator=False):
    """Write the design's .seq file and read it back."""
    os.makedirs(out_dir, exist_ok=True)
    f = os.path.join(out_dir, f"{name}{tag}.seq")
    info = {}
    if name == "cartesian":
        sequences.cartesian_gre(cfg, f, te_extra=te_extra, navigator=navigator)
    elif name == "radial":
        sequences.radial_gre(cfg, cfg.n_spokes, f, navigator=navigator)
    elif name == "spiral":
        info = sequences.spiral_gre(cfg, cfg.n_interleaves, cfg.spiral_fov_os, f, navigator=navigator)[1]
    else:
        raise ValueError(name)
    k, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(f)
    pulse = np.searchsorted(t_exc, t_adc, side="right") - 1          # the excitation each sample follows
    t_since = t_adc - t_exc[pulse]
    groups = np.split(np.arange(len(t_adc)), np.nonzero(np.diff(pulse))[0] + 1)
    nav = None
    if navigator:                                                     # imaging samples first in every TR
        n_img = info["n_adc"] if name == "spiral" else cfg.N * cfg.readout_os
        shots = [g[:n_img] for g in groups]
        info["nav_shots"] = [g[n_img:] for g in groups]
        nav = np.concatenate(info["nav_shots"])
        img = np.concatenate(shots)
        i0 = img[np.argmin(np.linalg.norm(k[img], axis=1))]            # TE = imaging echo, not the navigator
        TE = t_since[i0]
    else:
        shots, img = groups, np.arange(len(t_adc))
    dwell = float(np.median(np.diff(t_adc[shots[0]])))
    return Design(name, f, k, t_adc, t_exc, flips, float(TE), img, nav, shots, t_since, dwell, info)


# ------------------------------------------------------------------ phantom, truths, simulation, noise
class Phantom:
    """BrainWeb slice, its spins, and the two ground truths of any design."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.pd, self.t1, self.t2 = phantom.load_slice(cfg)
        self.pos, self.PD, self.T1, self.T2 = phantom.spin_arrays(cfg, self.pd, self.t1, self.t2)
        self.keep = self.pd > 0
        self._contrast = {}

    def contrast(self, TE, device=None):
        """Ideal MRzero image at the first imaging excitation, before k-space filtering."""
        if TE not in self._contrast:
            fine = np.zeros_like(self.pd)
            fine[self.keep] = mrzero.voxel_magnitudes(self.cfg, self.PD, self.T1, self.T2, TE, device=device)[0]
            self._contrast[TE] = fine
        return self._contrast[TE]

    def truths(self, design):
        """own    : what this design can ideally give (square k-space for Cartesian, disk for radial/spiral)
           common : full square k-space support for all three designs
           Both use the design's own TE (the contrast at TE is physics, not a reconstruction error)."""
        args = (self.cfg, self.contrast(design.TE))
        square = phantom.ground_truth(*args, "square")
        own = square if design.name == "cartesian" else phantom.ground_truth(*args, "disk")
        return {"own": own, "common": square}

    def simulate(self, design, k=None, df=None):
        """Noise-free signal of every ADC sample (complex NumPy). k: trajectory to simulate (default planned)."""
        k = design.k if k is None else k
        return mrzero.simulate(self.pos, self.PD, self.T1, self.T2, k, design.t_adc, design.t_exc,
                              design.flips, df=df).numpy()

    def noise_sigma(self, design):
        """Noise standard deviation per complex sample for this design.

        A spin contributes its post-dummy magnetisation m to the signal. The Cartesian inverse FFT
        (1/M normalisation, M = N * N * readout_os samples) turns the (sim_N/N)^2 spins of a pixel into a
        pixel value of (sim_N/N)^2 * m and complex sample noise sigma into image noise sigma / sqrt(M).
        sigma is set so that (mean brain signal) / (image noise) = cfg.snr for Cartesian; other designs use
        the same receiver, so sigma scales with 1/sqrt(dwell).
        """
        cfg = self.cfg
        level = self.contrast(0.0)[self.keep].mean()
        M = cfg.N * cfg.N * cfg.readout_os
        sigma_cart = level * (cfg.sim_N / cfg.N) ** 2 * np.sqrt(M) / cfg.snr
        dwell_cart = cfg.dwell / cfg.readout_os
        return float(sigma_cart * np.sqrt(dwell_cart / design.dwell))


def add_noise(signal, sigma, seed):
    """Complex Gaussian noise with standard deviation sigma (sigma / sqrt 2 on each of real and imaginary)."""
    rng = np.random.default_rng(seed)
    n = (rng.standard_normal(signal.shape) + 1j * rng.standard_normal(signal.shape)) * sigma / np.sqrt(2)
    return signal + n


def seed_for(cfg, *parts):
    """A fixed seed per purpose, so every run gets the same noise and noisy cases are paired."""
    return (cfg.seed + zlib.crc32("|".join(map(str, parts)).encode())) % (2 ** 31)


# ------------------------------------------------------------------ reconstruction
SMOOTHING = ("none", "mild", "hamming")


def window(k, cfg, kind):
    """Smoothing window on |k| / kmax (see the module docstring)."""
    r = np.clip(np.linalg.norm(k, axis=1) / cfg.kmax, 0, 1)
    if kind == "none":
        return np.ones_like(r)
    if kind == "hamming":
        return 0.54 + 0.46 * np.cos(np.pi * r)
    if kind == "mild":
        x = np.clip((r - 0.7) / 0.3, 0, 1)
        return 0.5 * (1 + np.cos(np.pi * x))
    raise ValueError(kind)


class Gridded:
    """Pipe-Menon + Kaiser-Bessel gridding for one trajectory (the matrix and weights are built once)."""

    def __init__(self, k, cfg, weights="pipe-menon", n_spokes=None, n_interleaves=None):
        self.k, self.cfg = np.asarray(k), cfg
        self.g = KBGridder(self.k, cfg)
        if weights == "pipe-menon":
            self.w = dcf.pipe_menon(self.g)
        elif weights == "ramp":
            self.w = dcf.ramp_radial(self.k, n_spokes, cfg.dk / cfg.readout_os)
        elif weights == "voronoi":
            self.w = dcf.voronoi(self.k, cfg.dk / cfg.readout_os)
        elif weights == "analytic":
            self.w = dcf.spiral_analytic(self.k, n_interleaves)
        else:
            self.w = np.asarray(weights)

    def __call__(self, signal, smooth="none"):
        s = np.asarray(signal) * window(self.k, self.cfg, smooth)
        return self.g.recon(s, self.w)


class CartesianFFT:
    """Inverse FFT of the planned Cartesian grid."""

    def __init__(self, design, cfg):
        self.cfg, self.k = cfg, design.k_img

    def __call__(self, signal, smooth="none"):
        s = np.asarray(signal) * window(self.k, self.cfg, smooth)
        return recon.cartesian_ifft(s, self.cfg)[0]


def planned_recon(design, cfg):
    """The standard reconstruction of a design with its planned trajectory: f(imaging signal, smooth)."""
    if design.name == "cartesian":
        return CartesianFFT(design, cfg)
    return Gridded(design.k_img, cfg)
