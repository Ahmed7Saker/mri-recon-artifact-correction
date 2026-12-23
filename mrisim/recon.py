"""Image reconstruction, without iterative image reconstruction or learning.

    Cartesian with its planned trajectory : reshape + inverse FFT
    everything else                       : density compensation + Kaiser-Bessel gridding + inverse FFT

A reconstruction is an object called as rec(signal, smooth) -> complex N x N image. `smooth` applies a window
on |k| to the data first, the same one for all three designs:
    "none"     no window
    "mild"     flat to 0.7 kmax, then a cosine taper to 0 at kmax (Tukey 0.3)
    "hamming"  the classic Hamming window over all of k-space (strong)
"""
import numpy as np

from mrisim import dcf
from mrisim.gridding import KBGridder

SMOOTHING = ("none", "mild", "hamming")


def window(k, cfg, kind):
    """Smoothing window at every sample, a function of |k| / kmax."""
    r = np.clip(np.linalg.norm(k, axis=1) / cfg.kmax, 0, 1)
    if kind == "none":
        return np.ones_like(r)
    if kind == "mild":
        return 0.5 * (1 + np.cos(np.pi * np.clip((r - 0.7) / 0.3, 0, 1)))
    if kind == "hamming":
        return 0.54 + 0.46 * np.cos(np.pi * r)
    raise ValueError(f"unknown smoothing {kind!r}, expected one of {SMOOTHING}")


def cartesian_ifft(signal, cfg):
    """Image of N * N * readout_os samples in acquisition order (phase-encode line by line)."""
    N, n_read = cfg.N, cfg.N * cfg.readout_os
    kspace = np.asarray(signal).reshape(N, n_read).T        # axis 0 = kx, axis 1 = ky (matches x, y)
    img = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(kspace)))
    start = (n_read - N) // 2                               # readout oversampling widened the FOV along x:
    return img[start:start + N, :]                          # keep the central N pixels


class CartesianFFT:
    """Inverse FFT of the planned Cartesian grid."""

    def __init__(self, k, cfg):
        self.k, self.cfg = k, cfg

    def __call__(self, signal, smooth="none"):
        return cartesian_ifft(np.asarray(signal) * window(self.k, self.cfg, smooth), self.cfg)


class Gridded:
    """Gridding for one trajectory. The matrix and the density-compensation weights are computed once.

    weights: "pipe-menon" (any trajectory), "voronoi" (any), "ramp" (radial) or "analytic" (spiral).
    """

    def __init__(self, k, cfg, weights="pipe-menon"):
        self.k, self.cfg = np.asarray(k), cfg
        self.gridder = KBGridder(self.k, cfg)
        step = cfg.dk / cfg.readout_os                      # sample spacing along a spoke
        if weights == "pipe-menon":
            self.weights = self.gridder.pipe_menon()
        elif weights == "voronoi":
            self.weights = dcf.voronoi(self.k, step)
        elif weights == "ramp":
            self.weights = dcf.ramp_radial(self.k, cfg.n_spokes, step)
        elif weights == "analytic":
            self.weights = dcf.spiral_analytic(self.k, cfg.n_interleaves)
        else:
            raise ValueError(f"unknown density compensation {weights!r}")

    def __call__(self, signal, smooth="none"):
        return self.gridder.recon(np.asarray(signal) * window(self.k, self.cfg, smooth), self.weights)


def planned_recon(design, cfg):
    """The standard reconstruction of a design with its planned trajectory."""
    if design.name == "cartesian":
        return CartesianFFT(design.k_img, cfg)
    return Gridded(design.k_img, cfg)
