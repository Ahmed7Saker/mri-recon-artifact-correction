"""Kaiser-Bessel gridding, written as a sparse matrix A (samples x grid points).

  A^T  spreads samples onto the grid (gridding),   A  interpolates the grid back to the samples.
  Reconstruction = A^T (w * s)  ->  inverse FFT  ->  divide by the kernel's image (deapodize)  ->  crop.
"""
import numpy as np
import scipy.sparse as sp
from scipy.special import i0


class KBGridder:
    def __init__(self, k, cfg, oversamp=2.0, width=4):
        """k: (n_samples, 2) sample positions [1/m]."""
        self.N, self.G = cfg.N, int(round(oversamp * cfg.N))     # image size, oversampled grid size
        self.width = width
        self.beta = np.pi * np.sqrt((width / oversamp) ** 2 * (oversamp - 0.5) ** 2 - 0.8)  # Beatty 2005
        dk_grid = 1.0 / (oversamp * cfg.fov)                       # grid spacing in k-space
        self.A = self._matrix(np.asarray(k) / dk_grid + self.G / 2)
        self.apod = self._apodization()

    def _kernel(self, d):
        """Kaiser-Bessel kernel at distance d (grid units); zero outside |d| < width/2."""
        x = 1 - (2 * d / self.width) ** 2
        return np.where(x > 0, i0(self.beta * np.sqrt(np.clip(x, 0, None))), 0.0)

    def _matrix(self, u):
        """Sparse matrix: each sample touches the (width+1)^2 nearest grid points with separable weights."""
        n, G, half = len(u), self.G, self.width / 2
        offs = np.arange(-int(np.ceil(half)), int(np.ceil(half)) + 1)       # candidate neighbours
        ix = np.floor(u[:, 0])[:, None] + offs                              # (n, m)
        iy = np.floor(u[:, 1])[:, None] + offs
        wx = self._kernel(u[:, 0][:, None] - ix)
        wy = self._kernel(u[:, 1][:, None] - iy)
        rows = np.repeat(np.arange(n), len(offs) ** 2)
        cols = ((ix.astype(int) % G)[:, :, None] * G + (iy.astype(int) % G)[:, None, :]).ravel()
        vals = (wx[:, :, None] * wy[:, None, :]).ravel()
        keep = vals > 0
        return sp.csr_matrix((vals[keep], (rows[keep], cols[keep])), shape=(n, G * G))

    def _apodization(self):
        """Image of one sample at k = 0: the blur the kernel adds, divided out later."""
        g = self._matrix(np.array([[self.G / 2, self.G / 2]])).T @ np.ones(1)
        return np.abs(self._to_image(g))

    def _to_image(self, grid_flat):
        g = grid_flat.reshape(self.G, self.G)
        img = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(g)))
        c, h = self.G // 2, self.N // 2
        return img[c - h:c + h, c - h:c + h]                                # central N x N = the FOV

    def grid(self, values):
        """Samples -> grid (A^T)."""
        return self.A.T @ values

    def interp(self, grid_flat):
        """Grid -> samples (A)."""
        return self.A @ grid_flat

    def recon(self, signal, dcf):
        """Density-compensated gridding reconstruction, N x N complex image."""
        return self._to_image(self.grid(np.asarray(signal) * dcf)) / self.apod
