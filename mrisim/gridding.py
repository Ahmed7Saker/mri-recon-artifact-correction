"""Kaiser-Bessel gridding, written as a sparse matrix A (samples x grid points), run on the GPU.

  A^T  spreads samples onto the grid (gridding),   A  interpolates the grid back to the samples.
  Reconstruction = A^T (w * s)  ->  inverse FFT  ->  divide by the kernel's image (deapodize)  ->  crop.

The matrix is assembled once with NumPy (fast), then stored as two PyTorch sparse CSR matrices (A and A^T)
on the device; gridding, FFTs and the Pipe-Menon iterations all run there. Inputs and outputs stay NumPy
arrays, so callers do not need to know where the work happens.
"""
import warnings
import numpy as np
import torch
from scipy.special import i0

warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta.*")

from mrisim.device import get_device


def _csr(rows, cols, vals, shape, device):
    order = np.lexsort((cols, rows))
    rows, cols, vals = rows[order], cols[order], vals[order]
    crow = np.zeros(shape[0] + 1, dtype=np.int64)
    np.add.at(crow, rows + 1, 1)
    crow = np.cumsum(crow)
    return torch.sparse_csr_tensor(torch.as_tensor(crow), torch.as_tensor(cols.astype(np.int64)),
                                   torch.as_tensor(vals, dtype=torch.float32), size=shape, device=device)


class KBGridder:
    def __init__(self, k, cfg, oversamp=2.0, width=4, device=None):
        """k: (n_samples, 2) sample positions [1/m]."""
        self.device = device or get_device()
        self.N, self.G = cfg.N, int(round(oversamp * cfg.N))     # image size, oversampled grid size
        self.width = width
        self.beta = np.pi * np.sqrt((width / oversamp) ** 2 * (oversamp - 0.5) ** 2 - 0.8)  # Beatty 2005
        dk_grid = 1.0 / (oversamp * cfg.fov)                       # grid spacing in k-space
        self.n = len(k)
        rows, cols, vals = self._entries(np.asarray(k) / dk_grid + self.G / 2)
        self.A = _csr(rows, cols, vals, (self.n, self.G * self.G), self.device)
        self.AT = _csr(cols, rows, vals, (self.G * self.G, self.n), self.device)
        self.apod = self._apodization()

    # ---------------------------------------------------------------- building the matrix
    def _kernel(self, d):
        """Kaiser-Bessel kernel at distance d (grid units); zero outside |d| < width/2."""
        x = 1 - (2 * d / self.width) ** 2
        return np.where(x > 0, i0(self.beta * np.sqrt(np.clip(x, 0, None))), 0.0)

    def _entries(self, u):
        """Each sample touches the (width+1)^2 nearest grid points with separable kernel weights."""
        n, G, half = len(u), self.G, self.width / 2
        offs = np.arange(-int(np.ceil(half)), int(np.ceil(half)) + 1)
        ix = np.floor(u[:, 0])[:, None] + offs
        iy = np.floor(u[:, 1])[:, None] + offs
        wx = self._kernel(u[:, 0][:, None] - ix)
        wy = self._kernel(u[:, 1][:, None] - iy)
        rows = np.repeat(np.arange(n), len(offs) ** 2)
        cols = ((ix.astype(int) % G)[:, :, None] * G + (iy.astype(int) % G)[:, None, :]).ravel()
        vals = (wx[:, :, None] * wy[:, None, :]).ravel()
        keep = vals > 0
        return rows[keep], cols[keep], vals[keep]

    # ---------------------------------------------------------------- device helpers
    def _t(self, x):
        x = torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x, device=self.device)
        return x.to(torch.complex64) if x.is_complex() else x.to(torch.float32)

    @staticmethod
    def _mv(M, v):
        if v.is_complex():
            return torch.complex((M @ v.real[:, None])[:, 0], (M @ v.imag[:, None])[:, 0])
        return (M @ v[:, None])[:, 0]

    def _to_image(self, grid):
        g = grid.reshape(self.G, self.G)
        img = torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(g)))
        c, h = self.G // 2, self.N // 2
        return img[c - h:c + h, c - h:c + h]

    def _apodization(self):
        """Image of one sample at k = 0: the blur the kernel adds, divided out later."""
        r, c, v = self._entries(np.array([[self.G / 2, self.G / 2]]))
        g = np.zeros(self.G * self.G)
        np.add.at(g, c, v)
        return torch.abs(self._to_image(torch.as_tensor(g, device=self.device, dtype=torch.complex64)))

    # ---------------------------------------------------------------- public API (NumPy in, NumPy out)
    def grid(self, values):
        """Samples -> grid (A^T)."""
        return self._mv(self.AT, self._t(values)).cpu().numpy()

    def interp(self, grid_flat):
        """Grid -> samples (A)."""
        return self._mv(self.A, self._t(grid_flat)).cpu().numpy()

    def pipe_menon(self, n_iter=25):
        """Pipe-Menon density compensation on the device: repeat w <- w / (A A^T w)."""
        w = torch.ones(self.n, device=self.device)
        for _ in range(n_iter):
            w = w / self._mv(self.A, self._mv(self.AT, w))
        return w.cpu().numpy()

    def recon(self, signal, dcf):
        """Density-compensated gridding reconstruction, N x N complex image."""
        v = self._t(signal) * self._t(dcf)
        return (self._to_image(self._mv(self.AT, v.to(torch.complex64))) / self.apod).cpu().numpy()

    def forward(self, img):
        """Image -> k-space samples (the adjoint pair of recon's gridding): pre-apodize, zero-pad, FFT, A."""
        g = torch.zeros((self.G, self.G), dtype=torch.complex64, device=self.device)
        c, h = self.G // 2, self.N // 2
        g[c - h:c + h, c - h:c + h] = self._t(img).to(torch.complex64) / self.apod
        grid = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(g)))
        return self._mv(self.A, grid.reshape(-1)).cpu().numpy()
