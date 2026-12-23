"""Kaiser-Bessel gridding, written as a sparse matrix A (samples x grid points) that runs on the GPU.

    A^T spreads samples onto the grid (gridding),  A interpolates the grid back to the samples.
    Reconstruction = A^T (w * s)  ->  inverse FFT  ->  divide by the kernel's image (deapodize)  ->  crop.

The matrix is assembled once with NumPy and SciPy, then stored as two PyTorch sparse CSR matrices (A and A^T)
on the device; gridding, FFTs and the Pipe-Menon iterations all run there. Inputs and outputs stay NumPy arrays, so
callers do not need to know where the work happens.
"""
import warnings

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.special import i0

from mrisim.device import get_device


def _to_torch(matrix, device):
    """SciPy CSR matrix -> PyTorch sparse CSR tensor on the device."""
    indptr, indices = (torch.from_numpy(a.astype(np.int64)) for a in (matrix.indptr, matrix.indices))
    values = torch.from_numpy(matrix.data.astype(np.float32))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta.*")
        return torch.sparse_csr_tensor(indptr, indices, values, size=matrix.shape, device=device)


class KBGridder:
    """Gridding for one trajectory k (n_samples, 2) [1/m]."""

    def __init__(self, k, cfg, oversamp=2.0, width=4, device=None):
        self.device = device or get_device()
        self.n = len(k)
        self.N, self.G = cfg.N, int(round(oversamp * cfg.N))       # image size, oversampled grid size
        self.width = width                                         # kernel width [grid points]
        self.beta = np.pi * np.sqrt((width / oversamp) ** 2 * (oversamp - 0.5) ** 2 - 0.8)  # Beatty 2005
        dk_grid = 1.0 / (oversamp * cfg.fov)                       # grid spacing in k-space
        rows, cols, vals = self._entries(np.asarray(k) / dk_grid + self.G / 2)
        A = csr_matrix((vals, (rows, cols)), shape=(self.n, self.G * self.G))
        A.sort_indices()
        self.A, self.AT = _to_torch(A, self.device), _to_torch(A.T.tocsr(), self.device)
        self.apod = self._apodization()

    # ---------------------------------------------------------------- building the matrix
    def _kernel(self, d):
        """Kaiser-Bessel kernel at distance d (grid units); zero outside |d| < width / 2."""
        x = 1 - (2 * d / self.width) ** 2
        return np.where(x > 0, i0(self.beta * np.sqrt(np.clip(x, 0, None))), 0.0)

    def _entries(self, u):
        """Non-zero entries of A: each sample touches the width x width grid points around it (separable kernel)."""
        n, G, half = len(u), self.G, int(np.ceil(self.width / 2))
        offsets = np.arange(1 - half, half + 1)
        ix = np.floor(u[:, 0])[:, None] + offsets
        iy = np.floor(u[:, 1])[:, None] + offsets
        wx = self._kernel(u[:, 0][:, None] - ix)
        wy = self._kernel(u[:, 1][:, None] - iy)
        rows = np.repeat(np.arange(n), len(offsets) ** 2)
        cols = ((ix.astype(int) % G)[:, :, None] * G + (iy.astype(int) % G)[:, None, :]).ravel()
        vals = (wx[:, :, None] * wy[:, None, :]).ravel()
        keep = vals > 0
        return rows[keep], cols[keep], vals[keep]

    def _apodization(self):
        """Image of one sample at k = 0: the shading the kernel adds, divided out by recon()."""
        _, cols, vals = self._entries(np.array([[self.G / 2, self.G / 2]]))
        grid = np.zeros(self.G * self.G)
        np.add.at(grid, cols, vals)
        return torch.abs(self._to_image(torch.as_tensor(grid, device=self.device, dtype=torch.complex64)))

    # ---------------------------------------------------------------- on the device
    def _to_device(self, x):
        x = torch.as_tensor(np.asarray(x), device=self.device)
        return x.to(torch.complex64) if x.is_complex() else x.to(torch.float32)

    @staticmethod
    def _matvec(M, v):
        if v.is_complex():
            return torch.complex((M @ v.real[:, None])[:, 0], (M @ v.imag[:, None])[:, 0])
        return (M @ v[:, None])[:, 0]

    def _to_image(self, grid):
        """Inverse FFT of the oversampled grid, cropped to the central N x N."""
        g = grid.reshape(self.G, self.G)
        img = torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(g)))
        c, h = self.G // 2, self.N // 2
        return img[c - h:c + h, c - h:c + h]

    # ---------------------------------------------------------------- NumPy in, NumPy out
    def pipe_menon(self, n_iter=25):
        """Pipe-Menon density compensation (1999): repeat w <- w / (A A^T w) until the gridded density is flat.

        A A^T w is "grid the weights, then read them back": it measures how crowded each sample's
        neighbourhood is. Dividing by it shrinks the weights where samples crowd (the centre) and keeps them
        where samples are sparse (the edge).
        """
        w = torch.ones(self.n, device=self.device)
        for _ in range(n_iter):
            w = w / self._matvec(self.A, self._matvec(self.AT, w))
        return w.cpu().numpy()

    def recon(self, signal, dcf):
        """Density-compensated gridding reconstruction: complex N x N image."""
        v = self._to_device(signal) * self._to_device(dcf)
        return (self._to_image(self._matvec(self.AT, v.to(torch.complex64))) / self.apod).cpu().numpy()
