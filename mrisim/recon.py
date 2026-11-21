"""Reconstruction. Step 1: Cartesian = reshape the samples into a grid and inverse FFT."""
import numpy as np


def cartesian_ifft(signal, cfg):
    """signal: (N * N * readout_os,) in acquisition order (phase-encode line by line)."""
    N, os_ = cfg.N, cfg.readout_os
    kspace = np.asarray(signal).reshape(N, N * os_)       # rows = ky lines, columns = kx samples
    kspace = kspace.T                                     # axis 0 = kx, axis 1 = ky  (matches x, y)
    img = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(kspace)))
    # readout oversampling doubled the FOV along x: keep the central N pixels
    start = (N * os_ - N) // 2
    return img[start:start + N, :], kspace
