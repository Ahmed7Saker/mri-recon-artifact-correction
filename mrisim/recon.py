"""Reconstruction. Step 1: Cartesian = reshape the samples into a grid and inverse FFT."""
import numpy as np
import torch

from mrisim.device import get_device


def cartesian_ifft(signal, cfg):
    """signal: (N * N * readout_os,) in acquisition order (phase-encode line by line)."""
    N, os_ = cfg.N, cfg.readout_os
    kspace = np.asarray(signal).reshape(N, N * os_)       # rows = ky lines, columns = kx samples
    kspace = kspace.T                                     # axis 0 = kx, axis 1 = ky  (matches x, y)
    img = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(kspace)))
    # readout oversampling doubled the FOV along x: keep the central N pixels
    start = (N * os_ - N) // 2
    return img[start:start + N, :], kspace


def cartesian_undersampled_ifft(signal, cfg, line_indices):
    """Zero-filled 2D IFFT for an undersampled Cartesian acquisition with `line_indices`."""
    N, os_ = cfg.N, cfg.readout_os
    kspace_rows = np.zeros((N, N * os_), dtype=np.complex128)
    kspace_rows[np.asarray(line_indices, dtype=int)] = np.asarray(signal).reshape(len(line_indices), N * os_)
    kspace = kspace_rows.T
    img = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(kspace)))
    start = (N * os_ - N) // 2
    return img[start:start + N, :], kspace


@torch.inference_mode()
def direct_adjoint(k, signal, dcf_weights, cfg, device=None, batch=2048):
    """Exact ungridded adjoint reconstruction: I(x) = sum_j w_j s_j exp(+i 2 pi k_j . x)."""
    device = device or get_device()
    N, fov = cfg.N, cfg.fov
    xs = (np.arange(N) - N // 2) * fov / N
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    pos = np.stack([X.ravel(), Y.ravel()], axis=1)        # (N^2, 2)

    pos_t = torch.as_tensor(pos, dtype=torch.float32, device=device)
    k_t = torch.as_tensor(np.asarray(k), dtype=torch.float32, device=device)
    ws = torch.as_tensor(np.asarray(signal) * np.asarray(dcf_weights),
                         dtype=torch.complex64, device=device)

    two_pi_pos = 2 * np.pi * pos_t.T                      # (2, N^2)
    out = torch.zeros(N * N, dtype=torch.complex64, device=device)
    for a in range(0, len(k), batch):
        b = min(a + batch, len(k))
        phase = k_t[a:b] @ two_pi_pos                     # (batch, N^2)
        ker = torch.complex(torch.cos(phase), torch.sin(phase))
        out += ws[a:b] @ ker
    return out.reshape(N, N).cpu().numpy()
