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


def b0_corrected_recon(k, signal, dcf_weights, t_since, df_img, cfg, n_bins=13, gridder=None):
    """Frequency-segmented (multi-frequency) B0 off-resonance correction.

    Reconstructs the signal demodulated at `n_bins` frequencies spanning `df_img`,
    then linearly interpolates each pixel at its local off-resonance `df_img[x, y]`.
    """
    from mrisim.gridding import KBGridder

    f_min, f_max = float(np.min(df_img)), float(np.max(df_img))
    if f_max - f_min < 1e-3:
        if k is None:
            return cartesian_ifft(signal, cfg)[0]
        g = gridder or KBGridder(k, cfg)
        return g.recon(signal, dcf_weights)

    freqs = np.linspace(f_min, f_max, n_bins)
    g = None if k is None else (gridder or KBGridder(k, cfg))
    stack = np.empty((n_bins, cfg.N, cfg.N), dtype=np.complex128)
    s_arr = np.asarray(signal)
    t_arr = np.asarray(t_since)
    for idx, f in enumerate(freqs):
        demod = s_arr * np.exp(2j * np.pi * f * t_arr)
        stack[idx] = cartesian_ifft(demod, cfg)[0] if k is None else g.recon(demod, dcf_weights)

    # Linear interpolation along frequency axis per pixel
    pos = np.clip((df_img - f_min) / (f_max - f_min) * (n_bins - 1), 0.0, n_bins - 1 - 1e-9)
    lo = np.floor(pos).astype(int)
    frac = pos - lo
    ii, jj = np.meshgrid(np.arange(cfg.N), np.arange(cfg.N), indexing="ij")
    return (1.0 - frac) * stack[lo, ii, jj] + frac * stack[lo + 1, ii, jj]


def cg_recon(gridder, signal, n_iter=15, lam=1e-2):
    """Conjugate-gradient iterative reconstruction solving (A^H A + lam I) x = A^H s."""
    ones = np.ones(gridder.n, dtype=np.float32)
    b = gridder.recon(signal, ones).astype(np.complex128)
    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rs_old = float(np.real(np.vdot(r, r)))
    if rs_old == 0:
        return x
    for _ in range(n_iter):
        Ap = gridder.recon(gridder.forward(p), ones).astype(np.complex128) + lam * p
        denom = float(np.real(np.vdot(p, Ap)))
        if denom <= 1e-18:
            break
        alpha = rs_old / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = float(np.real(np.vdot(r, r)))
        if np.sqrt(rs_new) < 1e-6 * np.sqrt(rs_old + 1e-18):
            break
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new
    return x
