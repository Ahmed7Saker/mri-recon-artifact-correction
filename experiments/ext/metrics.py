"""Shared image quality metrics for MRI reconstruction experiments."""
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def scaled(img, ref):
    """Least-squares magnitude scaling of `img` to match `ref`."""
    img = np.abs(img)
    denom = np.sum(img * img)
    if denom == 0:
        return img
    return img * np.sum(img * ref) / denom


def nrmse(img, ref):
    """Normalized root-mean-square error."""
    denom = np.linalg.norm(ref)
    if denom == 0:
        return 0.0
    return float(np.linalg.norm(img - ref) / denom)


def ssim(img, ref):
    """Structural similarity index against `ref`."""
    dr = float(np.max(ref))
    if dr == 0:
        return 1.0
    return float(structural_similarity(ref, img, data_range=dr))


def psnr(img, ref):
    """Peak signal-to-noise ratio [dB] against `ref`."""
    dr = float(np.max(ref))
    if dr == 0:
        return float("inf")
    mse = np.mean((img - ref) ** 2)
    if mse == 0:
        return float("inf")
    return float(peak_signal_noise_ratio(ref, img, data_range=dr))


def background_energy(img, ref, thresh=0.05):
    """Fraction of reconstructed image energy lying outside the object mask."""
    mask = ref <= thresh * np.max(ref)
    total = float(np.sum(np.abs(img) ** 2))
    if total == 0:
        return 0.0
    return float(np.sum(np.abs(img[mask]) ** 2) / total)
