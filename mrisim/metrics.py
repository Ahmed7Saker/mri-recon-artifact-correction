"""Error numbers against the ground truth.

Every image is compared with BOTH truths of its design (see designs.Phantom.truths):
    own     square k-space truth for Cartesian, disk k-space truth for radial and spiral
    common  square k-space truth for all three
The simulator's absolute scale is arbitrary, so the magnitude image is first scaled (least squares) to
the truth it is compared with.
    NRMSE = ||img - truth|| / ||truth||            (in %, lower is better)
    SSIM  = structural similarity                    (1 is perfect)
    PSNR  = 20 log10(max(truth) / RMSE)              (in dB, higher is better)
"""
import numpy as np
from skimage.metrics import structural_similarity


def scaled(img, ref):
    a = np.abs(img)
    return a * np.sum(a * ref) / np.sum(a * a)


def nrmse(img, ref):
    return float(np.linalg.norm(img - ref) / np.linalg.norm(ref))


def psnr(img, ref):
    rmse = np.sqrt(np.mean((img - ref) ** 2))
    return float(20 * np.log10(ref.max() / rmse))


def score(img, truths):
    """{nrmse_own_pct, ssim_own, psnr_own_db, nrmse_common_pct, ...} for one complex/magnitude image."""
    out = {}
    for key, ref in truths.items():
        a = scaled(img, ref)
        out[f"nrmse_{key}_pct"] = round(nrmse(a, ref) * 100, 3)
        out[f"ssim_{key}"] = round(float(structural_similarity(ref, a, data_range=ref.max())), 4)
        out[f"psnr_{key}_db"] = round(psnr(a, ref), 2)
    return out


def head_mask(truth, frac=0.1):
    return truth > frac * truth.max()


def image_snr(clean_img, noise_img, truth):
    """Mean |clean image| inside the head / standard deviation of the (complex) reconstructed noise there."""
    m = head_mask(truth)
    return float(np.abs(clean_img)[m].mean() / np.std(noise_img[m]))
