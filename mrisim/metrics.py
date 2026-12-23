"""Image quality numbers.

Every image is compared with both ground truths of its design (see phantom.Phantom.truths):
    own     what the design can ideally give (square k-space for Cartesian, disk for radial and spiral)
    common  full square k-space for all three
The simulator's absolute scale is arbitrary, so the magnitude image is first scaled (least squares) to the
truth it is compared with.
    NRMSE = ||img - truth|| / ||truth||        (in %, lower is better)
    SSIM  = structural similarity              (1 is perfect)
    PSNR  = 20 log10(max(truth) / RMSE)        (in dB, higher is better)
"""
import numpy as np
from skimage.metrics import structural_similarity


def scaled(img, ref):
    """|img| times the factor that fits it best to ref (least squares)."""
    a = np.abs(img)
    return a * np.sum(a * ref) / np.sum(a * a)


def nrmse(img, ref):
    return float(np.linalg.norm(img - ref) / np.linalg.norm(ref))


def psnr(img, ref):
    rmse = np.sqrt(np.mean((img - ref) ** 2))
    return float(20 * np.log10(ref.max() / rmse))


def score(img, truths):
    """{nrmse_own_pct, ssim_own, psnr_own_db, nrmse_common_pct, ...} of one complex or magnitude image."""
    out = {}
    for key, ref in truths.items():
        a = scaled(img, ref)
        out[f"nrmse_{key}_pct"] = round(nrmse(a, ref) * 100, 3)
        out[f"ssim_{key}"] = round(float(structural_similarity(ref, a, data_range=ref.max())), 4)
        out[f"psnr_{key}_db"] = round(psnr(a, ref), 2)
    return out


def image_snr(clean_img, noise_img, truth):
    """Mean |clean image| inside the head / standard deviation of the (complex) reconstructed noise there."""
    head = truth > 0.1 * truth.max()
    return float(np.abs(clean_img)[head].mean() / np.std(noise_img[head]))


def entropy(img):
    """Image entropy, a sharpness measure that needs no ground truth: lower = sharper.

    Blur and ghosts spread the intensity over more pixels, which raises it.
    """
    b = np.abs(img).ravel()
    b = b / np.sqrt(np.sum(b ** 2))
    b = b[b > 0]
    return float(-np.sum(b * np.log(b)))
