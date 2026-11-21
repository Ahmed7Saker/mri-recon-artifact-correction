"""Image quality numbers shared by the steps and final results.

PSNR (proposal section 4) is computed against the same ground truth as the NRMSE:
    PSNR = 20 log10( max(truth) / RMSE ),   RMSE = ||img - truth|| / sqrt(n_pixels)
Because NRMSE = ||img - truth|| / ||truth||, the PSNR follows exactly from a saved NRMSE and the truth:
    PSNR = 20 log10( max(truth) * sqrt(n) / (NRMSE * ||truth||) )
so the final results can add PSNR to tables from earlier runs without simulating again.
"""
import numpy as np


def psnr_db(img, truth):
    """PSNR [dB] of a (scaled) magnitude image against the ground truth."""
    rmse = np.sqrt(np.mean((np.abs(img) - truth) ** 2))
    return float(20 * np.log10(truth.max() / rmse))


def psnr_from_nrmse(nrmse_pct, truth):
    """PSNR [dB] from an NRMSE in percent (||img - truth|| / ||truth||) and the same truth."""
    nrmse = float(nrmse_pct) / 100
    if nrmse <= 0:
        return float("inf")
    return float(20 * np.log10(truth.max() * np.sqrt(truth.size) / (nrmse * np.linalg.norm(truth))))


def reference_truths(cfg, cache="reference_truths.npz"):
    """Ground truths of the three standard designs, as used by steps 4-6 (built once, then cached).

    Keys: "<design>|square" and "<design>|disk" for cartesian, radial, spiral, each with its own TE.
    """
    import os
    if os.path.exists(cache):
        return dict(np.load(cache))
    from mrisim import phantom, sequences, seq_io
    pd, t1, t2 = phantom.load_slice(cfg)
    files = {"cartesian": sequences.cartesian_gre(cfg, "_ref_cartesian.seq"),
             "radial": sequences.radial_gre(cfg, 201, "_ref_radial.seq"),
             "spiral": sequences.spiral_gre(cfg, 20, 1.25, "_ref_spiral.seq")[0]}
    out = {}
    for name, f in files.items():
        TE = seq_io.read_for_simulation(f)[4]
        for shape in ("square", "disk"):
            out[f"{name}|{shape}"] = phantom.ground_truth(cfg, pd, t1, t2, TE, shape)
    np.savez(cache, **out)
    return out
