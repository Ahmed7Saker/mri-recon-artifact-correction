"""Experiment H: Iterative Conjugate-Gradient Reconstruction vs. Baseline DCF + Gridding.

Compares Pipe-Menon Gridding against Iterative CG (L2-regularized) on undersampled
Radial (64, 32 spokes) and Spiral (4, 2 interleaves).

Outputs in final_results/:
  exp_h_iterative.csv
  exp_h_iterative.png
"""
import argparse
import csv
import dataclasses
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mrisim.config import CFG
from mrisim import phantom, sequences, seq_io, bloch, recon, dcf
from mrisim.gridding import KBGridder
from experiments.ext import recon as xrecon, sequences as xseq
from experiments.ext.metrics import scaled, nrmse, ssim, psnr

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
CASES = [
    ("radial", 64, "Radial (64 spokes)"),
    ("radial", 32, "Radial (32 spokes)"),
    ("spiral", 4, "Spiral (4 interleaves)"),
    ("spiral", 2, "Spiral (2 interleaves)"),
]


def style_axes():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    })


def run_experiments(cfg, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    pd, t1, t2 = phantom.load_slice(cfg)
    pos, PD, T1, T2 = phantom.spin_arrays(cfg, pd, t1, t2)

    rows, images = [], {}
    for design, param, label in CASES:
        cfg_i = cfg
        if design == "radial":
            seq_file = sequences.radial_gre(cfg, n_spokes=param, fname="_tmp_exp_h_rad.seq")
        else:
            # few interleaves = long readouts: the TR is raised to fit, and the truth uses that TR
            seq_file, _, cfg_i = xseq.spiral_gre_fit_tr(cfg, param, fov_os=1.0, fname="_tmp_exp_h_spi.seq")
        k, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
        truth = phantom.ground_truth(cfg_i, pd, t1, t2, TE, "disk")
        sig = bloch.simulate(pos, PD, T1, T2, k, t_adc, t_exc, flips).numpy()
        g = KBGridder(k, cfg)

        t0 = time.time()
        img_dcf = g.recon(sig, dcf.pipe_menon(g))
        t_dcf = time.time() - t0

        t0 = time.time()
        img_cg = xrecon.cg_recon(g, sig, n_iter=15, lam=1e-2)
        t_cg = time.time() - t0

        tag = f"{design}_{param}"
        images[f"{tag}|truth"] = truth
        for method, im, dt in (("gridding_dcf", img_dcf, t_dcf), ("iterative_cg", img_cg, t_cg)):
            a = scaled(im, truth)
            images[f"{tag}|{method}"] = a
            rows.append(dict(
                case=label, design=design, param=param, method=method,
                nrmse_pct=round(nrmse(a, truth) * 100, 3),
                ssim=round(ssim(a, truth), 4),
                psnr_db=round(psnr(a, truth), 2),
                runtime_s=round(dt, 4),
            ))
        print(f"[Exp H][{label:22s}] DCF={rows[-2]['nrmse_pct']:.2f}% | CG={rows[-1]['nrmse_pct']:.2f}%")

    with open(os.path.join(out_dir, "exp_h_iterative.csv"), "w", newline="") as f:
        w_csv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(rows)
    np.savez(os.path.join(out_dir, "exp_h_images.npz"), **images)
    return rows, images


def plot_results(rows, images, out_dir):
    style_axes()
    fig, axes = plt.subplots(len(CASES), 5, figsize=(13, 2.7 * len(CASES)))
    for r_idx, (design, param, label) in enumerate(CASES):
        tag = f"{design}_{param}"
        truth = images[f"{tag}|truth"]
        vmax = float(np.percentile(truth, 99.5))
        dcf_im = images[f"{tag}|gridding_dcf"]
        cg_im = images[f"{tag}|iterative_cg"]
        cols = [
            ("Truth", truth, False),
            (f"Gridding+DCF ({nrmse(dcf_im, truth)*100:.1f}%)", dcf_im, False),
            ("DCF |Error|", np.abs(dcf_im - truth), True),
            (f"Iterative CG ({nrmse(cg_im, truth)*100:.1f}%)", cg_im, False),
            ("CG |Error|", np.abs(cg_im - truth), True),
        ]
        for c_idx, (title, im, is_err) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            ax.imshow(im.T, origin="lower", cmap="inferno" if is_err else "gray",
                      vmin=0, vmax=(0.25 * vmax if is_err else vmax))
            ax.set_title(title, fontsize=9)
            if c_idx == 0:
                ax.set_ylabel(label, fontsize=9.5)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Exp H: Undersampled Gridding+DCF vs. Iterative Conjugate-Gradient Reconstruction", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exp_h_iterative.png"), dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--out-dir", default="final_results")
    args = ap.parse_args()

    cfg = dataclasses.replace(CFG, sim_N=128) if args.quick else CFG
    if args.plot_only:
        with open(os.path.join(args.out_dir, "exp_h_iterative.csv")) as f:
            rows = list(csv.DictReader(f))
        images = dict(np.load(os.path.join(args.out_dir, "exp_h_images.npz")))
    else:
        rows, images = run_experiments(cfg, args.out_dir)
    plot_results(rows, images, args.out_dir)


if __name__ == "__main__":
    main()
