"""Experiment C: DCF & Reconstruction Comparison (Radial & Spiral).

Tests:
  - DCF methods: Ramp (analytic radial/spiral) vs. Voronoi vs. Pipe-Menon
  - Reconstruction: Gridding + FFT (KBGridder) vs. Direct Adjoint

Outputs in final_results/:
  exp_c_dcf_recon.csv    NRMSE, SSIM, PSNR, background artifact energy, runtime
  exp_c_diff_maps.png    reconstructions & |difference| maps per DCF and recon method
  exp_c_summary.png      bar charts of accuracy, background energy, and runtime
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
from experiments.ext import recon as xrecon
from experiments.ext.metrics import scaled, nrmse, ssim, psnr, background_energy

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL_RECON = {"gridding_fft": "#2a78d6", "direct_adjoint": "#eb6834"}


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

    configs = [
        ("radial", sequences.radial_gre(cfg, 201, "_tmp_exp_c_rad.seq")),
        ("spiral", sequences.spiral_gre(cfg, 20, 1.25, "_tmp_exp_c_spi.seq")[0]),
    ]
    rows, images = [], {}

    for design, seq_file in configs:
        k, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
        truth = phantom.ground_truth(cfg, pd, t1, t2, TE, "disk")
        images[f"{design}|truth"] = truth
        sig = bloch.simulate(pos, PD, T1, T2, k, t_adc, t_exc, flips).numpy()

        g = KBGridder(k, cfg)
        if design == "radial":
            dcfs = {
                "ramp": dcf.ramp_radial(k, 201, cfg.dk / cfg.readout_os),
                "voronoi": dcf.voronoi(k, cfg.dk),
                "pipe_menon": dcf.pipe_menon(g),
            }
        else:
            dcfs = {
                "ramp": dcf.spiral_analytic(k, 20),
                "voronoi": dcf.voronoi(k, cfg.dk),
                "pipe_menon": dcf.pipe_menon(g),
            }

        for dcf_name, w in dcfs.items():
            # 1) Gridding + FFT
            t0 = time.time()
            img_grid = g.recon(sig, w)
            t_grid = time.time() - t0
            a_grid = scaled(img_grid, truth)
            rows.append(dict(
                design=design, dcf_method=dcf_name, recon_method="gridding_fft",
                nrmse_pct=round(nrmse(a_grid, truth) * 100, 3),
                ssim=round(ssim(a_grid, truth), 4),
                psnr_db=round(psnr(a_grid, truth), 2),
                bg_energy_pct=round(background_energy(a_grid, truth) * 100, 3),
                runtime_s=round(t_grid, 4),
            ))
            images[f"{design}|{dcf_name}|gridding_fft"] = a_grid

            # 2) Direct Adjoint
            t0 = time.time()
            img_adj = xrecon.direct_adjoint(k, sig, w, cfg)
            t_adj = time.time() - t0
            a_adj = scaled(img_adj, truth)
            rows.append(dict(
                design=design, dcf_method=dcf_name, recon_method="direct_adjoint",
                nrmse_pct=round(nrmse(a_adj, truth) * 100, 3),
                ssim=round(ssim(a_adj, truth), 4),
                psnr_db=round(psnr(a_adj, truth), 2),
                bg_energy_pct=round(background_energy(a_adj, truth) * 100, 3),
                runtime_s=round(t_adj, 4),
            ))
            images[f"{design}|{dcf_name}|direct_adjoint"] = a_adj
            print(f"[Exp C][{design:6s}][{dcf_name:10s}] grid={rows[-2]['nrmse_pct']:.2f}% ({t_grid:.3f}s) | "
                  f"adj={rows[-1]['nrmse_pct']:.2f}% ({t_adj:.3f}s)")

    with open(os.path.join(out_dir, "exp_c_dcf_recon.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez(os.path.join(out_dir, "exp_c_images.npz"), **images)
    return rows, images


def plot_results(rows, images, out_dir):
    style_axes()
    dcf_order = ["ramp", "voronoi", "pipe_menon"]

    # ---- 1. Difference maps per DCF and recon method
    fig, axes = plt.subplots(4, 3, figsize=(10.5, 13))
    row_specs = [
        ("radial", "gridding_fft", "Radial — Gridding + FFT |Error|"),
        ("radial", "direct_adjoint", "Radial — Direct Adjoint |Error|"),
        ("spiral", "gridding_fft", "Spiral — Gridding + FFT |Error|"),
        ("spiral", "direct_adjoint", "Spiral — Direct Adjoint |Error|"),
    ]
    for r_idx, (d, rmethod, rlabel) in enumerate(row_specs):
        truth = images[f"{d}|truth"]
        vmax = 0.2 * float(np.percentile(truth, 99.5))
        for c_idx, dn in enumerate(dcf_order):
            ax = axes[r_idx, c_idx]
            err = np.abs(images[f"{d}|{dn}|{rmethod}"] - truth)
            ax.imshow(err.T, origin="lower", cmap="inferno", vmin=0, vmax=vmax)
            ax.set_title(f"{dn.replace('_', '-').title()} (NRMSE {nrmse(images[f'{d}|{dn}|{rmethod}'], truth)*100:.1f}%)",
                         fontsize=9)
            if c_idx == 0:
                ax.set_ylabel(rlabel, fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Exp C: DCF & Reconstruction Comparison — Difference Maps", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exp_c_diff_maps.png"), dpi=180)
    plt.close(fig)

    # ---- 2. Summary bar charts
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.5))
    metrics = [("nrmse_pct", "NRMSE [%]"), ("bg_energy_pct", "Background Energy [%]"), ("runtime_s", "Runtime [s]")]
    x = np.arange(len(dcf_order))
    w = 0.36
    for r_idx, d in enumerate(("radial", "spiral")):
        for c_idx, (m_key, m_label) in enumerate(metrics):
            ax = axes[r_idx, c_idx]
            for j, rm in enumerate(("gridding_fft", "direct_adjoint")):
                vals = [float(next(r[m_key] for r in rows
                                   if r["design"] == d and r["dcf_method"] == dn and r["recon_method"] == rm))
                        for dn in dcf_order]
                ax.bar(x + (j - 0.5) * w, vals, width=w, color=COL_RECON[rm],
                       label=rm.replace("_", " ").title() if (r_idx == 0 and c_idx == 0) else None)
            ax.set_xticks(x)
            ax.set_xticklabels([dn.replace("_", "-") for dn in dcf_order])
            ax.set_ylabel(f"{d.capitalize()} — {m_label}")
            ax.grid(True, axis="y", color=GRID, lw=0.7)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Exp C: DCF & Reconstruction Accuracy, Background Artifacts, and Runtime", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exp_c_summary.png"), dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--out-dir", default="final_results")
    args = ap.parse_args()

    cfg = dataclasses.replace(CFG, sim_N=128) if args.quick else CFG
    if args.plot_only:
        with open(os.path.join(args.out_dir, "exp_c_dcf_recon.csv")) as f:
            rows = list(csv.DictReader(f))
        images = dict(np.load(os.path.join(args.out_dir, "exp_c_images.npz")))
    else:
        rows, images = run_experiments(cfg, args.out_dir)
    plot_results(rows, images, args.out_dir)


if __name__ == "__main__":
    main()
