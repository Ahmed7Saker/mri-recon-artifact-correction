"""Experiment A: Sampling Efficiency (Cartesian vs. Radial vs. Spiral).

Sweeps acceleration / readout count:
  - Cartesian lines  : 128, 96, 64, 48, 32
  - Radial spokes    : 202, 128, 96, 64, 32
  - Spiral interleaves: 1, 2, 4, 8 (same k-space coverage, longer readouts; TR raised to fit, truth uses that TR)

Outputs in final_results/:
  exp_a_sampling.csv   metrics vs. total samples and readout time
  exp_a_curves.png     NRMSE, SSIM, PSNR vs. total samples & readout time (ms)
  exp_a_images.png     undersampled reconstructions and |error| maps
"""
import argparse
import csv
import dataclasses
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mrisim.config import CFG
from mrisim import phantom, sequences, seq_io, bloch, recon, dcf
from mrisim.gridding import KBGridder
from experiments.ext import sequences as xseq, recon as xrecon
from experiments.ext.metrics import scaled, nrmse, ssim, psnr

COL = {"cartesian": "#2a78d6", "radial": "#eb6834", "spiral": "#1baf7a"}
MARK = {"cartesian": "o", "radial": "s", "spiral": "^"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

CART_LINES = [128, 96, 64, 48, 32]
RAD_SPOKES = [202, 128, 96, 64, 32]
SPI_INTERLEAVES = [8, 4, 2, 1]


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

    # ---- Cartesian
    for n_lines in CART_LINES:
        lines = xseq.undersample_lines(cfg.N, n_lines)
        seq_file = xseq.cartesian_gre_undersampled(cfg, lines, fname="_tmp_exp_a_cart.seq")
        k, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
        truth = phantom.ground_truth(cfg, pd, t1, t2, TE, "square")
        sig = bloch.simulate(pos, PD, T1, T2, k, t_adc, t_exc, flips).numpy()
        img, _ = xrecon.cartesian_undersampled_ifft(sig, cfg, lines)
        a = scaled(img, truth)
        ro_ms = float(np.ptp(t_adc[(t_adc > t_exc[cfg.n_dummy]) & (t_adc < t_exc[cfg.n_dummy + 1])]) * 1e3)
        rows.append(dict(
            design="cartesian", param_name="lines", param_val=n_lines,
            total_samples=len(t_adc), readout_ms=round(ro_ms, 3),
            total_scan_s=round(len(lines) * cfg.TR, 3), TR_ms=round(cfg.TR * 1e3, 2),
            nrmse_pct=round(nrmse(a, truth) * 100, 3),
            ssim=round(ssim(a, truth), 4),
            psnr_db=round(psnr(a, truth), 2),
        ))
        images[f"cartesian|{n_lines}"] = a
        images["cartesian|truth"] = truth
        print(f"[Exp A][cartesian] lines={n_lines:3d} | samples={len(t_adc):6d} | NRMSE={rows[-1]['nrmse_pct']:.2f}%")

    # ---- Radial
    for n_spokes in RAD_SPOKES:
        seq_file = sequences.radial_gre(cfg, n_spokes=n_spokes, fname="_tmp_exp_a_rad.seq")
        k, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
        truth = phantom.ground_truth(cfg, pd, t1, t2, TE, "disk")
        sig = bloch.simulate(pos, PD, T1, T2, k, t_adc, t_exc, flips).numpy()
        g = KBGridder(k, cfg)
        a = scaled(g.recon(sig, dcf.pipe_menon(g)), truth)
        ro_ms = float(np.ptp(t_adc[(t_adc > t_exc[cfg.n_dummy]) & (t_adc < t_exc[cfg.n_dummy + 1])]) * 1e3)
        rows.append(dict(
            design="radial", param_name="spokes", param_val=n_spokes,
            total_samples=len(t_adc), readout_ms=round(ro_ms, 3),
            total_scan_s=round(n_spokes * cfg.TR, 3), TR_ms=round(cfg.TR * 1e3, 2),
            nrmse_pct=round(nrmse(a, truth) * 100, 3),
            ssim=round(ssim(a, truth), 4),
            psnr_db=round(psnr(a, truth), 2),
        ))
        images[f"radial|{n_spokes}"] = a
        images["radial|truth"] = truth
        print(f"[Exp A][radial]    spokes={n_spokes:3d} | samples={len(t_adc):6d} | NRMSE={rows[-1]['nrmse_pct']:.2f}%")

    # ---- Spiral
    for n_int in SPI_INTERLEAVES:
        # Few interleaves = long readouts that do not fit in TR = 10 ms. The TR is then raised to fit
        # (cfg_i), and the ground truth uses that same TR, so the comparison stays fair.
        seq_file, info, cfg_i = xseq.spiral_gre_fit_tr(cfg, n_int, fov_os=1.0, fname="_tmp_exp_a_spi.seq")
        k, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
        truth = phantom.ground_truth(cfg_i, pd, t1, t2, TE, "disk")
        sig = bloch.simulate(pos, PD, T1, T2, k, t_adc, t_exc, flips).numpy()
        g = KBGridder(k, cfg)
        a = scaled(g.recon(sig, dcf.pipe_menon(g)), truth)
        rows.append(dict(
            design="spiral", param_name="interleaves", param_val=n_int,
            total_samples=len(t_adc), readout_ms=round(float(info["readout_ms"]), 3),
            total_scan_s=round(n_int * cfg_i.TR, 3), TR_ms=round(cfg_i.TR * 1e3, 2),
            nrmse_pct=round(nrmse(a, truth) * 100, 3),
            ssim=round(ssim(a, truth), 4),
            psnr_db=round(psnr(a, truth), 2),
        ))
        images[f"spiral|{n_int}"] = a
        images["spiral|truth"] = truth
        print(f"[Exp A][spiral]    interleaves={n_int:2d} | samples={len(t_adc):6d} | TR={cfg_i.TR*1e3:.0f} ms | NRMSE={rows[-1]['nrmse_pct']:.2f}%")

    csv_path = os.path.join(out_dir, "exp_a_sampling.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez(os.path.join(out_dir, "exp_a_images.npz"), **images)
    return rows, images


def plot_results(rows, images, out_dir):
    style_axes()
    # ---- 1. Metric curves vs total samples and readout time
    fig, axes = plt.subplots(3, 2, figsize=(11, 10))
    metrics = [("nrmse_pct", "NRMSE [%]"), ("ssim", "SSIM"), ("psnr_db", "PSNR [dB]")]
    x_axes = [("total_samples", "Total ADC samples"), ("readout_ms", "Per-TR readout time [ms]")]

    for r_idx, (m_key, m_label) in enumerate(metrics):
        for c_idx, (x_key, x_label) in enumerate(x_axes):
            ax = axes[r_idx, c_idx]
            for d in ("cartesian", "radial", "spiral"):
                sub = sorted([r for r in rows if r["design"] == d], key=lambda x: float(x[x_key]))
                xs = [float(r[x_key]) for r in sub]
                ys = [float(r[m_key]) for r in sub]
                ax.plot(xs, ys, marker=MARK[d], color=COL[d], lw=2, label=d.capitalize())
            ax.set_ylabel(m_label)
            if r_idx == 2:
                ax.set_xlabel(x_label)
            ax.grid(True, color=GRID, lw=0.7)
            if r_idx == 0 and c_idx == 0:
                ax.legend(frameon=False)

    fig.suptitle("Exp A: Sampling Efficiency — Image Quality vs. Samples & Readout Duration", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exp_a_curves.png"), dpi=180)
    plt.close(fig)

    # ---- 2. Undersampled image + error map grid
    panels = [
        ("cartesian", CART_LINES, "lines"),
        ("radial", RAD_SPOKES, "spokes"),
        ("spiral", SPI_INTERLEAVES, "interleaves"),
    ]
    max_cols = max(len(vals) for _, vals, _ in panels)
    fig, axes = plt.subplots(len(panels) * 2, max_cols, figsize=(2.6 * max_cols, 13.5))
    for p_idx, (d, vals, unit) in enumerate(panels):
        truth = images[f"{d}|truth"]
        vmax = float(np.percentile(truth, 99.5))
        for c_idx in range(max_cols):
            ax_img = axes[2 * p_idx, c_idx]
            ax_err = axes[2 * p_idx + 1, c_idx]
            if c_idx >= len(vals):
                ax_img.axis("off")
                ax_err.axis("off")
                continue
            v = vals[c_idx]
            img = images[f"{d}|{v}"]
            err = np.abs(img - truth)
            ax_img.imshow(img.T, origin="lower", cmap="gray", vmin=0, vmax=vmax)
            ax_img.set_title(f"{d.capitalize()} ({v} {unit})", fontsize=9)
            ax_err.imshow(err.T, origin="lower", cmap="inferno", vmin=0, vmax=0.25 * vmax)
            ax_err.set_title(f"|Error| (NRMSE {nrmse(img, truth)*100:.1f}%)", fontsize=8)
            ax_img.set_xticks([]); ax_img.set_yticks([])
            ax_err.set_xticks([]); ax_err.set_yticks([])

    fig.suptitle("Exp A: Undersampled Reconstructions and |Error| Maps", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exp_a_images.png"), dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Use sim_N=128 for fast validation")
    ap.add_argument("--plot-only", action="store_true", help="Re-plot from saved CSV/NPZ")
    ap.add_argument("--out-dir", default="final_results")
    args = ap.parse_args()

    cfg = dataclasses.replace(CFG, sim_N=128) if args.quick else CFG
    if args.plot_only:
        with open(os.path.join(args.out_dir, "exp_a_sampling.csv")) as f:
            rows = list(csv.DictReader(f))
        images = dict(np.load(os.path.join(args.out_dir, "exp_a_images.npz")))
    else:
        rows, images = run_experiments(cfg, args.out_dir)
    plot_results(rows, images, args.out_dir)


if __name__ == "__main__":
    main()
