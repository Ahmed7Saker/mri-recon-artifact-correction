"""Experiment E (Bonus): B0 Off-Resonance Modeling & Correction (Cartesian vs. Radial vs. Spiral).

Sweeps peak off-resonance df_max in {0, 25, 50, 100} Hz via smooth_off_resonance_map
and applies frequency-segmented (multi-frequency) B0 correction.

Outputs in final_results/:
  exp_e_off_resonance.csv
  exp_e_curves.png
  exp_e_images.png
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
from experiments.ext import recon as xrecon, phantom as xphantom, bloch_offres as xbloch
from experiments.ext.metrics import scaled, nrmse, ssim, psnr

COL = {"cartesian": "#2a78d6", "radial": "#eb6834", "spiral": "#1baf7a"}
MARK = {"cartesian": "o", "radial": "s", "spiral": "^"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
PEAK_HZS = [0, 25, 50, 100]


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
    keep = pd > 0

    designs = {
        "cartesian": sequences.cartesian_gre(cfg, "_tmp_exp_e_cart.seq"),
        "radial": sequences.radial_gre(cfg, 201, "_tmp_exp_e_rad.seq"),
        "spiral": sequences.spiral_gre(cfg, 8, 1.0, "_tmp_exp_e_spi.seq")[0],
    }

    rows, images = [], {}
    images["b0_map_norm"] = xphantom.downsample_map(cfg, xphantom.smooth_off_resonance_map(cfg, pd, peak_hz=1.0))

    for design, seq_file in designs.items():
        k, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
        pulse = np.searchsorted(t_exc, t_adc, side="right") - 1
        t_since = t_adc - t_exc[pulse]
        truth = phantom.ground_truth(cfg, pd, t1, t2, TE, "square" if design == "cartesian" else "disk")
        images[f"{design}|truth"] = truth
        g = None if design == "cartesian" else KBGridder(k, cfg)
        w = None if design == "cartesian" else dcf.pipe_menon(g)

        for hz in PEAK_HZS:
            df_map = xphantom.smooth_off_resonance_map(cfg, pd, peak_hz=hz)
            df_spins = df_map[keep] if hz > 0 else None
            df_img = xphantom.downsample_map(cfg, df_map)
            sig = xbloch.simulate(pos, PD, T1, T2, k, t_adc, t_exc, flips, df=df_spins).numpy()

            img_unc = recon.cartesian_ifft(sig, cfg)[0] if design == "cartesian" else g.recon(sig, w)
            img_cor = xrecon.b0_corrected_recon(
                None if design == "cartesian" else k, sig, w, t_since, df_img, cfg, n_bins=13, gridder=g
            )

            for state, im in (("uncorrected", img_unc), ("corrected", img_cor)):
                a = scaled(im, truth)
                rows.append(dict(
                    design=design, peak_hz=hz, state=state,
                    nrmse_pct=round(nrmse(a, truth) * 100, 3),
                    ssim=round(ssim(a, truth), 4),
                    psnr_db=round(psnr(a, truth), 2),
                ))
                images[f"{design}|{hz}|{state}"] = a
            print(f"[Exp E][{design:9s}] df_max={hz:3d} Hz | unc={rows[-2]['nrmse_pct']:.2f}% | cor={rows[-1]['nrmse_pct']:.2f}%")

    with open(os.path.join(out_dir, "exp_e_off_resonance.csv"), "w", newline="") as f:
        w_csv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(rows)
    np.savez(os.path.join(out_dir, "exp_e_images.npz"), **images)
    return rows, images


def plot_results(rows, images, out_dir):
    style_axes()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    for c_idx, (m_key, m_label) in enumerate([("nrmse_pct", "NRMSE [%]"), ("ssim", "SSIM"), ("psnr_db", "PSNR [dB]")]):
        ax = axes[c_idx]
        for d in ("cartesian", "radial", "spiral"):
            for st, ls, mk in (("uncorrected", "--", "x"), ("corrected", "-", MARK[d])):
                sub = sorted([r for r in rows if r["design"] == d and r["state"] == st], key=lambda x: float(x["peak_hz"]))
                lbl = f"{d.capitalize()} ({st[:3]})" if c_idx == 0 else None
                ax.plot([float(r["peak_hz"]) for r in sub], [float(r[m_key]) for r in sub],
                        linestyle=ls, marker=mk, color=COL[d], lw=2 if st == "corrected" else 1.4, label=lbl)
        ax.set_xlabel("Peak Off-Resonance df_max [Hz]")
        ax.set_ylabel(m_label)
        ax.grid(True, color=GRID, lw=0.7)
    axes[0].legend(fontsize=8, ncol=2, frameon=False)
    fig.suptitle("Exp E (Bonus): B0 Off-Resonance Modeling & Frequency-Segmented Correction", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exp_e_curves.png"), dpi=180)
    plt.close(fig)

    # Panel: Truth | Uncorrected (100 Hz) | Uncorr |Error| | Corrected (100 Hz) | Corr |Error|
    fig, axes = plt.subplots(3, 5, figsize=(13, 8))
    for r_idx, d in enumerate(("cartesian", "radial", "spiral")):
        truth = images[f"{d}|truth"]
        vmax = float(np.percentile(truth, 99.5))
        unc = images[f"{d}|100|uncorrected"]
        cor = images[f"{d}|100|corrected"]
        cols = [
            ("Truth", truth, False),
            (f"Uncorr 100Hz ({nrmse(unc, truth)*100:.1f}%)", unc, False),
            ("Uncorr |Error|", np.abs(unc - truth), True),
            (f"Corr 100Hz ({nrmse(cor, truth)*100:.1f}%)", cor, False),
            ("Corr |Error|", np.abs(cor - truth), True),
        ]
        for c_idx, (title, im, is_err) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            ax.imshow(im.T, origin="lower", cmap="inferno" if is_err else "gray",
                      vmin=0, vmax=(0.25 * vmax if is_err else vmax))
            ax.set_title(title, fontsize=9)
            if c_idx == 0:
                ax.set_ylabel(d.capitalize(), fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Exp E (Bonus): B0 Off-Resonance (df_max = 100 Hz) — Uncorrected vs. Corrected", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exp_e_images.png"), dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--out-dir", default="final_results")
    args = ap.parse_args()

    cfg = dataclasses.replace(CFG, sim_N=128) if args.quick else CFG
    if args.plot_only:
        with open(os.path.join(args.out_dir, "exp_e_off_resonance.csv")) as f:
            rows = list(csv.DictReader(f))
        images = dict(np.load(os.path.join(args.out_dir, "exp_e_images.npz")))
    else:
        rows, images = run_experiments(cfg, args.out_dir)
    plot_results(rows, images, args.out_dir)


if __name__ == "__main__":
    main()
