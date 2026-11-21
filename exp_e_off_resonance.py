"""Experiment E (Bonus): B0 Off-Resonance (Cartesian vs. Radial vs. Spiral).

Sweeps peak off-resonance df_max in {0, 25, 50, 100} Hz via smooth_off_resonance_map.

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
from mrisim.metrics import scaled, nrmse, ssim, psnr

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
    images["b0_map_norm"] = phantom.smooth_off_resonance_map(cfg, pd, peak_hz=1.0)

    for design, seq_file in designs.items():
        k, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
        truth = phantom.ground_truth(cfg, pd, t1, t2, TE, "square" if design == "cartesian" else "disk")
        images[f"{design}|truth"] = truth
        if design != "cartesian":
            g = KBGridder(k, cfg)
            w = dcf.pipe_menon(g)

        for hz in PEAK_HZS:
            df_map = phantom.smooth_off_resonance_map(cfg, pd, peak_hz=hz)
            df_spins = df_map[keep] if hz > 0 else None
            sig = bloch.simulate(pos, PD, T1, T2, k, t_adc, t_exc, flips, df=df_spins).numpy()
            img = recon.cartesian_ifft(sig, cfg)[0] if design == "cartesian" else g.recon(sig, w)
            a = scaled(img, truth)
            rows.append(dict(
                design=design, peak_hz=hz,
                nrmse_pct=round(nrmse(a, truth) * 100, 3),
                ssim=round(ssim(a, truth), 4),
                psnr_db=round(psnr(a, truth), 2),
            ))
            images[f"{design}|{hz}"] = a
            print(f"[Exp E][{design:9s}] df_max={hz:3d} Hz | NRMSE={rows[-1]['nrmse_pct']:.2f}% | SSIM={rows[-1]['ssim']:.4f}")

    with open(os.path.join(out_dir, "exp_e_off_resonance.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez(os.path.join(out_dir, "exp_e_images.npz"), **images)
    return rows, images


def plot_results(rows, images, out_dir):
    style_axes()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for c_idx, (m_key, m_label) in enumerate([("nrmse_pct", "NRMSE [%]"), ("ssim", "SSIM"), ("psnr_db", "PSNR [dB]")]):
        ax = axes[c_idx]
        for d in ("cartesian", "radial", "spiral"):
            sub = sorted([r for r in rows if r["design"] == d], key=lambda x: float(x["peak_hz"]))
            ax.plot([float(r["peak_hz"]) for r in sub], [float(r[m_key]) for r in sub],
                    marker=MARK[d], color=COL[d], lw=2, label=d.capitalize())
        ax.set_xlabel("Peak Off-Resonance df_max [Hz]")
        ax.set_ylabel(m_label)
        ax.grid(True, color=GRID, lw=0.7)
    axes[0].legend(frameon=False)
    fig.suptitle("Exp E (Bonus): B0 Off-Resonance Sensitivity", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exp_e_curves.png"), dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(3, len(PEAK_HZS), figsize=(2.7 * len(PEAK_HZS), 8))
    for r_idx, d in enumerate(("cartesian", "radial", "spiral")):
        truth = images[f"{d}|truth"]
        vmax = float(np.percentile(truth, 99.5))
        for c_idx, hz in enumerate(PEAK_HZS):
            ax = axes[r_idx, c_idx]
            img = images[f"{d}|{hz}"]
            ax.imshow(img.T, origin="lower", cmap="gray", vmin=0, vmax=vmax)
            if r_idx == 0:
                ax.set_title(f"df_max = {hz} Hz", fontsize=10)
            if c_idx == 0:
                ax.set_ylabel(d.capitalize(), fontsize=10)
            ax.set_xlabel(f"NRMSE {nrmse(img, truth)*100:.1f}%", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Exp E (Bonus): Spiral Off-Resonance Blurring vs. Radial & Cartesian", fontweight="bold")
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
