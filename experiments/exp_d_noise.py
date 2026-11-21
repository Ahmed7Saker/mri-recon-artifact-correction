"""Experiment D: Noise Sensitivity (Cartesian vs. Radial vs. Spiral).

Sweeps additive complex Gaussian noise across input k-space SNR in {40, 30, 20, 15, 10} dB.

Outputs in final_results/:
  exp_d_noise.csv
  exp_d_curves.png
  exp_d_images.png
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
from experiments.ext.metrics import scaled, nrmse, ssim, psnr

COL = {"cartesian": "#2a78d6", "radial": "#eb6834", "spiral": "#1baf7a"}
MARK = {"cartesian": "o", "radial": "s", "spiral": "^"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SNR_DBS = [40, 30, 20, 15, 10]


def style_axes():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    })


def add_complex_noise(sig, snr_db, rng):
    p_sig = float(np.mean(np.abs(sig) ** 2))
    sigma = np.sqrt(p_sig / (10.0 ** (snr_db / 10.0)))
    noise = (sigma / np.sqrt(2.0)) * (rng.standard_normal(sig.shape) + 1j * rng.standard_normal(sig.shape))
    return sig + noise


def run_experiments(cfg, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    pd, t1, t2 = phantom.load_slice(cfg)
    pos, PD, T1, T2 = phantom.spin_arrays(cfg, pd, t1, t2)
    rng = np.random.default_rng(42)

    designs = {
        "cartesian": sequences.cartesian_gre(cfg, "_tmp_exp_d_cart.seq"),
        "radial": sequences.radial_gre(cfg, 201, "_tmp_exp_d_rad.seq"),
        "spiral": sequences.spiral_gre(cfg, 20, 1.25, "_tmp_exp_d_spi.seq")[0],
    }

    rows, images = [], {}
    for design, seq_file in designs.items():
        k, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
        truth = phantom.ground_truth(cfg, pd, t1, t2, TE, "square" if design == "cartesian" else "disk")
        images[f"{design}|truth"] = truth
        sig_clean = bloch.simulate(pos, PD, T1, T2, k, t_adc, t_exc, flips).numpy()
        if design != "cartesian":
            g = KBGridder(k, cfg)
            w = dcf.pipe_menon(g)

        for snr_db in SNR_DBS:
            sig = add_complex_noise(sig_clean, snr_db, rng)
            img = recon.cartesian_ifft(sig, cfg)[0] if design == "cartesian" else g.recon(sig, w)
            a = scaled(img, truth)
            rows.append(dict(
                design=design, snr_db=snr_db,
                nrmse_pct=round(nrmse(a, truth) * 100, 3),
                ssim=round(ssim(a, truth), 4),
                psnr_db=round(psnr(a, truth), 2),
            ))
            images[f"{design}|{snr_db}"] = a
            print(f"[Exp D][{design:9s}] SNR={snr_db:2d} dB | NRMSE={rows[-1]['nrmse_pct']:.2f}% | SSIM={rows[-1]['ssim']:.4f}")

    with open(os.path.join(out_dir, "exp_d_noise.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez(os.path.join(out_dir, "exp_d_images.npz"), **images)
    return rows, images


def plot_results(rows, images, out_dir):
    style_axes()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for c_idx, (m_key, m_label) in enumerate([("nrmse_pct", "NRMSE [%]"), ("ssim", "SSIM"), ("psnr_db", "PSNR [dB]")]):
        ax = axes[c_idx]
        for d in ("cartesian", "radial", "spiral"):
            sub = sorted([r for r in rows if r["design"] == d], key=lambda x: float(x["snr_db"]))
            ax.plot([float(r["snr_db"]) for r in sub], [float(r[m_key]) for r in sub],
                    marker=MARK[d], color=COL[d], lw=2, label=d.capitalize())
        ax.set_xlabel("Input k-space SNR [dB]")
        ax.set_ylabel(m_label)
        ax.invert_xaxis()
        ax.grid(True, color=GRID, lw=0.7)
    axes[0].legend(frameon=False)
    fig.suptitle("Exp D: Noise Sensitivity Across Input k-space SNR", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exp_d_curves.png"), dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(3, len(SNR_DBS), figsize=(2.6 * len(SNR_DBS), 8))
    for r_idx, d in enumerate(("cartesian", "radial", "spiral")):
        truth = images[f"{d}|truth"]
        vmax = float(np.percentile(truth, 99.5))
        for c_idx, snr_db in enumerate(SNR_DBS):
            ax = axes[r_idx, c_idx]
            img = images[f"{d}|{snr_db}"]
            ax.imshow(img.T, origin="lower", cmap="gray", vmin=0, vmax=vmax)
            if r_idx == 0:
                ax.set_title(f"SNR = {snr_db} dB", fontsize=10)
            if c_idx == 0:
                ax.set_ylabel(d.capitalize(), fontsize=10)
            ax.set_xlabel(f"NRMSE {nrmse(img, truth)*100:.1f}%", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Exp D: Noisy Reconstructions Across SNR", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exp_d_images.png"), dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--out-dir", default="final_results")
    args = ap.parse_args()

    cfg = dataclasses.replace(CFG, sim_N=128) if args.quick else CFG
    if args.plot_only:
        with open(os.path.join(args.out_dir, "exp_d_noise.csv")) as f:
            rows = list(csv.DictReader(f))
        images = dict(np.load(os.path.join(args.out_dir, "exp_d_images.npz")))
    else:
        rows, images = run_experiments(cfg, args.out_dir)
    plot_results(rows, images, args.out_dir)


if __name__ == "__main__":
    main()
