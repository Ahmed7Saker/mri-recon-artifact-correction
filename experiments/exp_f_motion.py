"""Experiment F: Rigid Motion Robustness (Cartesian vs. Radial vs. Spiral).

Simulates periodic in-plane head/respiratory motion across TRs (translation + rotation)
and compares phase-encode ghosting (Cartesian) against radial/spiral averaging.

Outputs in final_results/:
  exp_f_motion.csv
  exp_f_curves.png
  exp_f_images.png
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
MOTION_MM = [0.0, 1.0, 2.0, 4.0, 6.0]   # peak translation [mm] and rotation [deg]


def style_axes():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    })


def apply_rigid_motion(k, t_adc, t_exc, amp_mm, amp_deg):
    """Return (k_rot, phase_shift) for periodic sinusoidal motion across TRs."""
    pulse = np.searchsorted(t_exc, t_adc, side="right") - 1
    t_p = t_exc[pulse]
    # ~0.4 Hz respiratory/head drift cycle
    cyc = np.sin(2 * np.pi * 0.4 * t_p)
    dx = (amp_mm * 1e-3) * cyc
    dy = (0.5 * amp_mm * 1e-3) * np.cos(2 * np.pi * 0.4 * t_p)
    th = np.deg2rad(amp_deg) * cyc
    c, s = np.cos(th), np.sin(th)
    k_rot = np.stack([c * k[:, 0] + s * k[:, 1], -s * k[:, 0] + c * k[:, 1]], axis=1)
    phase_shift = np.exp(-2j * np.pi * (k[:, 0] * dx + k[:, 1] * dy))
    return k_rot, phase_shift


def run_experiments(cfg, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    pd, t1, t2 = phantom.load_slice(cfg)
    pos, PD, T1, T2 = phantom.spin_arrays(cfg, pd, t1, t2)

    designs = {
        "cartesian": sequences.cartesian_gre(cfg, "_tmp_exp_f_cart.seq"),
        "radial": sequences.radial_gre(cfg, 201, "_tmp_exp_f_rad.seq"),
        "spiral": sequences.spiral_gre(cfg, 20, 1.25, "_tmp_exp_f_spi.seq")[0],
    }

    rows, images = [], {}
    for design, seq_file in designs.items():
        k, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
        truth = phantom.ground_truth(cfg, pd, t1, t2, TE, "square" if design == "cartesian" else "disk")
        images[f"{design}|truth"] = truth
        g = None if design == "cartesian" else KBGridder(k, cfg)
        w = None if design == "cartesian" else dcf.pipe_menon(g)

        for amp in MOTION_MM:
            k_eff, p_shift = apply_rigid_motion(k, t_adc, t_exc, amp, amp)
            sig = bloch.simulate(pos, PD, T1, T2, k_eff, t_adc, t_exc, flips).numpy() * p_shift
            img = recon.cartesian_ifft(sig, cfg)[0] if design == "cartesian" else g.recon(sig, w)
            a = scaled(img, truth)
            rows.append(dict(
                design=design, motion_mm_deg=amp,
                nrmse_pct=round(nrmse(a, truth) * 100, 3),
                ssim=round(ssim(a, truth), 4),
                psnr_db=round(psnr(a, truth), 2),
            ))
            images[f"{design}|{amp}"] = a
            print(f"[Exp F][{design:9s}] motion={amp:3.1f} mm/deg | NRMSE={rows[-1]['nrmse_pct']:.2f}% | SSIM={rows[-1]['ssim']:.4f}")

    with open(os.path.join(out_dir, "exp_f_motion.csv"), "w", newline="") as f:
        w_csv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(rows)
    np.savez(os.path.join(out_dir, "exp_f_images.npz"), **images)
    return rows, images


def plot_results(rows, images, out_dir):
    style_axes()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for c_idx, (m_key, m_label) in enumerate([("nrmse_pct", "NRMSE [%]"), ("ssim", "SSIM"), ("psnr_db", "PSNR [dB]")]):
        ax = axes[c_idx]
        for d in ("cartesian", "radial", "spiral"):
            sub = sorted([r for r in rows if r["design"] == d], key=lambda x: float(x["motion_mm_deg"]))
            ax.plot([float(r["motion_mm_deg"]) for r in sub], [float(r[m_key]) for r in sub],
                    marker=MARK[d], color=COL[d], lw=2, label=d.capitalize())
        ax.set_xlabel("Peak Motion Amplitude [mm / deg]")
        ax.set_ylabel(m_label)
        ax.grid(True, color=GRID, lw=0.7)
    axes[0].legend(frameon=False)
    fig.suptitle("Exp F: Rigid Motion Sensitivity — Ghosting vs. Radial/Spiral Averaging", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exp_f_curves.png"), dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(3, len(MOTION_MM), figsize=(2.6 * len(MOTION_MM), 8))
    for r_idx, d in enumerate(("cartesian", "radial", "spiral")):
        truth = images[f"{d}|truth"]
        vmax = float(np.percentile(truth, 99.5))
        for c_idx, amp in enumerate(MOTION_MM):
            ax = axes[r_idx, c_idx]
            img = images[f"{d}|{amp}"]
            ax.imshow(img.T, origin="lower", cmap="gray", vmin=0, vmax=vmax)
            if r_idx == 0:
                ax.set_title(f"{amp:.0f} mm / {amp:.0f}°", fontsize=10)
            if c_idx == 0:
                ax.set_ylabel(d.capitalize(), fontsize=10)
            ax.set_xlabel(f"NRMSE {nrmse(img, truth)*100:.1f}%", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Exp F: Motion Artifacts Across Trajectories", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exp_f_images.png"), dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--out-dir", default="final_results")
    args = ap.parse_args()

    cfg = dataclasses.replace(CFG, sim_N=128) if args.quick else CFG
    if args.plot_only:
        with open(os.path.join(args.out_dir, "exp_f_motion.csv")) as f:
            rows = list(csv.DictReader(f))
        images = dict(np.load(os.path.join(args.out_dir, "exp_f_images.npz")))
    else:
        rows, images = run_experiments(cfg, args.out_dir)
    plot_results(rows, images, args.out_dir)


if __name__ == "__main__":
    main()
