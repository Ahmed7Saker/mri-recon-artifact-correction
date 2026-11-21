"""Experiment G (Methodology): Trajectory, Gradient Waveform & Hardware-Limit Envelopes.

Plots for Cartesian, Radial, and Spiral:
  Row 1: 2D k-space trajectory (kx, ky)
  Row 2: Gradient waveforms Gx(t), Gy(t) [mT/m] vs. Gmax limit
  Row 3: Slew rate |S(t)| [T/m/s] vs. Smax limit (nominal vs. HW-limited vs. redesigned)

Outputs in final_results/:
  exp_g_waveforms.png
"""
import argparse
import dataclasses
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mrisim.config import CFG, GAMMA_BAR
from mrisim import sequences, seq_io, imperfections as imp

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {"x": "#2a78d6", "y": "#eb6834", "lim": "#d62728", "redesign": "#1baf7a"}


def style_axes():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
    })


def extract_one_tr(seq_file, cfg):
    t, G = imp.fine_waveforms(seq_file, dt=1e-5)
    _, t_adc, t_exc, _, _ = seq_io.read_for_simulation(seq_file)
    t0 = t_exc[cfg.n_dummy]
    t1 = t_exc[cfg.n_dummy + 1] if len(t_exc) > cfg.n_dummy + 1 else t[-1]
    mask = (t >= t0) & (t <= min(t1, t0 + 5e-3))
    return t[mask] - t0, G[mask]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="final_results")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    style_axes()

    cfg = CFG
    cfg_tight = dataclasses.replace(cfg, max_grad=25.0, max_slew=80.0)
    seqs = [
        ("Cartesian", sequences.cartesian_gre(cfg, "_tmp_exp_g_cart.seq"), None),
        ("Radial", sequences.radial_gre(cfg, 32, "_tmp_exp_g_rad.seq"), None),
        ("Spiral", sequences.spiral_gre(cfg, 20, 1.25, "_tmp_exp_g_spi.seq")[0],
         sequences.spiral_gre(cfg_tight, 20, 1.25, "_tmp_exp_g_spi_rd.seq")[0]),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for c_idx, (name, seq_f, seq_rd) in enumerate(seqs):
        k, _, _, _, _ = seq_io.read_for_simulation(seq_f)
        t_tr, G_tr = extract_one_tr(seq_f, cfg)
        G_mTm = G_tr / GAMMA_BAR * 1e3
        slew = np.linalg.norm(np.diff(G_tr / GAMMA_BAR, axis=0, prepend=G_tr[:1] / GAMMA_BAR), axis=1) / 1e-5

        # Row 1: k-space trajectory (subsample for clarity)
        ax_k = axes[0, c_idx]
        step = 1 if name == "Spiral" else 2
        ax_k.plot(k[::step, 0], k[::step, 1], ".", ms=1.2, color="#2a78d6", alpha=0.7)
        ax_k.set_aspect("equal")
        ax_k.set_title(f"{name}: k-space Trajectory", fontweight="bold")
        ax_k.set_xlabel("kx [1/m]")
        if c_idx == 0:
            ax_k.set_ylabel("ky [1/m]")
        ax_k.grid(True, color=GRID, lw=0.6)

        # Row 2: Gradients
        ax_g = axes[1, c_idx]
        ax_g.plot(t_tr * 1e3, G_mTm[:, 0], color=COL["x"], lw=1.6, label="Gx")
        ax_g.plot(t_tr * 1e3, G_mTm[:, 1], color=COL["y"], lw=1.6, label="Gy")
        ax_g.axhline(cfg.max_grad, color=COL["lim"], ls="--", lw=1.0, label=f"Gmax ({cfg.max_grad:.0f} mT/m)")
        ax_g.axhline(-cfg.max_grad, color=COL["lim"], ls="--", lw=1.0)
        ax_g.set_xlabel("Time in TR [ms]")
        if c_idx == 0:
            ax_g.set_ylabel("Gradient [mT/m]")
            ax_g.legend(fontsize=8, frameon=False)
        ax_g.grid(True, color=GRID, lw=0.6)

        # Row 3: Slew rate
        ax_s = axes[2, c_idx]
        ax_s.plot(t_tr * 1e3, slew, color=COL["x"], lw=1.6, label="Nominal (150 T/m/s)")
        ax_s.axhline(cfg.max_slew, color=COL["lim"], ls="--", lw=1.0, label="Smax (150 T/m/s)")
        if seq_rd is not None:
            t_rd, G_rd = extract_one_tr(seq_rd, cfg_tight)
            slew_rd = np.linalg.norm(np.diff(G_rd / GAMMA_BAR, axis=0, prepend=G_rd[:1] / GAMMA_BAR), axis=1) / 1e-5
            ax_s.plot(t_rd * 1e3, slew_rd, color=COL["redesign"], lw=1.6, label="Redesigned (80 T/m/s)")
            ax_s.axhline(80.0, color=COL["redesign"], ls=":", lw=1.1)
        ax_s.set_xlabel("Time in TR [ms]")
        if c_idx == 0:
            ax_s.set_ylabel("|Slew Rate| [T/m/s]")
        ax_s.legend(fontsize=8, frameon=False)
        ax_s.grid(True, color=GRID, lw=0.6)

    fig.suptitle("Trajectory Design, Gradient Waveforms & Hardware-Limit Envelopes", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "exp_g_waveforms.png"), dpi=180)
    plt.close(fig)
    print(f"[Exp G] Saved {os.path.join(args.out_dir, 'exp_g_waveforms.png')}")


if __name__ == "__main__":
    main()
