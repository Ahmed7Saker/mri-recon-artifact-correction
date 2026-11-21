"""Experiment B: Gradient Imperfections & Corrections (Ideal vs. Imperfect vs. Corrected).

Sweeps:
  1. Gradient delay: 0, 4, 8, 12, 20, 32 us
     - Modeled: time shift between gradient and ADC
     - Corrected: estimate delay from data and shift the trajectory
  2. Eddy currents: tau in {2, 5, 10, 20} ms & amplitude alpha_eddy in {0.25, 0.5, 1.0} %
     - Modeled: exponentially decaying gradient error
     - Corrected: use the modeled (actual) trajectory in gridding
  3. Hardware limits: tight (Gmax=25 mT/m, Smax=80 T/m/s) vs. redesigned trajectory
     - Modeled: limit gradient waveform to hardware limits
     - Corrected: redesign a slower trajectory that respects the limits

Outputs in final_results/:
  exp_b_results.csv
  exp_b_curves.png
  exp_b_panels.png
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
from mrisim import phantom, sequences, seq_io, bloch, recon, dcf, imperfections as imp, corrections as cor
from mrisim.gridding import KBGridder
from experiments.ext import imperfections as ximp
from experiments.ext.metrics import scaled, nrmse, ssim

COL = {"cartesian": "#2a78d6", "radial": "#eb6834", "spiral": "#1baf7a"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

DELAYS_US = [0, 4, 8, 12, 20, 32]
EDDY_TAUS_MS = [2, 5, 10, 20]
EDDY_ALPHAS_PCT = [0.25, 0.5, 1.0]
HW_TIGHT = (25.0, 80.0)   # (Gmax [mT/m], Smax [T/m/s])


def style_axes():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    })


def recon_with_k(design, k_recon, sig, cfg):
    if design == "cartesian" and k_recon is None:
        return recon.cartesian_ifft(sig, cfg)[0]
    g = KBGridder(k_recon, cfg)
    return g.recon(sig, dcf.pipe_menon(g))


def build_designs(cfg, suffix=""):
    return {
        "cartesian": sequences.cartesian_gre(cfg, f"_tmp_exp_b_cart{suffix}.seq"),
        "radial": sequences.radial_gre(cfg, 201, f"_tmp_exp_b_rad{suffix}.seq"),
        "spiral": sequences.spiral_gre(cfg, 20, 1.25, f"_tmp_exp_b_spi{suffix}.seq")[0],
    }


def run_experiments(cfg, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    pd, t1, t2 = phantom.load_slice(cfg)
    pos, PD, T1, T2 = phantom.spin_arrays(cfg, pd, t1, t2)

    nom_seqs = build_designs(cfg, "_nom")
    cfg_tight = dataclasses.replace(cfg, max_grad=HW_TIGHT[0], max_slew=HW_TIGHT[1])
    tight_seqs = build_designs(cfg_tight, "_tight")

    rows, images = [], {}

    for design in ("cartesian", "radial", "spiral"):
        seq_file = nom_seqs[design]
        k_nom, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
        tt = cor.TrialTrajectories(seq_file, t_adc, t_exc)
        truth = phantom.ground_truth(cfg, pd, t1, t2, TE, "square" if design == "cartesian" else "disk")
        images[f"{design}|truth"] = truth

        # Ideal baseline
        sig_ideal = bloch.simulate(pos, PD, T1, T2, k_nom, t_adc, t_exc, flips).numpy()
        img_ideal = scaled(recon_with_k(design, None if design == "cartesian" else k_nom, sig_ideal, cfg), truth)
        images[f"{design}|ideal"] = img_ideal

        def record(group, x_val, x_unit, state, img):
            a = scaled(img, truth)
            rows.append(dict(
                design=design, group=group, x_val=x_val, x_unit=x_unit, state=state,
                nrmse_pct=round(nrmse(a, truth) * 100, 3),
                ssim=round(ssim(a, truth), 4),
            ))
            return a

        # ---- 1. Gradient delay: 0, 4, 8, 12, 20, 32 us
        for us in DELAYS_US:
            tau = us * 1e-6
            k_act = tt.delayed(tau)
            sig = bloch.simulate(pos, PD, T1, T2, k_act, t_adc, t_exc, flips).numpy()
            a_unc = record("delay", us, "us", "uncorrected",
                           recon_with_k(design, None if design == "cartesian" else k_nom, sig, cfg))
            if us == 0:
                tau_hat = 0.0
            elif design == "radial":
                tau_hat, _ = cor.radial_delay_phase_slope(sig, k_nom, t_adc, 201, cfg.fov)
            else:
                found = cor.autofocus(tt.delayed, sig, cfg, 0.0, 40e-6, n_coarse=41, n_fine=15)
                tau_hat = found["consistency"]
            a_cor = record("delay", us, "us", "corrected",
                           recon_with_k(design, tt.delayed(tau_hat), sig, cfg))
            record("delay", us, "us", "ideal", img_ideal)
            if us == 20:
                images[f"{design}|delay20|uncorrected"] = a_unc
                images[f"{design}|delay20|corrected"] = a_cor
            print(f"[Exp B][{design:9s}] delay={us:2d} us | unc={rows[-3]['nrmse_pct']:.2f}% | cor={rows[-2]['nrmse_pct']:.2f}%")

        # ---- 2a. Eddy currents: sweep tau at alpha=1.0%
        for tau_ms in EDDY_TAUS_MS:
            k_act = tt.eddy(0.01, tau_ms * 1e-3)
            sig = bloch.simulate(pos, PD, T1, T2, k_act, t_adc, t_exc, flips).numpy()
            a_unc = record("eddy_tau", tau_ms, "ms", "uncorrected",
                           recon_with_k(design, None if design == "cartesian" else k_nom, sig, cfg))
            a_cor = record("eddy_tau", tau_ms, "ms", "corrected",
                           recon_with_k(design, k_act, sig, cfg))
            record("eddy_tau", tau_ms, "ms", "ideal", img_ideal)
            if tau_ms == 10:
                images[f"{design}|eddy10|uncorrected"] = a_unc
                images[f"{design}|eddy10|corrected"] = a_cor

        # ---- 2b. Eddy currents: sweep alpha at tau=10 ms
        for a_pct in EDDY_ALPHAS_PCT:
            k_act = tt.eddy(a_pct / 100.0, 10e-3)
            sig = bloch.simulate(pos, PD, T1, T2, k_act, t_adc, t_exc, flips).numpy()
            record("eddy_alpha", a_pct, "%", "uncorrected",
                   recon_with_k(design, None if design == "cartesian" else k_nom, sig, cfg))
            record("eddy_alpha", a_pct, "%", "corrected",
                   recon_with_k(design, k_act, sig, cfg))
            record("eddy_alpha", a_pct, "%", "ideal", img_ideal)

        # ---- 3. Hardware limits: tight (Gmax, Smax) vs. redesigned slower trajectory
        k_hw = imp.actual_trajectory(seq_file, t_adc, t_exc, ximp.hw_limit(*HW_TIGHT))
        sig_hw = bloch.simulate(pos, PD, T1, T2, k_hw, t_adc, t_exc, flips).numpy()
        a_hw_unc = record("hw_limit", 1, "tight", "uncorrected",
                          recon_with_k(design, None if design == "cartesian" else k_nom, sig_hw, cfg))

        k_rd, t_adc_rd, t_exc_rd, flips_rd, _ = seq_io.read_for_simulation(tight_seqs[design])
        sig_rd = bloch.simulate(pos, PD, T1, T2, k_rd, t_adc_rd, t_exc_rd, flips_rd).numpy()
        a_hw_cor = record("hw_limit", 1, "tight", "corrected",
                          recon_with_k(design, None if design == "cartesian" else k_rd, sig_rd, cfg))
        record("hw_limit", 1, "tight", "ideal", img_ideal)
        images[f"{design}|hw|uncorrected"] = a_hw_unc
        images[f"{design}|hw|corrected"] = a_hw_cor
        print(f"[Exp B][{design:9s}] hw_limit | unc={rows[-3]['nrmse_pct']:.2f}% | redesigned={rows[-2]['nrmse_pct']:.2f}%")

    csv_path = os.path.join(out_dir, "exp_b_results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez(os.path.join(out_dir, "exp_b_images.npz"), **images)
    return rows, images


def plot_results(rows, images, out_dir):
    style_axes()
    # ---- 1. Sensitivity curves: Delay, Eddy tau, Eddy alpha, HW limit
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8))
    specs = [
        ("delay", "Gradient Delay [us]"),
        ("eddy_tau", "Eddy Time Constant tau [ms] (alpha=1%)"),
        ("eddy_alpha", "Eddy Amplitude alpha [%] (tau=10 ms)"),
    ]
    for c_idx, (grp, xlabel) in enumerate(specs):
        for r_idx, (m_key, ylabel) in enumerate([("nrmse_pct", "NRMSE [%]"), ("ssim", "SSIM")]):
            ax = axes[r_idx, c_idx]
            for d in ("cartesian", "radial", "spiral"):
                for st, ls in [("uncorrected", "--"), ("corrected", "-")]:
                    sub = sorted([r for r in rows if r["design"] == d and r["group"] == grp and r["state"] == st],
                                 key=lambda x: float(x["x_val"]))
                    xs = [float(r["x_val"]) for r in sub]
                    ys = [float(r[m_key]) for r in sub]
                    lbl = f"{d.capitalize()} ({st[:3]})" if r_idx == 0 and c_idx == 0 else None
                    ax.plot(xs, ys, linestyle=ls, marker="o" if st == "corrected" else "x",
                            color=COL[d], lw=2 if st == "corrected" else 1.4, label=lbl)
            ax.set_ylabel(ylabel)
            if r_idx == 1:
                ax.set_xlabel(xlabel)
            ax.grid(True, color=GRID, lw=0.7)
    axes[0, 0].legend(fontsize=8, ncol=2, frameon=False)
    fig.suptitle("Exp B: Gradient Imperfections & Corrections — Sensitivity Curves", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exp_b_curves.png"), dpi=180)
    plt.close(fig)

    # ---- 2. Side-by-side image & error panels (Ideal / Uncorrected / Corrected) for Spiral & Radial
    cases = [
        ("radial", "delay20", "Radial — Delay 20 us"),
        ("spiral", "delay20", "Spiral — Delay 20 us"),
        ("spiral", "eddy10", "Spiral — Eddy 1%, tau=10 ms"),
        ("spiral", "hw", "Spiral — HW Limit (25 mT/m, 80 T/m/s)"),
    ]
    fig, axes = plt.subplots(len(cases), 5, figsize=(13, 2.7 * len(cases)))
    for r_idx, (d, tag, title) in enumerate(cases):
        truth = images[f"{d}|truth"]
        vmax = float(np.percentile(truth, 99.5))
        panels = [
            ("Ideal", images[f"{d}|ideal"], False),
            ("Uncorrected", images[f"{d}|{tag}|uncorrected"], False),
            ("Uncorr |Error|", np.abs(images[f"{d}|{tag}|uncorrected"] - truth), True),
            ("Corrected", images[f"{d}|{tag}|corrected"], False),
            ("Corr |Error|", np.abs(images[f"{d}|{tag}|corrected"] - truth), True),
        ]
        for c_idx, (sub_t, im, is_err) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            ax.imshow(im.T, origin="lower", cmap="inferno" if is_err else "gray",
                      vmin=0, vmax=(0.25 * vmax if is_err else vmax))
            ax.set_title(f"{sub_t}" if r_idx == 0 else sub_t, fontsize=9)
            if c_idx == 0:
                ax.set_ylabel(title, fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Exp B: Ideal vs. Uncorrected vs. Corrected Reconstructions", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "exp_b_panels.png"), dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Use sim_N=128 for fast validation")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--out-dir", default="final_results")
    args = ap.parse_args()

    cfg = dataclasses.replace(CFG, sim_N=128) if args.quick else CFG
    if args.plot_only:
        with open(os.path.join(args.out_dir, "exp_b_results.csv")) as f:
            rows = list(csv.DictReader(f))
        images = dict(np.load(os.path.join(args.out_dir, "exp_b_images.npz")))
    else:
        rows, images = run_experiments(cfg, args.out_dir)
    plot_results(rows, images, args.out_dir)


if __name__ == "__main__":
    main()
