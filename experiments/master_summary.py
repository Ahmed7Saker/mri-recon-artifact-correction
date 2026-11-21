"""Build master_summary.csv and master_dashboard.png from all experiment CSVs in final_results/."""
import argparse
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {"cartesian": "#2a78d6", "radial": "#eb6834", "spiral": "#1baf7a"}


def load_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="final_results")
    args = ap.parse_args()
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    summary = []

    # Exp A: Baseline vs 2x accelerated
    for r in load_csv(os.path.join(out_dir, "exp_a_sampling.csv")):
        if (r["design"] == "cartesian" and r["param_val"] in ("128", "64")) or \
           (r["design"] == "radial" and r["param_val"] in ("202", "64")) or \
           (r["design"] == "spiral" and r["param_val"] in ("8", "2")):
            summary.append(dict(experiment="Exp A: Sampling", design=r["design"],
                                condition=f"{r['param_name']}={r['param_val']}",
                                nrmse_pct=r["nrmse_pct"], ssim=r["ssim"], psnr_db=r["psnr_db"]))

    # Exp B: Delay 20 us, Eddy 1%/10ms, HW limit
    for r in load_csv(os.path.join(out_dir, "exp_b_results.csv")):
        if (r["group"] == "delay" and r["x_val"] == "20" and r["state"] in ("uncorrected", "corrected")) or \
           (r["group"] == "eddy_tau" and r["x_val"] == "10" and r["state"] in ("uncorrected", "corrected")) or \
           (r["group"] == "hw_limit" and r["state"] in ("uncorrected", "corrected")):
            summary.append(dict(experiment="Exp B: Imperfections", design=r["design"],
                                condition=f"{r['group']} ({r['state']})",
                                nrmse_pct=r["nrmse_pct"], ssim=r["ssim"], psnr_db=""))

    # Exp C: DCF + Recon
    for r in load_csv(os.path.join(out_dir, "exp_c_dcf_recon.csv")):
        if r["recon_method"] == "gridding_fft":
            summary.append(dict(experiment="Exp C: DCF", design=r["design"],
                                condition=f"{r['dcf_method']} (gridding)",
                                nrmse_pct=r["nrmse_pct"], ssim=r["ssim"], psnr_db=r["psnr_db"]))

    # Exp D: Noise 20 dB
    for r in load_csv(os.path.join(out_dir, "exp_d_noise.csv")):
        if r["snr_db"] in ("40", "20", "10"):
            summary.append(dict(experiment="Exp D: Noise", design=r["design"],
                                condition=f"SNR={r['snr_db']} dB",
                                nrmse_pct=r["nrmse_pct"], ssim=r["ssim"], psnr_db=r["psnr_db"]))

    # Exp E: B0 100 Hz
    for r in load_csv(os.path.join(out_dir, "exp_e_off_resonance.csv")):
        if r["peak_hz"] == "100":
            summary.append(dict(experiment="Exp E: B0 100Hz", design=r["design"],
                                condition=r["state"],
                                nrmse_pct=r["nrmse_pct"], ssim=r["ssim"], psnr_db=r["psnr_db"]))

    # Exp F: Motion 4 mm/deg
    for r in load_csv(os.path.join(out_dir, "exp_f_motion.csv")):
        if float(r["motion_mm_deg"]) in (2.0, 4.0):
            summary.append(dict(experiment="Exp F: Motion", design=r["design"],
                                condition=f"{r['motion_mm_deg']} mm/deg",
                                nrmse_pct=r["nrmse_pct"], ssim=r["ssim"], psnr_db=r["psnr_db"]))

    # Exp H: Iterative CG
    for r in load_csv(os.path.join(out_dir, "exp_h_iterative.csv")):
        summary.append(dict(experiment="Exp H: Iterative", design=r["design"],
                            condition=f"{r['case']} ({r['method']})",
                            nrmse_pct=r["nrmse_pct"], ssim=r["ssim"], psnr_db=r["psnr_db"]))

    if summary:
        out_csv = os.path.join(out_dir, "master_summary.csv")
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)
        print(f"[Master] Saved {out_csv} ({len(summary)} rows)")

    # Dashboard plot: 2x2 executive comparison across key stress tests
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    designs = ("cartesian", "radial", "spiral")
    x = np.arange(len(designs))

    def bar_panel(ax, title, data_pairs):
        w = 0.35
        for idx, (lbl, vals, color) in enumerate(data_pairs):
            ax.bar(x + (idx - (len(data_pairs) - 1) / 2) * w, vals, width=w, label=lbl, color=color)
        ax.set_xticks(x)
        ax.set_xticklabels([d.capitalize() for d in designs])
        ax.set_ylabel("NRMSE [%]")
        ax.set_title(title, fontweight="bold")
        ax.legend(frameon=False, fontsize=8.5)
        ax.grid(True, axis="y", color=GRID, lw=0.7)

    # Panel 1: Delay 20 us (Uncorr vs Corr)
    exp_b = load_csv(os.path.join(out_dir, "exp_b_results.csv"))
    if exp_b:
        unc = [float(next(r["nrmse_pct"] for r in exp_b if r["design"] == d and r["group"] == "delay" and r["x_val"] == "20" and r["state"] == "uncorrected")) for d in designs]
        cor = [float(next(r["nrmse_pct"] for r in exp_b if r["design"] == d and r["group"] == "delay" and r["x_val"] == "20" and r["state"] == "corrected")) for d in designs]
        bar_panel(axes[0, 0], "Gradient Delay (20 us): Uncorrected vs. Corrected",
                  [("Uncorrected", unc, "#eb6834"), ("Corrected", cor, "#1baf7a")])

    # Panel 2: Noise (20 dB vs 10 dB)
    exp_d = load_csv(os.path.join(out_dir, "exp_d_noise.csv"))
    if exp_d:
        n20 = [float(next(r["nrmse_pct"] for r in exp_d if r["design"] == d and r["snr_db"] == "20")) for d in designs]
        n10 = [float(next(r["nrmse_pct"] for r in exp_d if r["design"] == d and r["snr_db"] == "10")) for d in designs]
        bar_panel(axes[0, 1], "Noise Sensitivity (SNR 20 dB vs. 10 dB)",
                  [("SNR 20 dB", n20, "#2a78d6"), ("SNR 10 dB", n10, "#7b61ff")])

    # Panel 3: B0 100 Hz (Uncorr vs Corr)
    exp_e = load_csv(os.path.join(out_dir, "exp_e_off_resonance.csv"))
    if exp_e:
        u100 = [float(next(r["nrmse_pct"] for r in exp_e if r["design"] == d and r["peak_hz"] == "100" and r["state"] == "uncorrected")) for d in designs]
        c100 = [float(next(r["nrmse_pct"] for r in exp_e if r["design"] == d and r["peak_hz"] == "100" and r["state"] == "corrected")) for d in designs]
        bar_panel(axes[1, 0], "B0 Off-Resonance (100 Hz): Uncorrected vs. Corrected",
                  [("Uncorrected", u100, "#eb6834"), ("Corrected", c100, "#1baf7a")])

    # Panel 4: Motion (2 mm/deg vs 4 mm/deg)
    exp_f = load_csv(os.path.join(out_dir, "exp_f_motion.csv"))
    if exp_f:
        m2 = [float(next(r["nrmse_pct"] for r in exp_f if r["design"] == d and float(r["motion_mm_deg"]) == 2.0)) for d in designs]
        m4 = [float(next(r["nrmse_pct"] for r in exp_f if r["design"] == d and float(r["motion_mm_deg"]) == 4.0)) for d in designs]
        bar_panel(axes[1, 1], "Rigid Motion Robustness (2 vs. 4 mm/deg)",
                  [("2 mm / 2 deg", m2, "#2a78d6"), ("4 mm / 4 deg", m4, "#eb6834")])

    fig.suptitle("Master Summary Dashboard — Non-Cartesian MRI Simulation Framework", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "master_dashboard.png"), dpi=180)
    plt.close(fig)
    print(f"[Master] Saved {os.path.join(out_dir, 'master_dashboard.png')}")


if __name__ == "__main__":
    main()
