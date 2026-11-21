"""FINAL RESULT 6 (bonus): B0 off-resonance, uncorrected and corrected with a known field map.

Builds the table and plots from step7_results.csv and step7_images.npz (no new simulation).
Run step7_off_resonance.py first, then:   python -m steps.final_result6

Saves in final_results/:
    result6_table.csv      every run: design, peak off-resonance, uncorrected / corrected, NRMSE, SSIM, PSNR
    result6_curves.png     NRMSE and PSNR vs peak off-resonance, one colour per design
    result6_images.png     field map, and every design at 200 Hz: uncorrected / corrected
"""
import csv
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("final_results", exist_ok=True)
shutil.copy("step7_results.csv", "final_results/result6_table.csv")
rows = list(csv.DictReader(open("step7_results.csv")))
for r in rows:
    for c in ("peak_hz", "nrmse_pct", "ssim", "psnr_db", "readout_ms"):
        r[c] = float(r[c])

COL = {"cartesian": "#2a78d6", "radial": "#eb6834", "spiral": "#1baf7a"}
MARK = {"cartesian": "o", "radial": "s", "spiral": "^"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
designs = ["cartesian", "radial", "spiral"]
readout = {d: next(r["readout_ms"] for r in rows if r["design"] == d) for d in designs}

# ---------------------------------------------- curves
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
for j, (key, ylabel) in enumerate([("nrmse_pct", "NRMSE vs ground truth (%)"), ("psnr_db", "PSNR (dB)")]):
    for d in designs:
        for state, ls, lw in (("uncorrected", "--", 1.6), ("corrected", "-", 2.2)):
            pts = sorted((r["peak_hz"], r[key]) for r in rows if r["design"] == d and r["state"] == state)
            label = f"{d.capitalize()} ({readout[d]:.2f} ms readout), {state}"
            ax[j].plot(*zip(*pts), color=COL[d], ls=ls, lw=lw, marker=MARK[d], ms=7, mec=SURFACE, mew=1.5,
                       label=label, zorder=3)
    ax[j].set_xlabel("Peak off-resonance in the head (Hz)   [128 Hz = 1 ppm at 3 T]")
    ax[j].set_ylabel(ylabel); ax[j].grid(color=GRID, lw=0.8, zorder=0); ax[j].tick_params(length=0)
ax[0].set_title("Error grows with off-resonance x readout length", loc="left", fontsize=11.5)
ax[1].set_title("Dashed: uncorrected   solid: corrected with the field map", loc="left", fontsize=11.5)
ax[0].legend(frameon=False, fontsize=8.5)
fig.text(0.01, 0.01, "Perfect spoiling; field map assumed measured exactly (frequency-segmented reconstruction, "
         "10 Hz steps). Truth unchanged: off-resonance only adds phase.", fontsize=9, color=INK2)
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig("final_results/result6_curves.png", dpi=150)

# ---------------------------------------------- images
if os.path.exists("step7_images.npz"):
    st = np.load("step7_images.npz")
    peak = 200
    fig, ax = plt.subplots(3, 3, figsize=(12, 12))
    for i, d in enumerate(designs):
        truth = st[f"{d}|truth"]
        for j, (state, label) in enumerate([("truth", "Ground truth"), ("uncorrected", f"{peak} Hz, uncorrected"),
                                            ("corrected", f"{peak} Hz, corrected")]):
            if state == "truth":
                img = truth
                if i == 0:
                    m = np.where(st["mask"], st["b0_map_1hz"] * peak, np.nan)
                    a = ax[i, j]; im = a.imshow(m.T, origin="lower", cmap="RdBu_r", vmin=-peak, vmax=peak)
                    a.set_title(f"Field map (peak {peak} Hz)", fontsize=10.5); a.axis("off")
                    plt.colorbar(im, ax=a, fraction=0.046, label="Hz")
                    continue
            else:
                img = st[f"{d}|{peak}|{state}"]
            nr = next((r["nrmse_pct"] for r in rows if r["design"] == d and r["peak_hz"] == peak
                       and r["state"] == state), None)
            ax[i, j].imshow(img.T, cmap="gray", origin="lower", vmax=truth.max())
            ax[i, j].set_title(f"{d.capitalize()}: {label}" + (f"\nNRMSE {nr:.2f} %" if nr is not None else ""),
                               fontsize=10.5)
            ax[i, j].axis("off")
    plt.tight_layout(); plt.savefig("final_results/result6_images.png", dpi=110)
print("saved final_results/result6_table.csv, result6_curves.png, result6_images.png")
