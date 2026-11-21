"""FINAL RESULT 1: the three designs against the ground truth, with perfect spoiling and with real spoiling.

Builds the final table and plots from step4b_pdg_vs_truth.csv (no new simulation).
Run step4b_pdg_vs_truth.py first, then:   python -m steps.final_result1

Saves in final_results/:
    result1_table.csv          6 rows: 3 designs x {perfect spoiling, real spoiling (MRzero PDG)}; NRMSE, SSIM, PSNR
    result1_error.png          NRMSE and SSIM against the ground truth
    result1_tissue_bias.png    mean intensity error per tissue (WM, GM, CSF)
    result1_images.png         copy of the image grid from step 4b
"""
import csv
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mrisim.config import CFG
from mrisim.quality import reference_truths, psnr_from_nrmse

os.makedirs("final_results", exist_ok=True)
src = list(csv.DictReader(open("step4b_pdg_vs_truth.csv")))

# ------------------------------------------------------------------ tidy table
SPOIL = {"ideal": "perfect spoiling (our engine = MRzero iso)", "pdg": "real spoiling (MRzero PDG)"}
T = reference_truths(CFG)                                     # for PSNR (same truth as the NRMSE)
rows = []
for r in src:
    for key, label in SPOIL.items():
        rows.append(dict(design=r["design"], spoiling=label, truth=r["truth"],
                         nrmse_pct=float(r[f"nrmse_{key}_pct"]), ssim=float(r[f"ssim_{key}"]),
                         psnr_db=round(psnr_from_nrmse(r[f"nrmse_{key}_pct"], T[f"{r['design']}|{r['truth']}"]), 2),
                         WM_bias_pct=float(r[f"WM_{key}_vs_truth_pct"]),
                         GM_bias_pct=float(r[f"GM_{key}_vs_truth_pct"]),
                         CSF_bias_pct=float(r[f"CSF_{key}_vs_truth_pct"])))
with open("final_results/result1_table.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)

# ------------------------------------------------------------------ style (validated 2-slot palette)
C = {"ideal": "#2a78d6", "pdg": "#eb6834"}                    # blue = perfect, orange = real spoiling
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
designs = [r["design"] for r in src]
x = np.arange(len(designs))
W = 0.36
legend_labels = {"ideal": "Perfect spoiling", "pdg": "Real spoiling (MRzero PDG)"}


def bars(ax, values, key, offset, fmt):
    b = ax.bar(x + offset, values, W, color=C[key], edgecolor=SURFACE, linewidth=2, label=legend_labels[key], zorder=3)
    for rect, v in zip(b, values):                           # value labels in text ink, not series colour
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height(), fmt.format(v),
                ha="center", va="bottom", fontsize=10, color=INK2)


def style(ax, ylabel):
    ax.set_xticks(x); ax.set_xticklabels([d.capitalize() for d in designs])
    ax.set_ylabel(ylabel); ax.grid(axis="y", color=GRID, lw=0.8, zorder=0); ax.tick_params(length=0)


# ------------------------------------------------------------------ figure 1: NRMSE and SSIM
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
bars(ax[0], [float(r["nrmse_ideal_pct"]) for r in src], "ideal", -W / 2, "{:.2f}")
bars(ax[0], [float(r["nrmse_pdg_pct"]) for r in src], "pdg", W / 2, "{:.2f}")
style(ax[0], "NRMSE vs ground truth (%)")
ax[0].set_title("Image error: real spoiling hurts Cartesian and spiral most", loc="left", fontsize=12)
bars(ax[1], [float(r["ssim_ideal"]) for r in src], "ideal", -W / 2, "{:.3f}")
bars(ax[1], [float(r["ssim_pdg"]) for r in src], "pdg", W / 2, "{:.3f}")
style(ax[1], "SSIM vs ground truth"); ax[1].set_ylim(0.7, 1.02)
ax[1].set_title("Structural similarity (axis starts at 0.7)", loc="left", fontsize=12)
ax[0].legend(frameon=False, loc="upper right")
fig.text(0.01, 0.01, "Truth: square k-space for Cartesian, disk for radial and spiral. 128x128 BrainWeb slice, "
         "spoiled GRE, TR 10 ms, flip 15 deg.", fontsize=9, color=INK2)
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig("final_results/result1_error.png", dpi=150)

# ------------------------------------------------------------------ figure 2: tissue intensity bias
fig, ax = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
tissues = ["WM", "GM", "CSF"]
xt = np.arange(3)
lim = max(abs(float(r[f"{t}_{k}_vs_truth_pct"])) for r in src for t in tissues for k in C) * 1.25
for j, r in enumerate(src):
    for key, off in (("ideal", -W / 2), ("pdg", W / 2)):
        v = [float(r[f"{t}_{key}_vs_truth_pct"]) for t in tissues]
        b = ax[j].bar(xt + off, v, W, color=C[key], edgecolor=SURFACE, linewidth=2,
                      label=legend_labels[key], zorder=3)
        for rect, val in zip(b, v):
            ax[j].text(rect.get_x() + rect.get_width() / 2, val + (0.15 if val >= 0 else -0.15),
                       f"{val:+.1f}", ha="center", va="bottom" if val >= 0 else "top", fontsize=9, color=INK2)
    ax[j].axhline(0, color=INK2, lw=1, zorder=4)
    ax[j].set_xticks(xt); ax[j].set_xticklabels(["White matter", "Grey matter", "CSF"])
    ax[j].set_ylim(-lim, lim); ax[j].grid(axis="y", color=GRID, lw=0.8, zorder=0); ax[j].tick_params(length=0)
    ax[j].set_title(r["design"].capitalize(), loc="left", fontsize=12)
ax[0].set_ylabel("Mean intensity vs truth (%)")
ax[1].legend(frameon=False, loc="lower right")
fig.suptitle("Real spoiling shifts tissue contrast in Cartesian; spiral brightens CSF even with perfect spoiling",
             x=0.01, ha="left", fontsize=12)
plt.tight_layout(); plt.savefig("final_results/result1_tissue_bias.png", dpi=150)

if os.path.exists("step4b_pdg_vs_truth.png"):
    shutil.copy("step4b_pdg_vs_truth.png", "final_results/result1_images.png")
print("saved final_results/result1_table.csv, result1_error.png, result1_tissue_bias.png, result1_images.png")
