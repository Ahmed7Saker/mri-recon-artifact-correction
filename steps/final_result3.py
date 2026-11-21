"""FINAL RESULT 3 (phase A): the three designs compared on ideal hardware.

Builds the table and plots from saved run tables (no new simulation):
    runs/colab_a100/step4_comparison.csv   step4_compare.py on the Colab A100 (MRzero PDG; scan times, PSF,
                                           our engine's GPU time)
    runs/colab_a100/step4_cpu_vs_gpu.csv   MRzero simulation time on CPU and GPU
    runs/cpu_local/step4_comparison_torch_engine.csv
                                           first step 4 version (our engine, perfect spoiling, CPU):
                                           image error vs square and disk truth, our engine's CPU time
Run:  python -m steps.final_result3

Saves in final_results/:
    result3_table.csv           one row per design with every phase A number
    result3_scan_time.png       acquisition time and echo time
    result3_compute_time.png    simulation time: MRzero vs our engine, CPU vs A100 GPU (log scale)
    result3_quality.png         image error vs square and disk truth, and PSF width
"""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mrisim.config import CFG
from mrisim.quality import reference_truths, psnr_from_nrmse

os.makedirs("final_results", exist_ok=True)
read = lambda f: {r["design"]: r for r in csv.DictReader(open(f))}
gpu = read("runs/colab_a100/step4_comparison.csv")
cpu_torch = read("runs/cpu_local/step4_comparison_torch_engine.csv")
mr0_t = {(r["design"], r["device"]): float(r["total_s"]) for r in csv.DictReader(open("runs/colab_a100/step4_cpu_vs_gpu.csv"))}
designs = ["cartesian", "radial", "spiral"]
f = lambda d, src, c: float(src[d][c]) if src[d][c] not in ("", None) else None

# ------------------------------------------------------------------ table
T = reference_truths(CFG)                                     # PSNR from the NRMSE and the same truth
psnr = lambda d, c, shape: (round(psnr_from_nrmse(cpu_torch[d][c], T[f"{d}|{shape}"]), 2)
                            if cpu_torch[d][c] not in ("", None) else None)
rows = []
for d in designs:
    rows.append(dict(
        design=d, readouts=int(gpu[d]["readouts"]), readout_ms=f(d, gpu, "readout_ms"), TE_ms=f(d, gpu, "TE_ms"),
        acquisition_s=f(d, gpu, "acq_s"), total_with_dummies_s=f(d, gpu, "total_scan_s"),
        nrmse_vs_square_truth_pct=f(d, cpu_torch, "nrmse_square"), ssim_vs_square_truth=f(d, cpu_torch, "ssim_square"),
        nrmse_vs_disk_truth_pct=f(d, cpu_torch, "nrmse_disk"),
        psnr_vs_square_truth_db=psnr(d, "nrmse_square", "square"), psnr_vs_disk_truth_db=psnr(d, "nrmse_disk", "disk"),
        psf_fwhm_x_mm=f(d, gpu, "fwhm_x_mm"), psf_fwhm_diag_mm=f(d, gpu, "fwhm_diag_mm"),
        mrzero_cpu_s=mr0_t[(d, "cpu")], mrzero_gpu_s=mr0_t[(d, "cuda")],
        our_engine_cpu_s=f(d, cpu_torch, "sim_s"), our_engine_gpu_s=f(d, gpu, "torch_engine_s"),
        mrzero_gpu_speedup=round(mr0_t[(d, "cpu")] / mr0_t[(d, "cuda")], 1),
        recon_s=f(d, gpu, "recon_s")))
with open("final_results/result3_table.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# ------------------------------------------------------------------ style
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"          # validated categorical order
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
names = [d.capitalize() for d in designs]
x = np.arange(3)


def label_bars(ax, bars, fmt, log=False):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h * (1.08 if log else 1) + (0 if log else 0.01 * ax.get_ylim()[1]),
                fmt.format(h), ha="center", va="bottom", fontsize=9, color=INK2)


def tidy(ax, ylabel):
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0); ax.tick_params(length=0)


# ------------------------------------------------------------------ figure 1: scan time and TE
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
b = ax[0].bar(x, [r["acquisition_s"] for r in rows], 0.55, color=S1, edgecolor=SURFACE, linewidth=2, zorder=3)
tidy(ax[0], "Acquisition time (s)"); label_bars(ax[0], b, "{:.2f} s")
ax[0].set_title("Spiral acquires 6x faster than Cartesian, 10x faster than radial", loc="left", fontsize=11.5)
b = ax[1].bar(x, [r["TE_ms"] for r in rows], 0.55, color=S1, edgecolor=SURFACE, linewidth=2, zorder=3)
tidy(ax[1], "Echo time TE (ms)"); label_bars(ax[1], b, "{:.2f} ms")
ax[1].set_title("Spiral starts at the k-space centre: 10x shorter TE", loc="left", fontsize=11.5)
fig.text(0.01, 0.01, "Readouts: Cartesian 128, radial 201, spiral 20 interleaves; TR 10 ms. Plus 150 dummy "
         "pulses (1.5 s) for every design to reach steady state.", fontsize=9, color=INK2)
plt.tight_layout(rect=(0, 0.05, 1, 1)); plt.savefig("final_results/result3_scan_time.png", dpi=150)

# ------------------------------------------------------------------ figure 2: compute time
fig, ax = plt.subplots(figsize=(11, 4.8))
series = [("MRzero, CPU", "mrzero_cpu_s", S1), ("MRzero, A100", "mrzero_gpu_s", S2),
          ("Our engine, CPU", "our_engine_cpu_s", S3), ("Our engine, A100", "our_engine_gpu_s", S4)]
W = 0.2
for i, (lab, key, col) in enumerate(series):
    vals = [r[key] for r in rows]
    b = ax.bar(x + (i - 1.5) * W, vals, W, color=col, edgecolor=SURFACE, linewidth=2, label=lab, zorder=3)
    label_bars(ax, b, "{:g} s", log=True)
ax.set_yscale("log"); tidy(ax, "Simulation time (s, log scale)")
ax.set_ylim(0.05, 600)
ax.set_title("Simulation time: the A100 speeds MRzero up 5-33x; our engine runs in 0.1-0.2 s on it",
             loc="left", fontsize=11.5)
ax.legend(frameon=False, ncol=4, loc="upper left")
fig.text(0.01, 0.01, "Same phantom (28,611 spins) and sequences. CPU times from different machines "
         "(Colab CPU for MRzero, local CPU for our engine). MRzero = PDG mode.", fontsize=9, color=INK2)
plt.tight_layout(rect=(0, 0.05, 1, 1)); plt.savefig("final_results/result3_compute_time.png", dpi=150)

# ------------------------------------------------------------------ figure 3: quality
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
W = 0.36
b1 = ax[0].bar(x - W / 2, [r["nrmse_vs_square_truth_pct"] for r in rows], W, color=S1, edgecolor=SURFACE,
               linewidth=2, label="vs square truth (same for all)", zorder=3)
disk = [r["nrmse_vs_disk_truth_pct"] for r in rows]
b2 = ax[0].bar((x + W / 2)[1:], disk[1:], W, color=S2, edgecolor=SURFACE, linewidth=2,
               label="vs disk truth (what a disk of k-space can give)", zorder=3)
tidy(ax[0], "NRMSE (%)"); ax[0].set_ylim(0, 2.6)
label_bars(ax[0], b1, "{:.2f}"); label_bars(ax[0], b2, "{:.2f}")
ax[0].legend(frameon=False, loc="upper left")
ax[0].set_title("Most radial/spiral error is the missing k-space corners", loc="left", fontsize=11.5)
b1 = ax[1].bar(x - W / 2, [r["psf_fwhm_x_mm"] for r in rows], W, color=S1, edgecolor=SURFACE, linewidth=2,
               label="along x", zorder=3)
b2 = ax[1].bar(x + W / 2, [r["psf_fwhm_diag_mm"] for r in rows], W, color=S2, edgecolor=SURFACE, linewidth=2,
               label="diagonal", zorder=3)
tidy(ax[1], "PSF width, FWHM (mm)"); ax[1].set_ylim(0, 2.9)
label_bars(ax[1], b1, "{:.2f}"); label_bars(ax[1], b2, "{:.2f}")
ax[1].legend(frameon=False, loc="upper left", ncol=2)
ax[1].set_title("Cartesian resolves finest; radial and spiral are isotropic", loc="left", fontsize=11.5)
fig.text(0.01, 0.01, "Perfect spoiling, reconstruction with Pipe-Menon density compensation. "
         "Pixel size 1.72 mm. PSF: one white-matter spin at the centre.", fontsize=9, color=INK2)
plt.tight_layout(rect=(0, 0.05, 1, 1)); plt.savefig("final_results/result3_quality.png", dpi=150)
print("saved final_results/result3_table.csv, result3_scan_time.png, result3_compute_time.png, result3_quality.png")
