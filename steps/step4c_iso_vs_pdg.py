"""STEP 4c: MRzero ISO (perfect spoiling) vs MRzero PDG (real spoiling), for all three designs.

Both modes simulate the same phantom and the same .seq files; only the spoiling model differs:
    iso : isochromat simulation, spoiling assumed perfect (the ground truth's assumption)
    pdg : phase distribution graph, spoiler gradients and RF phase cycling simulated as played
For each design: image error vs the ground truth for both modes, the pdg-vs-iso signal difference,
tissue intensity bias (WM, GM, CSF), simulation time of each mode, and our own engine as a reference.

Run (GPU strongly recommended; iso is slow on CPU):
    python -m steps.step4c_iso_vs_pdg
    python -m steps.step4c_iso_vs_pdg --quick       small phantom (128 x 128 spins), only to test the script
Saves step4c_iso_vs_pdg.csv and in final_results/: result4_iso_vs_pdg.png, result4_iso_vs_pdg_images.png
"""
import argparse
import csv
import dataclasses
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity

from mrisim.config import CFG
from mrisim import phantom, sequences, seq_io, bloch, recon, dcf, mr0_sim
from mrisim.gridding import KBGridder

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="128 x 128 spins instead of 256 x 256 (script test only)")
ap.add_argument("--device", choices=["cpu", "cuda"], default=mr0_sim.available_devices()[-1])
args = ap.parse_args()
cfg = dataclasses.replace(CFG, sim_N=128) if args.quick else CFG
os.makedirs("final_results", exist_ok=True)


def nrmse(img, ref):
    return float(np.linalg.norm(img - ref) / np.linalg.norm(ref))


designs = {
    "cartesian": lambda: sequences.cartesian_gre(cfg, "cartesian.seq"),
    "radial": lambda: sequences.radial_gre(cfg, 201, "radial.seq"),
    "spiral": lambda: sequences.spiral_gre(cfg, 20, 1.25, "spiral.seq")[0],
}
pd, t1, t2 = phantom.load_slice(cfg)
pos, PD, T1, T2 = phantom.spin_arrays(cfg, pd, t1, t2)
data = mr0_sim.build_data(cfg, pd, t1, t2)
f = cfg.sim_N // cfg.N
t1_lo, pd_lo = t1[::f, ::f], pd[::f, ::f]
tissues = {"WM": (pd_lo > 0) & (t1_lo < 1.0), "GM": (pd_lo > 0) & (t1_lo >= 1.2) & (t1_lo < 1.6),
           "CSF": (pd_lo > 0) & (t1_lo > 3.0)}

rows, figs = [], {}
for name, build in designs.items():
    seq_file = build()
    k, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
    sig, tim = {}, {}
    for mode in ("iso", "pdg"):
        sig[mode], t = mr0_sim.simulate(seq_file, data, args.device, mode)
        tim[mode] = t["total_s"]
        print(f"[{name}] MRzero {mode} on {args.device}: {tim[mode]:.1f} s")
    ours = bloch.simulate(pos, PD, T1, T2, k, t_adc, t_exc, flips).numpy()

    if name == "cartesian":
        rec = lambda s: recon.cartesian_ifft(s, cfg)[0]
    else:
        g = KBGridder(k, cfg); w = dcf.pipe_menon(g)
        rec = lambda s, g=g, w=w: g.recon(s, w)
    truth = phantom.ground_truth(cfg, pd, t1, t2, TE, "square" if name == "cartesian" else "disk")
    raw = {m: np.abs(rec(sig[m])) for m in ("iso", "pdg")}
    c = np.sum(raw["iso"] * truth) / np.sum(raw["iso"] ** 2)          # one common scale (fitted on iso)
    img = {m: raw[m] * c for m in raw}
    figs[name] = (truth, img["iso"], img["pdg"])

    row = dict(design=name, truth="square" if name == "cartesian" else "disk", device=args.device,
               iso_s=round(tim["iso"], 2), pdg_s=round(tim["pdg"], 2),
               nrmse_iso_pct=round(nrmse(img["iso"], truth) * 100, 2),
               nrmse_pdg_pct=round(nrmse(img["pdg"], truth) * 100, 2),
               ssim_iso=round(structural_similarity(truth, img["iso"], data_range=truth.max()), 3),
               ssim_pdg=round(structural_similarity(truth, img["pdg"], data_range=truth.max()), 3),
               pdg_vs_iso_signal_pct=round(nrmse(np.abs(sig["pdg"]), np.abs(sig["iso"])) * 100, 2),
               iso_vs_our_engine_complex_pct=round(nrmse(sig["iso"], ours) * 100, 3))
    for tn, m in tissues.items():
        row[f"{tn}_iso_pct"] = round((img["iso"][m].mean() / truth[m].mean() - 1) * 100, 2)
        row[f"{tn}_pdg_pct"] = round((img["pdg"][m].mean() / truth[m].mean() - 1) * 100, 2)
    rows.append(row)
    print(f"[{name}] NRMSE vs truth: iso {row['nrmse_iso_pct']} %, pdg {row['nrmse_pdg_pct']} % | "
          f"iso vs our engine {row['iso_vs_our_engine_complex_pct']} % (complex)")

with open("step4c_iso_vs_pdg.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)

# ------------------------------------------------------------------ plots
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C = {"iso": "#2a78d6", "pdg": "#eb6834"}
LAB = {"iso": "MRzero iso (perfect spoiling)", "pdg": "MRzero PDG (real spoiling)"}
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
names = [r["design"].capitalize() for r in rows]
x, W = np.arange(len(rows)), 0.36


def grouped(ax, key_fmt, ylabel, fmt, log=False):
    for mode, off in (("iso", -W / 2), ("pdg", W / 2)):
        vals = [r[key_fmt.format(mode)] for r in rows]
        b = ax.bar(x + off, vals, W, color=C[mode], edgecolor=SURFACE, linewidth=2, label=LAB[mode], zorder=3)
        for rect, v in zip(b, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v * (1.06 if log else 1), fmt.format(v),
                    ha="center", va="bottom", fontsize=9, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0); ax.tick_params(length=0)
    if log:
        ax.set_yscale("log")


fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
grouped(ax[0], "nrmse_{}_pct", "NRMSE vs ground truth (%)", "{:.2f}")
ax[0].set_title("Image error", loc="left", fontsize=11.5)
grouped(ax[1], "ssim_{}", "SSIM vs ground truth", "{:.3f}"); ax[1].set_ylim(0.7, 1.03)
ax[1].set_title("Structural similarity (axis starts at 0.7)", loc="left", fontsize=11.5)
grouped(ax[2], "{}_s", f"Simulation time on {args.device} (s, log)", "{:.1f} s", log=True)
ax[2].set_title("Simulation time", loc="left", fontsize=11.5)
fig.suptitle("MRzero iso vs PDG: same phantom and sequences, perfect vs real spoiling", x=0.01, ha="left", fontsize=12.5)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(0.99, 0.99))
fig.text(0.01, 0.01, "Truth: square k-space for Cartesian, disk for radial and spiral. One common intensity scale "
         "per design (fitted on iso), so spoiling-induced intensity changes stay visible.", fontsize=9, color=INK2)
plt.tight_layout(rect=(0, 0.05, 1, 0.95)); plt.savefig("final_results/result4_iso_vs_pdg.png", dpi=150)

fig, ax = plt.subplots(len(rows), 4, figsize=(15, 3.7 * len(rows)))
for i, (name, (truth, iso, pdg)) in enumerate(figs.items()):
    lim = 0.1 * truth.max()
    ax[i, 0].imshow(truth.T, cmap="gray", origin="lower", vmax=truth.max()); ax[i, 0].set_title(f"{name}: ground truth")
    ax[i, 1].imshow(iso.T, cmap="gray", origin="lower", vmax=truth.max())
    ax[i, 1].set_title(f"{name}: MRzero iso\nNRMSE {rows[i]['nrmse_iso_pct']} %")
    ax[i, 2].imshow(pdg.T, cmap="gray", origin="lower", vmax=truth.max())
    ax[i, 2].set_title(f"{name}: MRzero PDG\nNRMSE {rows[i]['nrmse_pdg_pct']} %")
    ax[i, 3].imshow((pdg - iso).T, cmap="bwr", origin="lower", vmin=-lim, vmax=lim)
    ax[i, 3].set_title("PDG minus iso (±10 %)\n= effect of real spoiling")
    for a in ax[i]: a.axis("off")
plt.tight_layout(); plt.savefig("final_results/result4_iso_vs_pdg_images.png", dpi=100)
print("saved step4c_iso_vs_pdg.csv, final_results/result4_iso_vs_pdg.png, result4_iso_vs_pdg_images.png")
