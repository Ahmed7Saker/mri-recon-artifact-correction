"""FINAL RESULT 2: how each gradient imperfection damages each design (phase B).

Builds the table and plots from step5_results.csv and step5_images.npz (no new simulation).
Run step5_imperfections.py first, then:   python -m steps.final_result2

Saves in final_results/:
    result2_table.csv         every run: design, imperfection, severity, trajectory error, image error (NRMSE,
                              SSIM, PSNR)
    result2_curves.png        image error vs severity, one panel per imperfection, one line per design
    result2_slew_tradeoff.png spiral designed for different slew limits: readout time vs image error
    result2_amp_redesign.png  all designs built for a lower max gradient: timing vs image error
    result2_images.png        example artifacts: each design at one severity of each imperfection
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
rows = list(csv.DictReader(open("step5_results.csv")))
T = reference_truths(CFG)                                     # PSNR from the NRMSE and the same truth
for r in rows:
    t = T[f"{r['design']}|{'square' if r['design'] == 'cartesian' else 'disk'}"]
    r["psnr_db"] = round(psnr_from_nrmse(r["nrmse_pct"], t), 2)
    r["psnr_oracle_db"] = round(psnr_from_nrmse(r["nrmse_oracle_pct"], t), 2)
with open("final_results/result2_table.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
for r in rows:
    for c in ("severity", "traj_err_rms_dk", "nrmse_pct", "ssim", "nrmse_oracle_pct", "readout_ms"):
        r[c] = float(r[c])
    r["tr_block_ms"] = float(r["tr_block_ms"]) if r.get("tr_block_ms") not in ("", None) else None

# validated 3-slot categorical palette (blue, orange, aqua), fixed per design
COL = {"cartesian": "#2a78d6", "radial": "#eb6834", "spiral": "#1baf7a"}
MARK = {"cartesian": "o", "radial": "s", "spiral": "^"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
designs = ["cartesian", "radial", "spiral"]
base = {r["design"]: r for r in rows if r["experiment"] == "baseline"}


def series(design, exp):
    start = {"slew_hw": 150.0, "amp_hw": 40.0}.get(exp, 0.0)   # where "no imperfection" sits on the x axis
    pts = [(start, base[design]["nrmse_pct"])]
    pts += [(r["severity"], r["nrmse_pct"]) for r in rows if r["design"] == design and r["experiment"] == exp]
    return sorted(pts)


panels = [("delay", "Gradient delay (us)", "Delay: radial and spiral degrade, Cartesian is immune"),
          ("eddy_short", "Eddy-current strength (%), tau = 0.1 ms", "Short eddy currents"),
          ("eddy_long", "Eddy-current strength (%), tau = 1 ms", "Long eddy currents"),
          ("slew_hw", "Hardware slew limit (T/m/s)", "Hardware slower than the design"),
          ("amp_hw", "Hardware amplitude limit (mT/m)", "Hardware weaker than the design")]
fig, axes = plt.subplots(1, 5, figsize=(23, 4.8), sharey=False)
for ax, (exp, xlabel, title) in zip(axes, panels):
    for d in designs:
        p = np.array(series(d, exp))
        if len(p) > 1:
            ax.plot(p[:, 0], p[:, 1], color=COL[d], marker=MARK[d], lw=2, ms=8, mec=SURFACE, mew=2,
                    label=d.capitalize(), zorder=3)
    ax.set_xlabel(xlabel); ax.set_title(title, loc="left", fontsize=11.5)
    ax.grid(color=GRID, lw=0.8, zorder=0); ax.tick_params(length=0)
    if exp in ("slew_hw", "amp_hw"):
        ax.invert_xaxis()                                     # left = fine (design limit), right = more severe
axes[0].set_ylabel("NRMSE vs ground truth (%)")
axes[0].legend(frameon=False)
fig.text(0.01, 0.01, "Simulated with the actual (distorted) trajectory, reconstructed with the planned one. "
         "Perfect spoiling; same truth as result 1.", fontsize=9, color=INK2)
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig("final_results/result2_curves.png", dpi=150)

# ---------------------------------------------- spiral slew trade-off
red = sorted([r for r in rows if r["experiment"] == "spiral_redesign"], key=lambda r: r["severity"])
if red:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    s = [r["severity"] for r in red]
    ax[0].plot(s, [r["readout_ms"] for r in red], color=COL["spiral"], marker="^", lw=2, ms=8, mec=SURFACE, mew=2)
    ax[0].set_xlabel("Design max slew (T/m/s)"); ax[0].set_ylabel("Readout per interleave (ms)")
    ax[0].set_title("A slower slew limit means a longer readout", loc="left", fontsize=11.5)
    ax[1].plot(s, [r["nrmse_pct"] for r in red], color=COL["spiral"], marker="^", lw=2, ms=8, mec=SURFACE, mew=2)
    ax[1].set_xlabel("Design max slew (T/m/s)"); ax[1].set_ylabel("NRMSE vs disk truth (%)")
    ax[1].set_title("...but designing within the limit keeps the image correct", loc="left", fontsize=11.5)
    for a in ax:
        a.grid(color=GRID, lw=0.8); a.tick_params(length=0)
    plt.tight_layout(); plt.savefig("final_results/result2_slew_tradeoff.png", dpi=150)

# ---------------------------------------------- amplitude limit: honest redesign of every design
amp = [r for r in rows if r["experiment"] == "amp_redesign"]
if amp:
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for d in designs:
        red = sorted([r for r in amp if r["design"] == d], key=lambda r: -r["severity"])
        g = [40.0] + [r["severity"] for r in red]
        # Cartesian and radial share the same timing: draw Cartesian wider underneath so both stay visible
        wide = d == "cartesian"
        kw = dict(color=COL[d], marker=MARK[d], lw=6 if wide else 2, ms=12 if wide else 8, mec=SURFACE, mew=2,
                  label="Cartesian (same timing as radial)" if wide else d.capitalize())
        ax[0].plot(g, [base[d]["readout_ms"]] + [r["readout_ms"] for r in red], **kw)
        ax[1].plot([r["severity"] for r in red], [r["tr_block_ms"] for r in red], **kw)
        ax[2].plot(g, [base[d]["nrmse_pct"]] + [r["nrmse_pct"] for r in red], **kw)
    ax[0].set_ylabel("Readout per TR (ms)")
    ax[0].set_title("Only spiral's readout gets longer", loc="left", fontsize=11.5)
    ax[1].set_ylabel("Time the TR's blocks need (ms)")
    ax[1].set_title("Prephasers and spoilers stretch for all", loc="left", fontsize=11.5)
    ax[2].set_ylabel("NRMSE vs ground truth (%)")
    ax[2].set_title("Designing within the limit keeps the image correct", loc="left", fontsize=11.5)
    for a in ax:
        a.set_xlabel("Design max gradient (mT/m)"); a.invert_xaxis()
        a.grid(color=GRID, lw=0.8); a.tick_params(length=0)
    ax[0].legend(frameon=False)
    plt.tight_layout(); plt.savefig("final_results/result2_amp_redesign.png", dpi=150)

# ---------------------------------------------- example artifacts
if os.path.exists("step5_images.npz"):
    st = np.load("step5_images.npz")
    cols = [("baseline", "0.0", "No imperfection"), ("delay", "5", "Delay 5 us"),
            ("eddy_long", "1.0", "Eddy 1 %, 1 ms"), ("slew_hw", "110", "Hardware slew 110"),
            ("amp_hw", "25", "Hardware max 25 mT/m")]
    fig, ax = plt.subplots(3, 5, figsize=(16, 10))
    for i, d in enumerate(designs):
        truth = st[f"{d}|truth"]
        for j, (exp, sev, label) in enumerate(cols):
            key = next((k for k in st.files if k.startswith(f"{d}|{exp}|") and float(k.split("|")[2]) == float(sev)), None)
            if key is None:
                ax[i, j].axis("off"); continue
            img = st[key]
            nr = next(r["nrmse_pct"] for r in rows if r["design"] == d and r["experiment"] == exp
                      and abs(r["severity"] - float(sev)) < 1e-9)
            ax[i, j].imshow(img.T, cmap="gray", origin="lower", vmax=truth.max())
            ax[i, j].set_title(f"{d.capitalize()}: {label}\nNRMSE {nr:.2f} %", fontsize=10.5)
            ax[i, j].axis("off")
    plt.tight_layout(); plt.savefig("final_results/result2_images.png", dpi=110)
print("saved final_results/result2_table.csv, result2_curves.png, result2_slew_tradeoff.png, "
      "result2_amp_redesign.png, result2_images.png")
