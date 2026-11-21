"""FINAL RESULT 2: how each gradient imperfection damages each design (phase B).

Builds the table and plots from step5_results.csv and step5_images.npz (no new simulation).
Run step5_imperfections.py first, then:   python -m steps.final_result2

Saves in final_results/:
    result2_table.csv         every run: design, imperfection, severity, trajectory error, image error
    result2_curves.png        image error vs severity, one panel per imperfection, one line per design
    result2_slew_tradeoff.png spiral designed for different slew limits: readout time vs image error
    result2_images.png        example artifacts: each design at one severity of each imperfection
"""
import csv
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("final_results", exist_ok=True)
rows = list(csv.DictReader(open("step5_results.csv")))
shutil.copy("step5_results.csv", "final_results/result2_table.csv")
for r in rows:
    for c in ("severity", "traj_err_rms_dk", "nrmse_pct", "ssim", "nrmse_oracle_pct", "readout_ms"):
        r[c] = float(r[c])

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
    pts = [(0.0, base[design]["nrmse_pct"])] if exp != "slew_hw" else [(150.0, base[design]["nrmse_pct"])]
    pts += [(r["severity"], r["nrmse_pct"]) for r in rows if r["design"] == design and r["experiment"] == exp]
    return sorted(pts)


panels = [("delay", "Gradient delay (us)", "Delay: radial and spiral degrade, Cartesian is immune"),
          ("eddy_short", "Eddy-current strength (%), tau = 0.1 ms", "Short eddy currents"),
          ("eddy_long", "Eddy-current strength (%), tau = 1 ms", "Long eddy currents"),
          ("slew_hw", "Hardware slew limit (T/m/s)", "Hardware slower than the design")]
fig, axes = plt.subplots(1, 4, figsize=(19, 4.8), sharey=False)
for ax, (exp, xlabel, title) in zip(axes, panels):
    for d in designs:
        p = np.array(series(d, exp))
        if len(p) > 1:
            ax.plot(p[:, 0], p[:, 1], color=COL[d], marker=MARK[d], lw=2, ms=8, mec=SURFACE, mew=2,
                    label=d.capitalize(), zorder=3)
    ax.set_xlabel(xlabel); ax.set_title(title, loc="left", fontsize=11.5)
    ax.grid(color=GRID, lw=0.8, zorder=0); ax.tick_params(length=0)
    if exp == "slew_hw":
        ax.invert_xaxis()                                     # left = fine (150), right = more severe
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

# ---------------------------------------------- example artifacts
if os.path.exists("step5_images.npz"):
    st = np.load("step5_images.npz")
    cols = [("baseline", "0.0", "No imperfection"), ("delay", "5", "Delay 5 us"),
            ("eddy_long", "1.0", "Eddy 1 %, 1 ms"), ("slew_hw", "110", "Hardware slew 110")]
    fig, ax = plt.subplots(3, 4, figsize=(13, 10))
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
print("saved final_results/result2_table.csv, result2_curves.png, result2_slew_tradeoff.png, result2_images.png")
