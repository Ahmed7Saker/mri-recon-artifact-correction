"""FINAL RESULT 5 (phase C): do corrections make radial and spiral as robust as uncorrected Cartesian?

Builds the table and plots from step6_results.csv and step6_images.npz (no new simulation).
Run step6_corrections.py first, then:   python -m steps.final_result5

Saves in final_results/:
    result5_table.csv          every reconstruction: uncorrected, each correction method, oracle
    result5_headline.png       error vs severity: Cartesian (no correction) vs radial / spiral before and after
    result5_calibration.png    eddy-current correction: recovered damage vs calibration error
    result5_autofocus.png      which autofocus criterion works where (recovered damage)
    result5_images.png         delay 5 us and eddy 1 %: uncorrected / corrected / oracle
"""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from mrisim.config import CFG
from mrisim.quality import reference_truths, psnr_from_nrmse

os.makedirs("final_results", exist_ok=True)
rows = list(csv.DictReader(open("step6_results.csv")))
T = reference_truths(CFG)                                     # PSNR from the NRMSE and the same truth
for r in rows:
    r["psnr_db"] = round(psnr_from_nrmse(r["nrmse_pct"], T[f"{r['design']}|{'square' if r['design'] == 'cartesian' else 'disk'}"]), 2)
with open("final_results/result5_table.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
for r in rows:
    for c in ("severity", "nrmse_pct"):
        r[c] = float(r[c])
    r["recovered_pct"] = float(r["recovered_pct"]) if r["recovered_pct"] not in ("", None) else None

MAIN = {("radial", "delay"): "phase_slope", ("spiral", "delay"): "autofocus_entropy",
        ("radial", "eddy_long"): "calibrated_+10%", ("spiral", "eddy_long"): "calibrated_+10%"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {"cartesian": "#2a78d6", "radial": "#eb6834", "spiral": "#1baf7a"}
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def get(design, imperf, sev, method):
    return next((r for r in rows if r["design"] == design and r["imperfection"] == imperf
                 and abs(r["severity"] - sev) < 1e-9 and r["method"] == method), None)


# ------------------------------------------------------------------ headline
panels = [("delay", "Gradient delay (us)"), ("eddy_long", "Eddy-current strength (%), tau = 1 ms")]
fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
for ax, (imperf, xlabel) in zip(axes, panels):
    sevs = sorted({r["severity"] for r in rows if r["imperfection"] == imperf})
    x = np.arange(len(sevs))
    series = [("cartesian", "uncorrected", "Cartesian, no correction", None),
              ("radial", "uncorrected", "Radial, uncorrected", "//"),
              ("radial", MAIN[("radial", imperf)], f"Radial, corrected ({MAIN[('radial', imperf)]})", None),
              ("spiral", "uncorrected", "Spiral, uncorrected", "//"),
              ("spiral", MAIN[("spiral", imperf)], f"Spiral, corrected ({MAIN[('spiral', imperf)]})", None)]
    W = 0.16
    for i, (d, m, lab, hatch) in enumerate(series):
        vals = [get(d, imperf, s, m)["nrmse_pct"] for s in sevs]
        b = ax.bar(x + (i - 2) * W, vals, W, color=SURFACE if hatch else COL[d], edgecolor=COL[d],
                   hatch=hatch, linewidth=1.5, label=lab, zorder=3)
        for rect, v in zip(b, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v * 1.1, f"{v:.1f}" if v >= 1 else f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8, color=INK2)
        orc = [get(d, imperf, s, "oracle") for s in sevs] if d != "cartesian" else []
        if orc and m != "uncorrected":
            ax.scatter(x + (i - 2) * W, [o["nrmse_pct"] for o in orc], marker="_", s=260, color=INK, zorder=4,
                       label="oracle (true trajectory)" if (d == "spiral") else None)
    ax.set_yscale("log"); ax.set_ylim(0.05, 150)
    ax.set_xticks(x); ax.set_xticklabels([f"{s:g}" for s in sevs]); ax.set_xlabel(xlabel)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0); ax.tick_params(length=0)
axes[0].set_ylabel("NRMSE vs ground truth (%, log scale)")
axes[0].set_title("Delay: corrected radial/spiral approach their oracle", loc="left", fontsize=11.5)
axes[1].set_title("Eddy currents: calibrated model with a +10 % calibration error", loc="left", fontsize=11.5)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=9.5)
fig.text(0.01, 0.01, "Hatched = uncorrected; filled = corrected with the method chosen beforehand; black tick = oracle "
         "(reconstruction with the true trajectory). Cartesian is never corrected.", fontsize=9, color=INK2)
plt.tight_layout(rect=(0, 0.04, 1, 0.9)); plt.savefig("final_results/result5_headline.png", dpi=150)

# ------------------------------------------------------------------ calibration sensitivity
fig, ax = plt.subplots(figsize=(8, 4.6))
for d, ls in (("radial", "-"), ("spiral", "--")):
    for sev in sorted({r["severity"] for r in rows if r["imperfection"] == "eddy_long"}):
        errs, rec = [0.0], [100.0]
        for e in (-20, -10, 10, 20):
            r = get(d, "eddy_long", sev, f"calibrated_{e:+d}%")
            if r:
                errs.append(e); rec.append(r["recovered_pct"])
        o = np.argsort(errs)
        ax.plot(np.array(errs)[o], np.array(rec)[o], ls, marker="o", color=COL[d], lw=2, ms=7,
                label=f"{d.capitalize()}, eddy {sev:g} %")
ax.set_xlabel("Calibration error in eddy strength (%)"); ax.set_ylabel("Damage recovered (%)")
ax.set_title("A 10 % calibration error still recovers most of the damage", loc="left", fontsize=11.5)
ax.grid(color=GRID, lw=0.8); ax.tick_params(length=0); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig("final_results/result5_calibration.png", dpi=150)

# ------------------------------------------------------------------ autofocus criteria
cases = sorted({(r["design"], r["imperfection"], r["severity"]) for r in rows if r["design"] != "cartesian"})
crit = ["autofocus_entropy", "autofocus_gradient", "autofocus_consistency"]
M = np.array([[get(d, i, s, c)["recovered_pct"] for c in crit] for d, i, s in cases], float)
fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(cases) + 1.8))
im = ax.imshow(M, cmap="RdBu", norm=TwoSlopeNorm(vmin=-100, vcenter=0, vmax=100), aspect="auto")
for (i, j), v in np.ndenumerate(M):
    ax.text(j, i, f"{v:.0f} %", ha="center", va="center", fontsize=9, color=INK if abs(v) < 70 else SURFACE)
ax.set_xticks(range(3)); ax.set_xticklabels(["entropy", "gradient energy", "data consistency"])
ax.set_yticks(range(len(cases)))
ax.set_yticklabels([f"{d}, {'delay' if i == 'delay' else 'eddy'} {s:g}{' us' if i == 'delay' else ' %'}" for d, i, s in cases])
ax.set_title("Autofocus: damage recovered by each criterion", loc="left", fontsize=11.5)
plt.colorbar(im, ax=ax, fraction=0.04, label="recovered (%)")
plt.tight_layout(); plt.savefig("final_results/result5_autofocus.png", dpi=150)

# ------------------------------------------------------------------ images
st = np.load("step6_images.npz")
picks = [("delay", 5.0, "delay 5 us"), ("eddy_long", 1.0, "eddy 1 %")]
fig, ax = plt.subplots(5, 3, figsize=(10.5, 17))
r = 0
for d in ("radial", "spiral"):
    for imperf, sev, label in picks:
        truth = st[f"{d}|truth"]
        for j, kind in enumerate(("uncorrected", "corrected", "oracle")):
            key = f"{d}|{imperf}|{sev}|{kind}"
            ax[r, j].axis("off")
            if key in st.files:
                ax[r, j].imshow(st[key].T, cmap="gray", origin="lower", vmax=truth.max())
                m = "oracle" if kind == "oracle" else ("uncorrected" if kind == "uncorrected" else MAIN[(d, imperf)])
                row = get(d, imperf, sev, m)
                ax[r, j].set_title(f"{d.capitalize()}, {label}: {kind}\nNRMSE {row['nrmse_pct']:.2f} %", fontsize=10)
        r += 1
truth = st["cartesian|truth"]
for j, (imperf, sev, label) in enumerate(picks):
    key = f"cartesian|{imperf}|{sev}|uncorrected"
    ax[4, j].axis("off")
    if key in st.files:
        ax[4, j].imshow(st[key].T, cmap="gray", origin="lower", vmax=truth.max())
        ax[4, j].set_title(f"Cartesian, {label}: no correction\nNRMSE {get('cartesian', imperf, sev, 'uncorrected')['nrmse_pct']:.2f} %", fontsize=10)
ax[4, 2].axis("off")
plt.tight_layout(); plt.savefig("final_results/result5_images.png", dpi=100)
print("saved final_results/result5_table.csv, result5_headline.png, result5_calibration.png, "
      "result5_autofocus.png, result5_images.png")
