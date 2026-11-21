"""FINAL SUMMARY: which trajectory and which density compensation is most robust (proposal section 5).

Reads the saved tables (no new simulation) and ranks the designs for every imperfection:
    step5_results.csv   phase B: delay, eddy currents, slew and amplitude limits (uncorrected and oracle)
    step6_results.csv   phase C: corrections (main method of each case, fixed beforehand)
    step7_results.csv   bonus: B0 off-resonance (uncorrected and corrected)
    step2_dcf.csv, step3_dcf.csv   density compensation for radial and spiral
Missing tables are skipped.  Run after the steps:   python -m steps.final_summary

Saves in final_results/:
    summary_robustness.csv   one row per imperfection: NRMSE of each design, most robust design
    summary_dcf.csv          one row per trajectory x density compensation
    summary_robustness.md    the same as short sentences, for the slides and the discussion
"""
import csv
import os

from mrisim.config import CFG
from mrisim.quality import reference_truths, psnr_from_nrmse

os.makedirs("final_results", exist_ok=True)
DESIGNS = ["cartesian", "radial", "spiral"]
read = lambda f: list(csv.DictReader(open(f))) if os.path.exists(f) else []
T = reference_truths(CFG)
truth = lambda d: T[f"{d}|{'square' if d == 'cartesian' else 'disk'}"]
rows, md = [], ["# Robustness summary", "",
                "NRMSE against the ground truth (lower is better); PSNR in brackets. Perfect spoiling, noise-free.", ""]


def add(group, label, values, note=""):
    """values: {design: nrmse_pct}. Adds a table row and a sentence; returns the most robust design."""
    values = {d: float(v) for d, v in values.items() if v not in ("", None)}
    if not values:
        return None
    best = min(values, key=values.get)
    rows.append(dict(group=group, case=label, **{f"{d}_nrmse_pct": values.get(d, "") for d in DESIGNS},
                     **{f"{d}_psnr_db": round(psnr_from_nrmse(values[d], truth(d)), 2) if d in values else ""
                        for d in DESIGNS}, most_robust=best, note=note))
    order = sorted(values, key=values.get)
    text = " < ".join(f"{d} {values[d]:.2f} % ({psnr_from_nrmse(values[d], truth(d)):.1f} dB)" for d in order)
    md.append(f"- **{label}**: {text}. Most robust: **{best}**." + (f" {note}" if note else ""))
    return best


# ---------------------------------------------------------------- phase B (step 5)
s5 = read("step5_results.csv")
if s5:
    md += ["## Imperfections, uncorrected (phase B)", ""]
    pick = lambda d, e, sev: next((r for r in s5 if r["design"] == d and r["experiment"] == e
                                   and float(r["severity"]) == sev), None)
    add("ideal", "No imperfection", {d: pick(d, "baseline", 0.0)["nrmse_pct"] for d in DESIGNS if pick(d, "baseline", 0.0)})
    cases = [("delay", 10.0, "Gradient delay 10 us"), ("eddy_short", 1.0, "Eddy current 1 %, tau 0.1 ms"),
             ("eddy_long", 1.0, "Eddy current 1 %, tau 1 ms"), ("slew_hw", 100.0, "Hardware slew 100 T/m/s (designed 150)"),
             ("amp_hw", 20.0, "Hardware max gradient 20 mT/m (designed 40)")]
    for exp, sev, label in cases:
        vals = {d: pick(d, exp, sev)["nrmse_pct"] for d in DESIGNS if pick(d, exp, sev)}
        oracle = {d: pick(d, exp, sev)["nrmse_oracle_pct"] for d in DESIGNS if pick(d, exp, sev)}
        note = ("With the true trajectory (oracle): " + ", ".join(f"{d} {float(v):.2f} %" for d, v in oracle.items())
                + ".") if oracle else ""
        add("uncorrected", label, vals, note)
    amp = [r for r in s5 if r["experiment"] == "amp_redesign" and float(r["severity"]) == 20.0]
    if amp:
        add("redesigned", "Designed for max gradient 20 mT/m (correction of the amplitude limit)",
            {r["design"]: r["nrmse_pct"] for r in amp},
            "Cost: " + ", ".join(f"{r['design']} readout {float(r['readout_ms']):.2f} ms, TR blocks "
                                 f"{float(r['tr_block_ms']):.2f} ms" for r in amp) + ".")
    md.append("")

# ---------------------------------------------------------------- phase C (step 6)
s6 = read("step6_results.csv")
if s6:
    md += ["## After correction (phase C): radial / spiral corrected vs Cartesian uncorrected", ""]
    MAIN = {("radial", "delay"): "phase_slope", ("spiral", "delay"): "autofocus_entropy",
            ("radial", "eddy_long"): "calibrated_+10%", ("spiral", "eddy_long"): "calibrated_+10%"}
    for imperf, label in (("delay", "Gradient delay"), ("eddy_long", "Eddy current, tau 1 ms")):
        sevs = sorted({float(r["severity"]) for r in s6 if r["imperfection"] == imperf})
        for sev in sevs:
            vals = {}
            for d in DESIGNS:
                m = "uncorrected" if d == "cartesian" else MAIN[(d, imperf)]
                r = next((r for r in s6 if r["design"] == d and r["imperfection"] == imperf
                          and float(r["severity"]) == sev and r["method"] == m), None)
                if r:
                    vals[d] = r["nrmse_pct"]
            unit = "us" if imperf == "delay" else "%"
            add("corrected", f"{label} {sev:g} {unit}", vals,
                "Methods: radial " + MAIN[("radial", imperf)] + ", spiral " + MAIN[("spiral", imperf)] + ".")
    md.append("")

# ---------------------------------------------------------------- bonus (step 7)
s7 = read("step7_results.csv")
if s7:
    md += ["## B0 off-resonance (bonus)", ""]
    for peak in sorted({float(r["peak_hz"]) for r in s7 if float(r["peak_hz"]) > 0}):
        for state in ("uncorrected", "corrected"):
            vals = {r["design"]: r["nrmse_pct"] for r in s7 if float(r["peak_hz"]) == peak and r["state"] == state}
            add(f"off_resonance_{state}", f"Off-resonance peak {peak:g} Hz, {state}", vals)
    md.append("")

with open("final_results/summary_robustness.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# ---------------------------------------------------------------- density compensation (steps 2, 3)
dcf_rows = []
for traj, f in (("radial", "step2_dcf.csv"), ("spiral", "step3_dcf.csv")):
    for r in read(f):
        dcf_rows.append(dict(trajectory=traj, **r))
if dcf_rows:
    with open("final_results/summary_dcf.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dcf_rows[0].keys())); w.writeheader(); w.writerows(dcf_rows)
    md += ["## Density compensation (vs disk truth; flatness = gridded sample density at the k-space centre, ideal 1.000)", ""]
    for traj in ("radial", "spiral"):
        sub = [r for r in dcf_rows if r["trajectory"] == traj]
        if not sub:
            continue
        best = min(sub, key=lambda r: float(r["nrmse_disk_pct"]))
        md.append(f"- **{traj.capitalize()}**: " + ", ".join(
            f"{r['dcf']} {float(r['nrmse_disk_pct']):.2f} % ({float(r['psnr_disk_db']):.1f} dB, SSIM "
            f"{float(r['ssim_disk']):.3f}, centre {float(r['flat_centre']):.3f})" for r in sub)
            + f". Lowest NRMSE: **{best['dcf']}**; highest SSIM: **{max(sub, key=lambda r: float(r['ssim_disk']))['dcf']}**.")
    md.append("")

# ---------------------------------------------------------------- tally
md += ["## Tally of most robust design", ""]
for group in dict.fromkeys(r["group"] for r in rows):
    sub = [r["most_robust"] for r in rows if r["group"] == group]
    md.append(f"- {group}: " + ", ".join(f"{d} {sub.count(d)}" for d in DESIGNS if sub.count(d)) + f" (of {len(sub)})")
open("final_results/summary_robustness.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
print("saved final_results/summary_robustness.csv, summary_dcf.csv, summary_robustness.md")
