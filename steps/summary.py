"""SUMMARY: one table from the four steps (no new simulation).

Reads outputs/step*/step*_results.csv and writes outputs/summary/:
    summary.csv   one row per step x case x design x noise x smoothing x state: NRMSE / SSIM / PSNR vs both
                  truths (only the strongest imperfection level, plus step 1)
    summary.md    the same as readable tables (noisy data, no smoothing; and the effect of smoothing)

Run after the steps:  python -m steps.summary
"""
import csv
import os

OUT = os.path.join("outputs", "summary")
os.makedirs(OUT, exist_ok=True)
read = lambda f: list(csv.DictReader(open(f))) if os.path.exists(f) else []
KEYS = ["nrmse_own_pct", "nrmse_common_pct", "ssim_own", "ssim_common", "psnr_own_db", "psnr_common_db"]
DESIGNS = ["cartesian", "radial", "spiral"]

s1 = read("outputs/step1_reconstruction/step1_results.csv")
s2 = read("outputs/step2_b0/step2_results.csv")
s3 = read("outputs/step3_gradients/step3_results.csv")
s4 = read("outputs/step4_motion/step4_results.csv")
rows, md = [], ["# Summary", "",
                "## How to read the tables", "",
                "- Every number is an **NRMSE error in %** (lower is better), except the column *image SNR* "
                "(signal / noise, higher is better).",
                "- **a / b** = NRMSE against the design's **own** truth / against the **common** truth. Own truth: the "
                "best image this design can give (square k-space for Cartesian, disk for radial and spiral). Common "
                "truth: the same full-square-k-space image for all three designs. Cartesian: a = b.",
                "- **clean** = no noise (shows only the imperfection); **noisy** = with receiver noise (SNR about 30), "
                "which alone gives about 3-5 % error.",
                "- **smoothing**: none / mild (fades the outer 30 % of k-space) / hamming (strong). Less noise, more blur.",
                "- **uncorrected** = imperfection present, nothing done. **ideal** = corrected with the TRUE values "
                "(impossible on a real scanner, only the target). Every other column is a real correction that "
                "uses only measured data: *corrected* (B0, measured field map), *calibrated* (gradient calibration "
                "scan), *data-only* (this scan's data only), *navigator* (extra navigator readout), *self-nav* "
                "(imaging data only).",
                "- A correction close to *ideal* is as good as possible; close to *uncorrected* means it did not help.",
                ""]


def strongest(table, col):
    if col == "level":
        order = ["none", "mild", "moderate", "strong"]
        return [l for l in order if any(r["level"] == l for r in table)][-1]
    return max(float(r[col]) for r in table)


def pick(table, **match):
    return [r for r in table if all(str(r[k]) == str(v) for k, v in match.items())]


# ---------------------------------------------------------------- step 1
if s1:
    md += ["## Step 1: reconstructions without imperfections", "",
           "| design | DCF | smoothing | clean own / common | noisy own / common | image SNR |",
           "|---|---|---|---|---|---|"]
    for r in s1:
        if r["noise"] == "noisy":
            c = pick(s1, design=r["design"], dcf=r["dcf"], smoothing=r["smoothing"], noise="clean")[0]
            md.append(f"| {r['design']} | {r['dcf']} | {r['smoothing']} | {c['nrmse_own_pct']} / {c['nrmse_common_pct']} "
                      f"| {r['nrmse_own_pct']} / {r['nrmse_common_pct']} | {r['image_snr']} |")
        rows.append(dict(step="1 reconstruction", case=f"DCF {r['dcf']}", design=r["design"], noise=r["noise"],
                         smoothing=r["smoothing"], state="-", **{k: r[k] for k in KEYS}))
    md.append("")

# ---------------------------------------------------------------- steps 2-4
blocks = [("2 B0 off-resonance", s2, "peak_hz", "Hz", ["uncorrected", "corrected", "ideal"]),
          ("3 gradient delay + eddy", s3, "level", "", ["uncorrected", "calibrated", "data-only", "ideal"]),
          ("4 motion", s4, "motion_mm_deg", "mm/deg", ["uncorrected", "navigator", "self-nav", "ideal"])]
for title, table, col, unit, states in blocks:
    if not table:
        continue
    top = strongest(table, col)
    top_s = top if col == "level" else (int(top) if float(top).is_integer() else top)
    sub = [r for r in table if (r[col] == top if col == "level" else float(r[col]) == top)]
    md += [f"## Step {title}: strongest level ({top_s}{' ' + unit if unit else ''})", ""]
    for noise in ("clean", "noisy"):
        md += [f"**{noise} data, no smoothing** (NRMSE own / common, %)", "",
               "| design | " + " | ".join(states) + " |", "|---" * (len(states) + 1) + "|"]
        for dsn in DESIGNS:
            cells = []
            for st in states:
                m = pick(sub, design=dsn, noise=noise, smoothing="none", state=st)
                cells.append(f"{m[0]['nrmse_own_pct']} / {m[0]['nrmse_common_pct']}" if m else "-")
            md.append(f"| {dsn} | " + " | ".join(cells) + " |")
        md.append("")
    md += ["**noisy data, effect of smoothing on the corrected image** (NRMSE own, %)", "",
           "| design | none | mild | hamming |", "|---|---|---|---|"]
    best = states[1]
    for dsn in DESIGNS:
        cells = [pick(sub, design=dsn, noise="noisy", smoothing=sm, state=best) for sm in ("none", "mild", "hamming")]
        md.append(f"| {dsn} ({best}) | " + " | ".join(c[0]["nrmse_own_pct"] if c else "-" for c in cells) + " |")
    md.append("")
    for r in sub:
        rows.append(dict(step=title, case=f"{col} {top_s}", design=r["design"], noise=r["noise"],
                         smoothing=r["smoothing"], state=r["state"], **{k: r[k] for k in KEYS}))

with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print(f"saved {OUT}/summary.csv ({len(rows)} rows) and {OUT}/summary.md")
