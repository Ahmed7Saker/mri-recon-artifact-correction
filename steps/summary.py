"""Summary: one set of tables from the four steps (no new simulation).

Reads step*/step*_results.csv and writes summary/ next to them:
    summary.csv   one row per step x case x design x noise x smoothing x state: NRMSE / SSIM / PSNR vs both
                  truths (step 1, and the strongest imperfection of steps 2-4)
    summary.md    the same as readable tables (no smoothing; and the effect of smoothing)

Run after the steps:  python -m steps.summary [--dir outputs]
"""
import argparse
import csv
import os

METRICS = ("nrmse_own_pct", "nrmse_common_pct", "ssim_own", "ssim_common", "psnr_own_db", "psnr_common_db")
DESIGNS = ("cartesian", "radial", "spiral")
SMOOTHING = ("none", "mild", "hamming")
# title, results file, column of the imperfection level, its unit, states (the second one is the main correction)
STEPS = [
    ("2 B0 off-resonance", "step2_b0/step2_results.csv", "peak_hz", " Hz", ["uncorrected", "corrected", "ideal"]),
    ("3 gradient delay + eddy", "step3_gradients/step3_results.csv", "level", "",
     ["uncorrected", "calibrated", "data-only", "ideal"]),
    ("4 motion", "step4_motion/step4_results.csv", "motion_mm_deg", " mm/deg",
     ["uncorrected", "navigator", "self-nav", "ideal", "golden uncorrected", "golden self-nav", "golden ideal"]),
]
HOW_TO_READ = """\
## How to read the tables

- Every number is an **NRMSE error in %** (lower is better), except the column *image SNR* (higher is better).
- **a / b** = NRMSE against the design's **own** truth / against the **common** truth. Own truth: the best image
  this design can give (square k-space for Cartesian, disk for radial and spiral). Common truth: full square
  k-space at each design's TE. For Cartesian, a = b.
- **clean** = no noise (shows only the imperfection); **noisy** = with receiver noise (Cartesian image SNR 30),
  which alone gives an error of about 3 to 5 %.
- **smoothing**: none / mild (fades the outer 30 % of k-space) / hamming (strong). Less noise, more blur.
- **uncorrected** = imperfection present, nothing done. **ideal** = corrected with the true values (impossible on
  a real scanner, only the target). Every other column is a real correction that uses only measured data:
  *corrected* (B0, measured field map), *calibrated* (gradient calibration scan), *data-only* (this scan's data
  only), *navigator* (extra navigator readout), *self-nav* (imaging data only). *golden* = the same scan acquired
  in golden-angle order.
- A correction close to *ideal* is as good as possible; close to *uncorrected* means it did not help.
"""


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def pick(rows, **match):
    return [r for r in rows if all(r[key] == value for key, value in match.items())]


def table(header, rows):
    """Markdown table from a list of column names and a list of rows."""
    lines = [" | ".join(header), " | ".join(["---"] * len(header)), *(" | ".join(row) for row in rows)]
    return [f"| {line} |" for line in lines] + [""]


def own_common(rows):
    return f"{rows[0]['nrmse_own_pct']} / {rows[0]['nrmse_common_pct']}" if rows else "-"


def summary_row(step, case, row):
    return dict(step=step, case=case, design=row["design"], noise=row["noise"], smoothing=row["smoothing"],
                state=row.get("state", "-"), **{m: row[m] for m in METRICS})


def step1_tables(rows):
    body = []
    for noisy in pick(rows, noise="noisy"):
        clean = pick(rows, noise="clean", **{key: noisy[key] for key in ("design", "dcf", "smoothing")})
        body.append([noisy["design"], noisy["dcf"], noisy["smoothing"], own_common(clean), own_common([noisy]),
                     noisy["image_snr"]])
    header = ["design", "DCF", "smoothing", "clean own / common", "noisy own / common", "image SNR"]
    return ["## Step 1: reconstructions without imperfections", "", *table(header, body)]


def imperfection_tables(title, rows, level, states):
    """Step 2, 3 or 4 at one level: clean and noisy errors per state, then the effect of smoothing."""
    lines = [f"## Step {title}: strongest level ({level})", ""]
    for noise in ("clean", "noisy"):
        body = [[design, *(own_common(pick(rows, design=design, noise=noise, smoothing="none", state=state))
                           for state in states)] for design in DESIGNS]
        lines += [f"**{noise} data, no smoothing** (NRMSE own / common, %)", "", *table(["design", *states], body)]
    body = []
    for design in DESIGNS:
        cells = [pick(rows, design=design, noise="noisy", smoothing=s, state=states[1]) for s in SMOOTHING]
        body.append([f"{design} ({states[1]})", *(c[0]["nrmse_own_pct"] if c else "-" for c in cells)])
    lines += ["**noisy data, effect of smoothing on the corrected image** (NRMSE own, %)", ""]
    return lines + table(["design", *SMOOTHING], body)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="outputs", help="folder that holds the step folders")
    folder = parser.parse_args().dir
    rows, lines = [], ["# Summary", "", HOW_TO_READ]

    step1 = read_rows(os.path.join(folder, "step1_reconstruction/step1_results.csv"))
    if step1:
        lines += step1_tables(step1)
        rows += [summary_row("1 reconstruction", f"DCF {r['dcf']}", r) for r in step1]
    for title, file, column, unit, states in STEPS:
        results = read_rows(os.path.join(folder, file))
        if results:
            level = results[-1][column]                       # the steps run from the weakest to the strongest level
            results = pick(results, **{column: level})
            lines += imperfection_tables(title, results, level + unit, states)
            rows += [summary_row(title, f"{column} {level}", r) for r in results]
    if not rows:
        raise SystemExit(f"No step results in {folder}/. Run the steps first.")

    out = os.path.join(folder, "summary")
    os.makedirs(out, exist_ok=True)
    table_file, text_file = os.path.join(out, "summary.csv"), os.path.join(out, "summary.md")
    with open(table_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(text_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"saved {table_file} ({len(rows)} rows) and {text_file}")


if __name__ == "__main__":
    main()
