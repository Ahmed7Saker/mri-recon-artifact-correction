"""Fill the result tables of README.md from the CSV files in results/.

    python tools/update_readme.py            rewrite the tables
    python tools/update_readme.py --check    only check that they are up to date

A table stands between the lines <!-- table: name --> and <!-- end table -->, and is made by the function of that
name below. The numbers in the README therefore always are the numbers of the published run.
"""
import argparse
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README, RESULTS = ROOT / "README.md", ROOT / "results"
NBSP = "\N{NO-BREAK SPACE}"

TITLES = {"cartesian": "Cartesian", "radial": "Radial", "spiral": "Spiral"}
DENSITY = {"fft": "none needed (FFT)", "ramp": "ramp", "analytic": "analytic", "voronoi": "Voronoi",
           "pipe-menon": "Pipe-Menon"}
STEPS = {                                          # results file, column of the severity
    "b0": ("step2_b0/step2_results.csv", "peak_hz"),
    "gradients": ("step3_gradients/step3_results.csv", "level"),
    "motion": ("step4_motion/step4_results.csv", "motion_mm_deg"),
}


# ------------------------------------------------------------------ helpers
def read(file):
    with open(RESULTS / file, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def value(rows, column="nrmse_own_pct", digits=2, **match):
    """The number in `column` of the one row that matches, as text ('-' if there is none)."""
    found = [row for row in rows if all(row[key] == wanted for key, wanted in match.items())]
    if not found:
        return "-"
    if len(found) > 1:
        raise ValueError(f"{len(found)} rows match {match}")
    return f"{float(found[0][column]):.{digits}f}"


def bold(text, wanted=True):
    return f"**{text}**" if wanted and text != "-" else text


def markdown(header, rows):
    """Markdown table: the first column is text, the numbers are centred."""
    align = [":--"] + [":-:"] * (len(header) - 1)
    return "\n".join(f"| {' | '.join(cells)} |" for cells in (header, align, *rows))


def step_table(step, header, levels, states, strong, noises=("clean", "noisy")):
    """One row per design and severity, one column per noise setting and state (the states in `strong` in bold)."""
    file, column = STEPS[step]
    rows = [row for row in read(file) if row["smoothing"] == "none"]
    body = []
    for design, title in TITLES.items():
        for i, (level, label) in enumerate(levels.items()):
            cells = [bold(value(rows, design=design, noise=noise, state=state, **{column: level}), state in strong)
                     for noise in noises for state in states]
            body.append([title if i == 0 else "", label, *cells])
    return markdown(header, body)


# ------------------------------------------------------------------ the tables
def headline():
    """Every artifact at its strongest level: uncorrected -> corrected (ideal)."""
    cases = (("B0 off-resonance, 200 Hz", "b0", "200", "corrected", "measured field map"),
             ("Gradient delay + eddy currents, strong", "gradients", "strong", "calibrated", "calibration scan"),
             ("Head motion, 4 mm and 4°", "motion", "4", "navigator", "orbital navigator"))
    body = []
    for name, step, level, state, method in cases:
        file, column = STEPS[step]
        rows = [row for row in read(file) if row["smoothing"] == "none" and row[column] == level]
        for i, (design, title) in enumerate(TITLES.items()):
            cells = []
            for noise in ("clean", "noisy"):
                before, after, ideal = (value(rows, design=design, noise=noise, state=s)
                                        for s in ("uncorrected", state, "ideal"))
                cells += [f"{before} → **{after}**", ideal]
            body.append([f"**{name}**<br>{method}" if i == 0 else "", title, *cells])
    return markdown(["Artifact, and what corrects it", "Design", "No noise", "Ideal", "Noisy", "Ideal"], body)


def step1_density():
    rows = [row for row in read("step1_reconstruction/step1_results.csv") if row["smoothing"] == "none"]
    body = []
    for design, dcf in dict.fromkeys((row["design"], row["dcf"]) for row in rows):
        match = dict(design=design, dcf=dcf)
        body.append([TITLES[design], DENSITY[dcf],
                     *(value(rows, column, noise=noise, **match) for noise in ("clean", "noisy")
                       for column in ("nrmse_own_pct", "nrmse_common_pct")),
                     value(rows, "ssim_own", 3, noise="clean", **match),
                     value(rows, "image_snr", 1, noise="noisy", **match)])
    return markdown(["Design", "Density compensation", "No noise: own truth", "common truth",
                     "Noisy: own truth", "common truth", "SSIM (no noise)", "Image SNR"], body)


def step1_smoothing():
    rows = [row for row in read("step1_reconstruction/step1_results.csv") if row["dcf"] in ("fft", "pipe-menon")]
    columns = (("clean", "nrmse_own_pct", 2), ("noisy", "nrmse_own_pct", 2), ("noisy", "image_snr", 1))
    body = [[title, *(value(rows, column, digits, design=design, noise=noise, smoothing=window)
                      for noise, column, digits in columns for window in ("none", "mild", "hamming"))]
            for design, title in TITLES.items()]
    return markdown(["Design", "No noise: none", "mild", "Hamming", "Noisy: none", "mild", "Hamming",
                     "Image SNR: none", "mild", "Hamming"], body)


def step2():
    return step_table("b0", ["Design", "Peak", "No noise: not corrected", "corrected", "ideal",
                             "Noisy: not corrected", "corrected", "ideal"],
                      {level: f"{level}{NBSP}Hz" for level in ("0", "50", "100", "200")},
                      ("uncorrected", "corrected", "ideal"), {"corrected"})


def step3():
    return step_table("gradients", ["Design", "Level", "No noise: not corrected", "calibrated", "data only", "ideal",
                                    "Noisy: not corrected", "calibrated", "data only", "ideal"],
                      {level: level for level in ("none", "mild", "moderate", "strong")},
                      ("uncorrected", "calibrated", "data-only", "ideal"), {"calibrated"})


def step3_path():
    """RMS error of the k-space path that each reconstruction used."""
    file, column = STEPS["gradients"]
    rows = [row for row in read(file) if row["smoothing"] == "none" and row[column] == "strong"]
    body = [[title, value(rows, "traj_err_rms_dk", 3, design=design, noise="clean", state="uncorrected"),
             *(value(rows, "traj_err_rms_dk", 3, design=design, noise=noise, state=state)
               for state in ("calibrated", "data-only") for noise in ("clean", "noisy"))]
            for design, title in TITLES.items()]
    return markdown(["Design", "Not corrected", "Calibrated: no noise", "noisy", "Data only: no noise", "noisy"],
                    body)


def _step4(noise):
    levels = {level: f"{level}{NBSP}mm,{NBSP}{level}°" for level in ("0", "1", "2", "4")}
    return step_table("motion", ["Design", "Motion", "Not corrected", "Navigator", "Self-navigation", "Ideal",
                                 "Golden-angle order: not corrected", "self-navigation", "ideal"], levels,
                      ("uncorrected", "navigator", "self-nav", "ideal", "golden uncorrected", "golden self-nav",
                       "golden ideal"), {"navigator", "golden self-nav"}, (noise,))


def step4_clean():
    return _step4("clean")


def step4_noisy():
    return _step4("noisy")


def step4_poses():
    """RMS error of the estimated head pose at the largest motion, with noise."""
    file, column = STEPS["motion"]
    rows = [row for row in read(file) if row["smoothing"] == "none" and row[column] == "4" and row["noise"] == "noisy"]
    body = []
    for design, title in TITLES.items():
        cells = []
        for state in ("navigator", "self-nav", "golden self-nav"):
            angle, shift = (value(rows, key, digits, design=design, state=state)
                            for key, digits in (("rot_err_rms_deg", 2), ("shift_err_rms_mm", 2)))
            cells.append("-" if angle == "-" else f"{angle}° / {shift} mm")
        body.append([title, *cells])
    return markdown(["Design", "Navigator", "Self-navigation, linear order", "Self-navigation, golden-angle order"],
                    body)


def quality():
    """SSIM and PSNR at the strongest level, with noise."""
    cases = (("B0 off-resonance", "b0", "200", "corrected"), ("Gradient errors", "gradients", "strong", "calibrated"),
             ("Head motion", "motion", "4", "navigator"))
    body = []
    for name, step, level, state in cases:
        file, column = STEPS[step]
        rows = [row for row in read(file) if row["smoothing"] == "none" and row[column] == level
                and row["noise"] == "noisy"]
        for i, (design, title) in enumerate(TITLES.items()):
            body.append([f"**{name}**" if i == 0 else "", title,
                         *(value(rows, metric, digits, design=design, state=s)
                           for metric, digits in (("ssim_own", 3), ("psnr_own_db", 1))
                           for s in ("uncorrected", state, "ideal"))])
    return markdown(["Artifact", "Design", "SSIM: not corrected", "corrected", "ideal", "PSNR (dB): not corrected",
                     "corrected", "ideal"], body)


TABLES = {"headline": headline, "step1-density": step1_density, "step1-smoothing": step1_smoothing, "step2": step2,
          "step3": step3, "step3-path": step3_path, "step4-clean": step4_clean, "step4-noisy": step4_noisy,
          "step4-poses": step4_poses, "quality": quality}


# ------------------------------------------------------------------ the README
def fill(text):
    """The README text with every table made anew."""
    pattern = re.compile(r"(<!-- table: ([\w-]+) -->\n)(?:(?!<!-- )[^\n]*\n)*(<!-- end table -->)")
    return pattern.sub(lambda m: f"{m[1]}{TABLES[m[2]]()}\n{m[3]}", text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="change nothing, fail if a table is out of date")
    check = parser.parse_args().check
    text = README.read_text(encoding="utf-8")
    filled = fill(text)
    if filled == text:
        print("README.md: tables are up to date")
    elif check:
        raise SystemExit("README.md: tables are out of date. Run: python tools/update_readme.py")
    else:
        README.write_text(filled, encoding="utf-8", newline="\n")
        print("README.md: tables updated")


if __name__ == "__main__":
    main()
