"""Draw the README's figures into docs/images/.

    python tools/make_figures.py

Everything comes from the repository: the error charts from results/*.csv, the trajectories and waveforms from
the .seq files (written and read back by the library), the MR images from the figures of the published run.
Needs no GPU and no MRzero. Every chart is saved twice, for GitHub's light and dark theme.
"""
import csv
import sys
import tempfile
from functools import cache
from pathlib import Path

import numpy as np
import pypulseq as pp
from matplotlib import font_manager, rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mrisim import designs, gradient_system, motion  # noqa: E402
from mrisim.config import CFG, GAMMA_BAR  # noqa: E402

RESULTS, IMAGES = ROOT / "results", ROOT / "docs" / "images"
TITLES = {"cartesian": "Cartesian", "radial": "Radial", "spiral": "Spiral"}
SHOWN_SHOT = {"cartesian": 96, "radial": 30, "spiral": 0}
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", soft="#666666", grid="#e7e7e7", axis="#c2c2c2", faint="#c2c2c2",
                  blue="#257de0", orange="#f47230", aqua="#00b894", clean="#1757ac", noisy="#6aabf1"),
    "dark": dict(surface="#0d1117", ink="#efefef", soft="#9c9c9c", grid="#262b33", axis="#474747", faint="#4d5560",
                 blue="#338ced", orange="#e76624", aqua="#00a888", clean="#9dc8f7", noisy="#2370cd"),
}
FONTS = [f for f in ("Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans")
         if f in {font.name for font in font_manager.fontManager.ttflist}]
DPI = 160


# ------------------------------------------------------------------ data
def read(path, **wanted):
    """Rows of a results table that have the wanted values."""
    with open(RESULTS / path, encoding="utf-8", newline="") as f:
        return [row for row in csv.DictReader(f) if all(row[key] == value for key, value in wanted.items())]


@cache
def scans():
    """The three designs, as read back from freshly written .seq files."""
    folder = tempfile.mkdtemp()
    return {name: designs.build(name, CFG, folder) for name in designs.NAMES}


def grid_panels(path):
    """Cut one of the steps' image figures into its gray panels (not the error maps): result[row][column]."""
    image = np.asarray(Image.open(RESULTS / path).convert("L"))

    def black_runs(line):
        edges = np.flatnonzero(np.diff(np.concatenate([[0], line < 200, [0]]).astype(int))).reshape(-1, 2)
        return [(start, stop) for start, stop in edges if stop - start > 150]

    rows = black_runs(image[:, 20])                              # along the black left edge of the first column
    return [[image[top:bottom, left:right] for left, right in black_runs(image[top + 4])] for top, bottom in rows]


# ------------------------------------------------------------------ drawing helpers
def themed(draw, name):
    """Save a chart in both themes. draw(theme) returns its figure."""
    for mode, theme in THEMES.items():
        save(draw, theme, f"{name}-{mode}.png")


def save(draw, theme, file):
    style = {"font.family": FONTS, "font.size": 10, "text.color": theme["ink"], "axes.labelcolor": theme["soft"],
             "xtick.color": theme["soft"], "ytick.color": theme["soft"], "figure.facecolor": theme["surface"],
             "axes.facecolor": theme["surface"], "axes.edgecolor": theme["axis"]}
    with rc_context(style):
        fig = draw(theme)
        fig.savefig(IMAGES / file, dpi=DPI, facecolor=theme["surface"])
    print(f"saved docs/images/{file}")


def chart_axes(ax, theme, title=None):
    """Recessive axes: horizontal hairlines and a baseline."""
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.grid(axis="y", color=theme["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    if title:
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=theme["ink"])


def line(ax, theme, x, y, color):
    """A series: a 2 px line with ringed markers."""
    ax.plot(x, y, color=color, linewidth=1.8, marker="o", markersize=6.5, markeredgecolor=theme["surface"],
            markeredgewidth=1.4, solid_capstyle="round", zorder=3, clip_on=False)


def end_labels(ax, theme, x, values, height=155.0):
    """The values at the end of the lines, moved apart where they would touch (height: of the axes, in points)."""
    lowest = 5.0
    for value in sorted(values):
        true = value / ax.get_ylim()[1] * height
        shown = max(true, lowest)
        ax.annotate(f"{value:.1f} %", (x, value), xytext=(8, shown - true), textcoords="offset points", va="center",
                    fontsize=9.5, color=theme["ink"])
        lowest = shown + 11


def legend(fig, theme, entries, dashed=None):
    handles = [Line2D([], [], color=color, linewidth=1.8, marker="o", markersize=6.5, label=label)
               for label, color in entries]
    if dashed:
        handles.append(Line2D([], [], color=theme["soft"], linewidth=1.3, linestyle=(0, (4, 3)), label=dashed))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.045, 1.0), ncols=len(handles), frameon=False,
               fontsize=9.5, labelcolor=theme["ink"], handlelength=1.8, columnspacing=2.0)


# ------------------------------------------------------------------ the whole chain
def pipeline_chart(theme):
    """From the pulse sequence to the score. The artifact and what a scanner can measure join from below."""
    width, height = 9.6, 2.24                                    # all positions in inches
    fig = Figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")

    def box(x, y, w, h, title, text, color):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.07",
                                    facecolor=theme["surface"], edgecolor=color, linewidth=1.5))
        ax.text(x, y + h / 2 - 0.2, title, ha="center", va="center", fontsize=10.5, fontweight="bold")
        ax.text(x, y - 0.13, text, ha="center", va="center", fontsize=9.5, color=theme["soft"], linespacing=1.35)

    def arrow(start, end, color):
        ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.5, shrinkA=0, shrinkB=0,
                                                    mutation_scale=13))

    chain = (("Pulse sequence", "PyPulseq, saved\nas a .seq file"), ("k-space path", "and timing, read\nfrom the file"),
             ("Simulation", "of a brain slice\nin MRzero Core"), ("Receiver noise", "complex Gaussian,\nSNR 30"),
             ("Reconstruction", "inverse FFT\nor gridding"), ("Score", "against the\nground truth"))
    step, w, top, below = 1.632, 1.33, 1.75, 0.45
    centres = [0.72 + i * step for i in range(len(chain))]
    for x, (title, text) in zip(centres, chain):
        box(x, top, w, 0.86, title, text, theme["axis"])
    for x in centres[:-1]:
        arrow((x + w / 2 + 0.03, top), (x + step - w / 2 - 0.02, top), theme["soft"])
    joining = ((centres[2], "Artifact", "field map, gradient errors\nor head motion", "orange"),
               (centres[4], "What a scanner can measure", "field map, calibration,\nnavigator, the data itself",
                "blue"))
    for x, title, text, color in joining:
        box(x, below, 2.45, 0.8, title, text, theme[color])
        arrow((x, below + 0.43), (x, top - 0.45), theme[color])
    return fig


# ------------------------------------------------------------------ error charts
def error_chart(path, column, levels, ticks, xlabel, series, ylim):
    """One panel per design: NRMSE (own truth, clean data) against severity, one line per state."""
    def draw(theme):
        fig = Figure(figsize=(9.6, 3.35), layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.9))
        for ax, name in zip(fig.subplots(1, 3, sharey=True), designs.NAMES):
            chart_axes(ax, theme, TITLES[name])
            x, ends = np.arange(len(levels)), []
            for state, _, color, labelled in (*series, ("ideal", None, None, False)):
                rows = read(path, design=name, noise="clean", smoothing="none", state=state)
                if not rows:
                    continue
                y = [float(next(r["nrmse_own_pct"] for r in rows if r[column] == level)) for level in levels]
                ends += [y[-1]] if labelled else []
                if color:
                    line(ax, theme, x, y, theme[color])
                else:
                    ax.plot(x, y, color=theme["soft"], linewidth=1.3, linestyle=(0, (4, 3)), zorder=4, clip_on=False)
            ax.set_xticks(x, ticks)
            ax.set_xlim(-0.15, len(levels) - 0.45)
            ax.set_ylim(0, ylim)
            end_labels(ax, theme, x[-1], ends)
            ax.set_xlabel(xlabel)
        fig.axes[0].set_ylabel("NRMSE (%)")
        legend(fig, theme, [(label, theme[color]) for _, label, color, _ in series], "ideal (true values known)")
        return fig
    return draw


def density_chart(theme):
    """Step 1: every density compensation, without and with receiver noise."""
    rows = read("step1_reconstruction/step1_results.csv", smoothing="none")
    names = list(dict.fromkeys((r["design"], r["dcf"]) for r in rows))
    fig = Figure(figsize=(9.6, 3.1), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.9))
    ax = fig.subplots()
    chart_axes(ax, theme)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=theme["grid"], linewidth=0.8)
    for y, (name, dcf) in enumerate(names):
        clean, noisy = (float(next(r["nrmse_own_pct"] for r in rows
                                   if (r["design"], r["dcf"], r["noise"]) == (name, dcf, noise)))
                        for noise in ("clean", "noisy"))
        ax.plot([clean, noisy], [y, y], color=theme["axis"], linewidth=1.8, zorder=2)
        for value, color in ((clean, "clean"), (noisy, "noisy")):
            ax.plot(value, y, "o", color=theme[color], markersize=9, markeredgecolor=theme["surface"],
                    markeredgewidth=1.4, zorder=3)
    labels = {"fft": "inverse FFT", "pipe-menon": "Pipe-Menon", "voronoi": "Voronoi"}
    ax.set_yticks(range(len(names)), [f"{TITLES[name]} · {labels.get(dcf, dcf)}" for name, dcf in names],
                  color=theme["ink"])
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_xlim(0, 5.6)
    ax.set_xlabel("NRMSE (%)")
    legend(fig, theme, [("without noise", theme["clean"]), ("with receiver noise (SNR 30)", theme["noisy"])])
    return fig


def smoothing_chart(theme):
    """Step 1: what a smoothing window costs without noise and gains with noise."""
    fig = Figure(figsize=(9.6, 3.1), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.9))
    windows = ("none", "mild", "hamming")
    for ax, name in zip(fig.subplots(1, 3, sharey=True), designs.NAMES):
        chart_axes(ax, theme, TITLES[name])
        for noise in ("clean", "noisy"):
            rows = read("step1_reconstruction/step1_results.csv", design=name, noise=noise,
                        dcf="fft" if name == "cartesian" else "pipe-menon")
            y = [float(next(r["nrmse_own_pct"] for r in rows if r["smoothing"] == window)) for window in windows]
            line(ax, theme, np.arange(3), y, theme[noise])
        ax.set_xticks(range(3), ("none", "mild", "Hamming"))
        ax.set_xlim(-0.2, 2.2)
        ax.set_ylim(0, 6.6)
        ax.set_xlabel("smoothing window")
    fig.axes[0].set_ylabel("NRMSE (%)")
    legend(fig, theme, [("without noise", theme["clean"]), ("with receiver noise (SNR 30)", theme["noisy"])])
    return fig


# ------------------------------------------------------------------ how it works
def k_axes(ax, theme, half, title=None):
    """Square k-space plot in units of the k-space step."""
    ax.set_aspect("equal")
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.plot([-half, half], [0, 0], color=theme["grid"], linewidth=0.8, zorder=0)
    ax.plot([0, 0], [-half, half], color=theme["grid"], linewidth=0.8, zorder=0)
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", color=theme["ink"])


def shot_lines(ax, k, shots, **style):
    """All shots as one line object, with gaps between the shots (much faster than one line per shot)."""
    gap = [[np.nan, np.nan]]
    points = np.concatenate([np.concatenate([k[shot], gap]) for shot in shots]) / CFG.dk
    ax.plot(points[:, 0], points[:, 1], **style)


def designs_chart(theme):
    """The three trajectories (one shot highlighted) above the waveforms of that shot's repetition."""
    fig = Figure(figsize=(9.6, 6.6), layout="constrained")
    axes = fig.subplots(2, 3, height_ratios=(1.35, 1))
    lanes = (("RF", 3), ("Gx", 0), ("Gy", 1), ("Gz", 2), ("ADC", None))
    for column, (name, d) in enumerate(scans().items()):
        ax = axes[0, column]
        k_axes(ax, theme, 70, TITLES[name])
        shot = SHOWN_SHOT[name]
        shot_lines(ax, d.k, d.shots, color=theme["blue"], linewidth=0.45, alpha=0.75)
        shot_lines(ax, d.k, [d.shots[shot]], color=theme["orange"], linewidth=2.2)

        ax = axes[1, column]
        start = d.t_exc[CFG.n_dummy + shot] - 0.25e-3
        seq = pp.Sequence()
        seq.read(d.seq_file)
        waves = seq.waveforms_and_times(append_RF=True, time_range=[start, start + CFG.TR])[0]
        times = 1e3 * (d.t_adc[d.shots[shot]] - start)
        for lane, (label, channel) in enumerate(lanes):
            y = -lane
            ax.axhline(y, color=theme["grid"], linewidth=0.8, zorder=0)
            if channel is None:
                ax.fill_between([times[0], times[-1]], y, y + 0.55, color=theme["orange"], alpha=0.85, linewidth=0)
            else:
                t, values = np.array([]), np.array([])
                if waves[channel].size:
                    t, values = 1e3 * (waves[channel][0].real - start), waves[channel][1]
                    if label == "RF":
                        values = 0.6 * np.abs(values) / np.abs(values).max()
                    else:
                        values = 0.42 * values.real / (GAMMA_BAR * CFG.max_grad * 1e-3)
                t, values = np.concatenate([[0], t, [10]]), np.concatenate([[0], values, [0]])
                ax.plot(t, y + values, color=theme["ink"], linewidth=1.3)
            ax.text(-0.12, y, label, ha="right", va="center", fontsize=9.5, color=theme["soft"])
        ax.set_xlim(0, 6.6)
        ax.set_ylim(-4.35, 0.8)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlabel("time in the repetition (ms)")
    return fig


def gradient_error_chart(theme):
    """The centre of k-space: where the samples should be, and where the strong gradient errors put them."""
    fig = Figure(figsize=(9.6, 3.75), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.92))
    picks = {"cartesian": range(56, 73), "radial": range(0, 201, 25), "spiral": range(0, 20, 5)}
    for ax, (name, d) in zip(fig.subplots(1, 3), scans().items()):
        k_axes(ax, theme, 3.4, TITLES[name])
        played = gradient_system.Waveforms(d).k_played(gradient_system.LEVELS["strong"])
        shots = [d.shots[i] for i in picks[name]]
        shot_lines(ax, d.k, shots, color=theme["faint"], linewidth=1.4)
        shot_lines(ax, played, shots, color=theme["orange"], linewidth=1.4)
        inside = np.concatenate(shots)
        ax.plot(*(d.k[inside] / CFG.dk).T, "o", color=theme["faint"], markersize=4)
        ax.plot(*(played[inside] / CFG.dk).T, "o", color=theme["orange"], markersize=4)
    legend(fig, theme, [("demanded k-space samples", theme["faint"]), ("samples really played", theme["orange"])])
    return fig


def golden_angle_chart(theme):
    """21 successive spokes in both acquisition orders."""
    fig = Figure(figsize=(9.6, 3.9), layout="constrained")
    d = scans()["radial"]
    n, first, window = len(d.shots), 60, 21
    orders = {"Linear order": np.arange(n), "Golden-angle order": motion.golden_order(n)}
    for ax, (title, order) in zip(fig.subplots(1, 2), orders.items()):
        k_axes(ax, theme, 68, title)
        shot_lines(ax, d.k, d.shots, color=theme["faint"], linewidth=0.35, alpha=0.7)
        shot_lines(ax, d.k, [d.shots[i] for i in order[first:first + window]], color=theme["blue"], linewidth=1.8)
        ax.set_xlabel(f"{window} spokes acquired one after the other")
    return fig


# ------------------------------------------------------------------ hero image
def hero(theme):
    """Trajectories above split images: left half uncorrected, right half corrected."""
    cases = (("cartesian", "Head motion, 4 mm and 4°", "step4_motion/step4_images.png",
              ("step4_motion/step4_results.csv", {"motion_mm_deg": "4"}, "navigator")),
             ("radial", "Gradient delay and eddy currents", "step3_gradients/step3_images.png",
              ("step3_gradients/step3_results.csv", {"level": "strong"}, "calibrated")),
             ("spiral", "Gradient delay and eddy currents", "step3_gradients/step3_images.png",
              ("step3_gradients/step3_results.csv", {"level": "strong"}, "calibrated")))
    fig = Figure(figsize=(11, 8.0))
    for column, (name, problem, image_file, (table, level, state)) in enumerate(cases):
        left = 0.02 + column * 0.327
        ax = fig.add_axes((left, 0.515, 0.306, 0.42))
        d = scans()[name]
        k_axes(ax, {**theme, "grid": theme["surface"]}, 68)
        shot_lines(ax, d.k, d.shots, color="#42e4d4", linewidth=0.55, alpha=0.8)
        shot_lines(ax, d.k, [d.shots[SHOWN_SHOT[name]]], color="#ffbd67", linewidth=2.4)
        fig.text(left + 0.153, 0.957, TITLES[name], ha="center", fontsize=17, fontweight="bold")

        row = designs.NAMES.index(name)
        before, after = grid_panels(image_file)[row][1:3]
        split = np.hstack([before[:, :before.shape[1] // 2], after[:, after.shape[1] // 2:]])
        ax = fig.add_axes((left, 0.095, 0.306, 0.41))
        ax.imshow(split, cmap="gray", vmin=0, vmax=255, interpolation="bicubic", aspect="equal")
        ax.axvline(split.shape[1] / 2 - 0.5, color="#ffffff", linewidth=1.0, alpha=0.9)
        ax.set_xlim(20, split.shape[1] - 21)
        ax.set_ylim(split.shape[0] - 6, 5)
        ax.axis("off")
        ax.text(0.03, 0.965, "uncorrected", transform=ax.transAxes, fontsize=10.5, color="#ffffff", va="top")
        ax.text(0.97, 0.965, "corrected", transform=ax.transAxes, fontsize=10.5, color="#ffffff", va="top", ha="right")
        errors = [float(read(table, design=name, noise="noisy", smoothing="none", state=s, **level)[0]["nrmse_own_pct"])
                  for s in ("uncorrected", state)]
        fig.text(left + 0.153, 0.058, problem, ha="center", fontsize=12.5, color=theme["soft"])
        fig.text(left + 0.153, 0.018, f"error {errors[0]:.1f} %  →  {errors[1]:.1f} %", ha="center", fontsize=14,
                 fontweight="bold")
    return fig


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    save(hero, THEMES["dark"], "hero.png")
    themed(pipeline_chart, "pipeline")
    themed(designs_chart, "designs")
    themed(density_chart, "step1-density")
    themed(smoothing_chart, "step1-smoothing")
    themed(error_chart("step2_b0/step2_results.csv", "peak_hz", ("0", "50", "100", "200"), ("0", "50", "100", "200"),
                       "peak off-resonance (Hz)", (("uncorrected", "uncorrected", "orange", True),
                                                   ("corrected", "field-map correction", "blue", True)), 3.2),
           "step2-errors")
    levels = ("none", "mild", "moderate", "strong")
    themed(gradient_error_chart, "gradient-errors")
    themed(error_chart("step3_gradients/step3_results.csv", "level", levels, levels, "gradient errors",
                       (("uncorrected", "uncorrected", "orange", True), ("data-only", "data only", "aqua", False),
                        ("calibrated", "calibration scan", "blue", True)), 34), "step3-errors")
    themed(error_chart("step4_motion/step4_results.csv", "motion_mm_deg", ("0", "1", "2", "4"), ("0", "1", "2", "4"),
                       "peak shift (mm) and rotation (°)",
                       (("uncorrected", "uncorrected", "orange", True),
                        ("golden self-nav", "self-navigation, golden-angle order", "aqua", False),
                        ("navigator", "orbital navigator", "blue", True)), 21), "step4-errors")
    themed(golden_angle_chart, "golden-angle")


if __name__ == "__main__":
    main()
