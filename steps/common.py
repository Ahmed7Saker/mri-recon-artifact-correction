"""Shared by all steps: command-line options, output folders, CSV files and image figures."""
import argparse
import csv
import dataclasses
import os
import time

import numpy as np
from matplotlib.figure import Figure

from mrisim import metrics
from mrisim.config import CFG
from mrisim.device import allow_cpu

OUT = "outputs"
NOISE_STATES = ("clean", "noisy")        # clean = imperfection only, noisy = imperfection + receiver noise


def setup(step, description):
    """Parse the command line and make outputs/<step>/. Returns (cfg, output folder, quick)."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true",
                        help="small phantom (128 x 128 grid) and fewer cases: a fast test of the script, not a result")
    parser.add_argument("--cpu", action="store_true", help="allow the CPU if there is no CUDA GPU (slow)")
    args = parser.parse_args()
    if args.cpu:
        allow_cpu()
    import MRzeroCore
    cfg = dataclasses.replace(CFG, sim_N=128) if args.quick else CFG
    out = os.path.join(OUT, step)
    os.makedirs(out, exist_ok=True)
    print(f"=== {step}{' (QUICK TEST)' if args.quick else ''} ===")
    print(f"Simulator: MRzeroCore {MRzeroCore.__version__} (spoiled GRE, FID graph)")
    return cfg, out, args.quick


class Timer:
    """Prints as the time since it was made."""

    def __init__(self):
        self.t0 = time.time()

    def __str__(self):
        return f"{time.time() - self.t0:.1f} s"


def write_csv(path, rows):
    """Write a list of dicts; the columns are the keys in order of first appearance."""
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {path} ({len(rows)} rows)")


# ------------------------------------------------------------------ figures
@dataclasses.dataclass
class Panel:
    """One picture of an image grid: a gray image, or a blue-white-red map from -limit to limit."""
    row: int
    col: int
    image: np.ndarray
    title: str
    limit: float = None


def comparison_panels(row, name, truth, images, columns, differences):
    """One design per figure row: its own truth, the images in `columns`, then image - truth for `differences`."""
    fitted = {state: metrics.scaled(img, truth) for state, img in images.items()}
    panels = [Panel(row, 0, truth, f"{name}: own truth")]
    panels += [Panel(row, 1 + j, fitted[state], state) for j, state in enumerate(columns) if state in fitted]
    panels += [Panel(row, 1 + len(columns) + j, fitted[state] - truth, f"{state} - truth (±20 %)", 0.2 * truth.max())
               for j, state in enumerate(differences)]
    return panels


def image_grid(path, rows, cols, panels, title, cell=2.6):
    """Save the panels as one PNG (images are stored as [x, y]; y points up)."""
    fig = Figure(figsize=(cell * cols, cell * rows + 0.6))
    axes = fig.subplots(rows, cols, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for p in panels:
        ax = axes[p.row, p.col]
        if p.limit is None:
            ax.imshow(np.abs(p.image).T, cmap="gray", origin="lower", vmin=0, vmax=np.abs(p.image).max())
        else:
            ax.imshow(p.image.T, cmap="bwr", origin="lower", vmin=-p.limit, vmax=p.limit)
        ax.set_title(p.title, fontsize=9)
    fig.suptitle(title, fontsize=11)
    save_figure(fig, path)


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    print(f"saved {path}")
