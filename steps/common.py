"""Shared by all steps: command-line options, output folder, CSV writing, image figures."""
import argparse
import csv
import dataclasses
import os
import time

import MRzeroCore as mr0
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mrisim.config import CFG

OUT = "outputs"
NOISE_STATES = ("clean", "noisy")       # clean = imperfection only, noisy = imperfection + receiver noise
from mrisim.designs import SMOOTHING     # "none", "mild", "hamming"


def setup(step_name, description):
    """Parse --quick, make outputs/<step_name>/, return (cfg, out_dir, quick)."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--quick", action="store_true",
                    help="small phantom (128 x 128 spins) and fewer cases: a fast script test, not a result")
    args = ap.parse_args()
    cfg = dataclasses.replace(CFG, sim_N=128) if args.quick else CFG
    out = os.path.join(OUT, step_name)
    os.makedirs(out, exist_ok=True)
    print(f"=== {step_name}{' (QUICK TEST)' if args.quick else ''} ===")
    print(f"Simulator: MRzeroCore {mr0.__version__} (spoiled GRE, FID graph)")
    return cfg, out, args.quick


def write_csv(path, rows):
    cols = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"saved {path} ({len(rows)} rows)")


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __str__(self):
        return f"{time.time() - self.t0:.1f} s"


def show(ax, img, title, vmax=None, cmap="gray", vmin=0):
    ax.imshow(np.abs(img).T if cmap == "gray" else img.T, cmap=cmap, origin="lower", vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def image_grid(path, rows, cols, panels, suptitle, cell=2.6):
    """panels: list of (row, col, image, title, kind) with kind 'img' (gray) or ('diff', scale)."""
    fig, ax = plt.subplots(rows, cols, figsize=(cell * cols, cell * rows + 0.6), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for r, c, img, title, kind in panels:
        if kind == "img":
            show(ax[r, c], img, title, vmax=np.abs(img).max())
        else:
            s = kind[1]
            ax[r, c].imshow(img.T, cmap="bwr", origin="lower", vmin=-s, vmax=s)
            ax[r, c].set_title(title, fontsize=9)
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    print(f"saved {path}")
