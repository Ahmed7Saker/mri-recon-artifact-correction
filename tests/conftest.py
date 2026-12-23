"""Shared fixtures: a small scan of each design and a test object with a known signal.

The signals come from the encoding equation written out in NumPy, so these tests check the sequences, the
reconstructions and the corrections without MRzeroCore. Only test_mrzero.py needs it.
"""
import os
from dataclasses import replace

import numpy as np
import pytest

os.environ.setdefault("MRISIM_ALLOW_CPU", "1")

from mrisim import designs  # noqa: E402  (the variable above must be set first)
from mrisim.config import CFG  # noqa: E402
from mrisim.phantom import ground_truth  # noqa: E402

N = 64


@pytest.fixture(scope="session")
def cfg():
    """The study's settings on a 64 x 64 matrix, with fewer shots and dummies. The object is on the same grid."""
    return replace(CFG, N=N, sim_N=N, n_dummy=3, n_spokes=101, n_interleaves=10)


@pytest.fixture(scope="session")
def scans(cfg, tmp_path_factory):
    folder = str(tmp_path_factory.mktemp("seq"))
    return {name: designs.build(name, cfg, out_dir=folder) for name in designs.NAMES}


@pytest.fixture(scope="session")
def nav_scans(cfg, tmp_path_factory):
    folder = str(tmp_path_factory.mktemp("seq_nav"))
    return {name: designs.build(name, cfg, out_dir=folder, navigator=True) for name in designs.NAMES}


class Head:
    """An asymmetric head-like object: an ellipse with a bright rim and two round inclusions."""

    def __init__(self, cfg):
        x = (np.arange(cfg.N) - cfg.N // 2) / cfg.N
        X, Y = np.meshgrid(x, x, indexing="ij")
        self.image = 1.0 * ((X / 0.30) ** 2 + (Y / 0.36) ** 2 < 1)
        self.image[(X / 0.26) ** 2 + (Y / 0.32) ** 2 < 1] = 0.6
        self.image[(X - 0.10) ** 2 + (Y - 0.12) ** 2 < 0.06 ** 2] = 1.0
        self.image[(X + 0.08) ** 2 + (Y + 0.14) ** 2 < 0.08 ** 2] = 0.2
        self.inside = self.image > 0
        self.pos = cfg.fov * np.stack([X[self.inside], Y[self.inside]], axis=1)
        self.amplitude = self.image[self.inside]
        self.truth = {"cartesian": ground_truth(cfg, self.image, "square"),
                      "radial": ground_truth(cfg, self.image, "disk"),
                      "spiral": ground_truth(cfg, self.image, "disk")}

    def simulate(self, design, k=None, df=None):
        """Signal of every ADC sample (same interface as phantom.Phantom.simulate, without relaxation)."""
        k = design.k if k is None else k
        t = design.t_since if df is not None else None
        return encode(self.pos, self.amplitude, k, t, df)


def encode(pos, amplitude, k, t=None, df=None):
    """The encoding equation: s_n = sum over spins of a * exp(-2 pi i (k_n . r + f t_n))."""
    parts = []
    for i in np.array_split(np.arange(len(k)), 1 + len(k) // 2000):
        cycles = k[i] @ np.asarray(pos).T
        if df is not None:
            cycles += np.outer(t[i], df)
        phase = (2 * np.pi * cycles).astype(np.float32)                 # much faster than a complex exponential
        parts.append(np.cos(phase) @ amplitude - 1j * (np.sin(phase) @ amplitude))
    return np.concatenate(parts)


@pytest.fixture(scope="session")
def head(cfg):
    return Head(cfg)


@pytest.fixture(scope="session")
def signals(head, scans):
    """Error-free imaging signal of every design."""
    return {name: head.simulate(d)[d.img] for name, d in scans.items()}
