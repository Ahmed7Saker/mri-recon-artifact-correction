"""The three designs (Cartesian, radial, spiral): write the .seq file, read it back, index its samples.

A "shot" is one excitation: a phase-encode line, a spoke or a spiral interleave.
"""
import os
from dataclasses import dataclass

import numpy as np

from mrisim import seq_io, sequences

NAMES = ("cartesian", "radial", "spiral")


@dataclass
class Design:
    """One sequence as the simulator sees it, read back from its .seq file."""
    name: str
    seq_file: str
    k: np.ndarray                # k-space position of every ADC sample, imaging and navigator (n, 2) [1/m]
    t_adc: np.ndarray            # time of every ADC sample (n,) [s]
    t_since: np.ndarray          # the same, counted from the sample's own excitation (n,) [s]
    t_exc: np.ndarray            # time of every RF pulse, dummies included (p,) [s]
    flips: np.ndarray            # flip angle of every RF pulse (p,) [rad]
    TE: float                    # echo time: from the pulse to the imaging sample nearest k = 0 [s]
    dwell: float                 # time between imaging samples [s] (sets the noise per sample)
    img: np.ndarray              # indices of the imaging samples
    shots: list                  # indices of the imaging samples, one array per shot
    nav_shots: list              # indices of the navigator samples, one array per shot (None without navigator)

    @property
    def k_img(self):
        """Trajectory of the imaging samples."""
        return self.k[self.img]

    @property
    def readout_ms(self):
        """First to last imaging sample of one shot [ms]."""
        t = self.t_adc[self.shots[0]]
        return (t[-1] - t[0]) * 1e3

    def shots_in_img(self):
        """Like `shots`, but as positions inside the imaging signal (signal[self.img])."""
        return [np.searchsorted(self.img, shot) for shot in self.shots]


def build(name, cfg, out_dir="outputs/seq", tag="", te_extra=0.0, navigator=False):
    """Write the design's sequence to <out_dir>/<name><tag>.seq and read it back as a Design."""
    os.makedirs(out_dir, exist_ok=True)
    seq_file = os.path.join(out_dir, f"{name}{tag}.seq")
    if name == "cartesian":
        n_img = sequences.cartesian_gre(cfg, seq_file, te_extra=te_extra, navigator=navigator)
    elif name == "radial":
        n_img = sequences.radial_gre(cfg, seq_file, navigator=navigator)
    elif name == "spiral":
        n_img = sequences.spiral_gre(cfg, seq_file, navigator=navigator)
    else:
        raise ValueError(f"unknown design {name!r}, expected one of {NAMES}")

    k, t_adc, t_exc, flips = seq_io.read_for_simulation(seq_file)
    pulse = np.searchsorted(t_exc, t_adc, side="right") - 1            # the excitation each sample follows
    t_since = t_adc - t_exc[pulse]
    groups = np.split(np.arange(len(t_adc)), np.nonzero(np.diff(pulse))[0] + 1)
    shots = [g[:n_img] for g in groups]                                 # imaging samples come first in every TR
    nav_shots = [g[n_img:] for g in groups] if navigator else None
    img = np.concatenate(shots)
    TE = t_since[img[np.argmin(np.linalg.norm(k[img], axis=1))]]
    dwell = np.median(np.diff(t_adc[shots[0]]))
    return Design(name, seq_file, k, t_adc, t_since, t_exc, flips, float(TE), float(dwell), img, shots, nav_shots)
