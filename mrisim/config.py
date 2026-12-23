"""All shared parameters live here, so every module and every step uses the same numbers."""
from dataclasses import dataclass
from pathlib import Path

GAMMA_BAR = 42.577478e6          # gyromagnetic ratio / 2 pi of 1H [Hz/T]
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    # ---- geometry
    fov: float = 0.220           # field of view [m]
    N: int = 128                 # reconstruction matrix (N x N)
    sim_N: int = 256             # simulation grid (finer than N, avoids the "inverse crime")
    # ---- hardware (PyPulseq system limits)
    max_grad: float = 40.0       # [mT/m]
    max_slew: float = 150.0      # [T/m/s]
    grad_raster: float = 10e-6   # [s]
    # ---- spoiled gradient echo
    TR: float = 10e-3            # [s]
    flip_deg: float = 15.0
    # Dummy pulses bring the signal to its steady state. The slowest tissue (CSF, T1 4.16 s) approaches it by
    # cos(15 deg) * exp(-TR/T1) per pulse: still 5.4 % off after 150 pulses, 0.003 % off after 350.
    n_dummy: int = 350
    dwell: float = 10e-6         # time per k-space step along the Cartesian / radial readout [s]
    readout_os: int = 2          # readout oversampling (ADC samples per k-space step)
    # ---- the three designs (Cartesian acquires N lines)
    n_spokes: int = 201          # radial
    n_interleaves: int = 20      # spiral
    spiral_fov_os: float = 1.25  # spiral turns spaced for a 1.25x larger FOV (pushes aliasing out)
    # ---- receiver noise, sized so that the Cartesian image has this SNR (mean brain signal / noise
    #      standard deviation). All designs share the receiver: the noise per sample grows as
    #      1 / sqrt(dwell), so a design that samples faster gets more noise per sample.
    snr: float = 30.0
    seed: int = 1234
    # ---- phantom
    phantom_file: str = str(ROOT / "data" / "subject05.npz")
    slice_index: int = 64        # axial slice of the 128^3 BrainWeb volume

    @property
    def dk(self):
        """k-space step = 1 / FOV [1/m]."""
        return 1.0 / self.fov

    @property
    def kmax(self):
        """Edge of k-space = N / (2 FOV) [1/m]."""
        return self.N / (2 * self.fov)


CFG = Config()
