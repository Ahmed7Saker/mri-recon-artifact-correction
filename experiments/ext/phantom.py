"""B0 off-resonance maps for Exp E."""
import numpy as np
from scipy.ndimage import zoom


def smooth_off_resonance_map(cfg, pd, peak_hz=50.0):
    """Smooth 2D B0 off-resonance map [Hz] on the simulation grid, scaled to `peak_hz` inside tissue."""
    if peak_hz == 0:
        return np.zeros((cfg.sim_N, cfg.sim_N), dtype=np.float64)
    u = np.linspace(-1.0, 1.0, cfg.sim_N)
    X, Y = np.meshgrid(u, u, indexing="ij")
    raw = 0.6 * np.exp(-((X - 0.15) ** 2 + (Y + 0.1) ** 2) / 0.25) + 0.4 * X - 0.25 * Y ** 2
    mask = pd > 0
    if not np.any(mask):
        return np.zeros((cfg.sim_N, cfg.sim_N), dtype=np.float64)
    scale = np.max(np.abs(raw[mask]))
    return raw * (peak_hz / scale) if scale > 0 else np.zeros_like(raw)


def downsample_map(cfg, arr):
    """Resample a (sim_N, sim_N) map to the reconstruction grid (N, N)."""
    if arr.shape == (cfg.N, cfg.N):
        return arr.copy()
    return zoom(arr, cfg.N / arr.shape[0], order=1)
