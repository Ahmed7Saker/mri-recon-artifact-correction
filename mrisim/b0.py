"""B0 off-resonance: a realistic field map, its measurement, and the correction.

The true field (what the simulation uses)
    A smooth map on the simulation grid [Hz]: one strong susceptibility hot spot and two weaker ones near
    the edge of the head (air / tissue boundaries, like the sinuses and the ear canals), plus a linear and a
    quadratic term (imperfect shimming). Scaled so the largest |off-resonance| inside the head = peak_hz.
    Every spin gets the field at its own position, so the 4 spins inside one image pixel can disagree:
    near the hot spots this dephases the pixel (signal loss that no correction can bring back).

The measured field (what the correction uses: never the true map)
    A separate dual-echo Cartesian scan, as on a real scanner: the same sequence twice, the second with
    the echo time delta_TE later. A spin at off-resonance f gains the phase -2 pi f TE, so
        f = -angle(I2 * conj(I1)) / (2 pi delta_TE)
    It is measured with its own receiver noise; pixels without signal are masked, the map is smoothed
    inside the head and extended outside by the nearest measured value (standard field-map processing).

The correction: frequency-segmented reconstruction (Man, Pauly, Macovski 1997)
    Multiplying the data by exp(+i 2 pi f t) (t = time since the excitation) removes the off-resonance
    phase exactly for every spin at f, so the image reconstructed from that demodulated data is sharp
    wherever the field equals f. This is done for frequencies every step_hz across the map's range and
    every pixel takes the image made at its own frequency (linear interpolation between the two nearest).
    It works the same way for all three designs: only the reconstruction function differs.
"""
import numpy as np
from scipy import ndimage


def true_field_map(cfg, pd, peak_hz):
    """Off-resonance [Hz] on the simulation grid (cfg.sim_N x cfg.sim_N)."""
    if not peak_hz:
        return np.zeros((cfg.sim_N, cfg.sim_N))
    u = (np.arange(cfg.sim_N) - cfg.sim_N // 2) / (cfg.sim_N / 2)       # -1 .. 1 across the FOV
    X, Y = np.meshgrid(u, u, indexing="ij")
    blob = lambda x0, y0, w: np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * w ** 2))
    shape = (1.0 * blob(0.05, 0.62, 0.12)                                # strong hot spot at the edge
             - 0.5 * blob(-0.62, -0.05, 0.10) - 0.5 * blob(0.62, -0.05, 0.10)   # two weaker, opposite sign
             + 0.25 * X + 0.10 * Y + 0.15 * (X ** 2 + Y ** 2))           # shim residual
    inside = pd > 0
    return shape * (peak_hz / np.abs(shape[inside]).max())


def on_recon_grid(cfg, fine_map):
    """Fine-grid map -> reconstruction grid (recon pixel j sits at simulation pixel j * sim_N / N)."""
    s = cfg.sim_N // cfg.N
    return fine_map[::s, ::s]


def measure_field_map(I1, I2, delta_te, mask_frac=0.15, smooth_px=1.0):
    """Field map [Hz] from two complex images taken delta_te apart (see the module docstring)."""
    df = -np.angle(I2 * np.conj(I1)) / (2 * np.pi * delta_te)
    mag = np.abs(I1)
    mask = ndimage.binary_fill_holes(mag > mask_frac * np.percentile(mag, 99))
    w = mag ** 2 * mask
    num, den = ndimage.gaussian_filter(df * w, smooth_px), ndimage.gaussian_filter(w, smooth_px)
    smooth = np.where(den > 1e-12 * den.max(), num / np.maximum(den, 1e-30), 0.0)
    _, idx = ndimage.distance_transform_edt(~mask, return_indices=True)  # nearest measured pixel
    filled = smooth[idx[0], idx[1]]
    filled[mask] = smooth[mask]
    return ndimage.gaussian_filter(filled, 1.0), mask


def frequency_segmented(recon_at, signal, t_since, df_map, step_hz=10.0):
    """Off-resonance-corrected image (see the module docstring).

    recon_at : function signal -> complex N x N image (the design's own reconstruction)
    t_since  : time of every sample since its excitation [s]
    df_map   : off-resonance on the reconstruction grid [Hz]
    """
    s, t = np.asarray(signal), np.asarray(t_since)
    lo, hi = float(df_map.min()), float(df_map.max())
    if hi - lo < 1e-6:
        return recon_at(s * np.exp(2j * np.pi * lo * t))
    n = int(np.ceil((hi - lo) / step_hz)) + 1
    freqs = np.linspace(lo, hi, n)
    stack = np.stack([recon_at(s * np.exp(2j * np.pi * f * t)) for f in freqs])
    pos = (df_map - lo) / (freqs[1] - freqs[0])
    i0 = np.clip(np.floor(pos).astype(int), 0, n - 2)
    frac = pos - i0
    ii, jj = np.indices(df_map.shape)
    return (1 - frac) * stack[i0, ii, jj] + frac * stack[i0 + 1, ii, jj]
