"""BrainWeb phantom: load one axial slice, put it on the simulation grid, and compute the ground truth."""
import numpy as np
from scipy.ndimage import zoom

PHANTOM_FOV = 0.192              # the BrainWeb npz from MRzero covers 192 mm in 128 voxels (1.5 mm)


def load_slice(cfg):
    """Return PD, T1, T2 maps of one slice on the simulation grid (cfg.sim_N x cfg.sim_N over cfg.fov)."""
    d = np.load(cfg.phantom_file)
    pd, t1, t2 = (d[k][:, :, cfg.slice_index].astype(np.float64) for k in ("PD_map", "T1_map", "T2_map"))

    # resample 1.5 mm voxels to the simulation spacing (fov / sim_N)
    factor = (PHANTOM_FOV / pd.shape[0]) / (cfg.fov / cfg.sim_N)
    pd = zoom(pd, factor, order=1)                       # proton density: smooth interpolation
    t1 = zoom(t1, factor, order=0)                       # relaxation times: nearest neighbour,
    t2 = zoom(t2, factor, order=0)                       # so no non-physical mixed values appear

    maps = []
    for m in (pd, t1, t2):                               # centre the head in an sim_N x sim_N grid
        out = np.zeros((cfg.sim_N, cfg.sim_N))
        n = min(m.shape[0], cfg.sim_N)
        o_out, o_in = (cfg.sim_N - n) // 2, (m.shape[0] - n) // 2
        out[o_out:o_out + n, o_out:o_out + n] = m[o_in:o_in + n, o_in:o_in + n]
        maps.append(out)
    pd, t1, t2 = maps
    pd[(pd < 1e-3) | (t1 <= 0) | (t2 <= 0)] = 0       # no tissue -> no spin
    return pd, t1, t2


def spin_arrays(cfg, pd, t1, t2):
    """Flatten the maps into one spin per non-empty voxel: positions [m], PD, T1, T2."""
    xs = (np.arange(cfg.sim_N) - cfg.sim_N // 2) * cfg.fov / cfg.sim_N  # FFT convention: index N/2 is x = 0
    X, Y = np.meshgrid(xs, xs, indexing="ij")            # axis 0 = x, axis 1 = y
    keep = pd > 0
    pos = np.stack([X[keep], Y[keep]], axis=1)
    return pos, pd[keep], t1[keep], t2[keep]


def ernst(pd, t1, t2, TR, TE, flip_rad):
    """Steady-state spoiled-GRE signal per voxel (the Ernst formula). 0 where there is no tissue."""
    out = np.zeros_like(pd)
    m = pd > 0
    E1 = np.exp(-TR / t1[m])
    out[m] = pd[m] * np.sin(flip_rad) * (1 - E1) / (1 - np.cos(flip_rad) * E1) * np.exp(-TE / t2[m])
    return out


def ground_truth(cfg, pd, t1, t2, TE, kspace_shape="square"):
    """Ideal image: Ernst contrast on the fine grid, band-limited to the sampled k-space (|k| <= kmax).

    Cropping the central N x N of the fine image's spectrum gives exactly the image a perfect
    N x N Cartesian acquisition would produce, so any remaining difference comes from the physics
    (T2 decay during readout, steady state) or from errors, not from the grid size.
    kspace_shape="disk" keeps only |k| <= kmax: the ideal image for trajectories that cover a disk.
    """
    fine = ernst(pd, t1, t2, cfg.TR, TE, np.deg2rad(cfg.flip_deg))
    F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(fine)))
    c, h = cfg.sim_N // 2, cfg.N // 2
    F = F[c - h:c + h, c - h:c + h]
    if kspace_shape == "disk":                       # radial/spiral sample a disk |k| <= kmax, not a square
        kx = np.arange(-h, h)
        F = F * ((kx[:, None] ** 2 + kx[None, :] ** 2) <= h ** 2)
    img = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(F))) * (cfg.N / cfg.sim_N) ** 2
    return np.abs(img)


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
