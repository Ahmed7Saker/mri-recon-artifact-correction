"""The BrainWeb head phantom: one axial slice as spins, its simulated signal, and the ground-truth images."""
import numpy as np
from scipy.ndimage import zoom

PHANTOM_FOV = 0.192              # the phantom file covers 192 mm with 128 voxels (1.5 mm)


def load_slice(cfg):
    """PD, T1 and T2 maps of one slice on the simulation grid (cfg.sim_N x cfg.sim_N over cfg.fov)."""
    d = np.load(cfg.phantom_file)
    pd, t1, t2 = (d[key][:, :, cfg.slice_index].astype(np.float64) for key in ("PD_map", "T1_map", "T2_map"))

    # resample 1.5 mm voxels to the simulation spacing (fov / sim_N)
    factor = (PHANTOM_FOV / pd.shape[0]) / (cfg.fov / cfg.sim_N)
    pd = zoom(pd, factor, order=1)                       # proton density: smooth interpolation
    t1 = zoom(t1, factor, order=0)                       # relaxation times: nearest neighbour,
    t2 = zoom(t2, factor, order=0)                       # so no non-physical mixed values appear

    pd, t1, t2 = (_centre(m, cfg.sim_N) for m in (pd, t1, t2))
    pd[(pd < 1e-3) | (t1 <= 0) | (t2 <= 0)] = 0          # no tissue -> no spin
    return pd, t1, t2


def _centre(m, size):
    """Crop or zero-pad a square map to size x size around its centre."""
    out = np.zeros((size, size))
    n = min(m.shape[0], size)
    o_out, o_in = (size - n) // 2, (m.shape[0] - n) // 2
    out[o_out:o_out + n, o_out:o_out + n] = m[o_in:o_in + n, o_in:o_in + n]
    return out


def spin_arrays(cfg, pd, t1, t2):
    """One spin per non-empty voxel: positions (n, 2) [m], PD, T1, T2."""
    xs = (np.arange(cfg.sim_N) - cfg.sim_N // 2) * cfg.fov / cfg.sim_N   # FFT convention: index N/2 is x = 0
    X, Y = np.meshgrid(xs, xs, indexing="ij")            # axis 0 = x, axis 1 = y
    keep = pd > 0
    return np.stack([X[keep], Y[keep]], axis=1), pd[keep], t1[keep], t2[keep]


def ground_truth(cfg, fine, kspace_shape="square"):
    """Band-limit a fine-grid image to the sampled part of k-space.

    Cropping the central N x N of its spectrum gives exactly the image a perfect N x N Cartesian scan would
    produce, so any remaining difference comes from the physics (T2 decay during the readout, steady state)
    or from errors, not from the grid size. kspace_shape="disk" keeps only |k| <= kmax: the ideal image of a
    trajectory that covers a disk.
    """
    F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(fine)))
    c, h = cfg.sim_N // 2, cfg.N // 2
    F = F[c - h:c + h, c - h:c + h]
    if kspace_shape == "disk":
        kx = np.arange(-h, h)
        F = F * ((kx[:, None] ** 2 + kx[None, :] ** 2) <= h ** 2)
    return np.abs(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(F))) * (cfg.N / cfg.sim_N) ** 2)


class Phantom:
    """BrainWeb slice, its spins, and what each design measures of them."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.pd, self.t1, self.t2 = load_slice(cfg)
        self.pos, self.PD, self.T1, self.T2 = spin_arrays(cfg, self.pd, self.t1, self.t2)
        self.keep = self.pd > 0
        self._contrast = {}

    # mrzero is imported where it is used: everything except these two methods works without MRzeroCore.
    def simulate(self, design, k=None, df=None):
        """Noise-free signal of every ADC sample, complex (n,).

        k: trajectory that is really played (default: the planned one); df: off-resonance per spin [Hz].
        """
        from mrisim import mrzero
        return mrzero.simulate(self.pos, self.PD, self.T1, self.T2, design.k if k is None else k,
                               design.t_adc, design.t_exc, design.flips, df=df)

    def contrast(self, TE, device=None):
        """MRzero signal magnitude of every voxel at the first imaging excitation, on the simulation grid."""
        from mrisim import mrzero
        if TE not in self._contrast:
            fine = np.zeros_like(self.pd)
            fine[self.keep] = mrzero.voxel_magnitudes(self.cfg, self.PD, self.T1, self.T2, TE, device=device)[0]
            self._contrast[TE] = fine
        return self._contrast[TE]

    def truths(self, design):
        """The two ground truths of a design.

        own    : what this design can ideally give (square k-space for Cartesian, disk for radial / spiral)
        common : full square k-space for all three designs
        Both use the design's own TE: the contrast at TE is physics, not a reconstruction error.
        """
        fine = self.contrast(design.TE)
        square = ground_truth(self.cfg, fine, "square")
        own = square if design.name == "cartesian" else ground_truth(self.cfg, fine, "disk")
        return {"own": own, "common": square}

    def noise_sigma(self, dwell):
        """Noise standard deviation per complex sample, for a receiver that samples every `dwell` seconds.

        The Cartesian inverse FFT (1/M normalisation, M = N * N * readout_os samples) turns the (sim_N/N)^2
        spins of a pixel, each with post-dummy magnetization m, into a pixel value of (sim_N/N)^2 * m, and
        sample noise sigma into image noise sigma / sqrt(M). sigma is set so that (mean brain signal) /
        (image noise) = cfg.snr for Cartesian. All designs share the receiver, so sigma ~ 1 / sqrt(dwell).
        """
        cfg = self.cfg
        level = self.contrast(0.0)[self.keep].mean()
        M = cfg.N * cfg.N * cfg.readout_os
        sigma_cart = level * (cfg.sim_N / cfg.N) ** 2 * np.sqrt(M) / cfg.snr
        dwell_cart = cfg.dwell / cfg.readout_os
        return float(sigma_cart * np.sqrt(dwell_cart / dwell))
