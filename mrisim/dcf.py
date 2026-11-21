"""Density compensation: how much k-space area each sample stands for."""
import numpy as np
from scipy.spatial import Voronoi


def ramp_radial(k, n_spokes, step):
    """Analytic radial weight = area of the ring segment each sample owns: pi * |k| * step / n_spokes.

    n_spokes full spokes over 180 deg put 2*n_spokes samples on every circle of radius |k|,
    so each owns an arc of 2 pi |k| / (2 n_spokes) and a radial width of `step`.
    """
    return np.pi * np.linalg.norm(k, axis=1) * step / n_spokes


def voronoi(k, guard_step):
    """Area of each sample's Voronoi cell (the region of k-space closer to it than to any other sample).

    Cells on the outer edge would be infinite, so a ring of guard points just outside the
    trajectory closes them; the guard points themselves are discarded.
    """
    k = np.asarray(k, dtype=float)
    r_out = np.linalg.norm(k, axis=1).max() + guard_step
    n_guard = int(np.ceil(2 * np.pi * r_out / guard_step))
    a = 2 * np.pi * np.arange(n_guard) / n_guard
    pts = np.vstack([k, np.stack([r_out * np.cos(a), r_out * np.sin(a)], 1)])

    vor = Voronoi(pts)
    areas = np.empty(len(k))
    for i in range(len(k)):
        verts = vor.vertices[vor.regions[vor.point_region[i]]]
        c = verts.mean(axis=0)                                        # order the corners by angle
        verts = verts[np.argsort(np.arctan2(verts[:, 1] - c[1], verts[:, 0] - c[0]))]
        x, y = verts[:, 0], verts[:, 1]
        areas[i] = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))   # shoelace formula
    return areas


def pipe_menon(gridder, n_iter=25):
    if hasattr(gridder, "pipe_menon"):                 # runs on the gridder's device (GPU)
        return gridder.pipe_menon(n_iter)
    return _pipe_menon_numpy(gridder, n_iter)


def _pipe_menon_numpy(gridder, n_iter=25):
    """Iterative DCF (Pipe & Menon 1999): repeat w <- w / (A A^T w) until the gridded density is flat.

    A A^T w is "grid the weights, then read them back": it measures how crowded each sample's
    neighbourhood is. Dividing by it shrinks weights where samples crowd (the centre) and keeps
    them where samples are sparse (the edge).
    """
    w = np.ones(gridder.A.shape[0])
    for _ in range(n_iter):
        w = w / gridder.interp(gridder.grid(w))
    return w


def spiral_analytic(k, n_interleaves):
    """Analytic spiral weight (Meyer / Hoge): area = step along the path x gap to the neighbour interleave.

    The step along the path is |dk| between consecutive samples; the neighbour interleave sits a
    constant distance away radially, so the perpendicular gap scales with |sin(angle of dk - angle of k)|.
    """
    k = np.asarray(k).reshape(n_interleaves, -1, 2)
    dk = np.gradient(k, axis=1)                                   # direction and size of each step
    ang = np.arctan2(dk[..., 1], dk[..., 0]) - np.arctan2(k[..., 1], k[..., 0])
    return (np.linalg.norm(dk, axis=-1) * np.abs(np.sin(ang))).ravel()
