"""Reconstructions and density compensation, against direct sums and known images."""
import numpy as np
import pytest
from conftest import encode

from mrisim import dcf, metrics, recon
from mrisim.gridding import KBGridder


def error_pct(image, truth):
    return 100 * metrics.nrmse(metrics.scaled(image, truth), truth)


def test_cartesian_fft_returns_the_object(scans, signals, head, cfg):
    image = recon.planned_recon(scans["cartesian"], cfg)(signals["cartesian"])
    # only the magnitude: ADC samples sit in the middle of their dwell time, which adds a phase ramp along x
    np.testing.assert_allclose(np.abs(image), head.image, atol=2e-3)


@pytest.mark.parametrize("name", ["radial", "spiral"])
def test_gridding_returns_the_object(scans, signals, head, cfg, name):
    image = recon.planned_recon(scans[name], cfg)(signals[name])
    assert error_pct(image, head.truth[name]) < 3                       # sharp edges on a small matrix: about 2.4


def test_gridding_equals_the_direct_sum(cfg):
    """A^T, FFT and deapodization together must do what the slow adjoint Fourier sum does."""
    rng = np.random.default_rng(0)
    k = rng.uniform(-0.9 * cfg.kmax, 0.9 * cfg.kmax, (300, 2))
    s = rng.standard_normal(300) + 1j * rng.standard_normal(300)
    x = (np.arange(cfg.N) - cfg.N // 2) * cfg.fov / cfg.N
    X, Y = np.meshgrid(x, x, indexing="ij")
    direct = np.conj(encode(k, np.conj(s), np.stack([X.ravel(), Y.ravel()], 1))).reshape(cfg.N, cfg.N)
    gridded = KBGridder(k, cfg).recon(s, np.ones(300))
    scale = np.vdot(gridded, direct) / np.vdot(gridded, gridded)
    assert np.linalg.norm(scale * gridded - direct) < 0.005 * np.linalg.norm(direct)


@pytest.mark.parametrize("name", ["radial", "spiral"])
def test_pipe_menon_weights_flatten_the_sampling_density(scans, cfg, name):
    grid = KBGridder(scans[name].k_img, cfg)
    w = grid.pipe_menon()
    density = grid._matvec(grid.A, grid._matvec(grid.AT, grid._to_device(w))).cpu().numpy()
    assert np.all(w > 0)
    assert np.abs(density - 1).max() < 0.05


def test_geometric_weights_add_up_to_the_area_of_the_disk(scans, cfg):
    step, area = cfg.dk / cfg.readout_os, np.pi * cfg.kmax ** 2
    radial, spiral = scans["radial"].k_img, scans["spiral"].k_img
    assert dcf.ramp_radial(radial, cfg.n_spokes, step).sum() == pytest.approx(area, rel=0.03)
    assert dcf.voronoi(radial, step).sum() == pytest.approx(area, rel=0.03)
    assert dcf.voronoi(spiral, step).sum() == pytest.approx(area, rel=0.03)


def test_smoothing_windows(cfg):
    k = np.stack([np.linspace(0, cfg.kmax, 101), np.zeros(101)], 1)
    none, mild, hamming = (recon.window(k, cfg, kind) for kind in recon.SMOOTHING)
    assert np.all(none == 1)
    assert np.all(mild[:70] == 1) and mild[-1] == pytest.approx(0, abs=1e-12)
    assert hamming[0] == pytest.approx(1) and hamming[-1] == pytest.approx(0.08)
    with pytest.raises(ValueError):
        recon.window(k, cfg, "strong")
