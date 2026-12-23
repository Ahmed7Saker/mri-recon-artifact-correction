"""Gradient delay and eddy currents: the model, the calibration and the data-only estimates."""
import numpy as np
import pytest

from mrisim import gradient_system as gs


def test_an_ideal_system_plays_the_planned_path(scans, cfg):
    for d in scans.values():
        k = gs.Waveforms(d).k_played(gs.LEVELS["none"])
        assert np.abs(k - d.k).max() < 0.01 * cfg.dk


def test_a_delay_shifts_the_cartesian_lines_along_the_readout(scans, cfg):
    d = scans["cartesian"]
    shift = (gs.Waveforms(d).k_played(gs.GradientSystem(delay_us=(5.0, 5.0))) - d.k)[d.img] / cfg.dk
    np.testing.assert_allclose(shift[:, 0], -5e-6 / cfg.dwell, atol=0.01)         # half a k-space step
    np.testing.assert_allclose(shift[:, 1], 0, atol=0.01)


def test_eddy_currents_follow_the_step_response():
    t = np.arange(5000) * gs.DT
    step = np.where(t >= 1e-3, 1.0, 0.0)
    played = gs.apply_axis(t, step, 0.0, [(0.02, 0.5e-3)])
    after = t >= 1e-3
    np.testing.assert_allclose(played[after], 1 - 0.02 * np.exp(-(t[after] - 1e-3) / 0.5e-3), atol=1e-6)
    assert np.all(played[~after] == 0)


def test_the_calibration_predicts_the_played_path(scans, cfg):
    true = gs.LEVELS["strong"]
    fitted = gs.calibrate(true, seed=0)
    np.testing.assert_allclose(fitted.delay_us, true.delay_us, atol=0.3)
    d = scans["radial"]
    waveforms = gs.Waveforms(d)
    planned, predicted = (np.linalg.norm((k - waveforms.k_played(true))[d.img], axis=1).max() / cfg.dk
                          for k in (d.k, waveforms.k_played(fitted)))
    assert predicted < 0.05 * planned


def test_projections_reveal_the_delay_of_each_axis(scans, head, cfg):
    d = scans["radial"]
    k = gs.Waveforms(d).k_played(gs.GradientSystem(delay_us=(5.0, 3.0)))
    signal = head.simulate(d, k=k)[d.img]
    tau, phi = gs.radial_phase_slope(signal, d.k_img, d.t_adc[d.img], cfg.n_spokes, cfg.fov)
    np.testing.assert_allclose(1e6 * np.array(gs.fit_axis_delays(tau, phi)), [5, 3], atol=0.25)


def test_autofocus_finds_a_minimum_between_the_grid_points():
    best, evaluations = gs.autofocus(lambda x, y: (x - 1.3) ** 2 + (y + 0.4) ** 2, [(-2, 8), (-1, 1)])
    assert best == pytest.approx((1.3, -0.4), abs=0.2)
    assert evaluations <= 3 * 7 ** 2
