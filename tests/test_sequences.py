"""The .seq files: hardware limits, timing and k-space coverage."""
from dataclasses import replace

import numpy as np
import pypulseq as pp
import pytest

from mrisim import designs, sequences
from mrisim.config import GAMMA_BAR


@pytest.mark.parametrize("name", designs.NAMES)
def test_gradients_stay_within_the_hardware_limits(nav_scans, cfg, name):
    seq = pp.Sequence()
    seq.read(nav_scans[name].seq_file)
    waveforms = [wave for wave in seq.waveforms_and_times()[0][:3] if wave.size]
    assert len(waveforms) >= 2
    for t, g in waveforms:
        amplitude = np.abs(g).max() / GAMMA_BAR                                   # [T/m]
        steps = np.diff(t) > 1e-9
        slew = np.abs(np.diff(g)[steps] / np.diff(t)[steps]).max() / GAMMA_BAR    # [T/m/s]
        assert amplitude <= 1.001e-3 * cfg.max_grad
        assert slew <= 1.001 * cfg.max_slew


@pytest.mark.parametrize("name, shots", [("cartesian", 64), ("radial", 101), ("spiral", 10)])
def test_every_repetition_has_one_pulse_and_lasts_tr(scans, cfg, name, shots):
    d = scans[name]
    assert len(d.shots) == shots
    assert len(d.t_exc) == cfg.n_dummy + shots
    np.testing.assert_allclose(np.diff(d.t_exc), cfg.TR, atol=1e-9)
    np.testing.assert_allclose(np.rad2deg(d.flips), cfg.flip_deg, atol=1e-3)
    assert d.t_adc[0] > d.t_exc[cfg.n_dummy]                                      # no data from the dummies


def test_cartesian_samples_every_line_of_the_grid(scans, cfg):
    k = scans["cartesian"].k_img.reshape(cfg.N, -1, 2) / cfg.dk
    np.testing.assert_allclose(k[:, :, 1], np.arange(-cfg.N // 2, cfg.N // 2)[:, None] * np.ones(k.shape[1]), atol=1e-3)
    np.testing.assert_allclose(np.diff(k[:, :, 0], axis=1), 1 / cfg.readout_os, atol=1e-3)


def test_radial_spokes_cross_the_centre_at_equal_angles(scans, cfg):
    k = scans["radial"].k_img.reshape(cfg.n_spokes, -1, 2)
    assert np.linalg.norm(k, axis=2).min(axis=1).max() < 0.51 * cfg.dk / cfg.readout_os
    ends = k[:, -1] - k[:, 0]
    np.testing.assert_allclose(np.diff(np.unwrap(np.arctan2(ends[:, 1], ends[:, 0]))), np.pi / cfg.n_spokes, atol=1e-5)


def test_spiral_interleaves_run_from_the_centre_to_the_edge(scans, cfg):
    k = scans["spiral"].k_img.reshape(cfg.n_interleaves, -1, 2)
    r = np.linalg.norm(k, axis=2)
    assert r[:, 0].max() < 0.1 * cfg.dk
    assert 0.98 * cfg.kmax < r[:, -1].min() < 1.1 * cfg.kmax
    assert np.linalg.norm(np.diff(k, axis=1), axis=2).max() <= 1.001 * cfg.dk / cfg.readout_os


def test_second_echo_is_later_by_exactly_the_echo_spacing(scans, cfg, tmp_path):
    echo2 = designs.build("cartesian", cfg, out_dir=str(tmp_path), te_extra=2e-3)
    first = scans["cartesian"]
    assert echo2.TE - first.TE == pytest.approx(2e-3, abs=1e-9)
    np.testing.assert_allclose(echo2.k, first.k, atol=1e-3 * cfg.dk)


@pytest.mark.parametrize("name", designs.NAMES)
def test_navigator_is_a_circle_and_leaves_the_imaging_samples_alone(scans, nav_scans, cfg, name):
    plain, nav = scans[name], nav_scans[name]
    np.testing.assert_allclose(nav.k_img, plain.k_img, atol=1e-3 * cfg.dk)
    circles = np.array([nav.k[shot] for shot in nav.nav_shots])
    assert circles.shape == (len(plain.shots), 128, 2)
    np.testing.assert_allclose(np.linalg.norm(circles, axis=2), 6 * cfg.dk, atol=0.02 * cfg.dk)


def test_too_short_tr_is_refused_with_the_shortest_one_that_fits(cfg, tmp_path):
    path = str(tmp_path / "spiral.seq")
    with pytest.raises(sequences.TRTooShortError) as error:
        sequences.spiral_gre(replace(cfg, TR=2e-3), path)
    assert error.value.min_tr > 2e-3
    sequences.spiral_gre(replace(cfg, TR=error.value.min_tr), path)               # the suggested TR works
