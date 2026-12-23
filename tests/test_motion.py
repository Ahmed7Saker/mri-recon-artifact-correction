"""Rigid head motion: the simulation, the navigator, self-navigation and the correction."""
import numpy as np
import pytest
from conftest import encode
from test_reconstruction import error_pct

from mrisim import designs, motion, recon


@pytest.mark.parametrize("name", designs.NAMES)
def test_simulated_motion_equals_moving_every_spin(nav_scans, head, name):
    """The rotated trajectory and phase must give the signal of a head that really moves."""
    d = nav_scans[name]
    theta, shift = motion.path(len(d.shots), 4)
    signal = motion.simulate(head, d, theta, shift)
    for shot in (0, len(d.shots) - 1):
        moved = head.pos @ motion.rot(theta[shot]).T + shift[shot]
        for samples in (d.shots[shot], d.nav_shots[shot]):
            np.testing.assert_allclose(signal[samples], encode(moved, head.amplitude, d.k[samples]), atol=0.01)


@pytest.mark.parametrize("name", designs.NAMES)
def test_navigator_measures_and_removes_the_motion(nav_scans, head, cfg, name):
    d = nav_scans[name]
    truth = motion.path(len(d.shots), 4)
    signal = motion.simulate(head, d, *truth)
    pose = motion.navigator_estimate(d, signal)
    rotation_deg, shift_mm = motion.pose_errors(d, *pose, *truth)
    assert rotation_deg < 0.2 and shift_mm < 0.2                                   # after 4 deg and 4 mm of motion
    k, s = motion.correct(d, signal[d.img], *pose)
    before = error_pct(recon.planned_recon(d, cfg)(signal[d.img]), head.truth[name])
    after = error_pct(recon.Gridded(k, cfg)(s), head.truth[name])
    assert after < 0.35 * before


def test_golden_order_spreads_every_stretch_of_time_over_all_angles():
    n = 201
    order = motion.golden_order(n)
    assert sorted(order) == list(range(n))
    for start in range(0, n - 21, 21):
        angles = np.sort(order[start:start + 21])
        gaps = np.diff(np.append(angles, angles[0] + n))
        assert gaps.max() <= 3 * n / 21                                            # angle order would leave n - 20


def test_golden_angle_self_navigation_beats_no_correction(nav_scans, head, cfg):
    d = nav_scans["radial"]
    n = len(d.shots)
    order = motion.golden_order(n)
    signal = motion.simulate(head, d, *motion.path(n, 4, order))[d.img]
    pose = motion.selfnav(d, signal, cfg, n_iter=8, n_first=n // 10, median=5, order=order, median_shift=False,
                          k_phase=75.0, keep_sharpest=True)
    k, s = motion.correct(d, signal, *pose)
    before = error_pct(recon.planned_recon(d, cfg)(signal), head.truth["radial"])
    after = error_pct(recon.Gridded(k, cfg)(s), head.truth["radial"])
    assert after < 0.5 * before
