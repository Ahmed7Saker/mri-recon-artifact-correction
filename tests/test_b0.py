"""Off-resonance: the field-map measurement and the frequency-segmented correction."""
import numpy as np
import pytest
from test_reconstruction import error_pct

from mrisim import b0, designs, recon


@pytest.fixture(scope="module")
def field(cfg, head):
    return b0.true_field_map(cfg, head.image, 200)


def test_field_map_has_the_requested_peak_inside_the_head(field, head):
    assert np.abs(field[head.inside]).max() == pytest.approx(200)


def test_dual_echo_scan_measures_the_field(cfg, scans, head, field, tmp_path):
    first = scans["cartesian"]
    second = designs.build("cartesian", cfg, out_dir=str(tmp_path), te_extra=2e-3)
    rec = recon.planned_recon(first, cfg)
    images = [rec(head.simulate(echo, df=field[head.inside])[echo.img]) for echo in (first, second)]
    measured, mask = b0.measure_field_map(*images, 2e-3)
    assert mask[head.inside].mean() > 0.98
    assert np.sqrt(np.mean((measured - field)[mask] ** 2)) < 5                    # [Hz], of a 200 Hz peak


@pytest.mark.parametrize("name", designs.NAMES)
def test_correction_removes_the_blur(cfg, scans, signals, head, field, name):
    d = scans[name]
    rec = recon.planned_recon(d, cfg)
    signal = head.simulate(d, df=field[head.inside])[d.img]
    corrected = b0.frequency_segmented(rec, signal, d.t_since[d.img], field)
    images = rec(signals[name]), rec(signal), corrected
    without_field, before, after = (error_pct(image, head.truth[name]) for image in images)
    assert after - without_field < 0.5 * (before - without_field)
