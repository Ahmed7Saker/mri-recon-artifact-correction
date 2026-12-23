"""The MRzero Core adapter, against the closed-form signal of a perfectly spoiled gradient echo."""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("MRzeroCore")

from mrisim import designs, mrzero  # noqa: E402  (after the check for MRzeroCore)
from mrisim.config import CFG  # noqa: E402


def closed_form(pos, PD, T1, T2, k, t_adc, t_exc, flips, df):
    """Pulse by pulse: Mz -> sin(a) Mz is read out, cos(a) Mz recovers with T1 until the next pulse."""
    pulse = np.searchsorted(t_exc, t_adc, side="right") - 1
    signal, mz = np.zeros(len(t_adc), complex), np.ones(len(PD))
    for i, a in enumerate(flips):
        n = pulse == i
        t = t_adc[n] - t_exc[i]
        signal[n] = (np.exp(-np.outer(t, 1 / T2) - 2j * np.pi * (k[n] @ pos.T + np.outer(t, df)))
                     @ (PD * np.sin(a) * mz))
        if i + 1 < len(flips):
            mz = 1 + (np.cos(a) * mz - 1) * np.exp(-(t_exc[i + 1] - t_exc[i]) / T1)
    return signal


@pytest.fixture(scope="module")
def spins():
    """Forty spins with random positions, relaxation times and off-resonance."""
    rng = np.random.default_rng(0)
    return dict(pos=rng.uniform(-0.08, 0.08, (40, 2)), PD=rng.uniform(0.5, 1, 40), T1=rng.uniform(0.3, 4, 40),
                T2=rng.uniform(0.02, 0.3, 40), df=rng.uniform(-200, 200, 40))


@pytest.mark.parametrize("name", designs.NAMES)
def test_signal_matches_the_closed_form(nav_scans, spins, name):
    d = nav_scans[name]
    df = spins["df"]
    tissue = [spins[key] for key in ("pos", "PD", "T1", "T2")]
    signal = mrzero.simulate(*tissue, d.k, d.t_adc, d.t_exc, d.flips, device="cpu", df=df)
    expected = closed_form(*tissue, d.k, d.t_adc, d.t_exc, d.flips, df)
    assert np.abs(signal - expected).max() < 2e-3 * np.abs(expected).max()


def test_spins_can_be_simulated_in_chunks(nav_scans, spins, monkeypatch):
    d = nav_scans["spiral"]
    args = [spins[key] for key in ("pos", "PD", "T1", "T2")] + [d.k, d.t_adc, d.t_exc, d.flips]
    whole = mrzero.simulate(*args, device="cpu", df=spins["df"])
    monkeypatch.setattr(mrzero, "free_gpu_bytes", lambda device: 2 * 64 * 7 * 2500)      # room for a few spins
    np.testing.assert_allclose(mrzero.simulate(*args, device="cpu", df=spins["df"]), whole, atol=1e-4)


@pytest.mark.parametrize("name", designs.NAMES)
def test_events_keep_the_order_and_timing_of_the_seq_file(nav_scans, cfg, name):
    d = nav_scans[name]
    seq = mrzero.build_sequence(d.k, d.t_adc, d.t_exc, d.flips)
    assert len(seq) == cfg.n_dummy + len(d.shots)
    for rep in seq[:cfg.n_dummy]:
        assert not rep.adc_usage.any()
        assert float(rep.event_time.sum()) == pytest.approx(cfg.TR)
    kt = seq.get_kspace().numpy()
    np.testing.assert_allclose(kt[:, :2], d.k, atol=1e-3)
    np.testing.assert_allclose(kt[:, 3], d.t_since, atol=1e-8)


def test_magnetization_starts_relaxed_and_decays_to_the_steady_state():
    cfg = replace(CFG, N=2, flip_deg=30.0, n_dummy=300)
    trace = mrzero.voxel_magnitudes(cfg, [1.0], [1.0], [0.1], 0, trace=True, device="cpu")[:, 0]
    e1, a = np.exp(-cfg.TR), np.deg2rad(cfg.flip_deg)
    assert trace[0] == pytest.approx(np.sin(a), abs=1e-6)
    assert np.all(np.diff(trace[:50]) < 0)
    assert trace[-1] == pytest.approx(np.sin(a) * (1 - e1) / (1 - np.cos(a) * e1), rel=1e-4)      # Ernst formula
    first = mrzero.voxel_magnitudes(cfg, [1.0], [1.0], [0.1], 0, device="cpu")
    assert first.shape == (1, 1)
    assert first[0, 0] == pytest.approx(trace[cfg.n_dummy], abs=1e-6)


def test_wrong_event_arrays_are_refused():
    with pytest.raises(ValueError):
        mrzero.build_sequence(np.zeros((2, 2)), [0.0, 1.0], [0.5], [0.1])                # sample before the pulse
    with pytest.raises(ValueError):
        mrzero.build_sequence(np.zeros((2, 2)), [1.0, 2.0], [0.0, 0.5], [0.1])           # one flip for two pulses
