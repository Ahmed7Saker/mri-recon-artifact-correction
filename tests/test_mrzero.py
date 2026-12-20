"""Small CPU checks for the MRzero adapter. Run with python -m unittest discover -s tests."""
from dataclasses import replace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mrisim import designs, mrzero
from mrisim.config import CFG


class MRzeroTests(unittest.TestCase):
    def test_transient_starts_relaxed_and_evolves_through_dummies(self):
        cfg = replace(CFG, n_dummy=4, N=2, flip_deg=30.0)
        tissue = ([1.0], [1.0], [0.1])
        trace = mrzero.voxel_magnitudes(cfg, *tissue, 0, trace=True, device="cpu")[:, 0]
        self.assertAlmostEqual(float(trace[0]), 0.5, places=6)
        self.assertTrue(np.all(np.diff(trace) < 0))
        first = mrzero.voxel_magnitudes(cfg, *tissue, 0, device="cpu")
        self.assertAlmostEqual(float(first[0, 0]), float(trace[cfg.n_dummy]), places=6)

    def test_pulseq_adc_order_and_timing(self):
        # Check both ADC windows in each shot and the RF-only dummy repetitions.
        cfg = replace(CFG, n_dummy=2)
        with tempfile.TemporaryDirectory() as folder:
            for name in designs.NAMES:
                with self.subTest(name=name):
                    d = designs.build(name, cfg, out_dir=folder, navigator=True)
                    seq = mrzero.build_sequence(d.k, d.t_adc, d.t_exc, d.flips)
                    self.assertEqual(len(seq), cfg.n_dummy + len(d.shots))
                    self.assertEqual(len(d.nav), 128 * len(d.shots))
                    for rep in seq[:cfg.n_dummy]:
                        self.assertFalse(rep.adc_usage.any())
                        self.assertAlmostEqual(float(rep.event_time.sum()), cfg.TR)
                    kt = seq.get_kspace().numpy()
                    np.testing.assert_allclose(kt[:, :2], d.k, atol=1e-4)
                    np.testing.assert_allclose(kt[:, 3], d.t_since, atol=1e-8)

    def test_phase_and_signal_scale(self):
        # A quarter turn from position, then another quarter turn from B0.
        signal = mrzero.simulate([[0.025, 0]], [2.0], [1.0], [0.1],
                                 [[0, 0], [10, 0], [10, 0]], [0, 0, 0.001],
                                 [0], [np.pi / 2], df=[250.0], device="cpu")
        np.testing.assert_allclose(signal.numpy(), [2, -2j, -2 * np.exp(-0.01)], atol=1e-6)

    def test_voxel_measurement_matches_first_unencoded_sample(self):
        cfg = replace(CFG, n_dummy=4)
        pd, t1, t2 = [0.7, 0.9], [0.83, 1.33], [0.08, 0.1]
        te = 0.0013
        mag = mrzero.voxel_magnitudes(cfg, pd, t1, t2, te, device="cpu")
        exc = np.arange(cfg.n_dummy + 1) * cfg.TR
        args = (np.zeros((2, 2)), pd, t1, t2, [[0, 0]], [exc[-1] + te], exc,
                np.full(len(exc), np.deg2rad(cfg.flip_deg)))
        signal = mrzero.simulate(*args, device="cpu")
        self.assertEqual(mag.shape, (1, 2))
        np.testing.assert_allclose(signal.numpy(), mag.sum(1), atol=1e-6)
        with patch.object(mrzero, "free_gpu_bytes", return_value=256):
            split = mrzero.simulate(*args, device="cpu")
        np.testing.assert_allclose(split.numpy(), signal.numpy(), atol=1e-6)
