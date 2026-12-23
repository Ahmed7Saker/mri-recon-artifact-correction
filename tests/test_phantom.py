"""The BrainWeb slice and the ground-truth images."""
from dataclasses import replace

import numpy as np
import pytest

from mrisim import phantom
from mrisim.config import CFG
from mrisim.noise import add_noise, seed_for


def test_slice_keeps_the_tissue_values_of_the_file():
    pd, t1, t2 = phantom.load_slice(CFG)
    assert pd.shape == t1.shape == t2.shape == (CFG.sim_N, CFG.sim_N)
    assert 25_000 < (pd > 0).sum() < 31_000                                        # occupied voxels = spins
    file = np.load(CFG.phantom_file)["T1_map"][:, :, CFG.slice_index]
    assert np.isin(t1[pd > 0], file).all()                                         # resampling mixes no tissues


def test_ground_truth_is_the_image_of_a_perfect_cartesian_scan():
    """A pattern finer than the reconstruction can resolve must vanish, a coarse one must stay."""
    cfg = replace(CFG, N=64, sim_N=128)
    x = np.arange(cfg.sim_N) / cfg.sim_N
    coarse, fine = 1 + 0.5 * np.cos(2 * np.pi * 5 * x), 0.5 * np.cos(2 * np.pi * 50 * x)
    truth = phantom.ground_truth(cfg, np.tile((coarse + fine)[:, None], cfg.sim_N))
    np.testing.assert_allclose(truth, np.tile(coarse[::2, None], cfg.N), atol=1e-9)


def test_noise_grows_with_the_sampling_rate(monkeypatch):
    head = phantom.Phantom(CFG)
    monkeypatch.setattr(head, "contrast", lambda TE: head.pd)                      # no simulator needed here
    assert head.noise_sigma(1.25e-6) == pytest.approx(2 * head.noise_sigma(5e-6))


def test_noise_has_the_requested_size_and_a_fixed_seed():
    noise = add_noise(np.zeros(200_000, complex), 0.5, seed_for(CFG, "test"))
    assert np.std(noise) == pytest.approx(0.5, rel=0.01)
    np.testing.assert_array_equal(noise, add_noise(np.zeros(200_000, complex), 0.5, seed_for(CFG, "test")))
    assert seed_for(CFG, "a", 1) != seed_for(CFG, "a", 2)
