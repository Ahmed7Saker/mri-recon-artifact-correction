"""Error numbers with known answers."""
import numpy as np
import pytest

from mrisim import metrics


def test_a_scaled_copy_is_a_perfect_image(head):
    score = metrics.score(-3j * head.image, {"own": head.image + 1e-9})
    assert score["nrmse_own_pct"] == pytest.approx(0, abs=1e-3)
    assert score["ssim_own"] == 1


def test_nrmse_and_psnr_of_a_known_error():
    truth = np.ones((8, 8))
    image = truth + 0.1 * np.where(np.indices((8, 8)).sum(0) % 2, 1, -1)          # +-10 % checkerboard
    assert metrics.nrmse(image, truth) == pytest.approx(0.1)
    assert metrics.psnr(image, truth) == pytest.approx(20)


def test_image_snr():
    rng = np.random.default_rng(0)
    truth = np.ones((200, 200))
    noise = (rng.standard_normal(truth.shape) + 1j * rng.standard_normal(truth.shape)) / np.sqrt(2)
    assert metrics.image_snr(30 * truth, noise, truth) == pytest.approx(30, rel=0.02)


def test_entropy_grows_with_blur(head):
    blurred = sum(np.roll(head.image, shift, axis=0) for shift in range(4))
    assert metrics.entropy(blurred) > metrics.entropy(head.image)
