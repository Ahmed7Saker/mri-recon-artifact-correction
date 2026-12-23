"""Receiver noise: complex Gaussian noise on every ADC sample (phantom.Phantom.noise_sigma sets its size)."""
import zlib

import numpy as np


def add_noise(signal, sigma, seed):
    """Add complex Gaussian noise of standard deviation sigma (sigma / sqrt 2 on each of real and imaginary)."""
    rng = np.random.default_rng(seed)
    n = (rng.standard_normal(signal.shape) + 1j * rng.standard_normal(signal.shape)) * sigma / np.sqrt(2)
    return signal + n


def seed_for(cfg, *parts):
    """A fixed seed per purpose, so every run gets the same noise and noisy cases are paired."""
    return (cfg.seed + zlib.crc32("|".join(map(str, parts)).encode())) % (2 ** 31)
