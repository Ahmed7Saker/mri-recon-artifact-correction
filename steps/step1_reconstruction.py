"""Step 1: the three reconstructions, without imperfections.

For each design (Cartesian 128 lines, radial 201 spokes, spiral 20 interleaves):
    PyPulseq sequence -> MRzero simulation of the BrainWeb slice -> (+ receiver noise) -> reconstruction
and every image is compared with the design's own ground truth and with the common (square) ground truth.

Reconstructions
    Cartesian : inverse FFT
    radial    : gridding with three density compensations: ramp (analytic), Voronoi, Pipe-Menon
    spiral    : gridding with three density compensations: analytic (Meyer / Hoge), Voronoi, Pipe-Menon
each with clean / noisy data and smoothing none / mild / hamming. Steps 2-4 use Pipe-Menon.

Outputs (outputs/step1_reconstruction/)
    step1_results.csv   one row per design x DCF x noise x smoothing: NRMSE / SSIM / PSNR vs both truths,
                        measured image SNR, echo, readout and scan time
    step1_images.png    truth, clean, noisy, noisy + mild, noisy + hamming, error map

Run:  python -m steps.step1_reconstruction [--quick] [--cpu]
"""
import os

import numpy as np

from mrisim import designs, metrics, recon
from mrisim.noise import add_noise, seed_for
from mrisim.phantom import Phantom
from steps.common import NOISE_STATES, Panel, Timer, image_grid, setup, write_csv

DCFS = {"cartesian": ["fft"], "radial": ["ramp", "voronoi", "pipe-menon"],
        "spiral": ["analytic", "voronoi", "pipe-menon"]}


def main():
    cfg, out, _ = setup("step1_reconstruction", __doc__)
    phantom = Phantom(cfg)
    rows, panels = [], []

    for r, name in enumerate(designs.NAMES):
        timer = Timer()
        d = designs.build(name, cfg)
        truths = phantom.truths(d)
        clean = phantom.simulate(d)[d.img]
        sigma = phantom.noise_sigma(d.dwell)
        noise = add_noise(np.zeros_like(clean), sigma, seed_for(cfg, "step1", name))
        signals = {"clean": clean, "noisy": clean + noise}
        print(f"[{name:9s}] {len(clean)} samples, TE {d.TE * 1e3:.2f} ms, dwell {d.dwell * 1e6:.2f} us, "
              f"noise sigma {sigma:.3g}, simulated in {timer}")

        for dcf in DCFS[name]:
            rec = recon.CartesianFFT(d.k_img, cfg) if dcf == "fft" else recon.Gridded(d.k_img, cfg, dcf)
            images = {}
            for smooth in recon.SMOOTHING:
                snr = metrics.image_snr(rec(clean, smooth), rec(noise, smooth), truths["own"])
                scores = {}
                for state in NOISE_STATES:
                    images[state, smooth] = rec(signals[state], smooth)
                    scores[state] = metrics.score(images[state, smooth], truths)
                    rows.append(dict(design=name, dcf=dcf, noise=state, smoothing=smooth, **scores[state],
                                     image_snr=round(snr, 1), TE_ms=round(d.TE * 1e3, 3),
                                     readout_ms=round(d.readout_ms, 2), scan_s=round(len(d.shots) * cfg.TR, 2)))
                errors = " | ".join(f"{truth} clean {scores['clean'][f'nrmse_{truth}_pct']:.2f} %, "
                                    f"noisy {scores['noisy'][f'nrmse_{truth}_pct']:.2f} %" for truth in truths)
                print(f"    {dcf:10s} smoothing {smooth:7s}: NRMSE {errors} | image SNR {snr:.1f}")
            if dcf in ("fft", "pipe-menon"):
                panels += design_panels(r, name, truths["own"], images)

    write_csv(os.path.join(out, "step1_results.csv"), rows)
    image_grid(os.path.join(out, "step1_images.png"), 3, 6, panels,
               f"Step 1: reconstructions (Cartesian FFT, radial / spiral Pipe-Menon gridding), SNR {cfg.snr:g}")


def design_panels(row, name, truth, images):
    """Truth, clean, the three noisy images, and the error of the noisy one."""
    fitted = {key: metrics.scaled(img, truth) for key, img in images.items()}
    noisy = fitted["noisy", "none"]
    return [Panel(row, 0, truth, f"{name}: own truth"), Panel(row, 1, fitted["clean", "none"], "clean"),
            *(Panel(row, 2 + j, fitted["noisy", smooth], f"noisy, smoothing {smooth}")
              for j, smooth in enumerate(recon.SMOOTHING)),
            Panel(row, 5, noisy - truth, "noisy - truth (±10 %)", 0.1 * noisy.max())]


if __name__ == "__main__":
    main()
