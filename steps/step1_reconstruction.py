"""STEP 1: the three reconstructions, no imperfections.

For each design (Cartesian 128 lines, radial 201 spokes, spiral 20 interleaves):
    PyPulseq sequence -> MRzero simulation of the BrainWeb slice -> (+ receiver noise) -> reconstruction
and every image is compared with the design's own ground truth AND the common (square) ground truth.

Reconstructions
    Cartesian : inverse FFT
    radial    : gridding with three density compensations: ramp (analytic), Voronoi, Pipe-Menon
    spiral    : gridding with three density compensations: analytic (Meyer/Hoge), Voronoi, Pipe-Menon
each one: clean / noisy data  x  smoothing none / mild / hamming.
Pipe-Menon is the density compensation used in steps 2-4.

Outputs (outputs/step1_reconstruction/)
    step1_results.csv   one row per design x DCF x noise x smoothing: NRMSE / SSIM / PSNR vs both truths,
                        measured image SNR, scan and readout time
    step1_images.png    truth, clean, noisy, noisy + mild, noisy + hamming, error map

Run:  python -m steps.step1_reconstruction  [--quick]
"""
import os
import numpy as np

from mrisim import designs as D, metrics as M
from steps.common import setup, write_csv, image_grid, Timer, NOISE_STATES, SMOOTHING

cfg, out, quick = setup("step1_reconstruction", __doc__)
ph = D.Phantom(cfg)
DCFS = {"cartesian": ["fft"], "radial": ["ramp", "voronoi", "pipe-menon"],
        "spiral": ["analytic", "voronoi", "pipe-menon"]}
rows, panels = [], []

for r, name in enumerate(D.NAMES):
    t = Timer()
    d = D.build(name, cfg)
    truths = ph.truths(d)
    clean = ph.simulate(d)[d.img]
    sigma = ph.noise_sigma(d)
    noise = D.add_noise(np.zeros_like(clean), sigma, D.seed_for(cfg, "step1", name))
    data = {"clean": clean, "noisy": clean + noise}
    print(f"[{name:9s}] {len(clean)} samples, TE {d.TE * 1e3:.2f} ms, dwell {d.dwell * 1e6:.2f} us, "
          f"noise sigma {sigma:.3g}, simulated in {t}")

    for dcf_name in DCFS[name]:
        if dcf_name == "fft":
            rec = D.CartesianFFT(d, cfg)
        else:
            rec = D.Gridded(d.k_img, cfg, dcf_name, n_spokes=cfg.n_spokes, n_interleaves=cfg.n_interleaves)
        readout_ms = (d.t_adc[d.shots[0]][-1] - d.t_adc[d.shots[0]][0]) * 1e3
        for smooth in SMOOTHING:
            snr = M.image_snr(rec(clean, smooth), rec(noise, smooth), truths["own"])
            for state in NOISE_STATES:
                img = rec(data[state], smooth)
                rows.append(dict(design=name, dcf=dcf_name, noise=state, smoothing=smooth,
                                 **M.score(img, truths), image_snr=round(snr, 1),
                                 TE_ms=round(d.TE * 1e3, 3), readout_ms=round(readout_ms, 2),
                                 scan_s=round(len(d.shots) * cfg.TR, 2)))
                if dcf_name in ("fft", "pipe-menon"):
                    a = M.scaled(img, truths["own"])
                    if state == "clean" and smooth == "none":
                        panels += [(r, 0, truths["own"], f"{name}: own truth", "img"), (r, 1, a, "clean", "img")]
                    if state == "noisy":
                        col = {"none": 2, "mild": 3, "hamming": 4}[smooth]
                        panels.append((r, col, a, f"noisy, smoothing {smooth}", "img"))
                        if smooth == "none":
                            panels.append((r, 5, a - truths["own"], "noisy - truth (±10 %)", ("diff", 0.1 * a.max())))
            e = [x for x in rows if x["design"] == name and x["dcf"] == dcf_name and x["smoothing"] == smooth]
            print(f"    {dcf_name:10s} smoothing {smooth:7s}: NRMSE own clean {e[-2]['nrmse_own_pct']:.2f} %, "
                  f"noisy {e[-1]['nrmse_own_pct']:.2f} % | common clean {e[-2]['nrmse_common_pct']:.2f} %, "
                  f"noisy {e[-1]['nrmse_common_pct']:.2f} % | image SNR {snr:.1f}")

write_csv(os.path.join(out, "step1_results.csv"), rows)
image_grid(os.path.join(out, "step1_images.png"), 3, 6, panels,
           f"Step 1: reconstructions (Cartesian FFT, radial / spiral Pipe-Menon gridding), SNR {cfg.snr:g}")
