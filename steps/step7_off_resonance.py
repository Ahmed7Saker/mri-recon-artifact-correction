"""STEP 7 (bonus): B0 off-resonance, for all three designs, with and without correction.

A smooth field map (phantom.b0_map: a susceptibility hot spot + a shim gradient) is applied to the phantom,
scaled so the largest off-resonance inside the head is 0, 25, 50, 100 or 200 Hz (at 3 T, 1 ppm = 128 Hz).
For every design x peak:
  1) Bloch-simulate with the off-resonance (our engine, perfect spoiling, like the truth)
  2) reconstruct as usual                                  -> uncorrected
  3) reconstruct with the known field map (frequency-segmented, corrections.b0_frequency_segmented)
                                                           -> corrected (the map is assumed measured exactly)
  4) compare both with the ground truth (off-resonance only changes the phase, so the truth is unchanged)
The designs are the standard ones: Cartesian, radial 201 spokes, spiral 20 interleaves at 1.25x FOV
(no aliasing). Readouts: 1.27 ms (Cartesian, radial) and 3.77 ms (spiral): the longer the readout, the
more phase an off-resonant spin collects, so spiral is expected to blur most.

Run:  python -m steps.step7_off_resonance          (GPU: about a minute; CPU: a few minutes)
Results are appended to step7_results.csv (re-running skips finished rows); images in step7_images.npz.
"""
import csv
import os
import time
import numpy as np
from skimage.metrics import structural_similarity

from mrisim.config import CFG
from mrisim import phantom, sequences, seq_io, bloch, recon, dcf, corrections
from mrisim.gridding import KBGridder
from mrisim.quality import psnr_db

cfg = CFG
OUT, IMG = "step7_results.csv", "step7_images.npz"
COLS = ["design", "peak_hz", "state", "nrmse_pct", "ssim", "psnr_db", "readout_ms", "sim_s"]
PEAKS = [0, 25, 50, 100, 200]
KEEP = {100, 200}


def scaled(img, ref):
    img = np.abs(img)
    return img * np.sum(img * ref) / np.sum(img * img)


def nrmse(img, ref):
    return float(np.linalg.norm(img - ref) / np.linalg.norm(ref))


def done_keys():
    if not os.path.exists(OUT):
        return set()
    return {(r["design"], float(r["peak_hz"])) for r in csv.DictReader(open(OUT))}


def append(rows):
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new:
            w.writeheader()
        w.writerows(rows)


def save_images(items):
    store = dict(np.load(IMG)) if os.path.exists(IMG) else {}
    store.update(items)
    np.savez(IMG, **store)


pd, t1, t2 = phantom.load_slice(cfg)
pos, PD, T1, T2 = phantom.spin_arrays(cfg, pd, t1, t2)
keep = pd > 0
finished = done_keys()
unit_map = phantom.b0_map(cfg, pd, 1.0)                      # shape of the map, 1 Hz peak
save_images({"b0_map_1hz": unit_map[::2, ::2], "mask": keep[::2, ::2]})

designs = {
    "cartesian": lambda: sequences.cartesian_gre(cfg, "cartesian.seq"),
    "radial": lambda: sequences.radial_gre(cfg, 201, "radial.seq"),
    "spiral": lambda: sequences.spiral_gre(cfg, 20, 1.25, "spiral.seq")[0],
}

for name, build in designs.items():
    if all((name, float(p)) in finished for p in PEAKS):
        continue
    k, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(build())
    truth = phantom.ground_truth(cfg, pd, t1, t2, TE, "square" if name == "cartesian" else "disk")
    t_since = t_adc - t_exc[np.searchsorted(t_exc, t_adc, side="right") - 1]
    readout_ms = np.ptp(t_adc[(t_adc > t_exc[cfg.n_dummy]) & (t_adc < t_exc[cfg.n_dummy + 1])]) * 1e3
    if name == "cartesian":
        recon_at = lambda s: recon.cartesian_ifft(s, cfg)[0]
    else:
        g = KBGridder(k, cfg); w = dcf.pipe_menon(g)
        recon_at = lambda s, g=g, w=w: g.recon(s, w)

    for peak in PEAKS:
        if (name, float(peak)) in finished:
            continue
        df_fine = unit_map * peak                            # [Hz] on the simulation grid
        t0 = time.time()
        sig = bloch.simulate(pos, PD, T1, T2, k, t_adc, t_exc, flips,
                             df=df_fine[keep] if peak else None).numpy()
        t_sim = time.time() - t0
        # field map on the reconstruction grid: recon pixel j sits at simulation pixel 2j (same FFT convention)
        df_map = df_fine[::2, ::2]
        imgs = {"uncorrected": recon_at(sig),
                "corrected": corrections.b0_frequency_segmented(recon_at, sig, t_since, df_map)}
        rows, store = [], {}
        for state, img in imgs.items():
            a = scaled(img, truth)
            rows.append(dict(design=name, peak_hz=peak, state=state, nrmse_pct=round(nrmse(a, truth) * 100, 3),
                             ssim=round(structural_similarity(truth, a, data_range=truth.max()), 4),
                             psnr_db=round(psnr_db(a, truth), 2), readout_ms=round(readout_ms, 2),
                             sim_s=round(t_sim, 1)))
            if peak in KEEP or peak == 0:
                store[f"{name}|{peak}|{state}"] = a
        store[f"{name}|truth"] = truth
        append(rows)
        save_images(store)
        print(f"[{name:9s}] peak {peak:3d} Hz | NRMSE uncorrected {rows[0]['nrmse_pct']:.2f} % -> "
              f"corrected {rows[1]['nrmse_pct']:.2f} % | PSNR {rows[0]['psnr_db']:.1f} -> {rows[1]['psnr_db']:.1f} dB"
              f" | sim {t_sim:.0f} s")
print(f"saved {OUT} and {IMG}")
