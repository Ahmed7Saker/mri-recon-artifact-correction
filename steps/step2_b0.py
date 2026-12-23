"""Step 2: B0 off-resonance for all three designs: uncorrected, corrected with a measured field map, ideal.

For every peak off-resonance (0, 50, 100, 200 Hz; at 3 T 1 ppm = 128 Hz):
    1) the true field map (mrisim.b0.true_field_map) is given to every spin of the phantom
    2) field-map scan: the Cartesian sequence twice, TE and TE + 2 ms, simulated with the same field and
       its own noise -> measured field map (mrisim.b0.measure_field_map). The true map is never used to fix.
    3) every design is simulated with the field (+ noise) and reconstructed three ways:
         uncorrected : the design's normal reconstruction
         corrected   : frequency-segmented reconstruction with the measured map
         ideal       : frequency-segmented reconstruction with the true map (reference only: the best this
                       method can do)
    each with clean / noisy data and smoothing none / mild / hamming; errors vs the own and the common truth.

Outputs (outputs/step2_b0/)
    step2_results.csv      one row per design x peak x noise x smoothing x state
    step2_field_maps.png   true map, measured map, measurement error
    step2_images.png       largest peak, noisy, no smoothing: uncorrected / corrected / ideal per design

Run:  python -m steps.step2_b0 [--quick] [--cpu]
"""
import os
from functools import partial

import numpy as np

from mrisim import b0, designs, metrics, recon
from mrisim.noise import add_noise, seed_for
from mrisim.phantom import Phantom
from steps.common import NOISE_STATES, Panel, Timer, comparison_panels, image_grid, setup, write_csv

PEAKS = (0, 50, 100, 200)             # peak off-resonance [Hz]
DELTA_TE = 2.0e-3                     # field-map echo spacing [s]: no phase wrap up to +-250 Hz


def main():
    cfg, out, quick = setup("step2_b0", __doc__)
    peaks = (0, 200) if quick else PEAKS
    phantom = Phantom(cfg)
    scans = {name: designs.build(name, cfg) for name in designs.NAMES}
    echo2 = designs.build("cartesian", cfg, tag="_fieldmap_echo2", te_extra=DELTA_TE)   # echo 1 = the Cartesian scan
    recs = {name: recon.planned_recon(d, cfg) for name, d in scans.items()}
    rows, panels, map_panels = [], [], []

    for peak in peaks:
        timer = Timer()
        field = b0.true_field_map(cfg, phantom.pd, peak)
        true_map = b0.on_recon_grid(cfg, field)
        df = field[phantom.keep] if peak else None
        clean = {name: phantom.simulate(d, df=df)[d.img] for name, d in scans.items()}
        clean_echo2 = phantom.simulate(echo2, df=df)[echo2.img]
        print(f"[peak {peak:3d} Hz] simulated in {timer}")

        for state in NOISE_STATES:
            echoes = [clean["cartesian"], clean_echo2]
            if state == "noisy":                                     # its own noise: a separate scan
                sigma = phantom.noise_sigma(scans["cartesian"].dwell)
                echoes = [add_noise(e, sigma, seed_for(cfg, f"step2-fm{i}", peak)) for i, e in enumerate(echoes, 1)]
            measured_map, mask = b0.measure_field_map(*map(recs["cartesian"], echoes), DELTA_TE)
            map_error = float(np.sqrt(np.mean((measured_map - true_map)[mask] ** 2)))
            show = peak == peaks[-1] and state == "noisy"
            if show:
                map_panels = field_map_panels(true_map, measured_map, mask, peak, map_error)

            for r, (name, d) in enumerate(scans.items()):
                truths = phantom.truths(d)
                signal = clean[name]
                if state == "noisy":
                    signal = add_noise(signal, phantom.noise_sigma(d.dwell), seed_for(cfg, "step2", name, peak))
                for smooth in recon.SMOOTHING:
                    rec = partial(recs[name], smooth=smooth)
                    t = d.t_since[d.img]
                    images = {"uncorrected": rec(signal),
                              "corrected": b0.frequency_segmented(rec, signal, t, measured_map),
                              "ideal": b0.frequency_segmented(rec, signal, t, true_map)}
                    scores = {k: metrics.score(img, truths) for k, img in images.items()}
                    rows += [dict(design=name, peak_hz=peak, noise=state, smoothing=smooth, state=k, **score,
                                  field_map_rms_err_hz=round(map_error, 2), readout_ms=round(d.readout_ms, 2))
                             for k, score in scores.items()]
                    if show and smooth == "none":
                        panels += comparison_panels(r, name, truths["own"], images, columns=list(images),
                                                    differences=["uncorrected", "corrected"])
                    errors = "  ".join(f"{k} {s['nrmse_own_pct']:6.2f} %" for k, s in scores.items())
                    print(f"    {state:5s} {name:9s} smoothing {smooth:7s} NRMSE own: {errors}   "
                          f"(map error {map_error:.1f} Hz rms)")

    write_csv(os.path.join(out, "step2_results.csv"), rows)
    image_grid(os.path.join(out, "step2_field_maps.png"), 1, 3, map_panels, "Step 2: field map", cell=3.5)
    image_grid(os.path.join(out, "step2_images.png"), 3, 6, panels,
               f"Step 2: B0 off-resonance, peak {peaks[-1]} Hz, noisy, no smoothing")


def field_map_panels(true_map, measured_map, mask, peak, error):
    limit = max(np.abs(true_map[mask]).max(), 1)
    return [Panel(0, 0, true_map * mask, f"true map (Hz), peak {peak}", limit),
            Panel(0, 1, measured_map * mask, "measured map (noisy scan)", limit),
            Panel(0, 2, (measured_map - true_map) * mask, f"measured - true (±20 Hz), rms {error:.1f} Hz", 20)]


if __name__ == "__main__":
    main()
