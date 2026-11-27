"""STEP 2: B0 off-resonance, for all three designs: uncorrected, corrected with a MEASURED field map, ideal.

For every peak off-resonance (0, 50, 100, 200 Hz; at 3 T 1 ppm = 128 Hz):
    1) the true field map (mrisim.b0.true_field_map) is given to every spin of the phantom
    2) field-map scan: the Cartesian sequence twice, TE and TE + 2 ms, simulated with the same field and
       its own noise -> measured field map (mrisim.b0.measure_field_map). The true map is never used to fix.
    3) every design is simulated with the field (+ noise) and reconstructed three ways:
         uncorrected : the design's normal reconstruction
         corrected   : frequency-segmented reconstruction with the MEASURED map
         ideal       : frequency-segmented reconstruction with the TRUE map (reference only: the best the
                       method can do; what is left there is signal lost inside a voxel)
    each with clean / noisy data and smoothing none / mild / hamming; errors vs the own and the common truth.

Outputs (outputs/step2_b0/)
    step2_results.csv      one row per design x peak x noise x smoothing x state
    step2_field_maps.png   true map, measured map, measurement error
    step2_images.png       largest peak, noisy, no smoothing: uncorrected / corrected / ideal per design

Run:  python -m steps.step2_b0  [--quick]
"""
import os
import numpy as np

from mrisim import designs as D, metrics as M, b0
from steps.common import setup, write_csv, image_grid, Timer, NOISE_STATES, SMOOTHING

cfg, out, quick = setup("step2_b0", __doc__)
DELTA_TE = 2.0e-3                     # field-map echo spacing [s]: no phase wrap up to +-250 Hz
PEAKS = [0, 200] if quick else [0, 50, 100, 200]
ph = D.Phantom(cfg)
dsg = {n: D.build(n, cfg) for n in D.NAMES}
fm2 = D.build("cartesian", cfg, tag="_fieldmap_echo2", te_extra=DELTA_TE)
fm1 = dsg["cartesian"]                                     # echo 1 = the standard Cartesian sequence
recs = {n: D.planned_recon(d, cfg) for n, d in dsg.items()}
fft = recs["cartesian"]
rows, panels, map_panels = [], [], []

for peak in PEAKS:
    t = Timer()
    fine = b0.true_field_map(cfg, ph.pd, peak)
    df_spin = fine[ph.keep] if peak else None
    true_map = b0.on_recon_grid(cfg, fine)
    clean = {n: ph.simulate(d, df=df_spin)[d.img] for n, d in dsg.items()}
    fm_clean = (clean["cartesian"], ph.simulate(fm2, df=df_spin)[fm2.img])
    print(f"[peak {peak:3d} Hz] simulated in {t}")

    for state in NOISE_STATES:
        # ---- field-map scan (its own noise: a separate scan)
        e1, e2 = fm_clean
        if state == "noisy":
            sig_fm = ph.noise_sigma(fm1)
            e1 = D.add_noise(e1, sig_fm, D.seed_for(cfg, "step2-fm1", peak))
            e2 = D.add_noise(e2, sig_fm, D.seed_for(cfg, "step2-fm2", peak))
        meas_map, mask = b0.measure_field_map(fft(e1), fft(e2), DELTA_TE)
        map_err = float(np.sqrt(np.mean((meas_map - true_map)[mask] ** 2)))
        if peak == PEAKS[-1] and state == "noisy":
            s = max(abs(true_map[mask]).max(), 1)
            map_panels = [(0, 0, true_map * mask, f"true map (Hz), peak {peak}", ("diff", s)),
                          (0, 1, meas_map * mask, "measured map (noisy scan)", ("diff", s)),
                          (0, 2, (meas_map - true_map) * mask, f"measured - true (±20 Hz), rms {map_err:.1f} Hz",
                           ("diff", 20))]

        for r, (name, d) in enumerate(dsg.items()):
            truths = ph.truths(d)
            sig = clean[name]
            if state == "noisy":
                sig = D.add_noise(sig, ph.noise_sigma(d), D.seed_for(cfg, "step2", name, peak))
            ts = d.t_since[d.img]
            for smooth in SMOOTHING:
                rec = lambda x, s=smooth, n=name: recs[n](x, s)
                imgs = {"uncorrected": rec(sig),
                        "corrected": b0.frequency_segmented(rec, sig, ts, meas_map),
                        "ideal": b0.frequency_segmented(rec, sig, ts, true_map)}
                for st, img in imgs.items():
                    rows.append(dict(design=name, peak_hz=peak, noise=state, smoothing=smooth, state=st,
                                     **M.score(img, truths), field_map_rms_err_hz=round(map_err, 2),
                                     readout_ms=round((d.t_adc[d.shots[0]][-1] - d.t_adc[d.shots[0]][0]) * 1e3, 2)))
                if peak == PEAKS[-1] and state == "noisy" and smooth == "none":
                    own = truths["own"]
                    sc = {k: M.scaled(v, own) for k, v in imgs.items()}
                    panels += [(r, 0, own, f"{name}: own truth", "img")]
                    panels += [(r, 1 + j, sc[k], k, "img") for j, k in enumerate(sc)]
                    panels += [(r, 4, sc["uncorrected"] - own, "uncorrected - truth (±20 %)", ("diff", 0.2 * own.max())),
                               (r, 5, sc["corrected"] - own, "corrected - truth (±20 %)", ("diff", 0.2 * own.max()))]
                last = rows[-3:]
                print(f"    {state:5s} {name:9s} smoothing {smooth:7s} NRMSE own: uncorrected "
                      f"{last[0]['nrmse_own_pct']:6.2f} %  corrected {last[1]['nrmse_own_pct']:6.2f} %  "
                      f"ideal {last[2]['nrmse_own_pct']:6.2f} %   (map error {map_err:.1f} Hz rms)")

write_csv(os.path.join(out, "step2_results.csv"), rows)
image_grid(os.path.join(out, "step2_field_maps.png"), 1, 3, map_panels, "Step 2: field map", cell=3.5)
image_grid(os.path.join(out, "step2_images.png"), 3, 6, panels,
           f"Step 2: B0 off-resonance, peak {PEAKS[-1]} Hz, noisy, no smoothing")
