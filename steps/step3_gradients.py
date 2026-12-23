"""Step 3: gradient delay + eddy currents together, for all three designs: two corrections compared.

Levels of the imperfect gradient system (mrisim.gradient_system.LEVELS; x and y axes differ, as on real
hardware; each level has a delay and a short (0.1 ms) and a long (1 ms) eddy-current term):
    none, mild, moderate, strong
For every design x level:
    1) the played gradients -> actual k-space path; MRzero simulation along it (+ noise)
    2) reconstruct four ways
         uncorrected      planned trajectory (what the scanner assumes)
         calibrated (A)   trajectory predicted by the model fitted to a noisy calibration measurement
         data-only (B)    trajectory from parameters estimated from this scan's own data (phase slope /
                          autofocus) with a simpler model
         ideal            the true actual trajectory (reference only: the best any correction can do)
       each with clean / noisy data and smoothing none / mild / hamming.
Cartesian with its planned trajectory is reconstructed by FFT; every other trajectory is off the grid,
so it is reconstructed by Pipe-Menon gridding.
The corrections never see the true parameters: A sees a noisy calibration measurement (one per level, as
a scanner is calibrated once), B sees only the image data. The estimation is done on the unsmoothed data.

Outputs (outputs/step3_gradients/)
    step3_results.csv     one row per design x level x noise x smoothing x state: errors vs both truths,
                          RMS trajectory error (in k-space steps), estimated parameters
    step3_estimates.csv   true vs calibrated vs data-only parameters
    step3_images.png      strongest level, noisy, no smoothing

Run:  python -m steps.step3_gradients [--quick] [--cpu]
"""
import os

import numpy as np

from mrisim import designs, gradient_system, metrics, recon
from mrisim.noise import add_noise, seed_for
from mrisim.phantom import Phantom
from steps.common import NOISE_STATES, Timer, comparison_panels, image_grid, setup, write_csv


def main():
    cfg, out, quick = setup("step3_gradients", __doc__)
    levels = ["none", "strong"] if quick else list(gradient_system.LEVELS)
    grid = dict(n=5, rounds=1) if quick else dict(n=7, rounds=2)      # autofocus points per axis, refinements
    phantom = Phantom(cfg)
    scans = {name: designs.build(name, cfg) for name in designs.NAMES}
    waveforms = {name: gradient_system.Waveforms(d) for name, d in scans.items()}
    planned = {name: recon.planned_recon(d, cfg) for name, d in scans.items()}
    rows, estimates, panels = [], [], []

    for level in levels:
        timer = Timer()
        true_system = gradient_system.LEVELS[level]
        fitted_system = gradient_system.calibrate(true_system, seed=seed_for(cfg, "step3-calibration", level))
        print(f"[{level}] true       : {true_system.describe()}\n"
              f"[{level}] calibrated : {fitted_system.describe()}   ({timer})")
        estimates += [dict(level=level, source="true", system=true_system.describe()),
                      dict(level=level, source="calibrated (A)", system=fitted_system.describe())]

        for r, (name, d) in enumerate(scans.items()):
            timer = Timer()
            truths = phantom.truths(d)
            k_true = waveforms[name].k_played(true_system)
            k_calibrated = waveforms[name].k_played(fitted_system)
            clean = phantom.simulate(d, k=k_true)[d.img]
            print(f"  [{name:9s}] simulated in {timer}")

            for state in NOISE_STATES:
                timer = Timer()
                signal = clean if state == "clean" else add_noise(
                    clean, phantom.noise_sigma(d.dwell), seed_for(cfg, "step3", name, level))
                k_data, params, trials = gradient_system.estimate_from_data(d, waveforms[name], signal, cfg, **grid)
                text = ", ".join(f"{key} {value:.3g}" for key, value in params.items())
                estimates.append(dict(level=level, source=f"data-only (B), {name}, {state}", system=text))

                k_used = {"uncorrected": d.k, "calibrated": k_calibrated, "data-only": k_data, "ideal": k_true}
                recs = {k: planned[name] if k == "uncorrected" else recon.Gridded(path[d.img], cfg)
                        for k, path in k_used.items()}
                info = {k: dict(traj_err_rms_dk=trajectory_error(path[d.img], k_true[d.img], cfg))
                        for k, path in k_used.items()}
                info["data-only"].update({f"est_{key}": round(value, 4) for key, value in params.items()})
                print(f"    {state}: data-only estimate {text} ({trials} trial reconstructions, {timer})")

                for smooth in recon.SMOOTHING:
                    images = {k: rec(signal, smooth) for k, rec in recs.items()}
                    scores = {k: metrics.score(img, truths) for k, img in images.items()}
                    rows += [dict(design=name, level=level, noise=state, smoothing=smooth, state=k,
                                  **score, **info[k]) for k, score in scores.items()]
                    if level == levels[-1] and state == "noisy" and smooth == "none":
                        panels += comparison_panels(r, name, truths["own"], images, columns=list(images),
                                                    differences=["calibrated"])
                    errors = "  ".join(f"{k} {s['nrmse_own_pct']:.2f} %" for k, s in scores.items())
                    print(f"      smoothing {smooth:7s} NRMSE own: {errors}")

    write_csv(os.path.join(out, "step3_results.csv"), rows)
    write_csv(os.path.join(out, "step3_estimates.csv"), estimates)
    image_grid(os.path.join(out, "step3_images.png"), 3, 6, panels,
               f"Step 3: gradient delay + eddy currents, level '{levels[-1]}', noisy, no smoothing")


def trajectory_error(k, k_true, cfg):
    """RMS distance between two trajectories, in k-space steps."""
    return round(float(np.sqrt(np.mean(np.sum((k - k_true) ** 2, axis=1)))) / cfg.dk, 4)


if __name__ == "__main__":
    main()
