"""Step 4: rigid in-plane head motion, for all three designs: uncorrected, corrected, ideal.

Motion (mrisim.motion.path): a slow drift plus one sudden head movement at 55 % of the scan; peak
shift = peak rotation = 0, 1, 2, 4 (mm and degrees). All three designs get the same orbital navigator
(a 1.28 ms circular readout after the imaging readout, every TR).
For every design x motion level:
    1) MRzero simulation with the head moving (exact rigid-motion model) + noise
    2) reconstruct
         uncorrected  the design's normal reconstruction
         navigator    motion estimated from the navigators -> data and trajectory corrected -> gridding
         self-nav     (radial and spiral only) motion estimated from the imaging data itself
         ideal        corrected with the true motion (reference only: the best a correction can do)
    3) radial and spiral once more with the spokes / interleaves acquired in golden-angle order (same angles,
       same motion path in time): golden uncorrected, golden self-nav, golden ideal
Each with clean / noisy data and smoothing none / mild / hamming; errors vs both truths.
The estimation is done on the unsmoothed data and never sees the true motion.

Outputs (outputs/step4_motion/)
    step4_results.csv   one row per design x level x noise x smoothing x state: errors vs both truths and the
                        RMS error of the estimated rotation [deg] and shift [mm]
    step4_images.png    largest motion, noisy, no smoothing
    step4_motion.png    true vs estimated motion over the scan (largest motion, noisy)

Run:  python -m steps.step4_motion [--quick] [--cpu]
"""
import os

import numpy as np
from matplotlib.figure import Figure

from mrisim import designs, metrics, motion, recon
from mrisim.noise import add_noise, seed_for
from mrisim.phantom import Phantom
from steps.common import NOISE_STATES, Timer, comparison_panels, image_grid, save_figure, setup, write_csv

LEVELS = (0, 1, 2, 4)                 # peak shift [mm] = peak rotation [deg]


def main():
    cfg, out, quick = setup("step4_motion", __doc__)
    levels = (0, 4) if quick else LEVELS
    phantom = Phantom(cfg)
    scans = {name: designs.build(name, cfg, tag="_nav", navigator=True) for name in designs.NAMES}
    planned = {name: recon.planned_recon(d, cfg) for name, d in scans.items()}
    rows, panels, traces = [], [], {}

    for amp in levels:
        for r, (name, d) in enumerate(scans.items()):
            timer = Timer()
            truths, n = phantom.truths(d), len(d.shots)
            # acquisition orders to compare: (prefix of the state names, seed name, order of the shots)
            orders = [("", "step4", None)]
            if name != "cartesian":
                orders.append(("golden ", "step4g", motion.golden_order(n)))
            poses = {prefix: motion.path(n, amp, order) for prefix, _, order in orders}
            clean = {prefix: motion.simulate(phantom, d, *pose) for prefix, pose in poses.items()}
            print(f"[motion {amp} mm/deg] [{name:9s}] simulated in {timer}")

            for state in NOISE_STATES:
                timer = Timer()
                states = {}                                   # state name -> (reconstruction, signal, pose errors)
                for prefix, seed_name, order in orders:
                    signal = clean[prefix]
                    if state == "noisy":
                        signal = add_noise(signal, phantom.noise_sigma(d.dwell), seed_for(cfg, seed_name, name, amp))
                    found = estimate(d, signal, cfg, order)
                    if amp == levels[-1] and state == "noisy" and order is None:
                        traces[name] = dict(true=poses[prefix], **found)
                    no_motion = np.zeros(n), np.zeros((n, 2))
                    states[prefix + "uncorrected"] = (planned[name], signal[d.img], no_motion, poses[prefix])
                    for method, pose in {**found, "ideal": poses[prefix]}.items():
                        k, s = motion.correct(d, signal[d.img], *pose)
                        states[prefix + method] = (recon.Gridded(k, cfg), s, pose, poses[prefix])
                print(f"    {state}: estimation + corrections in {timer}")

                for smooth in recon.SMOOTHING:
                    images = {k: rec(s, smooth) for k, (rec, s, _, _) in states.items()}
                    scores = {k: metrics.score(img, truths) for k, img in images.items()}
                    for k, score in scores.items():
                        rotation, shift = motion.pose_errors(d, *states[k][2], *states[k][3])
                        rows.append(dict(design=name, motion_mm_deg=amp, noise=state, smoothing=smooth, state=k,
                                         **score, rot_err_rms_deg=round(rotation, 3),
                                         shift_err_rms_mm=round(shift, 3)))
                    if amp == levels[-1] and state == "noisy" and smooth == "none":
                        panels += comparison_panels(r, name, truths["own"], images, differences=["navigator"],
                                                    columns=["uncorrected", "navigator", "self-nav", "ideal"])
                    errors = "  ".join(f"{k} {s['nrmse_own_pct']:.2f} %" for k, s in scores.items())
                    print(f"      smoothing {smooth:7s} NRMSE own: {errors}")

    write_csv(os.path.join(out, "step4_results.csv"), rows)
    image_grid(os.path.join(out, "step4_images.png"), 3, 6, panels,
               f"Step 4: motion {levels[-1]} mm / {levels[-1]} deg, noisy, no smoothing")
    motion_figure(os.path.join(out, "step4_motion.png"), traces)


def estimate(design, signal, cfg, order):
    """Pose of every shot from the measured signal, per method. order: golden-angle order, or None."""
    n, radial = len(design.shots), design.name == "radial"
    # radial: average over the first 10 % of the spokes and over 5 neighbours; spiral has only 20 shots
    options = dict(n_first=max(1, n // 10) if radial else 1, median=5 if radial else 1)
    if order is not None:
        if not radial:
            options["n_first"] = 3
        options.update(order=order, n_iter=12, median_shift=False, k_phase=150.0, keep_sharpest=True)
        return {"self-nav": motion.selfnav(design, signal[design.img], cfg, **options)}
    found = {"navigator": motion.navigator_estimate(design, signal)}
    if design.name != "cartesian":
        found["self-nav"] = motion.selfnav(design, signal[design.img], cfg, n_iter=3, **options)
    return found


def motion_figure(path, traces):
    """True vs estimated rotation and shift of every shot, one design per row."""
    fig = Figure(figsize=(13, 8))
    axes = fig.subplots(3, 3, squeeze=False)
    curves = [("rotation [deg]", lambda pose: np.rad2deg(pose[0])), ("shift x [mm]", lambda pose: 1e3 * pose[1][:, 0]),
              ("shift y [mm]", lambda pose: 1e3 * pose[1][:, 1])]
    for row, (name, poses) in zip(axes, traces.items()):
        for ax, (label, curve) in zip(row, curves):
            for method, pose in poses.items():
                style = dict(color="k", lw=2) if method == "true" else dict(ls="", marker=".", ms=3)
                ax.plot(curve(pose), label=method, **style)
            ax.set_title(f"{name}: {label}", fontsize=9)
            ax.set_xlabel("excitation (line / spoke / interleave)", fontsize=8)
        row[0].legend(fontsize=7)
    fig.suptitle("Step 4: true vs estimated motion (radial self-nav shift: only the part along each spoke is "
                 "estimated)", fontsize=10)
    save_figure(fig, path)


if __name__ == "__main__":
    main()
