"""STEP 3: gradient delay + eddy currents TOGETHER, for all three designs: two corrections compared.

Levels of the imperfect gradient system (mrisim.gradient_system.LEVELS; x and y axes differ, as on real
hardware; each level has a delay and a short (0.1 ms) and a long (1 ms) eddy-current term):
    none, mild, moderate, strong
For every design x level:
    1) the played gradients -> ACTUAL k-space path; MRzero simulation along it (+ noise)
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
    step3_results.csv   one row per design x level x noise x smoothing x state: errors vs both truths,
                        RMS trajectory error (in k-space steps), estimated parameters
    step3_images.png    strongest level, noisy, no smoothing
    step3_estimates.csv true vs calibrated vs data-only parameters

Run:  python -m steps.step3_gradients  [--quick]
"""
import os
import numpy as np

from mrisim import designs as D, metrics as M, gradient_system as gs
from steps.common import setup, write_csv, image_grid, Timer, NOISE_STATES, SMOOTHING

cfg, out, quick = setup("step3_gradients", __doc__)
LEVEL_NAMES = ["none", "strong"] if quick else list(gs.LEVELS)
AF_N, AF_ROUNDS = (5, 1) if quick else (7, 2)               # autofocus grid points per axis, refinements
ph = D.Phantom(cfg)
dsg = {n: D.build(n, cfg) for n in D.NAMES}
wfs = {n: gs.Waveforms(d) for n, d in dsg.items()}
recs = {n: D.planned_recon(d, cfg) for n, d in dsg.items()}
rows, est_rows, panels = [], [], []


def traj_err(k, k_true):
    return round(float(np.sqrt(np.mean(np.sum((k - k_true) ** 2, axis=1)))) / cfg.dk, 4)


def data_only(name, d, wf, sig):
    """Correction B: parameters from the data -> (trajectory, description, number of reconstructions).

    Every trial trajectory gets its own Pipe-Menon weights. Reusing the planned path's weights for all trials
    made the entropy search prefer the wrong delay for spiral (1.15 us instead of 5 / 3 us).
    """
    entropy_of = lambda k: gs.entropy(D.Gridded(k[d.img], cfg)(sig))
    if name == "radial":
        tau, phi = gs.radial_phase_slope(sig, d.k_img, d.t_adc[d.img], cfg.n_spokes, cfg.fov)
        tx, ty = gs.fit_axis_delays(tau, phi)
        (a,), n = gs.autofocus(lambda a: entropy_of(wf.k_trial((tx, ty), a / 100)), [(0.0, 1.5)], AF_N * 2, AF_ROUNDS)
        return wf.k_trial((tx, ty), a / 100), dict(delay_x_us=tx * 1e6, delay_y_us=ty * 1e6, eddy_pct=a), n
    # 1) one common delay + eddy strength, 2) the x and y delays separately around it, eddy strength fixed
    (tau, a), n1 = gs.autofocus(lambda t_us, a: entropy_of(wf.k_trial((t_us * 1e-6,) * 2, a / 100)),
                                [(-2.0, 8.0), (0.0, 1.5)], AF_N, AF_ROUNDS)
    (tx, ty), n2 = gs.autofocus(lambda x_us, y_us: entropy_of(wf.k_trial((x_us * 1e-6, y_us * 1e-6), a / 100)),
                                [(tau - 3.0, tau + 3.0)] * 2, AF_N, AF_ROUNDS)
    return wf.k_trial((tx * 1e-6, ty * 1e-6), a / 100), dict(delay_x_us=tx, delay_y_us=ty, eddy_pct=a), n1 + n2

for level in LEVEL_NAMES:
    true_sys = gs.LEVELS[level]
    t = Timer()
    cal_sys = gs.calibrate(true_sys, seed=D.seed_for(cfg, "step3-calibration", level))
    print(f"[{level}] true       : {true_sys.describe()}\n"
          f"[{level}] calibrated : {cal_sys.describe()}   ({t})")
    est_rows.append(dict(level=level, source="true", system=true_sys.describe()))
    est_rows.append(dict(level=level, source="calibrated (A)", system=cal_sys.describe()))

    for r, (name, d) in enumerate(dsg.items()):
        wf, truths = wfs[name], ph.truths(d)
        t = Timer()
        k_true = wf.k_played(true_sys.apply(wf.t, wf.G))
        k_cal = wf.k_played(cal_sys.apply(wf.t, wf.G))
        clean = ph.simulate(d, k=k_true)[d.img]
        print(f"  [{name:9s}] simulated in {t}")
        for state in NOISE_STATES:
            sig = clean if state == "clean" else D.add_noise(clean, ph.noise_sigma(d), D.seed_for(cfg, "step3", name, level))
            t = Timer()
            k_dat, est, n_rec = data_only(name, d, wf, sig)
            est_rows.append(dict(level=level, source=f"data-only (B), {name}, {state}",
                                 system=", ".join(f"{k} {v:.3g}" for k, v in est.items())))
            trajs = {"uncorrected": d.k, "calibrated": k_cal, "data-only": k_dat, "ideal": k_true}
            grids = {k: D.Gridded(v[d.img], cfg) for k, v in trajs.items()
                     if not (k == "uncorrected" and name == "cartesian")}
            print(f"    {state}: data-only estimate {', '.join(f'{k} {v:.3g}' for k, v in est.items())} "
                  f"({n_rec} trial reconstructions, {t})")
            for smooth in SMOOTHING:
                imgs = {k: (recs[name](sig, smooth) if k not in grids else grids[k](sig, smooth)) for k in trajs}
                for st, img in imgs.items():
                    rows.append(dict(design=name, level=level, noise=state, smoothing=smooth, state=st,
                                     **M.score(img, truths), traj_err_rms_dk=traj_err(trajs[st][d.img], k_true[d.img]),
                                     **({f"est_{k}": round(v, 4) for k, v in est.items()} if st == "data-only" else {})))
                if level == LEVEL_NAMES[-1] and state == "noisy" and smooth == "none":
                    own = truths["own"]
                    sc = {k: M.scaled(v, own) for k, v in imgs.items()}
                    panels += [(r, 0, own, f"{name}: own truth", "img")]
                    panels += [(r, 1 + j, sc[k], k, "img") for j, k in enumerate(sc)]
                    panels.append((r, 5, sc["calibrated"] - own, "calibrated - truth (±20 %)", ("diff", 0.2 * own.max())))
                last = rows[-4:]
                print(f"      smoothing {smooth:7s} NRMSE own: " + "  ".join(
                    f"{x['state']} {x['nrmse_own_pct']:.2f} %" for x in last))

write_csv(os.path.join(out, "step3_results.csv"), rows)
write_csv(os.path.join(out, "step3_estimates.csv"), est_rows)
image_grid(os.path.join(out, "step3_images.png"), 3, 6, panels,
           f"Step 3: gradient delay + eddy currents, level '{LEVEL_NAMES[-1]}', noisy, no smoothing")
