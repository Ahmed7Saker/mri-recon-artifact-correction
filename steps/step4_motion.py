"""STEP 4: rigid in-plane head motion, for all three designs: uncorrected, corrected, ideal.

Motion (mrisim.motion.path): a slow drift plus one sudden head movement at 55 % of the scan; peak
shift = peak rotation = 0, 1, 2, 4 (mm and degrees). All three designs get the same orbital navigator
(a 1.28 ms circular readout after the imaging readout, every TR).
For every design x motion level:
    1) MRzero simulation with the head moving (exact rigid-motion model) + noise
    2) reconstruct
         uncorrected  the design's normal reconstruction
         navigator    motion estimated from the navigators -> data and trajectory corrected -> gridding
         self-nav     (radial and spiral only) motion estimated from the imaging data itself
         ideal        corrected with the TRUE motion (reference only: the best a correction can do)
       each with clean / noisy data and smoothing none / mild / hamming; errors vs both truths.
The estimation is done on the unsmoothed data and never sees the true motion.

Outputs (outputs/step4_motion/)
    step4_results.csv   one row per design x level x noise x smoothing x state: errors vs both truths and the
                        RMS error of the estimated rotation [deg] and shift [mm]
    step4_images.png    largest motion, noisy, no smoothing
    step4_motion.png    true vs estimated motion over the scan (largest motion, noisy)

Run:  python -m steps.step4_motion  [--quick]
"""
import os
import numpy as np
import matplotlib.pyplot as plt

from mrisim import designs as D, metrics as M, motion as mo
from steps.common import setup, write_csv, image_grid, Timer, NOISE_STATES, SMOOTHING

cfg, out, quick = setup("step4_motion", __doc__)
LEVELS = [0, 4] if quick else [0, 1, 2, 4]
ph = D.Phantom(cfg)
dsg = {n: D.build(n, cfg, tag="_nav", navigator=True) for n in D.NAMES}
recs = {n: D.planned_recon(d, cfg) for n, d in dsg.items()}
recon_k = lambda k, s: D.Gridded(k, cfg)(s)
rows, panels, traces = [], [], {}


def errors(design, theta, d, theta_true, d_true):
    """RMS rotation error [deg] and shift error [mm] (radial: only the shift along each spoke matters)."""
    rot = float(np.rad2deg(np.sqrt(np.mean((theta - theta_true) ** 2))))
    e = d - d_true
    if design.name == "radial":
        u = np.array([(design.k[s][-1] - design.k[s][0]) / np.linalg.norm(design.k[s][-1] - design.k[s][0])
                      for s in design.shots])
        e = np.sum(e * u, axis=1)[:, None]
    return round(rot, 3), round(float(1e3 * np.sqrt(np.mean(np.sum(e ** 2, axis=1)))), 3)


for amp in LEVELS:
    for r, (name, d) in enumerate(dsg.items()):
        truths, n = ph.truths(d), len(d.shots)
        th_true, d_true = mo.path(n, amp)
        t = Timer()
        clean_all = mo.simulate(ph, d, th_true, d_true)
        print(f"[motion {amp} mm/deg] [{name:9s}] simulated in {t}")
        for state in NOISE_STATES:
            sig_all = clean_all if state == "clean" else D.add_noise(
                clean_all, ph.noise_sigma(d), D.seed_for(cfg, "step4", name, amp))
            sig = sig_all[d.img]
            t = Timer()
            est = {"navigator": mo.navigator_estimate(d, sig_all)}
            if name != "cartesian":
                est["self-nav"] = mo.selfnav(d, sig, cfg, recon_k, n_iter=3,
                                             n_first=max(1, n // 10) if name == "radial" else 1,
                                             median=5 if name == "radial" else 1)
            est["ideal"] = (th_true, d_true)
            grids = {}
            for k_, (th, dv) in est.items():
                kc, sc = mo.correct(d.k_img, sig, mo.per_sample(d, th)[d.img], mo.per_sample(d, dv)[d.img])
                grids[k_] = (D.Gridded(kc, cfg), sc)
            print(f"    {state}: estimation + corrections in {t}")
            if amp == LEVELS[-1] and state == "noisy":
                traces[name] = (th_true, d_true, est)
            for smooth in SMOOTHING:
                imgs = {"uncorrected": recs[name](sig, smooth)}
                imgs.update({k_: g(sc, smooth) for k_, (g, sc) in grids.items()})
                for st, img in imgs.items():
                    th, dv = est.get(st, (np.zeros(n), np.zeros((n, 2))))
                    rot_e, sh_e = errors(d, th, dv, th_true, d_true)
                    rows.append(dict(design=name, motion_mm_deg=amp, noise=state, smoothing=smooth, state=st,
                                     **M.score(img, truths), rot_err_rms_deg=rot_e, shift_err_rms_mm=sh_e))
                if amp == LEVELS[-1] and state == "noisy" and smooth == "none":
                    own = truths["own"]
                    sc_ = {k_: M.scaled(v, own) for k_, v in imgs.items()}
                    panels.append((r, 0, own, f"{name}: own truth", "img"))
                    for j, k_ in enumerate(["uncorrected", "navigator", "self-nav", "ideal"]):
                        if k_ in sc_:
                            panels.append((r, 1 + j, sc_[k_], k_, "img"))
                    panels.append((r, 5, sc_["navigator"] - own, "navigator - truth (±20 %)", ("diff", 0.2 * own.max())))
                last = [x for x in rows[-len(imgs):]]
                print(f"      smoothing {smooth:7s} NRMSE own: " + "  ".join(
                    f"{x['state']} {x['nrmse_own_pct']:.2f} %" for x in last))

write_csv(os.path.join(out, "step4_results.csv"), rows)
image_grid(os.path.join(out, "step4_images.png"), 3, 6, panels,
           f"Step 4: motion {LEVELS[-1]} mm / {LEVELS[-1]} deg, noisy, no smoothing")

fig, ax = plt.subplots(3, 3, figsize=(13, 8), squeeze=False)
for r, (name, (th, dv, est)) in enumerate(traces.items()):
    x = np.arange(len(th))
    for c, (lab, true, f) in enumerate([("rotation [deg]", np.rad2deg(th), lambda e: np.rad2deg(e[0])),
                                         ("shift x [mm]", 1e3 * dv[:, 0], lambda e: 1e3 * e[1][:, 0]),
                                         ("shift y [mm]", 1e3 * dv[:, 1], lambda e: 1e3 * e[1][:, 1])]):
        ax[r, c].plot(x, true, "k", lw=2, label="true")
        for k_, e in est.items():
            if k_ != "ideal":
                ax[r, c].plot(x, f(e), ".", ms=3, label=k_)
        ax[r, c].set_title(f"{name}: {lab}", fontsize=9)
        ax[r, c].set_xlabel("excitation (line / spoke / interleave)", fontsize=8)
    ax[r, 0].legend(fontsize=7)
fig.suptitle("Step 4: true vs estimated motion (radial self-nav shift: only the part along each spoke is "
             "estimated)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(out, "step4_motion.png"), dpi=90)
plt.close(fig)
print(f"saved {os.path.join(out, 'step4_motion.png')}")
