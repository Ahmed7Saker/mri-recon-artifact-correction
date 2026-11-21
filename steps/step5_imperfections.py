"""STEP 5 (phase B): gradient imperfections, swept from zero to severe, for all three designs.

For every design x imperfection x severity:
  1) distort the gradients and integrate -> ACTUAL trajectory
  2) Bloch-simulate with the actual trajectory (our PyTorch engine: perfect spoiling, like the truth)
  3) reconstruct with the PLANNED trajectory (what the scanner believes)  -> the artifact
  4) compare with the ground truth; also reconstruct with the actual trajectory ("oracle", best case)

Experiments:
  delay        tau = 0, 1, 2, 5, 10 us
  eddy_short   alpha = 0.25, 0.5, 1 %  at tau_e = 0.1 ms
  eddy_long    alpha = 0.25, 0.5, 1 %  at tau_e = 1 ms
  slew_hw      hardware slew limit 135, 125, 110, 100 T/m/s (sequences are designed for 150)
  amp_hw       hardware amplitude limit 35, 30, 25, 20 mT/m per axis (sequences are designed for 40):
               every gradient demand above the limit is clipped, so its area is lost
  spiral_redesign  spiral designed honestly for max slew 50, 100, 150, 200 T/m/s (no imperfection)
  amp_redesign     all three designs built honestly for max gradient 35, 30, 25, 20 mT/m (no imperfection):
               the correction for an amplitude limit is a slower design, at the cost of longer timing

Run:  python -m steps.step5_imperfections          (about 30-40 min on CPU, a few minutes on a GPU)
Results are appended to step5_results.csv as they finish; re-running skips finished rows (safe to resume).
Example images are stored in step5_images.npz for final_result2.py.
"""
import csv
import dataclasses
import os
import time
import numpy as np
from skimage.metrics import structural_similarity

from mrisim.config import CFG
from mrisim import phantom, sequences, seq_io, bloch, recon, dcf, imperfections as imp
from mrisim.gridding import KBGridder

cfg = CFG
OUT, IMG = "step5_results.csv", "step5_images.npz"
COLS = ["design", "experiment", "severity", "unit", "traj_err_rms_dk", "traj_err_max_dk",
        "nrmse_pct", "ssim", "nrmse_oracle_pct", "readout_ms", "sim_s", "tr_block_ms"]

EXPERIMENTS = [("baseline", 0.0, "-", None)]
EXPERIMENTS += [("delay", us, "us", imp.delay(us * 1e-6)) for us in (1, 2, 5, 10)]
EXPERIMENTS += [("eddy_short", a, "%", imp.eddy([(a / 100, 0.1e-3)])) for a in (0.25, 0.5, 1.0)]
EXPERIMENTS += [("eddy_long", a, "%", imp.eddy([(a / 100, 1e-3)])) for a in (0.25, 0.5, 1.0)]
EXPERIMENTS += [("slew_hw", s, "T/m/s", imp.slew_limit(s)) for s in (135, 125, 110, 100)]
EXPERIMENTS += [("amp_hw", g, "mT/m", imp.amp_limit(g)) for g in (35, 30, 25, 20)]
AMP_REDESIGN = (35, 30, 25, 20)
KEEP_IMAGES = {("baseline", 0.0), ("delay", 5), ("eddy_long", 1.0), ("slew_hw", 110), ("amp_hw", 25)}


def scaled(img, ref):
    img = np.abs(img)
    return img * np.sum(img * ref) / np.sum(img * img)


def nrmse(img, ref):
    return float(np.linalg.norm(img - ref) / np.linalg.norm(ref))


def reconstruct(name, k, signal):
    if name == "cartesian" and k is None:                      # planned Cartesian samples are on the grid
        return recon.cartesian_ifft(signal, cfg)[0]
    g = KBGridder(k, cfg)
    return g.recon(signal, dcf.pipe_menon(g))


def tr_blocks_ms(seq_file):
    """Time the blocks of the first TR need, without the fill-up delay [ms]: the shortest possible TR."""
    import pypulseq as pp
    seq = pp.Sequence(); seq.read(seq_file)
    total, started = 0.0, False
    for i in seq.block_events:
        b = seq.get_block(i)
        if b.rf is not None:
            if started:
                break
            started = True
        pure_delay = all(getattr(b, e, None) is None for e in ("rf", "gx", "gy", "gz", "adc"))
        if not pure_delay:
            total += seq.block_durations[i]
    return total * 1e3


def upgrade_table():
    """A step5_results.csv from before the amplitude experiments lacks the tr_block_ms column: add it (empty)."""
    if os.path.exists(OUT):
        rows = list(csv.DictReader(open(OUT)))
        if rows and list(rows[0].keys()) != COLS:
            with open(OUT, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=COLS, restval="")
                w.writeheader(); w.writerows(rows)


def done_keys():
    upgrade_table()
    if not os.path.exists(OUT):
        return set()
    return {(r["design"], r["experiment"], float(r["severity"])) for r in csv.DictReader(open(OUT))}


def append(row):
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def save_image(key, img, truth):
    store = dict(np.load(IMG)) if os.path.exists(IMG) else {}
    store[key] = img; store[key.split("|")[0] + "|truth"] = truth
    np.savez(IMG, **store)


pd, t1, t2 = phantom.load_slice(cfg)
pos, PD, T1, T2 = phantom.spin_arrays(cfg, pd, t1, t2)
finished = done_keys()

designs = {
    "cartesian": lambda c: sequences.cartesian_gre(c, "cartesian.seq"),
    "radial": lambda c: sequences.radial_gre(c, 201, "radial.seq"),
    "spiral": lambda c: sequences.spiral_gre(c, 20, 1.25, "spiral.seq")[0],
}

for name, build in designs.items():
    seq_file = build(cfg)
    k_nom, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
    truth = phantom.ground_truth(cfg, pd, t1, t2, TE, "square" if name == "cartesian" else "disk")
    if name != "cartesian":                                    # planned-trajectory recon, built once
        g_nom = KBGridder(k_nom, cfg); w_nom = dcf.pipe_menon(g_nom)
    readout_ms = np.ptp(t_adc[(t_adc > t_exc[cfg.n_dummy]) & (t_adc < t_exc[cfg.n_dummy + 1])]) * 1e3

    for exp, sev, unit, distortion in EXPERIMENTS:
        if (name, exp, float(sev)) in finished:
            continue
        k_act = imp.actual_trajectory(seq_file, t_adc, t_exc, distortion)
        err = np.linalg.norm(k_act - k_nom, axis=1) / cfg.dk
        t0 = time.time()
        sig = bloch.simulate(pos, PD, T1, T2, k_act, t_adc, t_exc, flips).numpy()
        t_sim = time.time() - t0
        img = recon.cartesian_ifft(sig, cfg)[0] if name == "cartesian" else g_nom.recon(sig, w_nom)
        a = scaled(img, truth)
        oracle = scaled(reconstruct(name, k_act, sig), truth) if exp != "baseline" else a
        row = dict(design=name, experiment=exp, severity=sev, unit=unit,
                   traj_err_rms_dk=round(float(np.sqrt(np.mean(err ** 2))), 4),
                   traj_err_max_dk=round(float(err.max()), 3),
                   nrmse_pct=round(nrmse(a, truth) * 100, 3),
                   ssim=round(structural_similarity(truth, a, data_range=truth.max()), 4),
                   nrmse_oracle_pct=round(nrmse(oracle, truth) * 100, 3),
                   readout_ms=round(readout_ms, 2), sim_s=round(t_sim, 1))
        append(row)
        if (exp, sev) in KEEP_IMAGES:
            save_image(f"{name}|{exp}|{sev}", a, truth)
        print(f"[{name:9s}] {exp:10s} {sev:>6} {unit:5s} traj err rms {row['traj_err_rms_dk']:.3f} dk | "
              f"NRMSE {row['nrmse_pct']:.2f} % (oracle {row['nrmse_oracle_pct']:.2f} %) | sim {t_sim:.0f} s")

# ---------------------------------------------- spiral honest redesign: slower slew -> longer readout
for s_max in (50, 100, 150, 200):
    if ("spiral", "spiral_redesign", float(s_max)) in finished:
        continue
    c = dataclasses.replace(cfg, max_slew=float(s_max))
    seq_file, info = sequences.spiral_gre(c, 20, 1.25, f"spiral_slew{s_max}.seq")
    k, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
    truth = phantom.ground_truth(cfg, pd, t1, t2, TE, "disk")
    t0 = time.time()
    sig = bloch.simulate(pos, PD, T1, T2, k, t_adc, t_exc, flips).numpy()
    t_sim = time.time() - t0
    a = scaled(reconstruct("spiral", k, sig), truth)
    row = dict(design="spiral", experiment="spiral_redesign", severity=s_max, unit="T/m/s",
               traj_err_rms_dk=0.0, traj_err_max_dk=0.0, nrmse_pct=round(nrmse(a, truth) * 100, 3),
               ssim=round(structural_similarity(truth, a, data_range=truth.max()), 4),
               nrmse_oracle_pct=round(nrmse(a, truth) * 100, 3),
               readout_ms=round(info["readout_ms"], 2), sim_s=round(t_sim, 1))
    append(row)
    print(f"[spiral   ] redesign max slew {s_max:>3} T/m/s: readout {info['readout_ms']:.2f} ms | "
          f"NRMSE {row['nrmse_pct']:.2f} % | sim {t_sim:.0f} s")
# ---------------------------------------------- amplitude limit: honest redesign of all three designs
# tr_block_ms = time the blocks of one TR need (the shortest TR this design could run at)
for g_max in AMP_REDESIGN:
    c = dataclasses.replace(cfg, max_grad=float(g_max))
    for name, build in designs.items():
        if (name, "amp_redesign", float(g_max)) in finished:
            continue
        seq_file = build(c)
        k, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
        truth = phantom.ground_truth(cfg, pd, t1, t2, TE, "square" if name == "cartesian" else "disk")
        readout_ms = np.ptp(t_adc[(t_adc > t_exc[cfg.n_dummy]) & (t_adc < t_exc[cfg.n_dummy + 1])]) * 1e3
        t0 = time.time()
        sig = bloch.simulate(pos, PD, T1, T2, k, t_adc, t_exc, flips).numpy()
        t_sim = time.time() - t0
        a = scaled(reconstruct(name, None if name == "cartesian" else k, sig), truth)
        row = dict(design=name, experiment="amp_redesign", severity=g_max, unit="mT/m",
                   traj_err_rms_dk=0.0, traj_err_max_dk=0.0, nrmse_pct=round(nrmse(a, truth) * 100, 3),
                   ssim=round(structural_similarity(truth, a, data_range=truth.max()), 4),
                   nrmse_oracle_pct=round(nrmse(a, truth) * 100, 3), readout_ms=round(readout_ms, 2),
                   sim_s=round(t_sim, 1), tr_block_ms=round(tr_blocks_ms(seq_file), 3))
        append(row)
        print(f"[{name:9s}] redesign max grad {g_max:>2} mT/m: readout {readout_ms:.2f} ms, TR blocks "
              f"{row['tr_block_ms']:.2f} ms, TE {TE * 1e3:.2f} ms | NRMSE {row['nrmse_pct']:.2f} % | sim {t_sim:.0f} s")
print(f"saved {OUT} and {IMG}")
