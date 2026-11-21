"""STEP 6 (phase C): correct the gradient imperfections and compare with uncorrected Cartesian.

For each imperfection case the signal is simulated with the ACTUAL trajectory (as in phase B), then
reconstructed four ways:
    uncorrected : planned trajectory (phase B)
    corrected   : an ESTIMATED trajectory (one row per correction method)
    oracle      : the true actual trajectory (best any correction can reach)
Cartesian is kept uncorrected: it is the reference that radial and spiral should match.

Correction methods (main method of each case chosen BEFORE seeing results, marked * in the plots)
    delay, radial  : phase_slope*  (delay from the projections' phase ramp; data only, no calibration)
    delay, spiral  : autofocus_entropy*  (classic autofocus criterion)
    eddy, both     : calibrated_+-10%* / +-20%  (measured eddy model with a calibration error, like a GIRF)
    every case     : autofocus_entropy, autofocus_gradient, autofocus_consistency (side result: does the
                     criterion matter?)
recovered_pct = (uncorrected - corrected) / (uncorrected - oracle) * 100

Run:  python -m steps.step6_corrections            (GPU: a few minutes)
      python -m steps.step6_corrections --quick    (small phantom, 2 cases: script test only)
Saves step6_results.csv and step6_images.npz (used by final_result5.py).
"""
import argparse
import csv
import dataclasses
import time
import numpy as np
from skimage.metrics import structural_similarity

from mrisim.config import CFG
from mrisim import phantom, sequences, seq_io, bloch, recon, corrections as cor

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="128 x 128 spins, delay 5 us and eddy 1 % only")
args = ap.parse_args()
cfg = dataclasses.replace(CFG, sim_N=128) if args.quick else CFG

TAU_E = 1e-3                                                    # eddy time constant (the damaging one)
CASES = [("delay", 1.0), ("delay", 2.0), ("delay", 5.0), ("eddy_long", 0.5), ("eddy_long", 1.0)]
if args.quick:
    CASES = [("delay", 5.0), ("eddy_long", 1.0)]
KEEP = {("delay", 5.0), ("eddy_long", 1.0)}
CALIB_ERRORS = (-0.20, -0.10, 0.10, 0.20)


def scaled(img, ref):
    img = np.abs(img)
    return img * np.sum(img * ref) / np.sum(img * img)


def nrmse(img, ref):
    return float(np.linalg.norm(img - ref) / np.linalg.norm(ref))


designs = {
    "cartesian": lambda: sequences.cartesian_gre(cfg, "cartesian.seq"),
    "radial": lambda: sequences.radial_gre(cfg, 201, "radial.seq"),
    "spiral": lambda: sequences.spiral_gre(cfg, 20, 1.25, "spiral.seq")[0],
}
pd, t1, t2 = phantom.load_slice(cfg)
pos, PD, T1, T2 = phantom.spin_arrays(cfg, pd, t1, t2)
rows, images = [], {}

for name, build in designs.items():
    seq_file = build()
    k_nom, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
    tt = cor.TrialTrajectories(seq_file, t_adc, t_exc)
    truth = phantom.ground_truth(cfg, pd, t1, t2, TE, "square" if name == "cartesian" else "disk")
    images[f"{name}|truth"] = truth

    for imperf, sev in CASES:
        true_param = sev * 1e-6 if imperf == "delay" else sev / 100
        k_act = tt.delayed(true_param) if imperf == "delay" else tt.eddy(true_param, TAU_E)
        sig = bloch.simulate(pos, PD, T1, T2, k_act, t_adc, t_exc, flips).numpy()

        def score(img):
            a = scaled(img, truth)
            return a, nrmse(a, truth), structural_similarity(truth, a, data_range=truth.max())

        base = dict(design=name, imperfection=imperf, severity=sev,
                    unit="us" if imperf == "delay" else "%")
        if name == "cartesian":                                   # reference: no correction
            a, e, s = score(recon.cartesian_ifft(sig, cfg)[0])
            rows.append(dict(base, method="uncorrected", param_true=sev, param_est="", nrmse_pct=round(e * 100, 3),
                             ssim=round(s, 4), recovered_pct="", time_s=""))
            if (imperf, sev) in KEEP:
                images[f"{name}|{imperf}|{sev}|uncorrected"] = a
            print(f"[cartesian] {imperf} {sev}: uncorrected {e * 100:.2f} %")
            continue

        a_unc, e_unc, s_unc = score(cor.reconstruct(k_nom, sig, cfg))
        a_orc, e_orc, s_orc = score(cor.reconstruct(k_act, sig, cfg))
        rows.append(dict(base, method="uncorrected", param_true=sev, param_est="", nrmse_pct=round(e_unc * 100, 3),
                         ssim=round(s_unc, 4), recovered_pct=0.0, time_s=""))
        rows.append(dict(base, method="oracle", param_true=sev, param_est=sev, nrmse_pct=round(e_orc * 100, 3),
                         ssim=round(s_orc, 4), recovered_pct=100.0, time_s=""))
        if (imperf, sev) in KEEP:
            images[f"{name}|{imperf}|{sev}|uncorrected"] = a_unc
            images[f"{name}|{imperf}|{sev}|oracle"] = a_orc

        # ---- the corrections: (method, estimated parameter in SI, its trajectory, time)
        estimates = []
        make_k = tt.delayed if imperf == "delay" else (lambda a: tt.eddy(a, TAU_E))
        if imperf == "delay" and name == "radial":
            t0 = time.time()
            tau_hat, _ = cor.radial_delay_phase_slope(sig, k_nom, t_adc, 201, cfg.fov)
            estimates.append(("phase_slope", tau_hat, tt.delayed(tau_hat), time.time() - t0))
        if imperf == "eddy_long":
            for err in CALIB_ERRORS:
                a_hat = true_param * (1 + err)
                estimates.append((f"calibrated_{int(err * 100):+d}%", a_hat, tt.eddy(a_hat, TAU_E), 0.0))
        t0 = time.time()
        found = cor.autofocus(make_k, sig, cfg, 0.0, 12e-6 if imperf == "delay" else 0.02)
        t_af = time.time() - t0
        for crit, v in found.items():
            estimates.append((f"autofocus_{crit}", v, make_k(v), t_af))

        for method, p_hat, k_corr, t_est in estimates:
            a_cor, e_cor, s_cor = score(cor.reconstruct(k_corr, sig, cfg))
            rec = (e_unc - e_cor) / (e_unc - e_orc) * 100 if e_unc > e_orc else 100.0
            shown = p_hat * 1e6 if imperf == "delay" else p_hat * 100
            rows.append(dict(base, method=method, param_true=sev, param_est=round(shown, 4),
                             nrmse_pct=round(e_cor * 100, 3), ssim=round(s_cor, 4),
                             recovered_pct=round(rec, 1), time_s=round(t_est, 1)))
            main = {("radial", "delay"): "phase_slope", ("spiral", "delay"): "autofocus_entropy",
                    ("radial", "eddy_long"): "calibrated_+10%", ("spiral", "eddy_long"): "calibrated_+10%"}
            if (imperf, sev) in KEEP and method == main[(name, imperf)]:
                images[f"{name}|{imperf}|{sev}|corrected"] = a_cor
            print(f"[{name:9s}] {imperf} {sev}: uncorrected {e_unc * 100:.2f} %, oracle {e_orc * 100:.2f} %, "
                  f"{method:22s} est {shown:.3f} -> {e_cor * 100:.2f} % (recovered {rec:.0f} %)")

cols = ["design", "imperfection", "severity", "unit", "method", "param_true", "param_est",
        "nrmse_pct", "ssim", "recovered_pct", "time_s"]
with open("step6_results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
np.savez("step6_images.npz", **images)
print("saved step6_results.csv and step6_images.npz")
