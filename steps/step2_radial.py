"""STEP 2: Radial.

   radial sequence -> same Bloch simulation -> 3 density compensations x our Kaiser-Bessel gridding
   -> image, with three checks on the gridding and a comparison with the ground truth.

Run:  python -m steps.step2_radial        (run step1_cartesian.py first: check A reuses its signal)
"""
import os
import csv
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sigpy
import sigpy.mri
from skimage.metrics import structural_similarity

from mrisim.config import CFG
from mrisim import phantom, sequences, seq_io, bloch, recon, dcf
from mrisim.gridding import KBGridder
from mrisim.quality import psnr_db

cfg, N_SPOKES = CFG, 201
STEP = cfg.dk / cfg.readout_os                       # sample spacing along a spoke [1/m]


def scaled(img, ref):
    """Least-squares scale (the simulator's absolute scale is arbitrary), magnitude image."""
    img = np.abs(img)
    return img * np.sum(img * ref) / np.sum(img * img)


def nrmse(img, ref):
    return np.linalg.norm(img - ref) / np.linalg.norm(ref)


# 1) sequence ---------------------------------------------------------------------
seq_file = sequences.radial_gre(cfg, N_SPOKES, "radial.seq")
k, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
print(f"[1 sequence]   {N_SPOKES} spokes x {cfg.N * cfg.readout_os} samples = {len(k)} samples, "
      f"TE {TE * 1e3:.2f} ms, scan time {N_SPOKES * cfg.TR:.2f} s (+ dummies)")

# 2) phantom ---------------------------------------------------------------------
pd, t1, t2 = phantom.load_slice(cfg)
pos, PD, T1, T2 = phantom.spin_arrays(cfg, pd, t1, t2)

# 3) simulation (same simulator as step 1, only k(t) changed) --------------------------
t0 = time.time()
signal = bloch.simulate(pos, PD, T1, T2, k, t_adc, t_exc, flips).numpy()
t_sim = time.time() - t0
np.savez("radial_signal.npz", signal=signal, k=k, TE=TE)
print(f"[3 simulation] {len(signal)} samples, {len(pos)} spins: {t_sim:.1f} s")

# 4) density compensation + gridding -------------------------------------------------
t0 = time.time(); gridder = KBGridder(k, cfg); t_mat = time.time() - t0
weights, t_dcf = {}, {}
t0 = time.time(); weights["ramp"] = dcf.ramp_radial(k, N_SPOKES, STEP); t_dcf["ramp"] = time.time() - t0
t0 = time.time(); weights["voronoi"] = dcf.voronoi(k, STEP); t_dcf["voronoi"] = time.time() - t0
t0 = time.time(); weights["pipe-menon"] = dcf.pipe_menon(gridder); t_dcf["pipe-menon"] = time.time() - t0

images, t_grid = {}, {}
for name, w in weights.items():
    t0 = time.time(); images[name] = gridder.recon(signal, w); t_grid[name] = time.time() - t0
print(f"[4 recon]      gridding matrix {t_mat:.2f} s | DCF: " +
      ", ".join(f"{n} {t:.2f} s" for n, t in t_dcf.items()) +
      f" | one gridding recon {np.mean(list(t_grid.values())):.3f} s")

# 5) checks on the gridding ------------------------------------------------------------
print("[5 checks]")
# A: Cartesian data through OUR gridding must equal the plain inverse FFT
if not os.path.exists("cartesian_signal.npz"):
    raise SystemExit("run step1_cartesian.py first (check A reuses its signal)")
cart = np.load("cartesian_signal.npz")
img_fft = np.abs(recon.cartesian_ifft(cart["signal"], cfg)[0])
img_grid = KBGridder(cart["k"], cfg).recon(cart["signal"], np.ones(len(cart["signal"])))
print(f"   A  Cartesian: our gridding vs plain IFFT     NRMSE {nrmse(scaled(img_grid, img_fft), img_fft) * 100:.3f} %")
# B: our gridding vs SigPy's NUFFT (same weights, same oversampling and kernel width)
coord = k * cfg.fov                                  # SigPy wants k in cycles per FOV
img_sigpy = sigpy.nufft_adjoint(signal * weights["pipe-menon"], coord, (cfg.N, cfg.N), oversamp=2, width=4)
ref = np.abs(img_sigpy)
print(f"   B  radial: our gridding vs SigPy NUFFT        NRMSE {nrmse(scaled(images['pipe-menon'], ref), ref) * 100:.3f} %")
# C: the real test of a DCF: after gridding, the weighted sample density must be flat (= 1 everywhere)
r = np.linalg.norm(k, axis=1)
flatness = {}
for name, w in weights.items():
    D = gridder.interp(gridder.grid(w))
    D = D / np.median(D[(r > 50) & (r < 200)])
    flatness[name] = dict(flat_centre=round(float(np.median(D[r < 2])), 3), flat_edge=round(float(np.median(D[r > 280])), 3))
    print(f"   C  density flatness, {name:<11} centre (|k|<2) {np.median(D[r < 2]):.3f}   "
          f"edge (|k|>280) {np.median(D[r > 280]):.3f}   (ideal 1.000)")
# info: SigPy's own Pipe-Menon (default settings) inside SigPy's NUFFT, for reference
w_sigpy = np.asarray(sigpy.mri.pipe_menon_dcf(coord, (cfg.N, cfg.N), show_pbar=False))
img_sp = sigpy.nufft_adjoint(signal * w_sigpy, coord, (cfg.N, cfg.N))

# 6) compare with the ground truth -----------------------------------------------------
gt_square = phantom.ground_truth(cfg, pd, t1, t2, TE, "square")   # same reference as Cartesian
gt_disk = phantom.ground_truth(cfg, pd, t1, t2, TE, "disk")       # what a disk of k-space can give
print("[6 vs truth]   DCF          vs square truth (NRMSE, SSIM)   vs disk truth (NRMSE, SSIM)")
results, dcf_rows = {}, []
for name, img in images.items():
    a, b = scaled(img, gt_square), scaled(img, gt_disk)
    results[name] = a
    dcf_rows.append(dict(dcf=name, nrmse_square_pct=round(nrmse(a, gt_square) * 100, 3),
                         ssim_square=round(structural_similarity(gt_square, a, data_range=gt_square.max()), 4),
                         nrmse_disk_pct=round(nrmse(b, gt_disk) * 100, 3),
                         ssim_disk=round(structural_similarity(gt_disk, b, data_range=gt_disk.max()), 4),
                         psnr_disk_db=round(psnr_db(b, gt_disk), 2), **flatness[name]))
    print(f"               {name:<11}  {nrmse(a, gt_square) * 100:6.2f} %  "
          f"{structural_similarity(gt_square, a, data_range=gt_square.max()):.3f}"
          f"              {nrmse(b, gt_disk) * 100:6.2f} %  "
          f"{structural_similarity(gt_disk, b, data_range=gt_disk.max()):.3f}")
with open("step2_dcf.csv", "w", newline="") as f:                  # DCF comparison, for final_summary
    wr = csv.DictWriter(f, fieldnames=list(dcf_rows[0].keys())); wr.writeheader(); wr.writerows(dcf_rows)
b = scaled(img_sp, gt_disk)
print(f"               (info) SigPy NUFFT + SigPy default Pipe-Menon: {nrmse(b, gt_disk) * 100:.2f} % vs disk truth")

# figures -------------------------------------------------------------------------
fig, ax = plt.subplots(2, 4, figsize=(18, 9))
c = np.linalg.norm(k, axis=1) < 25
ax[0, 0].plot(k[c, 0], k[c, 1], ".", ms=1.5); ax[0, 0].set_aspect("equal")
ax[0, 0].set_title("Radial k-space centre (|k| < 25 1/m)")
r = np.linalg.norm(k, axis=1); o = np.argsort(r)
for name, w in weights.items():
    ax[0, 1].plot(r[o], (w / np.median(w[r > 100]) * np.median(r[r > 100]))[o], ".", ms=1, label=name)
ax[0, 1].plot([0, r.max()], [0, r.max()], "k--", lw=0.8, label="|k| (ideal ramp)")
ax[0, 1].set_xlabel("|k| (1/m)"); ax[0, 1].set_ylabel("weight (scaled)"); ax[0, 1].legend(markerscale=8)
ax[0, 1].set_title("Density compensation weights")
ax[0, 2].imshow(gt_square.T, cmap="gray", origin="lower"); ax[0, 2].set_title("Ground truth (square k-space)")
ax[0, 3].imshow(np.abs(img_fft).T, cmap="gray", origin="lower"); ax[0, 3].set_title("Cartesian (step 1)")
for j, name in enumerate(images):
    ax[1, j].imshow(results[name].T, cmap="gray", origin="lower", vmax=gt_square.max())
    ax[1, j].set_title(f"Radial, {name} DCF")
d = results["pipe-menon"] - gt_square
im = ax[1, 3].imshow(d.T, cmap="bwr", origin="lower", vmin=-0.1 * gt_square.max(), vmax=0.1 * gt_square.max())
ax[1, 3].set_title("Pipe-Menon minus truth (±10 %)"); plt.colorbar(im, ax=ax[1, 3], fraction=0.046)
for a in list(ax[0, 2:]) + list(ax[1]): a.axis("off")
plt.tight_layout(); plt.savefig("step2_radial.png", dpi=90)
print("saved step2_radial.png")
