"""STEP 3: Spiral.

   time-optimal spiral (20 interleaves, 1.25x FOV support) -> same Bloch simulation -> 3 density compensations
   x the step-2 gridding -> image, with checks and a comparison with the ground truth.

Run:  python -m steps.step3_spiral
"""
import csv
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sigpy
from skimage.metrics import structural_similarity

from mrisim.config import CFG, GAMMA_BAR
from mrisim import phantom, sequences, seq_io, bloch, dcf
from mrisim.gridding import KBGridder
from mrisim.quality import psnr_db

cfg, N_INT, FOV_OS = CFG, 20, 1.25
# 16 interleaves at exactly 1/FOV spacing is "Nyquist", but spiral aliasing forms a ring of radius FOV
# around every point, which cuts into the image corners (16 interleaves: 3.60 % NRMSE, 16 % in the
# corners). Spacing the interleaves at dk/1.25 (20 interleaves, same readout length) removes it.


def scaled(img, ref):
    img = np.abs(img)
    return img * np.sum(img * ref) / np.sum(img * img)


def nrmse(img, ref):
    return np.linalg.norm(img - ref) / np.linalg.norm(ref)


# 1) sequence ---------------------------------------------------------------------
seq_file, info = sequences.spiral_gre(cfg, N_INT, FOV_OS, "spiral.seq")
k, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
print(f"[1 sequence]   {N_INT} interleaves x {info['n_adc']} samples = {len(k)} samples | readout "
      f"{info['readout_ms']:.2f} ms, dwell {info['dwell_us']:.1f} us | peak |G| {info['gmax_mTm']:.1f} mT/m, "
      f"peak slew {info['smax_Tms']:.1f} T/m/s | TE {TE * 1e3:.2f} ms | scan {N_INT * cfg.TR:.2f} s (+ dummies)")

# 2) phantom ---------------------------------------------------------------------
pd, t1, t2 = phantom.load_slice(cfg)
pos, PD, T1, T2 = phantom.spin_arrays(cfg, pd, t1, t2)

# 3) simulation -------------------------------------------------------------------
t0 = time.time()
signal = bloch.simulate(pos, PD, T1, T2, k, t_adc, t_exc, flips).numpy()
t_sim = time.time() - t0
np.savez("spiral_signal.npz", signal=signal, k=k, TE=TE)
print(f"[3 simulation] {len(signal)} samples, {len(pos)} spins: {t_sim:.1f} s")

# 4) density compensation + gridding -------------------------------------------------
t0 = time.time(); gridder = KBGridder(k, cfg); t_mat = time.time() - t0
weights, t_dcf = {}, {}
t0 = time.time(); weights["analytic"] = dcf.spiral_analytic(k, N_INT); t_dcf["analytic"] = time.time() - t0
t0 = time.time(); weights["voronoi"] = dcf.voronoi(k, cfg.dk / cfg.readout_os); t_dcf["voronoi"] = time.time() - t0
t0 = time.time(); weights["pipe-menon"] = dcf.pipe_menon(gridder); t_dcf["pipe-menon"] = time.time() - t0
images, t_grid = {}, {}
for name, w in weights.items():
    t0 = time.time(); images[name] = gridder.recon(signal, w); t_grid[name] = time.time() - t0
print(f"[4 recon]      gridding matrix {t_mat:.2f} s | DCF: " +
      ", ".join(f"{n} {t:.2f} s" for n, t in t_dcf.items()) +
      f" | one gridding recon {np.mean(list(t_grid.values())):.3f} s")

# 5) checks ------------------------------------------------------------------------
print("[5 checks]")
coord = k * cfg.fov
ref = np.abs(sigpy.nufft_adjoint(signal * weights["pipe-menon"], coord, (cfg.N, cfg.N), oversamp=2, width=4))
print(f"   B  spiral: our gridding vs SigPy NUFFT        NRMSE {nrmse(scaled(images['pipe-menon'], ref), ref) * 100:.3f} %")
r = np.linalg.norm(k, axis=1)
flatness = {}
for name, w in weights.items():
    D = gridder.interp(gridder.grid(w))
    D = D / np.median(D[(r > 50) & (r < 200)])
    flatness[name] = dict(flat_centre=round(float(np.median(D[r < 5])), 3), flat_edge=round(float(np.median(D[r > 280])), 3))
    print(f"   C  density flatness, {name:<11} centre (|k|<5) {np.median(D[r < 5]):.3f}   "
          f"mid {np.median(D[(r > 50) & (r < 200)]):.3f}   edge (|k|>280) {np.median(D[r > 280]):.3f}")

# 6) compare with the ground truth -----------------------------------------------------
gt_square = phantom.ground_truth(cfg, pd, t1, t2, TE, "square")
gt_disk = phantom.ground_truth(cfg, pd, t1, t2, TE, "disk")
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
with open("step3_dcf.csv", "w", newline="") as f:                  # DCF comparison, for final_summary
    wr = csv.DictWriter(f, fieldnames=list(dcf_rows[0].keys())); wr.writeheader(); wr.writerows(dcf_rows)

# figures -------------------------------------------------------------------------
fig, ax = plt.subplots(2, 4, figsize=(18, 9))
n1 = info["n_adc"]
for j in range(N_INT):
    seg = k[j * n1:(j + 1) * n1]
    ax[0, 0].plot(seg[:, 0], seg[:, 1], lw=0.6)
ax[0, 0].set_aspect("equal"); ax[0, 0].set_title(f"{N_INT} spiral interleaves (1/m)")
wave, _ = sequences.spiral_waveform(cfg, N_INT, FOV_OS)
tt = np.arange(len(wave)) * cfg.grad_raster * 1e3
gT = wave / GAMMA_BAR * 1e3
ax[0, 1].plot(tt, gT[:, 0], label="Gx"); ax[0, 1].plot(tt, gT[:, 1], label="Gy")
ax[0, 1].plot(tt, np.linalg.norm(gT, axis=1), "k", lw=1, label="|G|")
ax[0, 1].set_xlabel("time (ms)"); ax[0, 1].set_ylabel("mT/m"); ax[0, 1].legend(); ax[0, 1].set_title("Gradient waveform, interleave 1")
o = np.argsort(r)
for name, w in weights.items():
    m = (r > 50) & (r < 200)
    ax[0, 2].plot(r[o], (w / np.median(w[m]) * np.median(r[m]))[o], ".", ms=0.8, label=name)
ax[0, 2].set_xlabel("|k| (1/m)"); ax[0, 2].set_ylabel("weight (scaled)"); ax[0, 2].legend(markerscale=10)
ax[0, 2].set_title("Density compensation weights")
ax[0, 3].imshow(gt_disk.T, cmap="gray", origin="lower"); ax[0, 3].set_title("Ground truth (disk k-space)")
for j, name in enumerate(images):
    ax[1, j].imshow(results[name].T, cmap="gray", origin="lower", vmax=gt_square.max())
    ax[1, j].set_title(f"Spiral, {name} DCF")
d = scaled(images["pipe-menon"], gt_disk) - gt_disk
im = ax[1, 3].imshow(d.T, cmap="bwr", origin="lower", vmin=-0.1 * gt_disk.max(), vmax=0.1 * gt_disk.max())
ax[1, 3].set_title("Pipe-Menon minus disk truth (±10 %)"); plt.colorbar(im, ax=ax[1, 3], fraction=0.046)
for a in [ax[0, 3]] + list(ax[1]): a.axis("off")
plt.tight_layout(); plt.savefig("step3_spiral.png", dpi=90)
print("saved step3_spiral.png")
