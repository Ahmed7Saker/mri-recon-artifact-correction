"""STEP 1: Cartesian end to end.

   PyPulseq sequence (.seq) -> Bloch simulation of a BrainWeb slice -> inverse FFT -> image,
   compared with the ground truth (Ernst formula on the same phantom).

Run:  python -m steps.step1_cartesian
"""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import normalized_root_mse, structural_similarity

from mrisim.config import CFG
from mrisim import phantom, sequences, seq_io, bloch, recon

cfg = CFG

# 1) sequence --------------------------------------------------------------
seq_file = sequences.cartesian_gre(cfg, "cartesian.seq")
k_adc, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
print(f"[1 sequence]   {len(t_exc)} pulses ({cfg.n_dummy} dummies), {len(t_adc)} ADC samples, "
      f"TE = {TE * 1e3:.2f} ms, max |k| = {np.abs(k_adc).max():.1f} 1/m (kmax = {cfg.kmax:.1f})")

# 2) phantom ---------------------------------------------------------------
pd, t1, t2 = phantom.load_slice(cfg)
pos, PD, T1, T2 = phantom.spin_arrays(cfg, pd, t1, t2)
print(f"[2 phantom]    BrainWeb slice {cfg.slice_index}: {len(pos)} spins on a {cfg.sim_N}x{cfg.sim_N} grid")

# 3) Bloch simulation --------------------------------------------------------
t0 = time.time()
signal = bloch.simulate(pos, PD, T1, T2, k_adc, t_adc, t_exc, flips)
print(f"[3 simulation] {len(signal)} complex samples in {time.time() - t0:.1f} s")

np.savez("cartesian_signal.npz", signal=signal.numpy(), k=k_adc, TE=TE)   # reused by later steps

# 4) reconstruction ----------------------------------------------------------
img, kspace = recon.cartesian_ifft(signal.numpy(), cfg)
img = np.abs(img)

# 5) compare with ground truth -----------------------------------------------
gt = phantom.ground_truth(cfg, pd, t1, t2, TE)
scale = np.sum(img * gt) / np.sum(img * img)              # the simulator's absolute scale is arbitrary
img_n = img * scale
mask = gt > 0
nrmse = normalized_root_mse(gt, img_n)
nrmse_brain = np.linalg.norm((img_n - gt)[mask]) / np.linalg.norm(gt[mask])
ssim = structural_similarity(gt, img_n, data_range=gt.max())
print(f"[5 compare]    NRMSE {nrmse * 100:.2f} %  (inside head {nrmse_brain * 100:.2f} %),  SSIM {ssim:.3f}")

# figure ----------------------------------------------------------------------
fig, ax = plt.subplots(1, 5, figsize=(19, 4))
ax[0].imshow(pd.T, cmap="gray", origin="lower"); ax[0].set_title(f"Phantom PD ({cfg.sim_N}x{cfg.sim_N})")
ax[1].imshow(np.log1p(np.abs(kspace)).T, cmap="gray", origin="lower", aspect="auto")
ax[1].set_title("Simulated k-space (log |s|)")
ax[2].imshow(gt.T, cmap="gray", origin="lower"); ax[2].set_title("Ground truth (Ernst)")
ax[3].imshow(img_n.T, cmap="gray", origin="lower", vmax=gt.max()); ax[3].set_title("Reconstructed (IFFT)")
im = ax[4].imshow((img_n - gt).T, cmap="bwr", origin="lower", vmin=-0.2 * gt.max(), vmax=0.2 * gt.max())
ax[4].set_title("Difference (±20 % of max)"); plt.colorbar(im, ax=ax[4], fraction=0.046)
for a in ax: a.axis("off")
plt.tight_layout(); plt.savefig("step1_cartesian.png", dpi=100)
print("saved step1_cartesian.png")
