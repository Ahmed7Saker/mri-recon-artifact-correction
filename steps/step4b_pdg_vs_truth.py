"""STEP 4b: How much does REAL spoiling (MRzero PDG) change the images, compared with our ground truth?

The ground truth (Ernst formula) assumes perfect spoiling. For each design this script reconstructs
  - the MRzero PDG image (real RF spoiling + spoiler gradients, as the sequence plays them)
  - our own engine's image (perfect spoiling, identical to MRzero --mode iso)
and compares both with the ground truth, overall and per tissue (white matter, grey matter, CSF).

Run:  python -m steps.step4b_pdg_vs_truth      (about 7 minutes on CPU, faster with a GPU)
Saves step4b_pdg_vs_truth.csv and step4b_pdg_vs_truth.png.
"""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity

from mrisim.config import CFG
from mrisim import phantom, sequences, seq_io, bloch, recon, dcf, mr0_sim
from mrisim.gridding import KBGridder

cfg = CFG
DEV = mr0_sim.available_devices()[-1]                      # GPU if present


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
data = mr0_sim.build_data(cfg, pd, t1, t2)

# tissue masks on the reconstruction grid, from the T1 map (BrainWeb: WM ~0.85 s, GM ~1.35 s, CSF ~4 s)
t1_lo = t1[::cfg.sim_N // cfg.N, ::cfg.sim_N // cfg.N]
pd_lo = pd[::cfg.sim_N // cfg.N, ::cfg.sim_N // cfg.N]
tissues = {"WM": (pd_lo > 0) & (t1_lo < 1.0),
           "GM": (pd_lo > 0) & (t1_lo >= 1.2) & (t1_lo < 1.6),
           "CSF": (pd_lo > 0) & (t1_lo > 3.0)}

rows, figs = [], {}
for name, build in designs.items():
    seq_file = build()
    k, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
    sig_pdg, _ = mr0_sim.simulate(seq_file, data, DEV, "pdg")
    sig_ideal = bloch.simulate(pos, PD, T1, T2, k, t_adc, t_exc, flips).numpy()

    if name == "cartesian":
        rec = lambda s: recon.cartesian_ifft(s, cfg)[0]
    else:
        g = KBGridder(k, cfg); w = dcf.pipe_menon(g)
        rec = lambda s, g=g, w=w: g.recon(s, w)

    gt = phantom.ground_truth(cfg, pd, t1, t2, TE, "square")
    gt_disk = phantom.ground_truth(cfg, pd, t1, t2, TE, "disk")
    ref = gt if name == "cartesian" else gt_disk             # fairest truth for each design
    # one common scale (fitted on the perfect-spoiling image) so intensity changes from spoiling stay visible
    raw_ideal, raw_pdg = np.abs(rec(sig_ideal)), np.abs(rec(sig_pdg))
    c = np.sum(raw_ideal * ref) / np.sum(raw_ideal ** 2)
    img_ideal, img_pdg = raw_ideal * c, raw_pdg * c
    figs[name] = (ref, img_ideal, img_pdg)

    row = dict(design=name, truth="square" if name == "cartesian" else "disk",
               nrmse_ideal_pct=round(nrmse(img_ideal, ref) * 100, 2),
               nrmse_pdg_pct=round(nrmse(img_pdg, ref) * 100, 2),
               ssim_ideal=round(structural_similarity(ref, img_ideal, data_range=ref.max()), 3),
               ssim_pdg=round(structural_similarity(ref, img_pdg, data_range=ref.max()), 3),
               signal_change_pdg_vs_ideal_pct=round(nrmse(np.abs(sig_pdg), np.abs(sig_ideal)) * 100, 2))
    for tname, m in tissues.items():                          # mean intensity relative to the truth
        row[f"{tname}_ideal_vs_truth_pct"] = round((img_ideal[m].mean() / ref[m].mean() - 1) * 100, 2)
        row[f"{tname}_pdg_vs_truth_pct"] = round((img_pdg[m].mean() / ref[m].mean() - 1) * 100, 2)
    rows.append(row)
    print(f"[{name}] NRMSE vs truth: perfect spoiling {row['nrmse_ideal_pct']} %, real spoiling (PDG) {row['nrmse_pdg_pct']} %")

cols = list(rows[0].keys())
with open("step4b_pdg_vs_truth.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=cols); wr.writeheader(); wr.writerows(rows)
print("\n" + "\n".join(f"{c:>28}: " + "  ".join(f"{str(r[c]):>10}" for r in rows) for c in cols))

fig, ax = plt.subplots(3, 4, figsize=(15, 11))
for i, (name, (ref, ideal, pdg)) in enumerate(figs.items()):
    vmax, lim = ref.max(), 0.1 * ref.max()
    ax[i, 0].imshow(ref.T, cmap="gray", origin="lower", vmax=vmax); ax[i, 0].set_title(f"{name}: ground truth")
    ax[i, 1].imshow(pdg.T, cmap="gray", origin="lower", vmax=vmax); ax[i, 1].set_title(f"{name}: MRzero PDG (real spoiling)")
    ax[i, 2].imshow((pdg - ref).T, cmap="bwr", origin="lower", vmin=-lim, vmax=lim)
    ax[i, 2].set_title(f"PDG minus truth (±10 %)\nNRMSE {rows[i]['nrmse_pdg_pct']} %")
    ax[i, 3].imshow((pdg - ideal).T, cmap="bwr", origin="lower", vmin=-lim, vmax=lim)
    ax[i, 3].set_title("PDG minus perfect spoiling (±10 %)\n= the effect of real spoiling only")
    for a in ax[i]: a.axis("off")
plt.tight_layout(); plt.savefig("step4b_pdg_vs_truth.png", dpi=85)
print("saved step4b_pdg_vs_truth.csv and step4b_pdg_vs_truth.png")
