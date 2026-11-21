"""STEP 4: Phase A comparison of Cartesian, radial and spiral on ideal hardware, simulated with MRzero.

For each design, under identical conditions (same phantom, FOV, matrix, TR, flip):
  scan time | simulation time on CPU and GPU | reconstruction time | image quality (NRMSE, SSIM)
  | PSF width (FWHM of a single white-matter spin) | cross-check against our own PyTorch engine.

Run (Colab: Runtime > Change runtime type > GPU for the GPU columns):
    python -m steps.step4_compare                    MRzero PDG on the GPU
    python -m steps.step4_compare --devices cpu cuda benchmark: also on the CPU (slow; fills the CPU-vs-GPU sheet)
    python -m steps.step4_compare --mode iso         MRzero isochromat sim with perfect spoiling (slower)
    python -m steps.step4_compare --no-crosscheck    skip the comparison with our own engine

Outputs:
    step4_comparison.csv   one row per design (the Phase A table)
    step4_cpu_vs_gpu.csv   one row per design and device: simulation timings, speed-up, CPU/GPU agreement
    step4_results.xlsx     the same two tables as two sheets: "comparison" and "cpu_vs_gpu"
    step4_comparison.png   images, error maps, PSF, times

Note on spoiling: MRzero PDG models real RF spoiling, while the ground truth (Ernst formula) and our own
engine assume perfect spoiling. With --mode pdg expect Cartesian NRMSE around 4 % (not 0.15 %): that gap is
the physics of imperfect spoiling, not an error. --mode iso uses perfect spoiling and matches the truth.
"""
import argparse
import csv
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity

from mrisim.config import CFG
from mrisim import phantom, sequences, seq_io, bloch, recon, dcf, mr0_sim
from mrisim.gridding import KBGridder

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["pdg", "iso"], default="pdg")
ap.add_argument("--devices", nargs="+", choices=["cpu", "cuda"], default=mr0_sim.available_devices())
ap.add_argument("--no-crosscheck", action="store_true")
args = ap.parse_args()
devices = [d for d in args.devices if d == "cpu" or d in mr0_sim.available_devices()]
MAIN = "cuda" if "cuda" in devices else "cpu"          # images come from the fastest device
print(f"MRzero mode: {args.mode} | devices: {devices} | images from: {MAIN}")

cfg = CFG
PIX = cfg.fov / cfg.N * 1e3                                   # pixel size [mm]
WM_T1, WM_T2 = 0.85, 0.075                                     # white matter, for the PSF spin


def scaled(img, ref):
    img = np.abs(img)
    return img * np.sum(img * ref) / np.sum(img * img)


def nrmse(img, ref):
    return float(np.linalg.norm(img - ref) / np.linalg.norm(ref))


def psf_profile(k, values, direction, t=np.arange(-4, 4, 0.01)):
    """|sum_j values_j exp(i 2 pi k_j . x)| along a line through the centre (0.01-pixel steps, no gridding)."""
    u = np.asarray(direction, float) / np.linalg.norm(direction)
    x = (t[:, None] * u[None, :]) * cfg.fov / cfg.N
    p = np.abs(np.exp(2j * np.pi * (x @ k.T)) @ values)
    return t, p / p.max()


def fwhm(t, p):
    above = t[p >= 0.5]
    return above.max() - above.min()


designs = {
    "cartesian": dict(build=lambda: sequences.cartesian_gre(cfg, "cartesian.seq"), readouts=cfg.N),
    "radial":    dict(build=lambda: sequences.radial_gre(cfg, 201, "radial.seq"), readouts=201),
    "spiral":    dict(build=lambda: sequences.spiral_gre(cfg, 20, 1.25, "spiral.seq")[0], readouts=20),
}

pd, t1, t2 = phantom.load_slice(cfg)
data = mr0_sim.build_data(cfg, pd, t1, t2)
pt = mr0_sim.point_data(WM_T1, WM_T2)
rows, dev_rows, images, profiles = [], [], {}, {}

for name, d in designs.items():
    seq_file = d["build"]()
    k, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)

    # ---- simulation with MRzero on every device (timed)
    sigs = {}
    for dev in devices:
        sigs[dev], tm = mr0_sim.simulate(seq_file, data, dev, args.mode)
        dev_rows.append(dict(design=name, device=dev, mode=args.mode, samples=len(k),
                             graph_s=round(tm["graph_s"], 2), execute_s=round(tm["execute_s"], 2),
                             total_s=round(tm["total_s"], 2)))
        print(f"[{name}] MRzero {args.mode} on {dev}: graph {tm['graph_s']:.1f} s + simulation {tm['execute_s']:.1f} s")
    signal = sigs[MAIN]
    for r in dev_rows:                                         # CPU/GPU agreement and speed-up
        if r["design"] == name:
            ref = sigs["cpu"] if "cpu" in sigs else sigs[MAIN]
            r["diff_vs_cpu_pct"] = round(nrmse(np.abs(sigs[r["device"]]), np.abs(ref)) * 100, 4)
    cpu_t = next((r["total_s"] for r in dev_rows if r["design"] == name and r["device"] == "cpu"), None)
    for r in dev_rows:
        if r["design"] == name:
            r["speedup_vs_cpu"] = round(cpu_t / r["total_s"], 2) if cpu_t else ""

    # ---- reconstruction (timed)
    t0 = time.time()
    if name == "cartesian":
        img = recon.cartesian_ifft(signal, cfg)[0]
        w = np.ones(len(k))
    else:
        g = KBGridder(k, cfg)
        w = dcf.pipe_menon(g)
        img = g.recon(signal, w)
    t_rec = time.time() - t0

    # ---- image quality
    gt_sq = phantom.ground_truth(cfg, pd, t1, t2, TE, "square")
    gt_dk = phantom.ground_truth(cfg, pd, t1, t2, TE, "disk")
    a = scaled(img, gt_sq)
    images[name] = (a, gt_sq)

    # ---- PSF: one white-matter spin at the centre, simulated by MRzero with this sequence
    s_pt, _ = mr0_sim.simulate(seq_file, pt, MAIN, args.mode)
    t_x, p_x = psf_profile(k, s_pt * w, (1, 0))
    t_d, p_d = psf_profile(k, s_pt * w, (1, 1))
    profiles[name] = (t_x, p_x)

    row = dict(design=name, readouts=d["readouts"], samples=len(k),
               readout_ms=round(np.ptp(t_adc[(t_adc > t_exc[cfg.n_dummy]) & (t_adc < t_exc[cfg.n_dummy + 1])]) * 1e3, 2),
               TE_ms=round(TE * 1e3, 2),
               acq_s=round(d["readouts"] * cfg.TR, 2),
               total_scan_s=round((d["readouts"] + cfg.n_dummy) * cfg.TR, 2),
               sim_s=next(r["total_s"] for r in dev_rows if r["design"] == name and r["device"] == MAIN),
               sim_device=MAIN, recon_s=round(t_rec, 3),
               nrmse_square=round(nrmse(a, gt_sq) * 100, 2),
               ssim_square=round(structural_similarity(gt_sq, a, data_range=gt_sq.max()), 3),
               nrmse_disk="" if name == "cartesian" else round(nrmse(scaled(img, gt_dk), gt_dk) * 100, 2),
               fwhm_x_mm=round(fwhm(t_x, p_x) * PIX, 2), fwhm_diag_mm=round(fwhm(t_d, p_d) * PIX, 2))

    # ---- optional cross-check: our own PyTorch engine on the same spins
    if not args.no_crosscheck:
        pos, PD, T1, T2 = phantom.spin_arrays(cfg, pd, t1, t2)
        t0 = time.time()
        ours = bloch.simulate(pos, PD, T1, T2, k, t_adc, t_exc, flips).numpy()
        row["torch_engine_s"] = round(time.time() - t0, 1)
        row["mrzero_vs_torch_pct"] = round(nrmse(np.abs(signal), np.abs(ours)) * 100, 3)
        print(f"[{name}] our torch engine: {row['torch_engine_s']} s, |signal| difference {row['mrzero_vs_torch_pct']} %")
    rows.append(row)

# ------------------------------------------------------------------ tables
cols = ["design", "readouts", "samples", "readout_ms", "TE_ms", "acq_s", "total_scan_s", "sim_s", "sim_device",
        "recon_s", "nrmse_square", "ssim_square", "nrmse_disk", "fwhm_x_mm", "fwhm_diag_mm"]
if not args.no_crosscheck:
    cols += ["torch_engine_s", "mrzero_vs_torch_pct"]
dev_cols = ["design", "device", "mode", "samples", "graph_s", "execute_s", "total_s", "speedup_vs_cpu", "diff_vs_cpu_pct"]


def write_csv(fname, table, columns):
    with open(fname, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        wr.writeheader(); wr.writerows(table)


write_csv("step4_comparison.csv", rows, cols)
write_csv("step4_cpu_vs_gpu.csv", dev_rows, dev_cols)
try:
    from openpyxl import Workbook
    wb = Workbook()
    for i, (title, table, columns) in enumerate([("comparison", rows, cols), ("cpu_vs_gpu", dev_rows, dev_cols)]):
        ws = wb.active if i == 0 else wb.create_sheet()
        ws.title = title
        ws.append(columns)
        for r in table:
            ws.append([r.get(c, "") for c in columns])
    wb.save("step4_results.xlsx")
except ImportError:
    print("(openpyxl not installed: skipped step4_results.xlsx; the two CSV files have the same tables)")

for title, table, columns in [("comparison", rows, cols), ("cpu_vs_gpu", dev_rows, dev_cols)]:
    print(f"\n== {title}")
    print(" | ".join(f"{c:>13}" for c in columns))
    for r in table:
        print(" | ".join(f"{str(r.get(c, '')):>13}" for c in columns))

# ------------------------------------------------------------------ figure
fig = plt.figure(figsize=(17, 9))
for j, name in enumerate(designs):
    a, gt = images[name]
    ax = fig.add_subplot(2, 5, j + 1); ax.imshow(a.T, cmap="gray", origin="lower", vmax=gt.max())
    ax.set_title(f"{name}\n{rows[j]['acq_s']} s acquisition"); ax.axis("off")
    ax = fig.add_subplot(2, 5, j + 6)
    ax.imshow((a - gt).T, cmap="bwr", origin="lower", vmin=-0.1 * gt.max(), vmax=0.1 * gt.max())
    ax.set_title(f"{name} minus truth (±10 %)\nNRMSE {rows[j]['nrmse_square']} %"); ax.axis("off")
ax = fig.add_subplot(2, 5, 4)
for name, (t, p) in profiles.items():
    ax.plot(t * PIX, p, label=name)
ax.axhline(0.5, color="k", lw=0.6, ls="--"); ax.set_xlim(-4 * PIX, 4 * PIX)
ax.set_xlabel("x (mm)"); ax.set_title("PSF along x (white-matter spin)"); ax.legend()
ax = fig.add_subplot(2, 5, 5)
names = list(designs); xs = np.arange(len(names)); wbar = 0.8 / len(devices)
for i, dev in enumerate(devices):
    ax.bar(xs + (i - (len(devices) - 1) / 2) * wbar,
           [next(r["total_s"] for r in dev_rows if r["design"] == n and r["device"] == dev) for n in names],
           wbar, label=f"simulation on {dev}")
ax.set_xticks(xs); ax.set_xticklabels(names); ax.set_ylabel("s"); ax.legend(); ax.set_title("Simulation time (MRzero)")
ax = fig.add_subplot(2, 5, 9)
ax.bar(names, [r["nrmse_square"] for r in rows], color=["C0", "C1", "C2"])
ax.set_ylabel("NRMSE vs square truth (%)"); ax.set_title("Image error")
ax = fig.add_subplot(2, 5, 10)
ax.bar(xs - 0.2, [r["fwhm_x_mm"] for r in rows], 0.4, label="along x")
ax.bar(xs + 0.2, [r["fwhm_diag_mm"] for r in rows], 0.4, label="diagonal")
ax.set_xticks(xs); ax.set_xticklabels(names); ax.set_ylabel("FWHM (mm)"); ax.legend(); ax.set_title("PSF width")
plt.tight_layout(); plt.savefig("step4_comparison.png", dpi=90)
print("\nsaved step4_comparison.csv, step4_cpu_vs_gpu.csv, step4_results.xlsx, step4_comparison.png")
