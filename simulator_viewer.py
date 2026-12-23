"""Interactive Non-Cartesian MRI Simulator Studio (Replay Existing Results + Live CUDA Simulation).

Usage:
    python simulator_viewer.py                # starts server at http://127.0.0.1:8765
    python simulator_viewer.py --port 8765    # custom port
    python simulator_viewer.py --no-browser   # do not auto-open browser tab

Features:
  - Immediately loads and plays existing results from `outputs/` (if present) or `results/<run>/`.
  - Streams TR-by-TR pulse waveforms, 2D k-space filling, and progressive 128x128 brain reconstructions.
  - Runs live on-demand PyPulseq + GPU MRzero simulations + Pipe-Menon gridding on your local CUDA GPU
    (caching watched configurations under `outputs/viewer_cache/` so replays are instant).
  - Simulates custom hand-drawn 2D k-space trajectories directly on the BrainWeb phantom via CUDA.
  - Can re-run full batch steps (`step1`..`step4` or `run_all`) with live streaming console logs.
"""
import argparse
import base64
import csv
from dataclasses import replace
import gzip
import hashlib
import io
import json
import mimetypes
import os
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
from PIL import Image
import torch

from mrisim.config import CFG, GAMMA_BAR
from mrisim import b0, mrzero, designs as D, gradient_system as gs, metrics as M, motion as mo, phantom as P
from mrisim.device import get_device
from mrisim.gridding import KBGridder

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
# Prefer the MRzero A100 run once it has been added; until then show the archived run of the previous simulator.
_MRZERO_DIR = os.path.join(ROOT_DIR, "results", "mrzero_a100")
DEFAULT_RESULTS_DIR = (_MRZERO_DIR if os.path.isfile(os.path.join(_MRZERO_DIR, "summary", "summary.csv"))
                       else os.path.join(ROOT_DIR, "results", "previous_engine_a100"))
RESULTS_LABEL = os.path.basename(DEFAULT_RESULTS_DIR)
OUTPUTS_DIR = os.path.join(ROOT_DIR, "outputs")
CACHE_DIR = os.path.join(OUTPUTS_DIR, "viewer_cache")
VIEWER_HTML_PATH = os.path.join(ROOT_DIR, "viewer", "index.html")

STEPS_META = [
    {
        "id": "step1_reconstruction",
        "num": 1,
        "title": "Step 1: Reconstructions & DCF",
        "module": "steps.step1_reconstruction",
        "csv": "step1_results.csv",
        "images": ["step1_images.png"],
        "log": "step1_reconstruction.log",
    },
    {
        "id": "step2_b0",
        "num": 2,
        "title": "Step 2: B0 Off-Resonance",
        "module": "steps.step2_b0",
        "csv": "step2_results.csv",
        "images": ["step2_images.png", "step2_field_maps.png"],
        "log": "step2_b0.log",
    },
    {
        "id": "step3_gradients",
        "num": 3,
        "title": "Step 3: Gradient Delay & Eddy Currents",
        "module": "steps.step3_gradients",
        "csv": "step3_results.csv",
        "extra_csv": "step3_estimates.csv",
        "images": ["step3_images.png"],
        "log": "step3_gradients.log",
    },
    {
        "id": "step4_motion",
        "num": 4,
        "title": "Step 4: Rigid Head Motion",
        "module": "steps.step4_motion",
        "csv": "step4_results.csv",
        "images": ["step4_images.png", "step4_motion.png"],
        "log": "step4_motion.log",
    },
]

# -------------------- GLOBAL ENGINE CACHE & LOCK --------------------
SIM_LOCK = threading.Lock()
ENGINE = {
    "phantom": None,
    "designs": {},
    "waveforms": {},
    "gridders": {},
    "cal_systems": {},
    "phantom_payload": None,
}

JOB_LOCK = threading.Lock()
CURRENT_JOB = {
    "running": False,
    "target": None,
    "quick": False,
    "started_at": None,
    "finished_at": None,
    "returncode": None,
    "lines": [],
    "proc": None,
}


def array_to_png_b64(arr2d, vmin=None, vmax=None, cmap_name="gray"):
    """Convert 2D array (x=axis0, y=axis1) to base64 PNG matching matplotlib imshow(arr.T, origin='lower')."""
    disp = np.asarray(arr2d, dtype=np.float64).T[::-1, :]
    if vmin is None:
        vmin = float(np.min(disp))
    if vmax is None:
        vmax = float(np.max(disp))
    denom = max(1e-12, vmax - vmin)
    norm = np.clip((disp - vmin) / denom, 0.0, 1.0)
    if cmap_name == "gray":
        u8 = np.round(norm * 255.0).astype(np.uint8)
        im = Image.fromarray(u8, mode="L")
    else:
        rgba = matplotlib.colormaps[cmap_name](norm)
        u8 = np.round(rgba[:, :, :3] * 255.0).astype(np.uint8)
        im = Image.fromarray(u8, mode="RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def get_device_Summary():
    cuda_ok = torch.cuda.is_available()
    name = torch.cuda.get_device_name(0) if cuda_ok else "CPU (MRISIM_ALLOW_CPU=1 required)"
    vram_gb = None
    if cuda_ok:
        _, total = torch.cuda.mem_get_info()
        vram_gb = round(total / (1024 ** 3), 2)
    return {
        "cuda_available": cuda_ok,
        "device": "cuda" if cuda_ok else "cpu",
        "device_name": name,
        "vram_gb": vram_gb,
    }


def _ensure_phantom():
    if ENGINE["phantom"] is None:
        ENGINE["phantom"] = D.Phantom(CFG)
    return ENGINE["phantom"]


def _ensure_design(name, tag="", te_extra=0.0, navigator=False):
    key = (name, tag, float(te_extra), bool(navigator))
    if key not in ENGINE["designs"]:
        seq_dir = os.path.join(OUTPUTS_DIR, "seq")
        # Reuse existing .seq file in results/<run>/seq if already present to save startup time
        seq_fname = f"{name}{tag}.seq"
        existing_seq = os.path.join(DEFAULT_RESULTS_DIR, "seq", seq_fname)
        if os.path.isfile(existing_seq) and not os.path.isfile(os.path.join(seq_dir, seq_fname)):
            os.makedirs(seq_dir, exist_ok=True)
            with open(existing_seq, "rb") as src, open(os.path.join(seq_dir, seq_fname), "wb") as dst:
                dst.write(src.read())
        ENGINE["designs"][key] = D.build(name, CFG, out_dir=seq_dir, tag=tag, te_extra=te_extra, navigator=navigator)
    return ENGINE["designs"][key]


def _ensure_gridder(design_name, dcf_name="pipe-menon"):
    key = (design_name, dcf_name)
    if key not in ENGINE["gridders"]:
        d = _ensure_design(design_name)
        if design_name == "cartesian" and dcf_name == "fft":
            ENGINE["gridders"][key] = D.CartesianFFT(d, CFG)
        else:
            w_kind = "pipe-menon" if dcf_name == "fft" else dcf_name
            ENGINE["gridders"][key] = D.Gridded(
                d.k_img, CFG, weights=w_kind, n_spokes=CFG.n_spokes, n_interleaves=CFG.n_interleaves
            )
    return ENGINE["gridders"][key]


# -------------------- EXISTING RESULTS LOADER --------------------
def resolve_step_folder(step_id):
    """Prefer outputs/<step_id> if its CSV exists; otherwise fall back to results/<run>/<step_id>."""
    meta = next((m for m in STEPS_META if m["id"] == step_id), None)
    csv_name = meta["csv"] if meta else ""
    out_cand = os.path.join(OUTPUTS_DIR, step_id)
    if csv_name and os.path.isfile(os.path.join(out_cand, csv_name)):
        return "outputs", out_cand
    ref_cand = os.path.join(DEFAULT_RESULTS_DIR, step_id)
    if os.path.isdir(ref_cand):
        return RESULTS_LABEL, ref_cand
    return None, None


def read_csv_rows(path):
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    parsed = []
    for r in rows:
        item = {}
        for k, v in r.items():
            if v == "" or v is None:
                item[k] = None
                continue
            try:
                fv = float(v)
                item[k] = int(fv) if fv.is_integer() and "." not in v else fv
            except ValueError:
                item[k] = v
        parsed.append(item)
    return parsed


def load_all_results_payload():
    steps_data = {}
    for m in STEPS_META:
        sid = m["id"]
        source, folder = resolve_step_folder(sid)
        if not folder:
            steps_data[sid] = {"available": False, "meta": m}
            continue
        rows = read_csv_rows(os.path.join(folder, m["csv"]))
        extra_rows = read_csv_rows(os.path.join(folder, m["extra_csv"])) if m.get("extra_csv") else []
        imgs = []
        for im_name in m["images"]:
            if os.path.isfile(os.path.join(folder, im_name)):
                imgs.append({"name": im_name, "url": f"/files/{source}/{sid}/{im_name}"})
        log_root = OUTPUTS_DIR if source == "outputs" else DEFAULT_RESULTS_DIR
        log_path = os.path.join(log_root, "logs", m["log"])
        log_text = open(log_path, "r", encoding="utf-8", errors="replace").read() if os.path.isfile(log_path) else ""
        steps_data[sid] = {
            "available": True,
            "source": source,
            "meta": m,
            "rows": rows,
            "extra_rows": extra_rows,
            "images": imgs,
            "log": log_text,
        }

    # Summary
    sum_source = "outputs" if os.path.isfile(os.path.join(OUTPUTS_DIR, "summary", "summary.csv")) else RESULTS_LABEL
    sum_dir = os.path.join(OUTPUTS_DIR if sum_source == "outputs" else DEFAULT_RESULTS_DIR, "summary")
    sum_md_path = os.path.join(sum_dir, "summary.md")
    return {
        "steps": steps_data,
        "summary": {
            "source": sum_source,
            "rows": read_csv_rows(os.path.join(sum_dir, "summary.csv")),
            "markdown": open(sum_md_path, "r", encoding="utf-8").read() if os.path.isfile(sum_md_path) else "",
        },
    }


def list_available_seqs():
    found = {}
    for src_label, base in [(RESULTS_LABEL, DEFAULT_RESULTS_DIR), ("outputs", OUTPUTS_DIR)]:
        sdir = os.path.join(base, "seq")
        if os.path.isdir(sdir):
            for fn in sorted(os.listdir(sdir)):
                if fn.endswith(".seq"):
                    found[fn] = {"name": fn, "source": src_label, "path": os.path.join(sdir, fn)}
    return found


# -------------------- PHANTOM & DUMMY STEADY-STATE PAYLOAD --------------------
def get_phantom_payload():
    if ENGINE["phantom_payload"] is not None:
        return ENGINE["phantom_payload"]
    with SIM_LOCK:
        if ENGINE["phantom_payload"] is not None:
            return ENGINE["phantom_payload"]
        ph = _ensure_phantom()
        s = CFG.sim_N // CFG.N
        pd_128 = ph.pd[::s, ::s]
        t1_128 = ph.t1[::s, ::s]
        t2_128 = ph.t2[::s, ::s]
        # One unencoded sample per voxel: light enough for the CPU, so this tab also works without a GPU.
        device = "cuda" if torch.cuda.is_available() else "cpu"
        fine = ph.contrast(1.28e-3, device=device)
        mrzero_sq = P.ground_truth(CFG, fine, "square")
        mrzero_dk = P.ground_truth(CFG, fine, "disk")
        b0_200 = b0.on_recon_grid(CFG, b0.true_field_map(CFG, ph.pd, 200.0)) * (pd_128 > 0)

        # Steady-state Mz approach across the dummy TRs + 128 imaging TRs
        tissues = [
            {"name": "White Matter (T1=0.83s)", "t1": 0.83, "pd": 0.77},
            {"name": "Gray Matter (T1=1.33s)", "t1": 1.33, "pd": 0.86},
            {"name": "CSF (T1=3.50s)", "t1": 3.50, "pd": 1.00},
        ]
        # Sample immediately after RF for each tissue, so T2 has no effect.
        trace = mrzero.voxel_magnitudes(
            CFG, [t["pd"] for t in tissues], [t["t1"] for t in tissues], np.ones(len(tissues)),
            0.0, trace=True, device=device,
        )
        curves = [{"name": t["name"], "mxy": values.tolist()} for t, values in zip(tissues, trace.T)]

        ENGINE["phantom_payload"] = {
            "sim_grid": f"{CFG.sim_N}x{CFG.sim_N}",
            "recon_grid": f"{CFG.N}x{CFG.N}",
            "n_spins": int(ph.pos.shape[0]),
            "fov_mm": round(CFG.fov * 1e3, 1),
            "TR_ms": round(CFG.TR * 1e3, 2),
            "flip_deg": CFG.flip_deg,
            "n_dummy": CFG.n_dummy,
            "maps": {
                "pd": array_to_png_b64(pd_128, 0, float(pd_128.max())),
                "t1": array_to_png_b64(np.clip(t1_128, 0, 4.0), 0, 3.8, "viridis"),
                "t2": array_to_png_b64(np.clip(t2_128, 0, 0.4), 0, 0.35, "magma"),
                "mrzero_square": array_to_png_b64(mrzero_sq, 0, float(mrzero_sq.max())),
                "mrzero_disk": array_to_png_b64(mrzero_dk, 0, float(mrzero_dk.max())),
                "b0_200": array_to_png_b64(b0_200, -200.0, 200.0, "bwr"),
            },
            "steady_state": {
                "n_dummy": CFG.n_dummy,
                "n_imaging": CFG.N,
                "curves": curves,
            },
        }
        return ENGINE["phantom_payload"]


# -------------------- LIVE / CACHED PROGRESSIVE SCANNER ("WATCH ALL WE DO") --------------------
def _progressive_frames(design, sig_img, rec_obj, smooth, truth_own, n_frames=18):
    """Build shot-by-shot progressive reconstruction frames showing the brain image forming as k-space fills."""
    n_shots = len(design.shots)
    win = D.window(rec_obj.k, CFG, smooth)
    sig_w = np.asarray(sig_img) * win

    # Map each shot to local indices inside sig_img
    local_shots = [np.searchsorted(design.img, idx) for idx in design.shots]

    # Pick shot milestones (always including shot 1, center crossing, and final shot)
    if n_shots <= n_frames:
        milestones = list(range(1, n_shots + 1))
    else:
        pts = np.unique(np.round(np.linspace(1, n_shots, n_frames)).astype(int)).tolist()
        mid = n_shots // 2 + 1
        if mid not in pts:
            pts.append(mid)
            pts.sort()
        milestones = pts

    vmax = float(truth_own.max())
    frames = []
    partial = np.zeros_like(sig_w)
    cur_shot = 0
    for target_shot in milestones:
        while cur_shot < target_shot:
            partial[local_shots[cur_shot]] = sig_w[local_shots[cur_shot]]
            cur_shot += 1
        if isinstance(rec_obj, D.CartesianFFT):
            from mrisim import recon
            img_p = recon.cartesian_ifft(partial, CFG)[0]
        else:
            img_p = rec_obj.g.recon(partial, rec_obj.w)
        sc = M.scaled(img_p, truth_own) if np.linalg.norm(img_p) > 1e-12 else np.abs(img_p)
        err_pct = round(M.nrmse(sc, truth_own) * 100.0, 2)
        frames.append({
            "shots_done": int(target_shot),
            "total_shots": int(n_shots),
            "nrmse_own_pct": err_pct,
            "img": array_to_png_b64(sc, 0.0, vmax),
        })
    return frames


def _compact_shot_trajectories(design, k_planned_img, k_actual_img):
    """Downsample per-shot k-space paths (in dk units) for smooth 60fps HTML5 canvas animation."""
    dk = CFG.dk
    local_shots = [np.searchsorted(design.img, idx) for idx in design.shots]
    planned_out, actual_out = [], []
    for loc in local_shots:
        stride = max(1, len(loc) // 64)
        pick = loc[::stride]
        if pick[-1] != loc[-1]:
            pick = np.append(pick, loc[-1])
        kp = np.round(k_planned_img[pick] / dk, 2).tolist()
        ka = np.round(k_actual_img[pick] / dk, 2).tolist()
        planned_out.append(kp)
        actual_out.append(ka)
    return planned_out, actual_out


def run_watch_scan(params):
    """Run or load cached end-to-end scan + progressive k-space movie + imperfection & correction."""
    design_name = params.get("design", "spiral")
    if design_name not in D.NAMES:
        raise ValueError(f"Unknown design: {design_name}")
    imperfection = params.get("imperfection", "none")  # none | b0 | gradients | motion
    if imperfection not in ("none", "b0", "gradients", "motion"):
        raise ValueError("Unknown imperfection")
    noise_mode = params.get("noise", "clean")          # clean | noisy
    smooth = params.get("smoothing", "none")           # none | mild | hamming
    dcf_name = params.get("dcf", "fft" if design_name == "cartesian" else "pipe-menon")
    if design_name == "cartesian":
        dcf_name = "fft"
    elif dcf_name == "fft":
        dcf_name = "pipe-menon"

    peak_hz = float(params.get("peak_hz", 200.0)) if imperfection == "b0" else 0.0
    grad_level = params.get("grad_level", "strong") if imperfection == "gradients" else "none"
    motion_amp = float(params.get("motion_amp", 4.0)) if imperfection == "motion" else 0.0
    force_resim = bool(params.get("force_resim", False))

    cache_Spec = {
        "v": 5,
        "engine": "MRzeroCore",
        "n_dummy": CFG.n_dummy,
        "design": design_name,
        "imp": imperfection,
        "noise": noise_mode,
        "smooth": smooth,
        "dcf": dcf_name,
        "peak_hz": peak_hz,
        "grad_level": grad_level,
        "motion_amp": motion_amp,
    }
    cache_key = hashlib.md5(json.dumps(cache_Spec, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(CACHE_DIR, f"scan_{design_name}_{imperfection}_{cache_key}.json")

    if not force_resim:
        demo = os.path.join(ROOT_DIR, "viewer", "demos", cache_key + ".json.gz")
        for path, opener in ((cache_file, open), (demo, gzip.open)):
            if os.path.isfile(path):
                with opener(path, "rt", encoding="utf-8") as f:
                    cached = json.load(f)
                cached["from_cache"] = True
                return cached

    t_start = time.time()
    log_steps = ["Simulator: MRzeroCore (spoiled GRE, FID graph)"]

    with SIM_LOCK:
        dev = get_device()
        ph = _ensure_phantom()
        use_nav = imperfection == "motion"
        d = _ensure_design(design_name, tag="_nav" if use_nav else "", navigator=use_nav)
        truths = ph.truths(d)
        own = truths["own"]
        vmax = float(own.max())
        log_steps.append(f"1. Loaded {os.path.basename(d.seq_file)} ({len(d.shots)} shots, TE={d.TE*1e3:.2f} ms, dwell={d.dwell*1e6:.1f} us)")

        rec_planned = _ensure_gridder(design_name, dcf_name) if not use_nav else (
            D.CartesianFFT(d, CFG) if design_name == "cartesian" else D.Gridded(d.k_img, CFG, weights=dcf_name, n_spokes=CFG.n_spokes, n_interleaves=CFG.n_interleaves)
        )

        k_actual_img = d.k_img.copy()
        extra_info = {}
        extra_panels = []

        # ---- Branch by Imperfection Physics ----
        t_sim = time.time()
        if imperfection == "none":
            clean_all = ph.simulate(d)
            sig_all = clean_all if noise_mode == "clean" else D.add_noise(
                clean_all, ph.noise_sigma(d), D.seed_for(CFG, "step1", design_name)
            )
            sig_img = sig_all[d.img]
            log_steps.append(f"2. Simulated {ph.pos.shape[0]:,} BrainWeb spins on {dev.upper()} in {time.time()-t_sim:.2f} s")

            img_uncorr = rec_planned(sig_img, smooth)
            sc_uncorr = M.scaled(img_uncorr, own)
            scores_uncorr = M.score(img_uncorr, truths)
            frames = _progressive_frames(d, sig_img, rec_planned, smooth, own)

            comparisons = [
                {"id": "truth", "label": f"Ground Truth ({'square' if design_name=='cartesian' else 'disk'})", "img": array_to_png_b64(own, 0, vmax), "metrics": None},
                {"id": "recon", "label": f"Reconstructed ({dcf_name}, {noise_mode})", "img": array_to_png_b64(sc_uncorr, 0, vmax), "metrics": scores_uncorr},
                {"id": "diff", "label": "Error Map: Recon - Truth (±10%)", "img": array_to_png_b64(sc_uncorr - own, -0.1 * vmax, 0.1 * vmax, "bwr"), "metrics": None},
            ]

        elif imperfection == "b0":
            fine_b0 = b0.true_field_map(CFG, ph.pd, peak_hz)
            df_spin = fine_b0[ph.keep] if peak_hz else None
            true_map = b0.on_recon_grid(CFG, fine_b0)
            clean_img = ph.simulate(d, df=df_spin)[d.img]
            log_steps.append(f"2. Simulated MRzero + B0 off-resonance (peak {peak_hz:.0f} Hz) on {dev.upper()} in {time.time()-t_sim:.2f} s")

            # Dual-echo Cartesian field map scan
            fm1 = _ensure_design("cartesian")
            fm2 = _ensure_design("cartesian", tag="_fieldmap_echo2", te_extra=2.0e-3)
            fft_fm = _ensure_gridder("cartesian", "fft")
            e1 = ph.simulate(fm1, df=df_spin)[fm1.img]
            e2 = ph.simulate(fm2, df=df_spin)[fm2.img]
            if noise_mode == "noisy":
                sig_fm = ph.noise_sigma(fm1)
                e1 = D.add_noise(e1, sig_fm, D.seed_for(CFG, "step2-fm1", int(peak_hz)))
                e2 = D.add_noise(e2, sig_fm, D.seed_for(CFG, "step2-fm2", int(peak_hz)))
            meas_map, mask = b0.measure_field_map(fft_fm(e1), fft_fm(e2), 2.0e-3)
            map_err = float(np.sqrt(np.mean((meas_map - true_map)[mask] ** 2)))
            log_steps.append(f"3. Dual-echo field-map scan (dTE=2 ms) measured B0 with {map_err:.2f} Hz RMS error")

            sig_img = clean_img if noise_mode == "clean" else D.add_noise(
                clean_img, ph.noise_sigma(d), D.seed_for(CFG, "step2", design_name, int(peak_hz))
            )
            ts = d.t_since[d.img]
            rec_fn = lambda x: rec_planned(x, smooth)
            img_uncorr = rec_fn(sig_img)
            img_corr = b0.frequency_segmented(rec_fn, sig_img, ts, meas_map)
            img_ideal = b0.frequency_segmented(rec_fn, sig_img, ts, true_map)
            log_steps.append("4. Multi-frequency interpolation (10 Hz steps) reconstructed corrected image")

            sc_u, sc_c, sc_i = M.scaled(img_uncorr, own), M.scaled(img_corr, own), M.scaled(img_ideal, own)
            frames = _progressive_frames(d, sig_img, rec_planned, smooth, own)
            fmax = max(float(np.abs(true_map[mask]).max()), 1.0)
            extra_info["field_map_rms_hz"] = round(map_err, 2)
            comparisons = [
                {"id": "truth", "label": "Ground Truth (Own)", "img": array_to_png_b64(own, 0, vmax), "metrics": None},
                {"id": "uncorrected", "label": f"Uncorrected ({peak_hz:.0f} Hz B0)", "img": array_to_png_b64(sc_u, 0, vmax), "metrics": M.score(img_uncorr, truths)},
                {"id": "corrected", "label": "Corrected (Measured Field Map)", "img": array_to_png_b64(sc_c, 0, vmax), "metrics": M.score(img_corr, truths)},
                {"id": "ideal", "label": "Ideal (True Field Map)", "img": array_to_png_b64(sc_i, 0, vmax), "metrics": M.score(img_ideal, truths)},
                {"id": "b0_map", "label": f"Measured B0 Map (RMS err {map_err:.1f} Hz)", "img": array_to_png_b64(meas_map * mask, -fmax, fmax, "bwr"), "metrics": None},
                {"id": "diff", "label": "Corrected - Truth (±20%)", "img": array_to_png_b64(sc_c - own, -0.2 * vmax, 0.2 * vmax, "bwr"), "metrics": None},
            ]

        elif imperfection == "gradients":
            if grad_level not in gs.LEVELS:
                grad_level = "strong"
            true_sys = gs.LEVELS[grad_level]
            if grad_level not in ENGINE["cal_systems"]:
                ENGINE["cal_systems"][grad_level] = gs.calibrate(true_sys, seed=D.seed_for(CFG, "step3-calibration", grad_level))
            cal_sys = ENGINE["cal_systems"][grad_level]
            if design_name not in ENGINE["waveforms"]:
                ENGINE["waveforms"][design_name] = gs.Waveforms(d)
            wf = ENGINE["waveforms"][design_name]

            k_true = wf.k_played(true_sys.apply(wf.t, wf.G))
            k_cal = wf.k_played(cal_sys.apply(wf.t, wf.G))
            k_actual_img = k_true[d.img]
            clean_img = ph.simulate(d, k=k_true)[d.img]
            log_steps.append(f"2. Applied '{grad_level}' gradient delay + eddy ({true_sys.describe()}) & simulated on {dev.upper()} in {time.time()-t_sim:.2f} s")

            sig_img = clean_img if noise_mode == "clean" else D.add_noise(
                clean_img, ph.noise_sigma(d), D.seed_for(CFG, "step3", design_name, grad_level)
            )
            grid_cal = D.Gridded(k_cal[d.img], CFG)
            grid_ideal = D.Gridded(k_true[d.img], CFG)
            img_uncorr = rec_planned(sig_img, smooth)
            img_cal = grid_cal(sig_img, smooth)
            img_ideal = grid_ideal(sig_img, smooth)
            log_steps.append(f"3. Reconstructed with Scanner Calibration Model ({cal_sys.describe()})")

            sc_u, sc_c, sc_i = M.scaled(img_uncorr, own), M.scaled(img_cal, own), M.scaled(img_ideal, own)
            # Progressive frames show the CALIBRATED reconstruction vs corrupted trajectory!
            frames = _progressive_frames(d, sig_img, grid_cal, smooth, own)
            traj_rms_dk = round(float(np.sqrt(np.mean(np.sum((d.k_img - k_actual_img) ** 2, axis=1)))) / CFG.dk, 3)
            extra_info["true_system"] = true_sys.describe()
            extra_info["cal_system"] = cal_sys.describe()
            extra_info["traj_err_rms_dk"] = traj_rms_dk
            comparisons = [
                {"id": "truth", "label": "Ground Truth (Own)", "img": array_to_png_b64(own, 0, vmax), "metrics": None},
                {"id": "uncorrected", "label": f"Uncorrected (err {traj_rms_dk} dk)", "img": array_to_png_b64(sc_u, 0, vmax), "metrics": M.score(img_uncorr, truths)},
                {"id": "calibrated", "label": "Calibrated Correction (A)", "img": array_to_png_b64(sc_c, 0, vmax), "metrics": M.score(img_cal, truths)},
                {"id": "ideal", "label": "Ideal (True Trajectory)", "img": array_to_png_b64(sc_i, 0, vmax), "metrics": M.score(img_ideal, truths)},
                {"id": "diff_u", "label": "Uncorrected - Truth (±20%)", "img": array_to_png_b64(sc_u - own, -0.2 * vmax, 0.2 * vmax, "bwr"), "metrics": None},
                {"id": "diff_c", "label": "Calibrated - Truth (±20%)", "img": array_to_png_b64(sc_c - own, -0.2 * vmax, 0.2 * vmax, "bwr"), "metrics": None},
            ]

        elif imperfection == "motion":
            n_shots = len(d.shots)
            th_true, d_true = mo.path(n_shots, motion_amp)
            clean_all = mo.simulate(ph, d, th_true, d_true)
            log_steps.append(f"2. Simulated rigid head motion ({motion_amp:g} mm / {motion_amp:g} deg jump @ 55%) on {dev.upper()} in {time.time()-t_sim:.2f} s")

            sig_all = clean_all if noise_mode == "clean" else D.add_noise(
                clean_all, ph.noise_sigma(d), D.seed_for(CFG, "step4", design_name, int(motion_amp))
            )
            sig_img = sig_all[d.img]
            th_nav, d_nav = mo.navigator_estimate(d, sig_all)
            k_actual_img = mo.rotate_k(d.k_img, mo.per_sample(d, th_true)[d.img])

            kc_nav, sc_sig_nav = mo.correct(d.k_img, sig_img, mo.per_sample(d, th_nav)[d.img], mo.per_sample(d, d_nav)[d.img])
            kc_id, sc_sig_id = mo.correct(d.k_img, sig_img, mo.per_sample(d, th_true)[d.img], mo.per_sample(d, d_true)[d.img])
            grid_nav = D.Gridded(kc_nav, CFG)
            grid_id = D.Gridded(kc_id, CFG)

            img_uncorr = rec_planned(sig_img, smooth)
            img_nav = grid_nav(sc_sig_nav, smooth)
            img_id = grid_id(sc_sig_id, smooth)
            rot_rms = float(np.rad2deg(np.sqrt(np.mean((th_nav - th_true) ** 2))))
            sh_rms = float(1e3 * np.sqrt(np.mean(np.sum((d_nav - d_true) ** 2, axis=1))))
            log_steps.append(f"3. Orbital navigator estimated pose (rot RMS {rot_rms:.3f} deg, shift RMS {sh_rms:.3f} mm)")

            sc_u, sc_n, sc_i = M.scaled(img_uncorr, own), M.scaled(img_nav, own), M.scaled(img_id, own)
            frames = _progressive_frames(d, sc_sig_nav, grid_nav, smooth, own)
            extra_info["motion_curve"] = {
                "rot_true_deg": np.round(np.rad2deg(th_true), 3).tolist(),
                "rot_nav_deg": np.round(np.rad2deg(th_nav), 3).tolist(),
                "dx_true_mm": np.round(d_true[:, 0] * 1e3, 3).tolist(),
                "dx_nav_mm": np.round(d_nav[:, 0] * 1e3, 3).tolist(),
                "dy_true_mm": np.round(d_true[:, 1] * 1e3, 3).tolist(),
                "dy_nav_mm": np.round(d_nav[:, 1] * 1e3, 3).tolist(),
            }
            comparisons = [
                {"id": "truth", "label": "Ground Truth (Own)", "img": array_to_png_b64(own, 0, vmax), "metrics": None},
                {"id": "uncorrected", "label": f"Uncorrected ({motion_amp:g} mm/deg)", "img": array_to_png_b64(sc_u, 0, vmax), "metrics": M.score(img_uncorr, truths)},
                {"id": "navigator", "label": "Orbital Navigator Corrected", "img": array_to_png_b64(sc_n, 0, vmax), "metrics": M.score(img_nav, truths)},
                {"id": "ideal", "label": "Ideal (True Motion)", "img": array_to_png_b64(sc_i, 0, vmax), "metrics": M.score(img_id, truths)},
                {"id": "diff_u", "label": "Uncorrected - Truth (±20%)", "img": array_to_png_b64(sc_u - own, -0.2 * vmax, 0.2 * vmax, "bwr"), "metrics": None},
                {"id": "diff_n", "label": "Navigator - Truth (±20%)", "img": array_to_png_b64(sc_n - own, -0.2 * vmax, 0.2 * vmax, "bwr"), "metrics": None},
            ]
        else:
            raise ValueError(f"Unknown imperfection: {imperfection}")

        planned_shots, actual_shots = _compact_shot_trajectories(d, d.k_img, k_actual_img)
        elapsed = round(time.time() - t_start, 2)
        log_steps.append(f"Done in {elapsed:.2f} s ({len(frames)} progressive TR reconstruction frames generated).")

        result = {
            "from_cache": False,
            "engine": "MRzeroCore",
            "elapsed_s": elapsed,
            "device": dev,
            "seq_file": os.path.basename(d.seq_file),
            "design": design_name,
            "imperfection": imperfection,
            "noise": noise_mode,
            "smoothing": smooth,
            "dcf": dcf_name,
            "n_shots": len(d.shots),
            "n_samples": int(len(d.img)),
            "TE_ms": round(d.TE * 1e3, 3),
            "dwell_us": round(d.dwell * 1e6, 2),
            "scan_s": round(len(d.shots) * CFG.TR, 2),
            "planned_shots": planned_shots,
            "actual_shots": actual_shots,
            "frames": frames,
            "comparisons": comparisons,
            "extra_info": extra_info,
            "pipeline_log": log_steps,
        }

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(result, f)
    return result


# -------------------- SIMULATE HAND-DRAWN CUSTOM TRAJECTORY ON CUDA --------------------
def run_custom_sketch_sim(params):
    """Run GPU MRzero simulation + Pipe-Menon gridding on a user-drawn 2D k-space trajectory!"""
    kx_dk = np.asarray(params.get("kx", []), dtype=np.float64)
    ky_dk = np.asarray(params.get("ky", []), dtype=np.float64)
    if len(kx_dk) < 10 or len(kx_dk) != len(ky_dk):
        raise ValueError("Custom trajectory must contain at least 10 (kx, ky) points.")
    n_interleaves = max(1, min(128, int(params.get("n_interleaves", 16))))
    flip_deg = max(1.0, min(90.0, float(params.get("flip_deg", 15.0))))
    dur_ms = max(0.5, min(15.0, float(params.get("dur_ms", 3.6))))
    noise_mode = params.get("noise", "clean")

    t0 = time.time()
    with SIM_LOCK:
        dev = get_device()
        ph = _ensure_phantom()
        dk = CFG.dk
        base_k = np.stack([kx_dk * dk, ky_dk * dk], axis=1)
        n_pts = len(base_k)
        dwell = (dur_ms * 1e-3) / n_pts

        # Build dummy + rotated multi-interleave excitations
        n_dummy = CFG.n_dummy
        n_pulses = n_dummy + n_interleaves
        # For long sketches, leave room for the readout after the RF pulse.
        sketch = replace(CFG, TR=max(CFG.TR, 0.3e-3 + dur_ms * 1e-3), flip_deg=flip_deg)
        t_exc = np.arange(n_pulses, dtype=np.float64) * sketch.TR
        flips = np.full(n_pulses, np.deg2rad(flip_deg), dtype=np.float64)

        all_k = []
        all_t = []
        shots_pts = []
        t_rel = 0.3e-3 + (np.arange(n_pts) + 0.5) * dwell
        for i in range(n_interleaves):
            ang = 2.0 * np.pi * i / n_interleaves if n_interleaves > 1 else 0.0
            c, s = np.cos(ang), np.sin(ang)
            rot_k = np.stack([c * base_k[:, 0] - s * base_k[:, 1], s * base_k[:, 0] + c * base_k[:, 1]], axis=1)
            all_k.append(rot_k)
            all_t.append(t_exc[n_dummy + i] + t_rel)
            stride = max(1, n_pts // 64)
            shots_pts.append(np.round(rot_k[::stride] / dk, 2).tolist())

        k_adc = np.vstack(all_k)
        t_adc = np.concatenate(all_t)

        # TE = sample closest to k=0 in first interleave
        i0 = int(np.argmin(np.linalg.norm(base_k, axis=1)))
        te_s = float(t_rel[i0])

        sig = mrzero.simulate(ph.pos, ph.PD, ph.T1, ph.T2, k_adc, t_adc, t_exc, flips).numpy()
        if noise_mode == "noisy":
            d_ref = _ensure_design("cartesian")
            sigma_cart = ph.noise_sigma(d_ref)
            sigma = float(sigma_cart * np.sqrt(d_ref.dwell / dwell))
            sig = D.add_noise(sig, sigma, D.seed_for(CFG, "custom-sketch", n_interleaves))

        gridder = KBGridder(k_adc, CFG)
        w = gridder.pipe_menon()
        img = gridder.recon(sig, w)

        fine = np.zeros_like(ph.pd)
        fine[ph.keep] = mrzero.voxel_magnitudes(sketch, ph.PD, ph.T1, ph.T2, te_s)[0]
        truth_disk = P.ground_truth(sketch, fine, "disk")
        truth_sq = P.ground_truth(sketch, fine, "square")
        truths = {"own": truth_disk, "common": truth_sq}
        sc = M.scaled(img, truth_disk)
        vmax = float(truth_disk.max())
        scores = M.score(img, truths)

        return {
            "elapsed_s": round(time.time() - t0, 2),
            "device": dev,
            "n_interleaves": n_interleaves,
            "n_samples": int(len(k_adc)),
            "TE_ms": round(te_s * 1e3, 2),
            "shots": shots_pts,
            "metrics": scores,
            "truth_img": array_to_png_b64(truth_disk, 0, vmax),
            "recon_img": array_to_png_b64(sc, 0, vmax),
            "diff_img": array_to_png_b64(sc - truth_disk, -0.2 * vmax, 0.2 * vmax, "bwr"),
        }


# -------------------- BACKGROUND BATCH STEP RUNNER --------------------
def start_step_job(target, quick=False):
    with JOB_LOCK:
        if CURRENT_JOB["running"]:
            raise RuntimeError(f"Job '{CURRENT_JOB['target']}' is already running.")
        if target == "all":
            cmd = [sys.executable, "-u", "-W", "ignore", "run_all.py"]
        else:
            meta = next((m for m in STEPS_META if m["id"] == target), None)
            if not meta:
                raise ValueError(f"Unknown step target: {target}")
            cmd = [sys.executable, "-u", "-W", "ignore", "-m", meta["module"]]
        if quick:
            cmd.append("--quick")

        env = os.environ.copy()
        if not torch.cuda.is_available():
            env["MRISIM_ALLOW_CPU"] = "1"

        CURRENT_JOB.update({
            "running": True,
            "target": target,
            "quick": bool(quick),
            "started_at": time.time(),
            "finished_at": None,
            "returncode": None,
            "lines": [f"$ {' '.join(cmd)}"],
            "proc": None,
        })

    def _worker():
        os.makedirs(os.path.join(OUTPUTS_DIR, "logs"), exist_ok=True)
        log_file = os.path.join(OUTPUTS_DIR, "logs", f"{target}.log")
        try:
            proc = subprocess.Popen(
                cmd, cwd=ROOT_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
            )
            with JOB_LOCK:
                CURRENT_JOB["proc"] = proc
            with open(log_file, "w", encoding="utf-8") as lf:
                for line in proc.stdout:
                    lf.write(line)
                    lf.flush()
                    with JOB_LOCK:
                        CURRENT_JOB["lines"].append(line.rstrip("\r\n"))
                        if len(CURRENT_JOB["lines"]) > 600:
                            CURRENT_JOB["lines"] = CURRENT_JOB["lines"][-600:]
                proc.wait()
            if target != "all" and proc.returncode == 0:
                subprocess.run([sys.executable, "-W", "ignore", "-m", "steps.summary"], cwd=ROOT_DIR, env=env)
            with JOB_LOCK:
                CURRENT_JOB["returncode"] = proc.returncode
        except Exception as exc:
            with JOB_LOCK:
                CURRENT_JOB["lines"].append(f"ERROR: {exc}")
                CURRENT_JOB["returncode"] = -1
        finally:
            with JOB_LOCK:
                CURRENT_JOB["running"] = False
                CURRENT_JOB["finished_at"] = time.time()
                CURRENT_JOB["proc"] = None

    threading.Thread(target=_worker, daemon=True).start()


def get_job_snapshot():
    with JOB_LOCK:
        dur = None
        if CURRENT_JOB["started_at"]:
            end_t = CURRENT_JOB["finished_at"] or time.time()
            dur = round(end_t - CURRENT_JOB["started_at"], 1)
        return {
            "running": CURRENT_JOB["running"],
            "target": CURRENT_JOB["target"],
            "quick": CURRENT_JOB["quick"],
            "duration_s": dur,
            "returncode": CURRENT_JOB["returncode"],
            "lines": list(CURRENT_JOB["lines"][-250:]),
        }


# -------------------- HTTP REQUEST HANDLER --------------------
class SimulatorHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # Keep console clean

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, data, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        try:
            if path in ("/studio.css", "/study.js", "/capture.js"):
                with open(os.path.join(ROOT_DIR, "viewer", path[1:]), "rb") as f:
                    kind = "text/css" if path.endswith(".css") else "text/javascript"
                    self._send_bytes(f.read(), kind + "; charset=utf-8")
                return
            if path in ("/", "/index.html"):
                with open(VIEWER_HTML_PATH, "rb") as f:
                    self._send_bytes(f.read(), "text/html; charset=utf-8")
                return

            if path == "/api/status":
                # The three designs are always offered: /api/seq builds a missing file.
                seqs = dict.fromkeys([*list_available_seqs(), *(f"{n}.seq" for n in D.NAMES)])
                step_sources = {m["id"]: resolve_step_folder(m["id"])[0] for m in STEPS_META}
                self._send_json({
                    "gpu": get_device_Summary(),
                    "step_sources": step_sources,
                    "seqs": list(seqs.keys()),
                    "job": get_job_snapshot(),
                })
                return

            if path == "/api/results":
                self._send_json(load_all_results_payload())
                return

            if path == "/api/phantom":
                self._send_json(get_phantom_payload())
                return

            if path.startswith("/api/seq/"):
                seq_name = os.path.basename(path[len("/api/seq/"):])
                seqs = list_available_seqs()
                if seq_name not in seqs and seq_name.removesuffix(".seq") in D.NAMES:
                    with SIM_LOCK:
                        _ensure_design(seq_name.removesuffix(".seq"))      # PyPulseq only, no GPU needed
                    seqs = list_available_seqs()
                if seq_name not in seqs:
                    self._send_json({"error": f"Sequence '{seq_name}' not found"}, 404)
                    return
                with open(seqs[seq_name]["path"], "r", encoding="utf-8") as f:
                    self._send_json({"name": seq_name, "source": seqs[seq_name]["source"], "text": f.read()})
                return

            if path == "/api/job_status":
                self._send_json(get_job_snapshot())
                return

            if path.startswith("/files/"):
                parts = path[len("/files/"):].split("/", 1)
                if len(parts) == 2:
                    src_root, rel = parts
                    base = OUTPUTS_DIR if src_root == "outputs" else DEFAULT_RESULTS_DIR
                    full = os.path.abspath(os.path.join(base, rel))
                    if full.startswith(os.path.abspath(base)) and os.path.isfile(full):
                        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
                        with open(full, "rb") as f:
                            self._send_bytes(f.read(), ctype)
                        return
                self._send_json({"error": "File not found"}, 404)
                return

            self._send_json({"error": "Not found"}, 404)
        except Exception as exc:
            traceback.print_exc()
            self._send_json({"error": str(exc)}, 500)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"

        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
            if path == "/api/watch_scan":
                self._send_json(run_watch_scan(payload))
                return

            if path == "/api/sim_custom_sketch":
                self._send_json(run_custom_sketch_sim(payload))
                return

            if path == "/api/run_step":
                start_step_job(payload.get("target", "step1_reconstruction"), bool(payload.get("quick", False)))
                self._send_json(get_job_snapshot())
                return

            if path == "/api/stop_job":
                with JOB_LOCK:
                    if CURRENT_JOB["proc"] is not None:
                        CURRENT_JOB["proc"].terminate()
                self._send_json(get_job_snapshot())
                return

            self._send_json({"error": "Not found"}, 404)
        except Exception as exc:
            traceback.print_exc()
            self._send_json({"error": str(exc)}, 500)


def main():
    ap = argparse.ArgumentParser(description="Non-Cartesian MRI Simulator Viewer & Live CUDA Studio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    gpu = get_device_Summary()
    url = f"http://{args.host}:{args.port}"
    server = ThreadingHTTPServer((args.host, args.port), SimulatorHandler)
    print(f"=== Non-Cartesian MRI Simulator Studio ===")
    print(f"  URL    : {url}")
    print(f"  Device : {gpu['device_name']} (CUDA={gpu['cuda_available']})")
    print(f"  Results: preloaded from results/{RESULTS_LABEL}/ (+ live outputs/ updates)")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down viewer.")
        server.server_close()


if __name__ == "__main__":
    main()
