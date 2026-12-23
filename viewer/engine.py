"""Live scans for the viewer, made with the project's own library.

A scan is simulated, reconstructed and corrected exactly as in steps/ (same seeds, so the same numbers), then
packed as pictures for the browser. The phantom, sequences, gridding matrices and calibrations are built once
and kept. Finished scans are saved in outputs/viewer_cache/ and replay at once. One simulation runs at a time.
"""
import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from functools import cache, partial

import numpy as np
import torch

from mrisim import __version__, b0, designs, gradient_system, metrics, motion, recon
from mrisim.config import CFG
from mrisim.device import get_device
from mrisim.noise import add_noise, seed_for
from mrisim.phantom import Phantom, ground_truth
from viewer.images import png_url
from viewer.results import SOURCES, sequences

LOCK = threading.Lock()
CACHE = SOURCES["outputs"] / "viewer_cache"
DELTA_TE = 2.0e-3                               # echo spacing of the field-map scan [s], as in step 2
SEVERITIES = {"none": (None,), "b0": (0, 50, 100, 200), "motion": (0, 1, 2, 4),
              "gradients": tuple(gradient_system.LEVELS)}
WEIGHTS = {"cartesian": ("fft",), "radial": ("pipe-menon", "voronoi", "ramp"),
           "spiral": ("pipe-menon", "voronoi", "analytic")}
TISSUES = (("White matter", 0.77, 0.83), ("Gray matter", 0.86, 1.33), ("CSF", 1.00, 4.16))     # name, PD, T1 [s]


def device_info():
    if not torch.cuda.is_available():
        return {"cuda": False, "name": "CPU"}
    memory = torch.cuda.mem_get_info()[1] / 1024 ** 3
    return {"cuda": True, "name": f"{torch.cuda.get_device_name(0)} ({memory:.0f} GB)"}


# ------------------------------------------------------------------ built once and kept
@cache
def phantom():
    return Phantom(CFG)


@cache
def design(name, navigator=False, te_extra=0.0):
    tag = "_nav" if navigator else "_fieldmap_echo2" if te_extra else ""
    return designs.build(name, CFG, str(SOURCES["outputs"] / "seq"), tag, te_extra, navigator)


@cache
def planned_recon(name, weights, navigator=False):
    k = design(name, navigator).k_img
    return recon.CartesianFFT(k, CFG) if weights == "fft" else recon.Gridded(k, CFG, weights)


@cache
def waveforms(name):
    return gradient_system.Waveforms(design(name))


@cache
def calibration(level):
    return gradient_system.calibrate(gradient_system.LEVELS[level], seed_for(CFG, "step3-calibration", level))


# ------------------------------------------------------------------ one scan
@dataclass(frozen=True)
class Scan:
    """One choice of settings in the browser."""
    design: str
    imperfection: str
    severity: object
    noise: str
    smoothing: str
    dcf: str

    @classmethod
    def from_request(cls, request):
        def pick(key, allowed):
            if request.get(key) not in allowed:
                raise ValueError(f"{key} must be one of: {', '.join(map(str, allowed))}")
            return allowed[allowed.index(request.get(key))]          # our own value: 200.0 and 200 are the same scan

        name, imperfection = pick("design", designs.NAMES), pick("imperfection", tuple(SEVERITIES))
        return cls(name, imperfection, pick("severity", SEVERITIES[imperfection]), pick("noise", ("clean", "noisy")),
                   pick("smoothing", recon.SMOOTHING), pick("dcf", WEIGHTS[name]))

    def receive(self, signal, dwell, *seed):
        """The signal with the receiver noise of the steps, or unchanged for a clean scan."""
        if self.noise == "clean":
            return signal
        return add_noise(signal, phantom().noise_sigma(dwell), seed_for(CFG, *seed))


@dataclass
class Outcome:
    """What a scan gave, before it becomes pictures."""
    images: dict                                 # state -> reconstructed image
    movie: tuple                                 # (reconstruction, signal) that is shown shot by shot
    error_maps: dict                             # state -> half range of its error map, in % of the brightest pixel
    log: list
    k_played: np.ndarray = None                  # path really sampled (None = the planned one)
    field_map: tuple = None                      # (map [Hz], rms error [Hz])
    extra: dict = field(default_factory=dict)


def run(request, refresh=False):
    """Simulate a scan (or load it from the cache) and return it as JSON-ready data."""
    scan = Scan.from_request(request)
    key = json.dumps([__version__, asdict(CFG), asdict(scan)], sort_keys=True)
    path = CACHE / f"{scan.design}_{scan.imperfection}_{hashlib.sha256(key.encode()).hexdigest()[:16]}.json"
    if path.is_file() and not refresh:
        return {**json.loads(path.read_text(encoding="utf-8")), "from_cache": True}
    with LOCK:
        result = _simulate(scan)
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result), encoding="utf-8")
    return {**result, "from_cache": False}


def _simulate(scan):
    start = time.time()
    device = get_device()
    navigator = scan.imperfection == "motion"
    d = design(scan.design, navigator)
    rec = partial(planned_recon(scan.design, scan.dcf, navigator), smooth=scan.smoothing)
    truths = phantom().truths(d)
    out = _SCANS[scan.imperfection](scan, d, rec)
    seconds = round(time.time() - start, 2)
    k_played = d.k_img if out.k_played is None else out.k_played
    return {
        **asdict(scan), "device": device, "elapsed_s": seconds, "seq_file": f"{scan.design}{'_nav' * navigator}.seq",
        "n_shots": len(d.shots), "n_samples": len(d.img), "TE_ms": round(d.TE * 1e3, 3),
        "scan_s": round(len(d.shots) * CFG.TR, 2),
        "planned_shots": shot_paths(d, d.k_img), "actual_shots": shot_paths(d, k_played),
        "frames": movie_frames(d, *out.movie, truths["own"]), "comparisons": comparisons(scan, d, out, truths),
        "extra": out.extra,
        "log": [f"{phantom().keep.sum():,} spins, {len(d.shots)} shots after {CFG.n_dummy} dummy pulses, "
                f"TE {d.TE * 1e3:.2f} ms, dwell {d.dwell * 1e6:.1f} us", *out.log, f"done in {seconds} s on {device}"],
    }


def _scan_ideal(scan, d, rec):
    signal = scan.receive(phantom().simulate(d)[d.img], d.dwell, "step1", d.name)
    return Outcome({"recon": rec(signal)}, (rec, signal), {"recon": 10}, ["no imperfection"])


def _scan_b0(scan, d, rec):
    ph, peak = phantom(), scan.severity
    fine = b0.true_field_map(CFG, ph.pd, peak)
    true_map, df = b0.on_recon_grid(CFG, fine), fine[ph.keep] if peak else None
    signal = scan.receive(ph.simulate(d, df=df)[d.img], d.dwell, "step2", d.name, peak)
    echoes = [scan.receive(ph.simulate(echo, df=df)[echo.img], echo.dwell, f"step2-fm{i}", peak)
              for i, echo in enumerate((design("cartesian"), design("cartesian", te_extra=DELTA_TE)), 1)]
    measured, mask = b0.measure_field_map(*map(planned_recon("cartesian", "fft"), echoes), DELTA_TE)
    rms = float(np.sqrt(np.mean((measured - true_map)[mask] ** 2)))
    t = d.t_since[d.img]
    images = {"uncorrected": rec(signal), "corrected": b0.frequency_segmented(rec, signal, t, measured),
              "ideal": b0.frequency_segmented(rec, signal, t, true_map)}
    log = [f"off-resonance with a peak of {peak} Hz", f"dual-echo field map: {rms:.2f} Hz rms error",
           "correction: frequency-segmented reconstruction, 10 Hz steps"]
    return Outcome(images, (rec, signal), {"corrected": 20}, log, field_map=(measured * mask, rms))


def _scan_gradients(scan, d, rec):
    true, fitted = gradient_system.LEVELS[scan.severity], calibration(scan.severity)
    k_true, k_fitted = (waveforms(d.name).k_played(system) for system in (true, fitted))
    signal = scan.receive(phantom().simulate(d, k=k_true)[d.img], d.dwell, "step3", d.name, scan.severity)
    calibrated, ideal = (partial(recon.Gridded(k[d.img], CFG), smooth=scan.smoothing) for k in (k_fitted, k_true))
    images = {"uncorrected": rec(signal), "calibrated": calibrated(signal), "ideal": ideal(signal)}
    error = np.sqrt(np.mean(np.sum((d.k - k_true)[d.img] ** 2, axis=1))) / CFG.dk
    log = [f"true gradient system: {true.describe()}", f"calibration found: {fitted.describe()}",
           f"the planned path is off by {error:.2f} k-space steps (rms)"]
    return Outcome(images, (calibrated, signal), {"uncorrected": 20, "calibrated": 20}, log,
                   k_played=k_true[d.img], extra={"system": true.describe()})


def _scan_motion(scan, d, rec):
    amp, n = scan.severity, len(d.shots)
    pose = motion.path(n, amp)
    signal = scan.receive(motion.simulate(phantom(), d, *pose), d.dwell, "step4", d.name, amp)
    measured = motion.navigator_estimate(d, signal)
    signal = signal[d.img]
    images, corrected = {"uncorrected": rec(signal)}, {}
    for state, poses in (("navigator", measured), ("ideal", pose)):
        k, s = motion.correct(d, signal, *poses)
        corrected[state] = partial(recon.Gridded(k, CFG), smooth=scan.smoothing), s
        images[state] = corrected[state][0](s)
    rotation, shift = motion.pose_errors(d, *measured, *pose)
    curves = {name: {"rotation": np.rad2deg(theta).round(3).tolist(), "x": (1e3 * xy[:, 0]).round(3).tolist(),
                     "y": (1e3 * xy[:, 1]).round(3).tolist()}
              for name, (theta, xy) in (("true", pose), ("navigator", measured))}
    log = [f"rigid head motion up to {amp} mm and {amp} deg",
           f"orbital navigator: rotation error {rotation:.3f} deg, shift error {shift:.3f} mm (rms)"]
    return Outcome(images, corrected["navigator"], {"uncorrected": 20, "navigator": 20}, log,
                   k_played=motion.rotate_k(d.k_img, motion.per_sample(d, pose[0])[d.img]), extra={"motion": curves})


_SCANS = {"none": _scan_ideal, "b0": _scan_b0, "gradients": _scan_gradients, "motion": _scan_motion}


# ------------------------------------------------------------------ pictures of a scan
def comparisons(scan, d, out, truths):
    """The reference, every image, the field map and the error maps, each with its scores or a caption."""
    own = truths["own"]
    top = float(own.max())
    fitted = {state: metrics.scaled(image, own) for state, image in out.images.items()}
    shape = "Square" if scan.design == "cartesian" else "Disk"
    panels = [dict(id="truth", img=png_url(own, 0, top), caption=f"{shape} reference · TE {d.TE * 1e3:.2f} ms")]
    panels += [dict(id=state, img=png_url(image, 0, top), metrics=metrics.score(out.images[state], truths))
               for state, image in fitted.items()]
    if out.field_map:
        hz, rms = out.field_map
        limit = max(np.abs(hz).max(), 1)
        panels.append(dict(id="field_map", img=png_url(hz, -limit, limit, "bwr"),
                           caption=f"±{limit:.0f} Hz · rms error {rms:.1f} Hz"))
    for state, percent in out.error_maps.items():
        limit = percent / 100 * top
        panels.append(dict(id=f"error_{state}", img=png_url(fitted[state] - own, -limit, limit, "bwr"),
                           caption=f"Image − truth · ±{percent} %"))
    return panels


def movie_frames(d, rec, signal, truth, n_frames=18):
    """The image after a growing number of shots."""
    shots = d.shots_in_img()
    n = len(shots)
    stops = np.unique(np.append(np.linspace(1, n, min(n, n_frames)).round(), n // 2 + 1)).astype(int)
    frames, partial_signal, done = [], np.zeros_like(signal), 0
    for stop in stops:
        for shot in shots[done:stop]:
            partial_signal[shot] = signal[shot]
        done = stop
        image = metrics.scaled(rec(partial_signal), truth)
        frames.append({"shots_done": int(stop), "nrmse_own_pct": round(100 * metrics.nrmse(image, truth), 2),
                       "img": png_url(image, 0, float(truth.max()))})
    return frames


def shot_paths(d, k, points=64):
    """The k-space path of every shot in k-space steps, thinned for drawing."""
    paths = []
    for shot in d.shots_in_img():
        pick = np.linspace(0, len(shot) - 1, min(points, len(shot))).round().astype(int)
        paths.append(np.round(k[shot[pick]] / CFG.dk, 2).tolist())
    return paths


# ------------------------------------------------------------------ phantom page
@cache
def phantom_page():
    """Tissue maps, both ground truths and the approach to the steady state. Light enough for any CPU."""
    from mrisim import mrzero
    with LOCK:
        ph, device = phantom(), "cuda" if torch.cuda.is_available() else "cpu"
        step = CFG.sim_N // CFG.N
        fine = ph.contrast(design("cartesian").TE, device=device)
        square, disk = (ground_truth(CFG, fine, shape) for shape in ("square", "disk"))
        field_map = b0.on_recon_grid(CFG, b0.true_field_map(CFG, ph.pd, 200) * ph.keep)
        _, pd, t1 = zip(*TISSUES)
        curves = mrzero.voxel_magnitudes(CFG, pd, t1, np.ones(len(t1)), 0.0, trace=True, device=device)
    maps = [("Proton density", png_url(ph.pd[::step, ::step], 0, ph.pd.max())),
            ("T1 (0 to 4.2 s)", png_url(ph.t1[::step, ::step], 0, 4.2, "viridis")),
            ("T2 (0 to 0.35 s)", png_url(ph.t2[::step, ::step], 0, 0.35, "magma")),
            ("Truth, square k-space", png_url(square, 0, square.max())),
            ("Truth, disk k-space", png_url(disk, 0, disk.max())),
            ("B₀ field map (±200 Hz)", png_url(field_map, -200, 200, "bwr"))]
    return {
        "facts": [f"{ph.keep.sum():,} spins on a {CFG.sim_N} × {CFG.sim_N} grid",
                  f"{CFG.N} × {CFG.N} reconstruction", f"FOV {CFG.fov * 1e3:.0f} mm", f"TR {CFG.TR * 1e3:.0f} ms",
                  f"flip angle {CFG.flip_deg:.0f}°", f"{CFG.n_dummy} dummy pulses"],
        "maps": [{"label": name, "img": img} for name, img in maps],
        "steady_state": {"n_dummy": CFG.n_dummy, "curves": [
            {"label": f"{name} (T1 {t:.2f} s)", "signal": curve.round(5).tolist()}
            for (name, _, t), curve in zip(TISSUES, curves.T)]},
    }


# ------------------------------------------------------------------ pulse designer
def run_custom(request):
    """Scan the phantom with a path drawn in the browser (kx, ky in k-space steps), rotated n_shots times."""
    from mrisim import mrzero
    path = np.stack([np.asarray(request.get(axis, []), dtype=float) for axis in ("kx", "ky")], axis=1)
    if not 10 <= len(path) <= 5000 or not np.isfinite(path).all():
        raise ValueError("draw a trajectory first (10 to 5000 points)")
    n_shots = int(np.clip(int(request.get("n_shots", 16)), 1, 128))
    flip = float(np.clip(float(request.get("flip_deg", CFG.flip_deg)), 1, 90))
    duration = 1e-3 * float(np.clip(float(request.get("duration_ms", 3.6)), 0.5, 15))

    start = time.time()
    with LOCK:
        device, ph = get_device(), phantom()
        dwell, wait = duration / len(path), 0.3e-3                       # the readout starts 0.3 ms after the pulse
        cfg = replace(CFG, TR=max(CFG.TR, wait + duration), flip_deg=flip)
        t_exc = np.arange(cfg.n_dummy + n_shots) * cfg.TR
        t = wait + (np.arange(len(path)) + 0.5) * dwell
        k = np.vstack([path @ motion.rot(2 * np.pi * i / n_shots).T for i in range(n_shots)]) * cfg.dk
        t_adc = np.concatenate([pulse + t for pulse in t_exc[cfg.n_dummy:]])
        signal = mrzero.simulate(ph.pos, ph.PD, ph.T1, ph.T2, k, t_adc, t_exc, np.full(len(t_exc), np.deg2rad(flip)))
        if request.get("noise") == "noisy":
            signal = add_noise(signal, ph.noise_sigma(dwell), seed_for(cfg, "custom", n_shots))
        image = recon.Gridded(k, cfg)(signal)

        TE = float(t[np.argmin(np.linalg.norm(path, axis=1))])           # the sample nearest the k-space centre
        fine = np.zeros_like(ph.pd)
        fine[ph.keep] = mrzero.voxel_magnitudes(cfg, ph.PD, ph.T1, ph.T2, TE)[0]
        truth = ground_truth(cfg, fine, "disk")
    fitted, top = metrics.scaled(image, truth), float(truth.max())
    return {"device": device, "elapsed_s": round(time.time() - start, 2), "n_samples": len(k),
            "metrics": metrics.score(image, {"own": truth}), "recon_img": png_url(fitted, 0, top),
            "error_img": png_url(fitted - truth, -0.2 * top, 0.2 * top, "bwr")}


def sequence_file(name):
    """Path of a .seq file: one of the study's, built if it does not exist yet (needs no GPU)."""
    base = name.removesuffix(".seq")
    if name not in sequences() and base in designs.NAMES:
        with LOCK:
            design(base)
    return sequences().get(name)
