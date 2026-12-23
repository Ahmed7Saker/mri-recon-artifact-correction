"""Pulse sequences with PyPulseq: Cartesian, radial and spiral spoiled gradient echo (GRE).

Every design is written to a .seq file and read back by seq_io, so the simulator only ever sees what a
scanner would play. The three designs share one skeleton (`_write_gre`): an RF-spoiled block pulse, the
design's own encoding and readout, a gradient spoiler, and a delay that fills the repetition time TR. The
first cfg.n_dummy repetitions play the same gradients without the ADC, to reach the steady state.

Options used by the later steps:
    te_extra   (Cartesian) extra wait before the readout: the second echo of the field-map scan (step 2)
    navigator  (all three) a circular "orbital navigator" readout after the imaging readout (step 4): the
               same navigator for every design, so the motion comparison is fair
"""
import numpy as np
import pypulseq as pp

from mrisim.config import GAMMA_BAR

RF_DURATION = 0.2e-3             # block pulse [s]
RF_SPOILING = 117                # quadratic phase increment of the RF spoiling [deg]
SLICE_THICKNESS = 5e-3           # only written to the .seq header: the simulation is 2D [m]


class TRTooShortError(ValueError):
    """One TR's blocks take longer than cfg.TR. min_tr is the shortest TR that fits [s]."""

    def __init__(self, used, cfg):
        self.min_tr = float(np.ceil(used / cfg.grad_raster - 1e-9) * cfg.grad_raster)
        super().__init__(f"the blocks of one TR take {used * 1e3:.2f} ms, longer than TR = {cfg.TR * 1e3:.2f} ms. "
                         f"Use a TR of at least {self.min_tr * 1e3:.2f} ms (the TR is never stretched silently).")


# ------------------------------------------------------------------ shared by the three designs
def system_limits(cfg):
    return pp.Opts(max_grad=cfg.max_grad, grad_unit="mT/m", max_slew=cfg.max_slew, slew_unit="T/m/s",
                   grad_raster_time=cfg.grad_raster, rf_raster_time=1e-6,
                   rf_ringdown_time=20e-6, rf_dead_time=100e-6, adc_dead_time=10e-6)


def _pad_to_tr(seq, cfg, used):
    """Fill the rest of the TR with a delay block; stop if the TR's blocks do not fit."""
    delay = round((cfg.TR - used) / cfg.grad_raster) * cfg.grad_raster
    if delay < 0:
        raise TRTooShortError(used, cfg)
    if delay > 0:
        seq.add_block(pp.make_delay(delay))


def _write_gre(cfg, system, fname, name, n_shots, adc, shot_blocks):
    """Write cfg.n_dummy + n_shots repetitions to fname.

    shot_blocks(i) returns what follows the RF pulse in repetition i: a list of blocks, each a tuple of the
    events played together. Repetitions i < 0 are the dummies.
    """
    seq = pp.Sequence(system)
    rf = pp.make_block_pulse(flip_angle=np.deg2rad(cfg.flip_deg), duration=RF_DURATION,
                             delay=system.rf_dead_time, system=system, use="excitation")
    phase = increment = 0.0
    for i in range(-cfg.n_dummy, n_shots):
        rf.phase_offset = adc.phase_offset = np.deg2rad(phase)          # the receiver follows the pulse
        increment = (increment + RF_SPOILING) % 360
        phase = (phase + increment) % 360

        blocks = [(rf,), *shot_blocks(i)]
        for block in blocks:
            seq.add_block(*block)
        _pad_to_tr(seq, cfg, sum(pp.calc_duration(*block) for block in blocks))

    ok, errors = seq.check_timing()
    if not ok:
        raise RuntimeError(f"timing check failed: {errors[:3]}")
    seq.set_definition("FOV", [cfg.fov, cfg.fov, SLICE_THICKNESS])
    seq.set_definition("Name", name)
    seq.write(fname)


def _line_readout(cfg, system):
    """Readout of one straight line through k-space along x: (prephaser, readout, ADC, spoiler)."""
    width = cfg.N * cfg.dk
    gx = pp.make_trapezoid("x", flat_area=width, flat_time=cfg.N * cfg.dwell, system=system)
    adc = pp.make_adc(num_samples=cfg.N * cfg.readout_os, duration=cfg.N * cfg.dwell,
                      delay=gx.rise_time, system=system)
    gx_pre = pp.make_trapezoid("x", area=-gx.area / 2, system=system)
    gx_spoil = pp.make_trapezoid("x", area=2 * width, system=system)
    return gx_pre, gx, adc, gx_spoil


# ------------------------------------------------------------------ orbital navigator
def orbital_navigator(cfg, radius, turn_time, ramp_time=0.2e-3):
    """Gradient waveform (n, 2) [Hz/m] of a circular k-space path of the given radius [1/m].

    k(t) = radius * (cos phi, sin phi), starting at (radius, 0). The angular speed ramps up linearly,
    stays constant for exactly one turn (where the ADC samples) and ramps down, so the gradient
    g = dk/dt starts and ends at zero. Returns (waveform, start of the ADC [s]).
    """
    dt = cfg.grad_raster
    w = 2 * np.pi / turn_time                                   # angular speed during the turn [rad/s]
    n_r, n_c = int(round(ramp_time / dt)), int(round(turn_time / dt))
    rate = np.concatenate([np.linspace(0, w, n_r, endpoint=False) + w / (2 * n_r),   # raster-centre values
                           np.full(n_c, w), np.linspace(w, 0, n_r, endpoint=False) - w / (2 * n_r)])
    phi = np.cumsum(rate) * dt - rate * dt / 2                  # angle at each raster centre
    wave = radius * rate[:, None] * np.stack([-np.sin(phi), np.cos(phi)], axis=1)
    return wave, n_r * dt


class _Navigator:
    """One-turn orbital navigator (radius 6 dk, 128 samples, 1.28 ms), played after the imaging readout."""

    def __init__(self, cfg, system):
        self.system, self.radius = system, 6 * cfg.dk
        turn = 1.28e-3
        wave, adc_start = orbital_navigator(cfg, self.radius, turn)
        self.gx = pp.make_arbitrary_grad("x", wave[:, 0], first=0, last=0, system=system)
        self.gy = pp.make_arbitrary_grad("y", wave[:, 1], first=0, last=0, system=system)
        self.adc = pp.make_adc(num_samples=128, duration=turn, delay=adc_start, system=system)
        self.move_time = pp.calc_duration(pp.make_trapezoid("x", area=1.3 * cfg.kmax + self.radius, system=system))

    def blocks(self, k_from, with_adc, phase_offset):
        """Move from k_from to (radius, 0), then the circle (ADC only if with_adc)."""
        move = [pp.make_trapezoid(axis, area=area, duration=self.move_time, system=self.system)
                for axis, area in (("x", self.radius - k_from[0]), ("y", -k_from[1])) if abs(area) > 1e-6]
        self.adc.phase_offset = phase_offset
        return [tuple(move) if move else (pp.make_delay(self.move_time),),
                (self.gx, self.gy, self.adc) if with_adc else (self.gx, self.gy)]


# ------------------------------------------------------------------ the three designs
def cartesian_gre(cfg, fname, te_extra=0.0, navigator=False):
    """2D Cartesian GRE, one phase-encode line per TR. Returns the imaging samples per shot.

    te_extra waits that long between the pulse and the readout [s], which raises TE by the same amount.
    """
    system = system_limits(cfg)
    gx_pre, gx, adc, gx_spoil = _line_readout(cfg, system)
    pe_areas = (np.arange(cfg.N) - cfg.N / 2) * cfg.dk          # ky from -kmax to kmax - dk
    pe_time = pp.calc_duration(pp.make_trapezoid("y", area=pe_areas[0], system=system))
    wait = round(te_extra / cfg.grad_raster) * cfg.grad_raster
    nav = _Navigator(cfg, system) if navigator else None

    def shot_blocks(i):
        area = pe_areas[i] if i >= 0 else 0.0
        gy = pp.make_trapezoid("y", area=area, duration=pe_time, system=system)
        blocks = [(pp.make_delay(wait),)] if wait > 0 else []
        blocks += [(gx_pre, gy), (gx, adc) if i >= 0 else (gx,)]
        if nav:
            return blocks + nav.blocks((gx.area / 2, area), i >= 0, adc.phase_offset) + [(gx_spoil,)]
        gy_rewind = pp.make_trapezoid("y", area=-area, duration=pe_time, system=system)
        return blocks + [(gx_spoil, gy_rewind)]

    _write_gre(cfg, system, fname, "cartesian_gre", cfg.N, adc, shot_blocks)
    return adc.num_samples


def radial_gre(cfg, fname, navigator=False):
    """2D radial GRE: full spokes through the k-space centre at angles pi * i / n_spokes.

    One spoke is the Cartesian readout rotated to its angle. Returns the imaging samples per shot.
    """
    system = system_limits(cfg)
    gx_pre, gx, adc, gx_spoil = _line_readout(cfg, system)
    nav = _Navigator(cfg, system) if navigator else None

    def shot_blocks(i):
        phi = np.pi * i / cfg.n_spokes if i >= 0 else 0.0
        blocks = [tuple(pp.rotate(gx_pre, angle=phi, axis="z")),
                  tuple(pp.rotate(gx, adc, angle=phi, axis="z")) if i >= 0 else (gx,)]
        if nav:
            spoke_end = (gx.area / 2 * np.cos(phi), gx.area / 2 * np.sin(phi))
            blocks += nav.blocks(spoke_end, i >= 0, adc.phase_offset)
        return blocks + [tuple(pp.rotate(gx_spoil, angle=phi, axis="z"))]

    _write_gre(cfg, system, fname, "radial_gre", cfg.n_spokes, adc, shot_blocks)
    return adc.num_samples


def spiral_waveform(cfg, n_interleaves, fov_os=1.0, margin=0.95):
    """Time-optimal Archimedean spiral on the gradient raster, designed step by step.

    k(theta) = A * theta * exp(i theta), with A = n_interleaves * dk / (2 pi fov_os): one turn of a single
    interleave moves outward by n_interleaves * dk / fov_os, so neighbouring interleaves are dk / fov_os
    apart. fov_os > 1 supports a field of view fov_os times larger than cfg.fov (pushes aliasing out).
    Every raster step advances theta as far as possible while
        |g| <= margin * Gmax                     (amplitude limit)
        |g - g_previous| / dt <= margin * Smax   (slew limit)
    Returns the gradient waveform (n, 2) [Hz/m] and the number of readout steps.
    """
    dt = cfg.grad_raster
    g_max = margin * cfg.max_grad * 1e-3 * GAMMA_BAR            # [Hz/m]
    s_max = margin * cfg.max_slew * GAMMA_BAR                   # [Hz/m/s]
    A = n_interleaves * cfg.dk / (2 * np.pi * fov_os)
    theta_end = cfg.kmax / A

    theta, k_prev, g_prev, g = 0.0, np.zeros(2), np.zeros(2), []
    while theta < theta_end:
        # The allowed steps in theta form a window (too small = braking too hard, too large = too fast
        # or turning too hard), so test many candidates and keep the largest allowed one.
        largest = min(0.2, 2 * g_max * dt / (A * max(theta, 1.0)))
        th = theta + largest * np.linspace(0, 1, 4001)[1:]      # may pass kmax slightly on the last step
        kc = A * th[:, None] * np.stack([np.cos(th), np.sin(th)], axis=1)
        gc = (kc - k_prev) / dt
        good = (np.linalg.norm(gc, axis=1) <= g_max) & (np.linalg.norm(gc - g_prev, axis=1) <= s_max * dt)
        if not good.any():
            raise RuntimeError(f"no allowed step at theta = {theta:.3f}")
        j = np.nonzero(good)[0][-1]
        theta, k_prev, g_prev = th[j], kc[j], gc[j]
        g.append(g_prev)
    g = np.array(g)
    # ramp the gradient back to zero at the slew limit (needed before the next block)
    n_down = int(np.ceil(np.linalg.norm(g[-1]) / (s_max * dt)))
    ramp = g[-1] * np.linspace(1, 0, n_down + 1)[1:, None]
    return np.vstack([np.zeros((1, 2)), g, ramp]), len(g)


def spiral_gre(cfg, fname, navigator=False):
    """2D spiral-out GRE: rotated copies of one time-optimal spiral. Returns the imaging samples per shot."""
    system = system_limits(cfg)
    wave, n_readout = spiral_waveform(cfg, cfg.n_interleaves, cfg.spiral_fov_os)
    # ADC: samples at most dk / readout_os apart where the path is fastest
    speed = np.linalg.norm(wave, axis=1).max()                  # [1/m per s]
    dwell = np.floor(cfg.dk / cfg.readout_os / speed / 1e-7) * 1e-7
    adc = pp.make_adc(num_samples=int(n_readout * cfg.grad_raster / dwell), dwell=dwell,
                      delay=cfg.grad_raster, system=system)     # starts when the spiral starts
    g_spoil = pp.make_trapezoid("z", area=4 * cfg.N * cfg.dk, system=system)     # through-plane spoiler
    nav = _Navigator(cfg, system) if navigator else None

    def shot_blocks(i):
        a = 2 * np.pi * max(i, 0) / cfg.n_interleaves           # rotate the interleave
        c, s = np.cos(a), np.sin(a)
        gx = pp.make_arbitrary_grad("x", c * wave[:, 0] - s * wave[:, 1], first=0, last=0, system=system)
        gy = pp.make_arbitrary_grad("y", s * wave[:, 0] + c * wave[:, 1], first=0, last=0, system=system)
        blocks = [(gx, gy, adc) if i >= 0 else (gx, gy)]
        if nav:
            blocks += nav.blocks((gx.area, gy.area), i >= 0, adc.phase_offset)
        return blocks + [(g_spoil,)]

    _write_gre(cfg, system, fname, "spiral_gre", cfg.n_interleaves, adc, shot_blocks)
    return adc.num_samples
