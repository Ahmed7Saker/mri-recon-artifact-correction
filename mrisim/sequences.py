"""Sequence design with PyPulseq: Cartesian, radial and spiral spoiled gradient echo.

Every design is written to a .seq file; seq_io reads it back, so the simulator only ever sees what the
scanner would play. Options used later:
    te_extra   (Cartesian) extra wait before the readout: the second echo of the field-map scan (step 2)
    navigator  (all three) a circular "orbital navigator" readout after the imaging readout (step 4):
               the same navigator for every design, so the motion comparison is fair
"""
import numpy as np
import pypulseq as pp


class TRTooShortError(ValueError):
    """One TR's blocks take longer than cfg.TR. min_tr is the shortest TR that fits [s]."""

    def __init__(self, used, cfg):
        self.min_tr = float(np.ceil(used / cfg.grad_raster - 1e-9) * cfg.grad_raster)
        super().__init__(f"the blocks of one TR take {used * 1e3:.2f} ms, longer than TR = {cfg.TR * 1e3:.2f} ms. "
                         f"Use a TR of at least {self.min_tr * 1e3:.2f} ms (the TR is never stretched silently).")


def _pad_to_tr(seq, cfg, used):
    """Fill the rest of the TR with a delay block; stop if the TR's blocks do not fit."""
    delay = round((cfg.TR - used) / cfg.grad_raster) * cfg.grad_raster
    if delay < 0:
        raise TRTooShortError(used, cfg)
    if delay > 0:
        seq.add_block(pp.make_delay(delay))


def system_limits(cfg):
    return pp.Opts(max_grad=cfg.max_grad, grad_unit="mT/m", max_slew=cfg.max_slew, slew_unit="T/m/s",
                   grad_raster_time=cfg.grad_raster, rf_raster_time=1e-6,
                   rf_ringdown_time=20e-6, rf_dead_time=100e-6, adc_dead_time=10e-6)


def orbital_navigator(cfg, radius, turn_time, ramp_time=0.2e-3):
    """Gradient waveform (n, 2) [Hz/m] of a circular k-space path of the given radius [1/m].

    k(t) = radius * (cos phi, sin phi), starting at (radius, 0). The angular speed ramps up linearly,
    stays constant for exactly one turn (where the ADC samples) and ramps down, so the gradient
    g = dk/dt starts and ends at zero. Returns (wave, adc_start [s], n_raster).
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
        move = [pp.make_trapezoid(ax, area=a, duration=self.move_time, system=self.system)
                for ax, a in (("x", self.radius - k_from[0]), ("y", -k_from[1])) if abs(a) > 1e-6]
        self.adc.phase_offset = phase_offset
        return [tuple(move) if move else (pp.make_delay(self.move_time),),
                (self.gx, self.gy, self.adc) if with_adc else (self.gx, self.gy)]


def cartesian_gre(cfg, fname="cartesian.seq", te_extra=0.0, navigator=False):
    """2D Cartesian spoiled GRE: one phase-encode line per TR, dummy pulses first.

    te_extra  : extra wait between the pulse and the readout [s] (raises TE by that much)
    navigator : add the orbital navigator after the imaging readout
    """
    system = system_limits(cfg)
    seq = pp.Sequence(system)
    N, dk = cfg.N, cfg.dk

    rf = pp.make_block_pulse(flip_angle=np.deg2rad(cfg.flip_deg), duration=0.2e-3,
                             system=system, use="excitation")
    # readout: N k-space steps of dk, sampled readout_os times per step
    gx = pp.make_trapezoid("x", flat_area=N * dk, flat_time=N * cfg.dwell, system=system)
    adc = pp.make_adc(num_samples=N * cfg.readout_os, duration=N * cfg.dwell,
                      delay=gx.rise_time, system=system)
    gx_pre = pp.make_trapezoid("x", area=-gx.area / 2, system=system)
    gx_spoil = pp.make_trapezoid("x", area=2 * N * dk, system=system)
    pe_areas = (np.arange(N) - N / 2) * dk                    # ky from -kmax to kmax - dk
    pe_time = pp.calc_duration(pp.make_trapezoid("y", area=pe_areas[0], system=system))
    wait = round(te_extra / cfg.grad_raster) * cfg.grad_raster

    nav = _Navigator(cfg, system) if navigator else None

    rf_phase, rf_inc = 0.0, 0.0
    for line in range(-cfg.n_dummy, N):
        rf.phase_offset = adc.phase_offset = np.deg2rad(rf_phase)      # RF spoiling (117 deg)
        rf_inc = (rf_inc + 117) % 360
        rf_phase = (rf_phase + rf_inc) % 360
        area = pe_areas[line] if line >= 0 else 0.0
        gy = pp.make_trapezoid("y", area=area, duration=pe_time, system=system)
        gy_rew = pp.make_trapezoid("y", area=-area, duration=pe_time, system=system)

        blocks = [(rf,)]
        if wait > 0:
            blocks.append((pp.make_delay(wait),))
        blocks += [(gx_pre, gy), (gx, adc) if line >= 0 else (gx,)]
        if nav:
            blocks += nav.blocks((gx.area / 2, area), line >= 0, adc.phase_offset) + [(gx_spoil,)]
        else:
            blocks.append((gx_spoil, gy_rew))
        for b in blocks:                                                 # dummies have no ADC
            seq.add_block(*b)
        used = sum(pp.calc_duration(*b) for b in blocks)
        _pad_to_tr(seq, cfg, used)

    ok, err = seq.check_timing()
    if not ok:
        raise RuntimeError(f"timing check failed: {err[:3]}")
    seq.set_definition("FOV", [cfg.fov, cfg.fov, 5e-3])
    seq.set_definition("Name", "cartesian_gre")
    seq.write(fname)
    return fname


def radial_gre(cfg, n_spokes=201, fname="radial.seq", navigator=False):
    """2D radial spoiled GRE: full spokes through the k-space centre at angles pi*i/n_spokes."""
    system = system_limits(cfg)
    seq = pp.Sequence(system)
    N, dk = cfg.N, cfg.dk

    rf = pp.make_block_pulse(flip_angle=np.deg2rad(cfg.flip_deg), duration=0.2e-3,
                             system=system, use="excitation")
    # one spoke = the Cartesian readout (-kmax .. kmax), rotated to angle phi
    gx = pp.make_trapezoid("x", flat_area=N * dk, flat_time=N * cfg.dwell, system=system)
    adc = pp.make_adc(num_samples=N * cfg.readout_os, duration=N * cfg.dwell,
                      delay=gx.rise_time, system=system)
    gx_pre = pp.make_trapezoid("x", area=-gx.area / 2, system=system)
    gx_spoil = pp.make_trapezoid("x", area=2 * N * dk, system=system)
    nav = _Navigator(cfg, system) if navigator else None

    rf_phase, rf_inc = 0.0, 0.0
    for i in range(-cfg.n_dummy, n_spokes):
        rf.phase_offset = adc.phase_offset = np.deg2rad(rf_phase)       # RF spoiling (117 deg)
        rf_inc = (rf_inc + 117) % 360
        rf_phase = (rf_phase + rf_inc) % 360
        phi = np.pi * i / n_spokes if i >= 0 else 0.0

        blocks = [(rf,),
                  tuple(pp.rotate(gx_pre, angle=phi, axis="z")),
                  tuple(pp.rotate(gx, adc, angle=phi, axis="z")) if i >= 0 else (gx,)]
        if nav:
            blocks += nav.blocks((gx.area / 2 * np.cos(phi), gx.area / 2 * np.sin(phi)), i >= 0, adc.phase_offset)
        blocks.append(tuple(pp.rotate(gx_spoil, angle=phi, axis="z")))
        for b in blocks:
            seq.add_block(*b)
        used = sum(pp.calc_duration(*b) for b in blocks)
        _pad_to_tr(seq, cfg, used)

    ok, err = seq.check_timing()
    if not ok:
        raise RuntimeError(f"timing check failed: {err[:3]}")
    seq.set_definition("FOV", [cfg.fov, cfg.fov, 5e-3])
    seq.set_definition("Name", "radial_gre")
    seq.write(fname)
    return fname


def spiral_waveform(cfg, n_interleaves=16, fov_os=1.0, margin=0.95):
    """Time-optimal Archimedean spiral on the gradient raster, designed step by step.

    k(theta) = A * theta * exp(i theta), with A = n_interleaves * dk / (2 pi fov_os): one turn of a single
    interleave moves outward by n_interleaves * dk / fov_os, so neighbouring interleaves are dk / fov_os
    apart. fov_os > 1 supports a field of view fov_os times larger than cfg.fov (pushes aliasing out).
    At every raster step we advance theta as far as possible while
        |g| <= margin * Gmax      (amplitude limit)
        |g - g_previous| / dt <= margin * Smax   (slew limit)
    Returns the gradient waveform (n, 2) in Hz/m (PyPulseq units) and the number of readout steps.
    """
    from mrisim.config import GAMMA_BAR
    dt = cfg.grad_raster
    g_max = margin * cfg.max_grad * 1e-3 * GAMMA_BAR          # [Hz/m]
    s_max = margin * cfg.max_slew * GAMMA_BAR                  # [Hz/m/s]
    A = n_interleaves * cfg.dk / (2 * np.pi * fov_os)
    theta_end = cfg.kmax / A
    kpos = lambda th: A * th * np.array([np.cos(th), np.sin(th)])

    theta, k_prev, g_prev, g = 0.0, np.zeros(2), np.zeros(2), []
    while theta < theta_end:
        # candidate steps in theta; the allowed ones form a window (too small = braking too hard,
        # too large = too fast or turning too hard), so test them all and keep the largest allowed
        hi = min(0.2, 2 * g_max * dt / (A * max(theta, 1.0)))
        dth = hi * np.linspace(0, 1, 4001)[1:]
        th = theta + dth                                        # may pass kmax slightly on the last step
        kc = A * th[:, None] * np.stack([np.cos(th), np.sin(th)], axis=1)
        gc = (kc - k_prev) / dt
        good = (np.linalg.norm(gc, axis=1) <= g_max) & (np.linalg.norm(gc - g_prev, axis=1) <= s_max * dt)
        if not good.any():
            raise RuntimeError(f"no allowed step at theta = {theta:.3f}")
        j = np.nonzero(good)[0][-1]
        theta, k_prev, g_prev = th[j], kc[j], gc[j]
        g.append(g_prev)
    g = np.array(g)
    n_readout = len(g)
    # ramp the gradient back to zero at the slew limit (needed before the next block)
    n_down = int(np.ceil(np.linalg.norm(g[-1]) / (s_max * dt)))
    ramp = g[-1] * np.linspace(1, 0, n_down + 1)[1:, None]
    return np.vstack([np.zeros((1, 2)), g, ramp]), n_readout


def spiral_gre(cfg, n_interleaves=16, fov_os=1.0, fname="spiral.seq", navigator=False):
    """2D spiral-out spoiled GRE: n_interleaves rotated copies of one time-optimal spiral."""
    from mrisim.config import GAMMA_BAR
    system = system_limits(cfg)
    seq = pp.Sequence(system)
    wave, n_ro = spiral_waveform(cfg, n_interleaves, fov_os)
    t_ro = n_ro * cfg.grad_raster                               # spiral readout duration

    # ADC: samples at most dk / readout_os apart along the path at the highest k-space speed
    speed = np.linalg.norm(wave, axis=1).max()                  # [1/m per s]
    dwell = np.floor(cfg.dk / cfg.readout_os / speed / 1e-7) * 1e-7
    adc = pp.make_adc(num_samples=int(t_ro / dwell), dwell=dwell,
                      delay=cfg.grad_raster, system=system)    # starts when the spiral starts
    rf = pp.make_block_pulse(flip_angle=np.deg2rad(cfg.flip_deg), duration=0.2e-3,
                             system=system, use="excitation")
    g_spoil = pp.make_trapezoid("z", area=4 * cfg.N * cfg.dk, system=system)  # through-plane spoiler
    nav = _Navigator(cfg, system) if navigator else None

    rf_phase, rf_inc = 0.0, 0.0
    for i in range(-cfg.n_dummy, n_interleaves):
        rf.phase_offset = adc.phase_offset = np.deg2rad(rf_phase)
        rf_inc = (rf_inc + 117) % 360
        rf_phase = (rf_phase + rf_inc) % 360
        a = 2 * np.pi * max(i, 0) / n_interleaves               # rotate the interleave
        c, s = np.cos(a), np.sin(a)
        gx = pp.make_arbitrary_grad("x", c * wave[:, 0] - s * wave[:, 1], first=0, last=0, system=system)
        gy = pp.make_arbitrary_grad("y", s * wave[:, 0] + c * wave[:, 1], first=0, last=0, system=system)

        blocks = [(rf,), (gx, gy, adc) if i >= 0 else (gx, gy)]
        if nav:
            blocks += nav.blocks((gx.area, gy.area), i >= 0, adc.phase_offset)
        blocks.append((g_spoil,))
        for b in blocks:
            seq.add_block(*b)
        used = sum(pp.calc_duration(*b) for b in blocks)
        _pad_to_tr(seq, cfg, used)

    ok, err = seq.check_timing()
    if not ok:
        raise RuntimeError(f"timing check failed: {err[:3]}")
    seq.set_definition("FOV", [cfg.fov, cfg.fov, 5e-3])
    seq.set_definition("Name", "spiral_gre")
    seq.write(fname)
    g_T = wave / GAMMA_BAR
    info = dict(readout_ms=t_ro * 1e3, dwell_us=dwell * 1e6, n_adc=adc.num_samples,
                gmax_mTm=np.linalg.norm(g_T, axis=1).max() * 1e3,
                smax_Tms=(np.linalg.norm(np.diff(g_T, axis=0), axis=1) / cfg.grad_raster).max())
    return fname, info
