"""Extra sequences for the experiments, built with the core helpers in mrisim.sequences.

  undersample_lines / cartesian_gre_undersampled : Cartesian GRE that acquires only some phase-encode lines (Exp A)
  spiral_gre_fit_tr                              : spiral GRE whose TR is raised to fit a long readout (Exp A)
"""
import dataclasses
import numpy as np
import pypulseq as pp

from mrisim.sequences import system_limits, spiral_gre, TRTooShortError, _pad_to_tr


def undersample_lines(N, n_lines, center_frac=0.25):
    """Sorted phase-encode indices (0..N-1) keeping a dense central band + uniform outer lines."""
    if n_lines >= N:
        return np.arange(N, dtype=int)
    n_center = max(2, int(round(n_lines * center_frac)))
    c_start = (N - n_center) // 2
    center = set(range(c_start, c_start + n_center))
    rem = n_lines - len(center)
    outer_pool = [i for i in range(N) if i not in center]
    if rem > 0 and outer_pool:
        pick = np.linspace(0, len(outer_pool) - 1, rem, dtype=int)
        center.update(outer_pool[j] for j in pick)
    return np.array(sorted(center), dtype=int)


def cartesian_gre_undersampled(cfg, line_indices, fname="cartesian_us.seq"):
    """mrisim.sequences.cartesian_gre, but acquiring only the phase-encode lines in `line_indices`."""
    system = system_limits(cfg)
    seq = pp.Sequence(system)
    N, dk = cfg.N, cfg.dk

    rf = pp.make_block_pulse(flip_angle=np.deg2rad(cfg.flip_deg), duration=0.2e-3,
                             system=system, use="excitation")
    gx = pp.make_trapezoid("x", flat_area=N * dk, flat_time=N * cfg.dwell, system=system)
    adc = pp.make_adc(num_samples=N * cfg.readout_os, duration=N * cfg.dwell,
                      delay=gx.rise_time, system=system)
    gx_pre = pp.make_trapezoid("x", area=-gx.area / 2, system=system)
    gx_spoil = pp.make_trapezoid("x", area=2 * N * dk, system=system)
    pe_areas = (np.arange(N) - N / 2) * dk
    pe_time = pp.calc_duration(pp.make_trapezoid("y", area=pe_areas[0], system=system))
    lines = np.asarray(line_indices, dtype=int)

    rf_phase, rf_inc = 0.0, 0.0
    for idx in range(-cfg.n_dummy, len(lines)):
        rf.phase_offset = adc.phase_offset = np.deg2rad(rf_phase)      # RF spoiling (117 deg)
        rf_inc = (rf_inc + 117) % 360
        rf_phase = (rf_phase + rf_inc) % 360
        area = pe_areas[lines[idx]] if idx >= 0 else 0.0
        gy = pp.make_trapezoid("y", area=area, duration=pe_time, system=system)
        gy_rew = pp.make_trapezoid("y", area=-area, duration=pe_time, system=system)

        blocks = [(rf,), (gx_pre, gy), (gx, adc) if idx >= 0 else (gx,), (gx_spoil, gy_rew)]
        for b in blocks:
            seq.add_block(*b)
        _pad_to_tr(seq, cfg, sum(pp.calc_duration(*b) for b in blocks))

    ok, err = seq.check_timing()
    if not ok:
        raise RuntimeError(f"timing check failed: {err[:3]}")
    seq.set_definition("FOV", [cfg.fov, cfg.fov, 5e-3])
    seq.set_definition("Name", "cartesian_gre_undersampled")
    seq.write(fname)
    return fname


def spiral_gre_fit_tr(cfg, n_interleaves, fov_os=1.0, fname="spiral.seq", tr_step=1e-3):
    """Spiral GRE with cfg.TR, or, if the readout does not fit, with the TR raised to the next tr_step.

    Returns (fname, info, cfg_used). cfg_used.TR is the TR actually played, so the ground truth
    (Ernst formula) can be computed with the same TR as the simulation.
    """
    try:
        fname, info = spiral_gre(cfg, n_interleaves, fov_os, fname)
        return fname, info, cfg
    except TRTooShortError as e:
        cfg_used = dataclasses.replace(cfg, TR=float(np.ceil(e.min_tr / tr_step - 1e-9) * tr_step))
        fname, info = spiral_gre(cfg_used, n_interleaves, fov_os, fname)
        return fname, info, cfg_used
