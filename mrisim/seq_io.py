"""Read a .seq file into the arrays the simulator needs. The .seq file is the contract between modules."""
import numpy as np
import pypulseq as pp


def read_for_simulation(seq_file):
    """Return k_adc (n, 2) [1/m], t_adc (n,) [s], t_exc (p,) [s] and flips (p,) [rad] of a .seq file."""
    seq = pp.Sequence()
    seq.read(seq_file)
    k_adc, _, _, _, t_adc = seq.calculate_kspace()

    t_exc, flips, t_block = [], [], 0.0
    for i in seq.block_events:
        rf = seq.get_block(i).rf
        if rf is not None and abs(rf.freq_offset) < 1.0:              # skip off-resonant pulses (fat saturation)
            dt = np.diff(rf.t, append=rf.t[-1])
            flips.append(2 * np.pi * abs(np.sum(rf.signal * dt)))      # flip = 2 pi * integral of B1 [Hz]
            t_exc.append(t_block + rf.delay + pp.calc_rf_center(rf)[0])
        t_block += seq.block_durations[i]
    return k_adc[:2].T, t_adc, np.array(t_exc), np.array(flips)
