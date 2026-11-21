"""Read a .seq file into the arrays the simulator needs. The .seq file is the contract between modules."""
import numpy as np
import pypulseq as pp


def read_for_simulation(seq_file):
    """Return k_adc (n,2) [1/m], t_adc (n,) [s], t_exc (p,) [s], flips (p,) [rad], TE [s]."""
    seq = pp.Sequence()
    seq.read(seq_file)
    k_adc, _, _, _, t_adc = seq.calculate_kspace()
    k_adc = k_adc[:2].T

    t_exc, flips, t_block = [], [], 0.0
    for i in seq.block_events:
        blk = seq.get_block(i)
        if blk.rf is not None and abs(blk.rf.freq_offset) < 1.0:       # skip off-resonant pulses (fat-sat)
            dt = np.diff(blk.rf.t, append=blk.rf.t[-1])
            flips.append(2 * np.pi * abs(np.sum(blk.rf.signal * dt)))  # flip = 2 pi * integral of B1 [Hz]
            t_exc.append(t_block + blk.rf.delay + pp.calc_rf_center(blk.rf)[0])
        t_block += seq.block_durations[i]
    t_exc, flips = np.array(t_exc), np.array(flips)

    # echo time = time from the pulse to the sample closest to the k-space centre
    i0 = np.argmin(np.linalg.norm(k_adc, axis=1))
    TE = t_adc[i0] - t_exc[np.searchsorted(t_exc, t_adc[i0]) - 1]
    return k_adc, t_adc, t_exc, flips, TE
