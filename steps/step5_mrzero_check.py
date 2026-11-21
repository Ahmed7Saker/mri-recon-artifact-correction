"""STEP 5 check: validate the whole phase B pipeline (distort -> integrate -> simulate) with MRzero.

A gradient delay of tau is the same, relative to the gradients, as starting the ADC tau earlier.
The ADC start can be written into a .seq file at any value (100 ns raster), so MRzero can simulate
a delayed acquisition exactly. We compare:
    MRzero (perfect spoiling) on radial.seq with the ADC moved tau earlier
    our engine on the normal radial.seq, with the trajectory from imperfections.delay(tau)
They must agree (the tiny T2 decay over tau is the only physical difference).

Run:  python -m steps.step5_mrzero_check      (a few minutes on CPU)
"""
import numpy as np
from mrisim.config import CFG
from mrisim import phantom, sequences, seq_io, bloch, mr0_sim, imperfections as imp

cfg, TAU = CFG, 5e-6
pd, t1, t2 = phantom.load_slice(cfg)
pos, PD, T1, T2 = phantom.spin_arrays(cfg, pd, t1, t2)

# ours: normal sequence, delayed gradients through our imperfection code
seq_file = sequences.radial_gre(cfg, 201, "radial.seq")
k_nom, t_adc, t_exc, flips, TE = seq_io.read_for_simulation(seq_file)
k_act = imp.actual_trajectory(seq_file, t_adc, t_exc, imp.delay(TAU))
ours = bloch.simulate(pos, PD, T1, T2, k_act, t_adc, t_exc, flips).numpy()

# MRzero: sequence written with the ADC tau earlier (= gradients tau late)
seq_shift = sequences.radial_gre(cfg, 201, "radial_adc_shift.seq", adc_shift=TAU)
k_shift = seq_io.read_for_simulation(seq_shift)[0]
mr0, t = mr0_sim.simulate(seq_shift, mr0_sim.build_data(cfg, pd, t1, t2), mr0_sim.available_devices()[-1], "iso")

print(f"trajectories: our delayed k vs k of the ADC-shifted file: max difference "
      f"{np.abs(k_act - k_shift).max() / cfg.dk:.5f} dk")
print(f"signals: |ours| vs |MRzero| difference "
      f"{np.linalg.norm(np.abs(ours) - np.abs(mr0)) / np.linalg.norm(np.abs(mr0)) * 100:.4f} %  "
      f"(MRzero {t['total_s']:.0f} s)")
