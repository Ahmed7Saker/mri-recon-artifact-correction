# MRzero A100 run (to be filled)

This folder is for the first full A100 run with MRzero Core as the simulator and 300 dummy pulses.
The project's results will come from this run.

How to fill it:
1. On Colab (A100), run `notebooks/run_on_colab.ipynb` with `QUICK = False` and download `results.zip`.
2. Unzip it here, so this folder contains `step1_reconstruction/`, `step2_b0/`, `step3_gradients/`,
   `step4_motion/`, `summary/`, `logs/` and `seq/`.
3. Check that every log in `logs/` starts with `Simulator: MRzeroCore 1.6.0`, then commit.

The earlier A100 run (MRzeroCore 1.6.0, 300 dummy pulses, original step 3 autofocus) is in `../previous_engine_a100/`.
