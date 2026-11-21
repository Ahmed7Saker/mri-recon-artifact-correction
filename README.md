# Non-Cartesian MRI Simulation Framework

**From trajectory design to reconstruction, with gradient imperfection analysis.**
Team 3 (SBME 28): Medical Imaging I (SBE 4120) / Medical Imaging MRI (SBEG 473), Cairo University, Fall 2026.

Cartesian, radial and spiral spoiled-gradient-echo acquisitions of a BrainWeb brain slice are designed with
PyPulseq, simulated with the Bloch equations (our own PyTorch engine, validated against MRzero), reconstructed
(FFT, or density compensation + Kaiser-Bessel gridding), and compared against a ground truth. Gradient
imperfections (delay, eddy currents, slew limits) are then added to measure how each design degrades.

## Run it on Colab (GPU required)

The code runs on a CUDA GPU and stops with a message if none is attached. Simulation, gridding, FFTs and density compensation all run on the GPU.
(For a slow CPU test only: set the environment variable `MRISIM_ALLOW_CPU=1`.)

**One-time setup**
1. Create a GitHub token: GitHub > Settings > Developer settings > Personal access tokens > *Fine-grained tokens*
   > Generate new token. Repository access: *Only select repositories* > `noncartesian-mri-sim`.
   Permissions: *Contents: Read-only*. Copy the token.
2. In Colab, click the **key icon** in the left sidebar (Secrets) > *Add new secret*: name `GITHUB_TOKEN`,
   value = the token, and switch on *Notebook access*.

**Every session**
1. Open `notebooks/run_on_colab.ipynb` in Colab (File > Open notebook > GitHub tab, tick
   *Include private repos*; or upload the file).
2. Runtime > Change runtime type > **A100 GPU**.
3. Run the cells from the top. Cell 2 clones the repo the first time and updates it to the newest
   commit afterwards, so new steps appear by simply re-running it.

## Run it locally

    pip install -r requirements.txt
    python -m steps.step1_cartesian          # always from the repository root, and so on in order
    python -m experiments.exp_a_sampling     # an experiment
    MRISIM_ALLOW_CPU=1 python -m steps.step6_corrections --quick   # on a computer without a GPU

Scripts are run as modules (`python -m folder.script`) from the repository root, so `mrisim`, `data/` and
`runs/` are found and outputs land in the root as before.

## Layout: who owns what

| Folder | Owner | Contents |
| --- | --- | --- |
| `mrisim/` | Ahmed | the simulator itself (below). Nothing experiment-specific lives here |
| `steps/` | Ahmed | steps 1-6 and final results 1, 2, 3, 5 (the main pipeline and results) |
| `experiments/` | Seif | experiments A-H, `master_summary.py`, `run_all_experiments.py` |
| `experiments/ext/` | Seif | the extra functions the experiments need, kept out of `mrisim/` |
| `notebooks/run_on_colab.ipynb` | both | the Colab notebook: steps in sections 4-7, experiments in 7b |
| `data/subject05.npz` | | BrainWeb phantom (from the MRzero-Core repository) |
| `runs/` | Ahmed | saved result tables of earlier runs (used by `final_result3`) |
| `results/2026-11-20_session/` | Ahmed | reference results of the development session |

### `mrisim/` (core simulator)

| File | Contents |
| --- | --- |
| `config.py` | all shared parameters (FOV 220 mm, matrix 128, 40 mT/m, 150 T/m/s, TR 10 ms, flip 15 deg) |
| `phantom.py` | BrainWeb slice on the 256 x 256 simulation grid; ground truth (Ernst formula, band-limited); B0 field map |
| `sequences.py` | PyPulseq sequences: Cartesian, radial (201 spokes), time-optimal spiral (20 interleaves). A TR too short for its blocks raises `TRTooShortError` (never stretched silently) |
| `seq_io.py` | `.seq` file -> k(t), ADC times, pulse times, flip angles |
| `bloch.py` | our Bloch engine: exact solution per TR; all samples in GPU-memory-sized batches; optional B0 off-resonance per spin |
| `mr0_sim.py` | MRzero as simulator (PDG or iso), CPU or GPU |
| `gridding.py`, `dcf.py`, `recon.py` | Kaiser-Bessel gridding as sparse GPU matrices; ramp / spiral-analytic / Voronoi / Pipe-Menon weights; FFT |
| `imperfections.py` | gradients on a 1 us grid; delay, eddy-current, slew-limit and amplitude-limit models; actual trajectory |
| `corrections.py` | fast trial trajectories; radial phase-slope delay estimate; autofocus (entropy, gradient energy, data consistency); B0 correction with a known field map |
| `quality.py` | PSNR (directly, or exactly from a saved NRMSE and the same truth); ground truths of the three standard designs |
| `device.py` | GPU selection (CPU only with `MRISIM_ALLOW_CPU=1`), full-precision float32 on A100 |

### `experiments/ext/` (Seif's additions)

| File | Contents |
| --- | --- |
| `bloch_offres.py` | `simulate()` with per-spin B0 off-resonance (Exp E) |
| `sequences.py` | undersampled Cartesian (Exp A); spiral with the TR raised to fit a long readout (Exp A) |
| `recon.py` | undersampled Cartesian FFT, direct adjoint, B0-corrected and CG reconstructions |
| `imperfections.py` | gradient amplitude limit, combined amplitude + slew limit (Exp B) |
| `phantom.py` | smooth off-resonance map and its resampling (Exp E) |
| `metrics.py` | NRMSE, SSIM, PSNR, background energy |

## Steps (`steps/`, Ahmed)

| Script | What it does |
| --- | --- |
| `step1_cartesian` | Cartesian end to end (NRMSE 0.15 % vs truth) |
| `step2_radial` | radial: three density compensations, our gridding, checks vs SigPy (saves `step2_dcf.csv`) |
| `step3_spiral` | spiral: time-optimal design, reconstruction, checks (saves `step3_dcf.csv`) |
| `step4_compare` | phase A comparison with MRzero on CPU and GPU (CPU-vs-GPU sheet) |
| `step4b_pdg_vs_truth` + `final_result1` | final result 1: perfect vs real spoiling |
| `step4c_iso_vs_pdg` + `final_result4` | result 4: MRzero iso vs PDG (plots, and the table with PSNR) |
| `final_result3` | final result 3: phase A plots from `runs/` |
| `step5_imperfections` + `step5_mrzero_check` + `final_result2` | phase B: delay, eddy currents, slew and amplitude limits, slew and amplitude redesigns; MRzero validation; final result 2 |
| `step6_corrections` + `final_result5` | phase C: corrections vs uncorrected Cartesian, final result 5 |
| `step7_off_resonance` + `final_result6` | bonus: B0 off-resonance 0-200 Hz, uncorrected and corrected with the field map, final result 6 |
| `final_summary` | which design is most robust to each imperfection, and which density compensation is best |

Every final result table has NRMSE, SSIM and PSNR against the same ground truth. The same code runs on the
GPU (default, Colab A100) and on the CPU (`MRISIM_ALLOW_CPU=1`); the two agree to <= 0.005 %.

## Experiments (`experiments/`, Seif)

| Script | What it does |
| --- | --- |
| `exp_a_sampling` | fewer Cartesian lines / radial spokes / spiral interleaves: quality vs samples and readout time |
| `exp_b_imperfections` | larger delays, slower eddy currents, tight hardware limits: ideal vs uncorrected vs corrected |
| `exp_c_dcf_recon` | ramp / Voronoi / Pipe-Menon, gridding vs direct adjoint |
| `exp_d_noise` | complex noise at input SNR 40-10 dB |
| `exp_e_off_resonance` | B0 off-resonance 0-100 Hz, with frequency-segmented correction |
| `exp_f_motion` | motion |
| `exp_g_waveforms` | gradient waveform plots |
| `exp_h_iterative_recon` | conjugate-gradient iterative reconstruction |
| `master_summary` | one table and dashboard from all experiment CSVs |

Each experiment takes `--quick` (small phantom, script test only), `--plot-only` and `--out-dir` (default `final_results/`).

Outputs (`*.seq`, signals, CSVs, PNGs, `final_results/`) are generated by the scripts and are not tracked.
