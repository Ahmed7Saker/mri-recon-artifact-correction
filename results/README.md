# Published results

The run behind every table and figure of the [main README](../README.md).

| | |
| :-- | :-- |
| Date | 20 December 2026 |
| Hardware | one NVIDIA A100 (80 GB) |
| Duration | 16 minutes for all four steps |
| Software | MRzero Core 1.6.0, PyPulseq 1.5.0.post1, PyTorch 2.14.1 with CUDA 12.6 |
| Settings | the defaults in [config.py](../mrisim/config.py): 128 × 128 matrix, 28,611 spins, 350 dummy pulses, SNR 30, seed 1234 |

| Folder | Contents | Scored images |
| :-- | :-- | :-: |
| [step1_reconstruction/](step1_reconstruction/) | three designs, every density compensation and smoothing window | 42 |
| [step2_b0/](step2_b0/) | off-resonance of 0, 50, 100 and 200 Hz | 216 |
| [step3_gradients/](step3_gradients/) | four levels of gradient delay and eddy currents, true and estimated parameters | 288 |
| [step4_motion/](step4_motion/) | head motion of 0, 1, 2 and 4 mm and degrees, linear and golden-angle order | 408 |
| [summary/](summary/summary.md) | the main tables of all steps in one place | |
| [seq/](seq/) | the pulse sequences, as Pulseq files | |
| [logs/](logs/) | the printed output of every step | |

The columns of the CSV files are explained in the [main README](../README.md#output-files).

## Make them again

```bash
python run_all.py                            # writes outputs/ in the same layout, needs a CUDA GPU
python -m steps.summary --dir results        # only the summary, from the CSV files in this folder
python tools/update_readme.py                # the tables of the main README
python tools/make_figures.py                 # the figures in docs/images/
```

The seeds are fixed, so a new run gives the same numbers, apart from the last digits, which depend on the hardware.
