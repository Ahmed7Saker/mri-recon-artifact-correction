# Results of the development session (20-21 Nov 2026)

All produced on CPU in the development environment, except where noted. Re-running the scripts on Colab
regenerates the same files in the repository root (those are not tracked); these copies are kept as the
reference results.

## final_results/
| Files | Content | Produced by |
| --- | --- | --- |
| `result1_*` | 3 designs vs ground truth with perfect spoiling (our engine) and real spoiling (MRzero PDG) | `step4b_pdg_vs_truth.py` + `final_result1.py` |
| `result2_*` | phase B: 49 runs, delay / eddy currents / slew limits, spiral slew redesign | `step5_imperfections.py` + `final_result2.py` |
| `result3_*` | phase A comparison: scan time, image quality, PSF, compute time | `final_result3.py` from `runs/` (includes the Colab A100 timings) |

## steps/
| File | Content |
| --- | --- |
| `step1_cartesian.png` | step 1: Cartesian end to end (NRMSE 0.15 %) |
| `step2_radial.png` | step 2: radial, three density compensations |
| `step3_spiral.png` | step 3: spiral, 20 interleaves at 1.25x FOV |
| `step4_comparison.csv/.png` | first version of step 4 (our engine on CPU, MRzero cross-check); same table as `runs/cpu_local/` |
| `step4b_pdg_vs_truth.csv/.png` | source of result 1 |
| `step5_results.csv`, `step5_images.npz` | source of result 2; copy them to the repo root to rebuild the result 2 plots without re-simulating |

## quicktest_iso_vs_pdg/
**Script test only**, not a final result: `step4c_iso_vs_pdg.py --quick` (128 x 128 phantom, CPU).
The metrics chart is from before a legend fix. Run the full version on the A100 for result 4.

## Known issue fixed after these runs
MRzero `isochromat_sim` (mode `iso`) placed spins at a random sub-voxel offset, shifting images by up to half
a voxel. Fixed in `mrisim/mr0_sim.py`. It did not affect any file above: results 1-3 use our engine or MRzero PDG.
