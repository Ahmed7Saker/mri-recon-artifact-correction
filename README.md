# Non-Cartesian MRI Simulation: Reconstruction and Imperfections

**Cartesian vs radial vs spiral MRI: how well each is reconstructed, how much three real-world imperfections
damage it, and whether those imperfections can be corrected.**

Team 3 (SBME 28): Medical Imaging I (SBE 4120) / Medical Imaging MRI (SBEG 473), Cairo University, Fall 2026.

A BrainWeb brain slice is scanned (in simulation) with three spoiled-gradient-echo designs written as real
PyPulseq sequences, simulated with **MRzero Core** on a GPU, reconstructed, and compared with a ground truth.
Then three imperfections are added, **B0 off-resonance**, **gradient delay + eddy currents**, and **head
motion**, and each is corrected for all three designs using only information a real scanner could measure.

> **Results:** the tables and figures come from the full Colab A100 run (MRzeroCore 1.6.0, 300 dummy pulses),
> currently stored in `results/previous_engine_a100/`. [How to run it again](#9-how-to-run).

---

## Contents

1. [Main findings](#1-main-findings)
2. [How the simulation works](#2-how-the-simulation-works)
3. [How results are measured](#3-how-results-are-measured)
4. [Step 1: the three reconstructions](#4-step-1-the-three-reconstructions)
5. [The three imperfections at a glance](#5-the-three-imperfections-at-a-glance)
6. [Step 2: B0 off-resonance](#6-step-2-b0-off-resonance)
7. [Step 3: gradient delay + eddy currents](#7-step-3-gradient-delay--eddy-currents)
8. [Step 4: head motion](#8-step-4-head-motion)
9. [How to run](#9-how-to-run)
10. [Project layout](#10-project-layout)
11. [Output files and their columns](#11-output-files-and-their-columns)
12. [References](#12-references)

---

## 1. Main findings

All numbers are **NRMSE errors in %** against the design's own ground truth (lower is better), clean data (no
noise), no smoothing, at the strongest level of each imperfection. Full tables are in sections 4-8.

| Imperfection | Design | No correction | Best correction | Ideal (true values) |
|---|---|---|---|---|
| none (reconstruction only) | Cartesian / radial / spiral | 0.11 / 0.44 / 0.80 | - | - |
| B0 off-resonance, 200 Hz | Cartesian | 0.99 | **0.38** (measured field map) | 0.39 |
| | radial | 1.32 | **0.67** | 0.68 |
| | spiral | 2.79 | **0.91** | 0.91 |
| Gradient delay + eddy currents, strong | Cartesian | 1.91 | **0.12** (calibration) | 0.11 |
| | radial | 31.43 | **0.74** | 0.67 |
| | spiral | 23.76 | **0.86** | 0.86 |
| Head motion, 4 mm / 4 deg | Cartesian | 12.13 | **0.76** (navigator) | 0.75 |
| | radial | 18.34 | **2.05** | 2.05 |
| | spiral | 15.95 | **1.53** | 1.53 |

- **Reconstruction:** all three designs are accurate without noise (below 1 %).
- **Each design has its own weak point:** spiral is hurt most by B0 (longest readout), radial most by gradient
  errors, with spiral close behind. Motion damages all three. Cartesian is almost immune to gradient errors.
- **All three imperfections can be fixed for all three designs**, to within 0.1 percentage points of the ideal at
  the strongest level, **as long as the right extra information is measured**: a field map (B0), a gradient
  calibration (delay + eddy), a navigator (motion).
- **Using the image data alone works only partly:** data-only gradient correction works for radial
  (31.43 % -> 2.47 %) but not for spiral (23.76 % -> 18.47 %) or Cartesian, and self-navigation cannot
  follow a large sudden head movement (radial 18.34 % -> 17.32 %).
- **Smoothing rarely helps:** at SNR 30 a mild window clearly helps only spiral (noisy 5.00 % -> 4.42 %).
  Strong (Hamming) smoothing always makes the error worse: it blurs more than it removes noise.

---

## 2. How the simulation works

```
PyPulseq sequence (.seq file) -> read k(t), timing -> MRzero simulation of the brain slice (GPU)
   -> (+ imperfection) (+ receiver noise) -> reconstruction (+ correction) (+ smoothing)
   -> compare with the ground truth: NRMSE, SSIM, PSNR
```

### Phantom
BrainWeb subject 05, axial slice 64 (proton density, T1 and T2 maps), from the MRzero-Core repository.
It is resampled to a **256 x 256 simulation grid** (one spin per voxel, about 28,000 spins), finer than the
**128 x 128 reconstruction grid**, so the simulation and the reconstruction never share a grid (this avoids
the "inverse crime", which would make results look too good).

### Scanner and sequence parameters (`mrisim/config.py`)
| Parameter | Value |
|---|---|
| Field of view / matrix | 220 mm / 128 x 128 (1.72 mm pixels) |
| Gradient hardware | 40 mT/m, 150 T/m/s, 10 us raster |
| Sequence | spoiled gradient echo, TR 10 ms, flip 15 deg, 300 dummy pulses to reach steady state, RF spoiling 117 deg |
| Readout | 10 us per k-space step, 2x oversampling |

### The three designs (`mrisim/sequences.py`)
| | Cartesian | Radial | Spiral |
|---|---|---|---|
| k-space path | 128 parallel lines | 201 spokes through the centre, angles 0-180 deg | 20 time-optimal spiral-out interleaves |
| Samples | 32,768 | 51,456 | 44,340 |
| Readout per TR | 1.27 ms | 1.27 ms | 3.77 ms |
| Echo time (TE) | 1.28 ms | 1.28 ms | 0.13 ms |
| Scan time (without dummies) | 1.28 s | 2.01 s | 0.20 s |
| Area of k-space covered | square | disk | disk |
| Reconstruction | inverse FFT | density compensation + gridding | density compensation + gridding |

Spiral interleaves are spaced for a 1.25x larger FOV, which pushes the spiral aliasing ring out of the image.

### `.seq` files
Every design is written as a **Pulseq `.seq` file**: an open, vendor-independent text file listing every RF
pulse, gradient and ADC event with exact timing. The same file could run on a real scanner with the Pulseq
interpreter. The simulator reads the k-space path and timing back from the file, so it only ever sees what a
scanner would play. They are regenerated on every run (`outputs/seq/`) and included in `results.zip`.

### MRzero Core simulation (`mrisim/mrzero.py`)

[MRzero Core 1.6.0](https://pypi.org/project/mrzerocore/1.6.0/) generates every scan. The adapter
converts the RF centres, flip angles, ADC times and k-space positions from PyPulseq into an
`mr0.Sequence`. Gradient moments are differences of successive positions in cycles/m, starting at
zero for each excitation. The same conversion accepts the actual path for gradient errors and the
rotated path for motion. Imaging and navigator samples stay in acquisition order.

`mr0.execute_graph` runs MRzero's `fid_graph` for perfectly spoiled GRE. The simulation starts
at thermal equilibrium and follows Bloch dynamics pulse by pulse through all 300 dummy excitations
and the imaging train. The signal can approach steady state naturally. No Ernst formula or
steady-state initialization is used. Each RF pulse acts as an instantaneous rotation, and perfect
spoiling discards residual transverse magnetization before the next excitation.

Each occupied BrainWeb voxel contributes one point spin with its PD, T1, T2 and optional
B0 in Hz. The model uses a uniform coil and omits diffusion and extra T2-prime decay.
The RF and receiver phases track each other. The adapter
removes MRzero's constant excitation phase so the existing inverse FFT and field-map sign still apply.

### Reconstruction (`mrisim/designs.py`, `gridding.py`, `dcf.py`)
- **Cartesian:** reshape the samples into a grid, inverse FFT.
- **Radial and spiral:** **density compensation (DCF)** weights each sample by the k-space area it represents
  (the centre is sampled much more densely), then **Kaiser-Bessel gridding** (2x oversampled grid, kernel
  width 4) moves the samples onto a grid, then FFT and deapodization. Written as sparse GPU matrices.
- DCFs compared in step 1: **ramp** (radial formula), **analytic** (spiral formula), **Voronoi** (geometric
  cell areas), **Pipe-Menon** (iterative; used in steps 2-4).
- No iterative reconstruction is used: this is deliberately the standard "gridding" approach.

### Noise
Complex Gaussian receiver noise is added to every sample, sized so the Cartesian image has **SNR 30** (mean
brain signal / noise standard deviation). The calibration uses the mean MRzero voxel magnitude immediately
after the first imaging excitation. All designs use the same receiver: noise per sample
grows with 1/sqrt(dwell time), so spiral (1.7 us dwell) gets more noise per sample than Cartesian and radial
(5 us). The noise uses fixed seeds, so every run gives the same numbers.

### Smoothing
A window on |k| applied to the data before the FFT/gridding, the same for all three designs:
| Name | Window |
|---|---|
| none | no window |
| mild | flat up to 70 % of the k-space radius, then a cosine taper to 0 at the edge (Tukey 0.3) |
| hamming | the classic Hamming window over all of k-space (strong) |

---

## 3. How results are measured

### The error numbers
Every table value is an **NRMSE in %** unless stated otherwise:

    NRMSE = || image - truth || / || truth || x 100 %

0 % means identical to the truth; **lower is better**. The CSV files also contain **SSIM** (1 = perfect)
and **PSNR** in dB (higher is better). Before comparing, the magnitude image is scaled to the truth by least
squares, because the simulator's absolute signal scale is arbitrary.

### Two ground truths: why tables show "a / b"
MRzero measures each voxel without spatial encoding at the design's TE after the 300 dummy pulses.
This fixes the ideal contrast at the first imaging excitation. With 300 dummies even the slowest tissue
(CSF, T1 4.16 s) is within 0.02 % of steady state, so later TRs match it. We band-limit this
image in two ways for the metrics.

| | own truth (number before "/") | common truth (number after "/") |
|---|---|---|
| What | the best image **this design** can give: square k-space for Cartesian, **disk** for radial and spiral | full square k-space at each design’s TE |
| Shows | the error of the reconstruction or the imperfection only | a fair comparison of all designs against one reference |

For Cartesian both numbers are always equal. For radial and spiral the second is slightly higher, because a
disk misses the corners of the square k-space (a little fine detail).

### Clean and noisy
- **clean** = no noise: shows the error of the reconstruction or the imperfection alone.
- **noisy** = with receiver noise (SNR 30): realistic. Noise alone gives an error of a few percent, so no
  corrected value can go below that.

### Columns in the imperfection tables
| Column | Meaning |
|---|---|
| uncorrected | the imperfection is present and nothing is done: the normal reconstruction |
| corrected / calibrated / data-only / navigator / self-nav | real corrections: they use only measured data, never the true values (explained per step) |
| ideal | corrected with the **true** values the simulation used. Impossible on a real scanner: only the target |

A correction close to **ideal** is as good as possible; close to **uncorrected** means it did not help.

---

## 4. Step 1: the three reconstructions

`steps/step1_reconstruction.py`. No imperfection: how good is each reconstruction, and does smoothing help?

### Error of every density compensation (NRMSE own / common, %, no smoothing)
| Design | DCF | Clean | Noisy | Image SNR |
|---|---|---|---|---|
| Cartesian | FFT (none needed) | 0.11 / 0.11 | 4.09 / 4.09 | 29.5 |
| Radial | ramp | 3.27 / 3.67 | 4.39 / 4.70 | 42.3 |
| Radial | Voronoi | 3.27 / 3.67 | 4.39 / 4.70 | 42.4 |
| Radial | Pipe-Menon | 0.44 / 1.72 | 2.97 / 3.39 | 40.3 |
| Spiral | analytic | 0.91 / 1.90 | 5.10 / 5.36 | 24.1 |
| Spiral | Voronoi | 0.68 / 1.83 | 4.89 / 5.17 | 24.9 |
| Spiral | Pipe-Menon | 0.80 / 1.88 | 5.00 / 5.26 | 24.5 |

*Image SNR* is not an error: signal / noise, higher is better.

### Effect of smoothing (NRMSE own, %; Cartesian FFT, radial and spiral Pipe-Menon)
| Design | Clean: none / mild / hamming | Noisy: none / mild / hamming | Image SNR: none / mild / hamming |
|---|---|---|---|
| Cartesian | 0.11 / 2.88 / 5.69 | 4.09 / 4.05 / 5.89 | 29.5 / 40.9 / 73.9 |
| Radial | 0.44 / 2.29 / 5.46 | 2.97 / 3.07 / 5.52 | 40.3 / 55.7 / 121.4 |
| Spiral | 0.80 / 2.43 / 5.65 | 5.00 / 4.42 / 5.90 | 24.5 / 32.3 / 66.0 |

![Step 1](results/previous_engine_a100/step1_reconstruction/step1_images.png)

**Findings**
- Without noise all three are accurate: Cartesian 0.11 %, radial 0.44 %, spiral 0.80 %.
- For radial, **Pipe-Menon is clearly best** (0.44 % against 3.27 % for ramp and Voronoi). For spiral the three are
  close; Voronoi is slightly the lowest (0.68 %).
- **Radial has the lowest error with noise** (2.97 %; it has the most samples); **spiral the highest** (5.00 %; shortest
  scan, fastest sampling).
- **Smoothing trades noise for blur.** It always raises the SNR, but with noise the mild window clearly lowers the
  error only for spiral (5.00 % -> 4.42 %). Hamming is always worse.

---

## 5. The three imperfections at a glance

### Why these three imperfections
| Imperfection | Why it matters in real MRI | Sources |
|---|---|---|
| **Head motion** | The most common source of artifacts in clinical MRI. One clinical study found significant motion artifacts in 7.5 % of outpatient and 29.4 % of inpatient / emergency exams, with sequences repeated in about 20 % of exams, at an estimated cost of about $115,000 per scanner per year. Reviews describe it as a problem with "many partial solutions" and no single fix. | Andre et al. 2015; Zaitsev et al. 2015; Godenschweger et al. 2016 |
| **B0 off-resonance** | Field inhomogeneity from tissue susceptibility (air / tissue boundaries) is unavoidable. Non-Cartesian trajectories with long readouts, especially spiral, are much more sensitive to it than Cartesian imaging; poor off-resonance behaviour is named as a main obstacle to wider use of spiral. | Schenck 1996; Haskell, Nielsen, Noll 2023; Block & Frahm 2005 |
| **Gradient delay + eddy currents** | For Cartesian imaging these errors only add a harmless phase, but for radial and spiral they put samples at the wrong k-space positions (streaks, blur). Gradient deviations are named as a main practical difficulty of spiral imaging, and many correction methods exist because they are so common. | Block & Frahm 2005; Peters et al. 2003; Duyn et al. 1998; Vannesjo et al. 2013 |

### Overview

| | B0 off-resonance | Gradient delay + eddy currents | Head motion |
|---|---|---|---|
| **What it is** | the magnetic field is not uniform (air/tissue boundaries, imperfect shimming): spins precess at a slightly wrong frequency | the gradient chain plays the waveforms late and distorted, so k-space is sampled at the wrong positions | the head shifts and rotates during the scan |
| **How it is simulated** | each spin gets the field of a realistic map (0-200 Hz peak) in the MRzero simulation | the demanded gradients pass through a per-axis model (delay + short and long eddy terms); the MRzero simulation uses the resulting actual k-space path | each TR uses the rotated k-space path R^T k and the phase exp(-i 2 pi k.d): exact for rigid in-plane motion |
| **Effect: Cartesian** | small shift and blur | almost none from the delay; mild blur from eddy currents | ghosts along the phase-encode direction |
| **Effect: radial** | blur | severe blur and streaks | streaks |
| **Effect: spiral** | **strongest** blur (longest readout) | severe blur and swirl | blur and rings |
| **Correction (same idea for all 3 designs)** | frequency-segmented reconstruction with a **measured field map** | **(A) calibration scan + model fit**, **(B) data only** | **navigator** for all; **self-navigation** for radial and spiral as a comparison |
| **Extra information needed** | a 2-echo field-map scan | a gradient calibration measurement (once per scanner) | a navigator readout in every TR |
| **Does the correction know the size beforehand?** | no: measured | no: (A) fitted to a noisy measurement, (B) estimated from data | no: estimated from the navigators / data |

---

## 6. Step 2: B0 off-resonance

`steps/step2_b0.py`, `mrisim/b0.py`

**Simulation.** A smooth field map: one strong susceptibility hot spot and two weaker ones near the edge of
the head (like the sinuses and ear canals) plus a linear and quadratic shim residual, scaled to a peak of
0, 50, 100 or 200 Hz (at 3 T, 1 ppm = 128 Hz). Every spin gets the field at its own position, so near the hot
spots the 4 spins of one image pixel dephase (signal loss that no correction can bring back).

**Measurement of the field map (what the correction uses).** A separate Cartesian scan, run twice with echo
times 2 ms apart, simulated with the same field and its **own noise**. The field is the phase difference
divided by the echo spacing; it is masked, smoothed inside the head and extended outside.

**Correction.** Frequency-segmented reconstruction (multi-frequency interpolation): the data are demodulated
at frequencies every 10 Hz across the map, reconstructed each time, and every pixel takes the image made at its
own frequency. The same method for all three designs, only the reconstruction inside differs.

### Results (NRMSE own, %, no smoothing)
| Design | Peak | Clean: uncorrected | corrected | ideal | Noisy: uncorrected | corrected | ideal |
|---|---|---|---|---|---|---|---|
| Cartesian | 0 Hz | 0.11 | 0.11 | 0.11 | 4.05 | 4.05 | 4.05 |
|  | 50 Hz | 0.27 | 0.14 | 0.15 | 4.08 | 4.07 | 4.07 |
|  | 100 Hz | 0.51 | 0.22 | 0.22 | 4.05 | 4.03 | 4.03 |
|  | 200 Hz | 0.99 | 0.38 | 0.39 | 4.20 | 4.10 | 4.10 |
| Radial | 0 Hz | 0.44 | 0.44 | 0.44 | 3.00 | 3.00 | 3.00 |
|  | 50 Hz | 0.54 | 0.46 | 0.46 | 2.99 | 2.98 | 2.98 |
|  | 100 Hz | 0.76 | 0.51 | 0.51 | 3.03 | 2.97 | 2.97 |
|  | 200 Hz | 1.32 | 0.67 | 0.68 | 3.26 | 3.05 | 3.05 |
| Spiral | 0 Hz | 0.80 | 0.80 | 0.80 | 5.04 | 5.03 | 5.04 |
|  | 50 Hz | 0.87 | 0.80 | 0.80 | 5.05 | 5.03 | 5.03 |
|  | 100 Hz | 1.32 | 0.82 | 0.82 | 5.12 | 4.98 | 4.98 |
|  | 200 Hz | 2.79 | 0.91 | 0.91 | 5.69 | 5.01 | 5.01 |

![Field maps](results/previous_engine_a100/step2_b0/step2_field_maps.png)
![Step 2](results/previous_engine_a100/step2_b0/step2_images.png)

**Findings**
- **Spiral is the most sensitive** (0.80 % -> 2.79 % at 200 Hz): its readout is 3x longer, so the wrong frequency
  acts 3x longer. Radial and Cartesian lose less.
- **Correctable:** with the measured map, corrected = ideal for all three, so the map is accurate enough
  (rms error 1.2 Hz clean, 1.4 Hz noisy at 200 Hz). The result stays 0.1-0.3 points above the error without B0.
- With noise the effect is partly hidden by the noise; spiral still gains 5.69 % -> 5.01 %.

---

## 7. Step 3: gradient delay + eddy currents

`steps/step3_gradients.py`, `mrisim/gradient_system.py`

**Simulation (both together, as one imperfect gradient system).** Per axis, the played gradient is the
demanded one delayed, minus eddy currents (every gradient change induces an opposing field decaying with
0.1 ms and 1 ms time constants). x and y differ, as on real hardware.

| Level | Delay x / y | Eddy, short term (0.1 ms) x / y | Eddy, long term (1 ms) x / y |
|---|---|---|---|
| none | 0 / 0 us | - | - |
| mild | 1.0 / 0.6 us | 0.20 / 0.15 % | 0.10 / 0.08 % |
| moderate | 2.5 / 1.5 us | 0.40 / 0.30 % | 0.25 / 0.20 % |
| strong | 5.0 / 3.0 us | 0.80 / 0.60 % | 0.50 / 0.40 % |

**Correction A: calibration scan.** Done once per scanner: test gradients (4 triangles, 3 trapezoids) are
played on each axis and the played gradient is measured (as with a field camera), with measurement noise. A
delay + two-eddy-term model is fitted to the measurement, and it predicts the actual k-space path of any
sequence. Example (strong): fitted delay x 5.02 us (true 5), eddy 0.773 % @ 0.107 ms (true 0.8 % @ 0.1 ms).

**Correction B: data only, no calibration.** Estimated from the scan itself with a simpler model (per-axis
delays + one eddy term with an assumed 1 ms time constant):
- radial: the delay of every spoke from the phase slope of its projection, fitted per axis; then autofocus
  for the eddy strength;
- Cartesian and spiral: autofocus over (delay, eddy strength), then over the x and y delays separately:
  trial reconstructions, keep the sharpest (lowest entropy). Every trial is reconstructed with its own
  Pipe-Menon weights. The archived run reused the planned path's weights for every trial, which steered the
  spiral search to 1.15 us on both axes (true 5 / 3 us) and gave its 18.31 % data-only error.
- Cartesian: a delay shared by every readout line only adds a phase ramp, so a magnitude-sharpness search
  cannot see it; Cartesian data-only therefore stays close to uncorrected.

Cartesian with the planned path uses the FFT; every corrected path is off the grid and uses gridding.

### Results (NRMSE own, %, no smoothing)
| Design | Level | Clean: uncorrected | calibrated (A) | data-only (B) | ideal | Noisy: uncorrected | calibrated (A) | data-only (B) | ideal |
|---|---|---|---|---|---|---|---|---|---|
| Cartesian | none | 0.11 | 0.12 | 0.14 | 0.14 | 4.09 | 4.09 | 4.08 | 4.09 |
|  | mild | 0.40 | 0.11 | 0.42 | 0.11 | 4.08 | 4.06 | 4.07 | 4.06 |
|  | moderate | 0.97 | 0.10 | 0.98 | 0.09 | 4.14 | 4.05 | 4.13 | 4.04 |
|  | strong | 1.91 | 0.12 | 1.92 | 0.11 | 4.45 | 4.09 | 4.45 | 4.09 |
| Radial | none | 0.44 | 0.44 | 0.44 | 0.44 | 2.97 | 2.98 | 2.97 | 2.97 |
|  | mild | 5.04 | 0.71 | 0.74 | 0.57 | 5.92 | 3.10 | 3.09 | 3.05 |
|  | moderate | 14.05 | 0.61 | 1.35 | 0.61 | 14.36 | 2.98 | 3.22 | 2.98 |
|  | strong | 31.43 | 0.74 | 2.47 | 0.67 | 31.53 | 3.06 | 3.85 | 3.04 |
| Spiral | none | 0.80 | 0.81 | 0.82 | 0.80 | 5.00 | 5.00 | 5.05 | 5.00 |
|  | mild | 5.44 | 0.80 | 4.24 | 0.80 | 7.24 | 5.00 | 6.41 | 5.00 |
|  | moderate | 12.81 | 0.81 | 9.69 | 0.81 | 13.60 | 4.99 | 10.76 | 4.99 |
|  | strong | 23.76 | 0.86 | 18.47 | 0.86 | 24.07 | 4.97 | 18.93 | 4.97 |

![Step 3](results/previous_engine_a100/step3_gradients/step3_images.png)

**Findings**
- **Radial and spiral are badly damaged** (31.43 % and 23.76 % at the strong level); **Cartesian barely**
  (1.91 %), because a delay shifts every Cartesian line the same way, which does not blur the image.
- **Calibration (A) fixes it** for all designs and levels, at or close to ideal.
- **Data-only (B) works for radial** (thanks to the phase-slope delay estimate) but **not for spiral or
  Cartesian**: autofocus did not find the eddy currents (it estimated 0 % at every level). Here the image alone
  was not enough, which is why a calibration is useful.

---

## 8. Step 4: head motion

`steps/step4_motion.py`, `mrisim/motion.py`

**Simulation.** Rigid in-plane motion: a slow drift plus one sudden movement at 55 % of the scan, peak
shift = peak rotation = 0, 1, 2, 4 (mm and degrees). The pose is constant within a TR and changes between TRs.
The simulation is exact for rigid in-plane motion. The same motion pattern is stretched over each design's
scan, so the designs are compared by how they order k-space, not by how long they scan.

**Navigator (main correction, all three designs).** All three sequences get the same **orbital navigator**:
a 1.28 ms circular readout at 6 k-space steps from the centre after every imaging readout. The magnitude of
the navigator rotates with the head and ignores shifts, which gives the rotation; the remaining phase gives the
shift. Motion is measured relative to the first TR, then the data are corrected (phase for the shift, rotated
k-space path for the rotation) and reconstructed by gridding.

**Self-navigation (comparison, radial and spiral).** No extra readout: every spoke or interleave passes the
k-space centre and is compared with a reference image at trial rotations and shifts, iterating 3 times.

### Results (NRMSE own, %, no smoothing)
| Design | Motion | Clean: uncorrected | navigator | self-nav | ideal | Noisy: uncorrected | navigator | self-nav | ideal |
|---|---|---|---|---|---|---|---|---|---|
| Cartesian | 0 | 0.11 | 0.12 | - | 0.14 | 4.12 | 4.18 | - | 4.11 |
|  | 1 mm/deg | 5.15 | 0.32 | - | 0.31 | 6.52 | 4.12 | - | 4.08 |
|  | 2 mm/deg | 8.28 | 0.46 | - | 0.45 | 9.21 | 4.21 | - | 4.16 |
|  | 4 mm/deg | 12.13 | 0.76 | - | 0.75 | 12.83 | 4.19 | - | 4.17 |
| Radial | 0 | 0.44 | 0.44 | 0.81 | 0.44 | 2.96 | 3.01 | 3.07 | 2.96 |
|  | 1 mm/deg | 7.13 | 0.60 | 6.20 | 0.60 | 7.74 | 3.06 | 6.51 | 3.02 |
|  | 2 mm/deg | 12.03 | 1.00 | 10.89 | 1.00 | 12.39 | 3.13 | 11.25 | 3.08 |
|  | 4 mm/deg | 18.34 | 2.05 | 17.32 | 2.05 | 18.57 | 3.63 | 17.63 | 3.56 |
| Spiral | 0 | 0.80 | 0.80 | 1.59 | 0.80 | 4.97 | 5.24 | 5.25 | 4.97 |
|  | 1 mm/deg | 6.22 | 0.86 | 3.63 | 0.85 | 7.99 | 5.20 | 6.45 | 5.02 |
|  | 2 mm/deg | 10.44 | 1.01 | 7.52 | 1.01 | 11.59 | 5.20 | 9.03 | 5.11 |
|  | 4 mm/deg | 15.95 | 1.53 | 13.92 | 1.53 | 16.70 | 5.23 | 14.82 | 5.18 |

"-" = self-navigation is not possible for Cartesian (its lines do not all pass the k-space centre).

![Step 4](results/previous_engine_a100/step4_motion/step4_images.png)
![Motion estimates](results/previous_engine_a100/step4_motion/step4_motion.png)

**Findings**
- **Motion damages all three designs** (12-18 % at 4 mm / 4 deg).
- **The navigator fixes all three**, equal to ideal within 0.01 percentage points without noise.
- **Self-navigation fails** for a large sudden movement with these orderings (radial 18.34 % -> 17.32 %, spiral
  15.95 % -> 13.92 %): the reference image mixes the head positions before and after the movement. It helps
  spiral partly when the motion is small (6.22 % -> 3.63 % at 1 mm / 1 deg).
- The navigator costs almost nothing when the head does not move. With noise it costs most for spiral
  (4.97 % -> 5.24 %), because small false motion estimates are corrected too.

---


## 9. How to run

### Study cases and present a demo

From the repository root, use the same Python environment as the simulator.

```bash
python -m pip install -r requirements.txt
python simulator_viewer.py
```

The viewer opens at [localhost](http://127.0.0.1:8765/). Use `--port 8766` for another port or
`--no-browser` to start just the server. Keep the server running while using the viewer.

- **Case studies** opens with spiral reconstruction. Choose a trajectory and adjust the scan settings.
  The two image menus let you compare the reference, reconstruction, corrections and available maps.
  Click an image to enlarge it. Cycle through 1×, 2× and 4× zoom and move across either image to inspect
  the same location on both. The displayed phantom is BrainWeb subject 05, axial slice 64.
- **Playback** shows selected imaging shots after 300 dummy excitations. For reconstruction and B₀, the
  reconstruction or uncorrected image builds up. For gradients and motion, the corrected image builds up.
  The other image stays fixed. The metric strip always describes the final reconstruction or primary
  correction against the design's own reference. Scan time excludes setup and calibration.
- **Compare results** reads the batch CSVs, preferring local outputs. These can differ from the full
  simulation if the batch used quick mode. The original figures show fixed examples from each experiment.
  **Inspect live scan** opens the same configuration with pulse waveforms or the motion trace.
- **Present** (P) hides study controls. Use **Play tour** to reset to the four presets and play them
  in order. The arrow keys change cases, Space plays or pauses the scan, F toggles full screen where
  supported, and Esc exits. The tour loads spiral reconstruction, 200 Hz spiral off-resonance,
  strong radial gradient errors and 4 mm / 4° Cartesian motion.
- **Export** saves a 1920 × 1080 PNG with the two selected final images or a silent eight-second WebM
  with the standard pair for the case. Keep the tab visible while recording. Video export requires
  a browser with WebM MediaRecorder and canvas capture.

The first run of each case needs CUDA and is saved in `outputs/viewer_cache/`, so it replays at once later.
To replay a case on a computer without a GPU, gzip its cache file into `viewer/demos/<key>.json.gz`, where
`<key>` is the code at the end of the cache file's name. The viewer checks `outputs/viewer_cache/` first.
New configurations require CUDA unless you explicitly enable the slow CPU path described below.
To refresh a cached case, use **Recompute** in Live scan and reload the viewer.

### On Colab (recommended: A100 or L4 GPU)
1. On your computer, from the project folder:

        python make_colab_bundle.py

   This makes `colab_bundle.zip` (code + phantom, about 19 MB).
2. Open `notebooks/run_on_colab.ipynb` in Colab, choose **Runtime > Change runtime type > GPU** (A100 or
   L4), then **Runtime > Run all**.
3. Upload `colab_bundle.zip` when cell 2 asks. Nothing else needs uploading.
4. The last cell downloads `results.zip`. Leave `QUICK = False` for the full experiment.
5. Unzip `results.zip` into `results/mrzero_a100/`, so that `results/mrzero_a100/summary/summary.md` exists.
   The figures in this README and the viewer's **Compare results** read that folder.

   If a step fails, whatever finished is still downloaded and the last cell then reports the failure.
   The notebook installs dependencies from `requirements.txt` and uses a fresh folder for each upload.

### Locally (needs a CUDA GPU)
    pip install -r requirements.txt
    python run_all.py                     # all steps + summary -> outputs/ and results.zip
    python -m steps.step2_b0              # or one step at a time

### Quick script test without a GPU
    MRISIM_ALLOW_CPU=1 python run_all.py --quick

`--quick` uses a smaller phantom and fewer cases: it only checks that the code runs. Its numbers are **not
results**. Run scripts from the repository root.

---

## 10. Project layout

### Folders
| Folder | What it is |
|---|---|
| `mrisim/` | the simulator library (sequences, MRzero simulation, reconstruction, imperfections, corrections) |
| `steps/` | the four steps + summary: the scripts you run |
| `data/` | the BrainWeb phantom |
| `notebooks/` | `run_on_colab.ipynb`: runs everything on a Colab GPU |
| `results/previous_engine_a100/` | the full Colab A100 run (MRzero, 300 dummy pulses) shown in this README |
| `results/mrzero_a100/` | where to unzip `results.zip` from a new run (see section 9); the viewer loads it first |
| `outputs/` | *not in the repository; appears when you run the code*: where the scripts write. Copy a finished run to `results/<name>/` to keep it. `--quick` test runs also write here. |

Never kept in the repository (regenerated): `outputs/`, `results.zip`, `colab_bundle.zip`, `*.seq` in the root.

### Files
| File | Contents |
|---|---|
| `mrisim/config.py` | all shared parameters |
| `mrisim/phantom.py` | BrainWeb slice on the simulation grid; square or disk filtering of MRzero voxel magnitudes |
| `mrisim/sequences.py` | PyPulseq sequences: Cartesian, radial, spiral; field-map second echo; orbital navigator |
| `mrisim/seq_io.py` | `.seq` file -> k(t), ADC times, pulse times, flip angles, TE |
| `mrisim/mrzero.py` | MRzero sequence and phantom conversion, signal and voxel measurements |
| `mrisim/gridding.py` | Kaiser-Bessel gridding as sparse GPU matrices |
| `mrisim/dcf.py` | density compensation: ramp, spiral analytic, Voronoi, Pipe-Menon |
| `mrisim/recon.py` | Cartesian inverse FFT |
| `mrisim/designs.py` | the three designs in one place: build, simulate, noise, smoothing windows, reconstruction |
| `mrisim/metrics.py` | NRMSE, SSIM, PSNR against both truths; image SNR |
| `mrisim/b0.py` | true field map, field-map measurement, frequency-segmented correction |
| `mrisim/gradient_system.py` | delay + eddy model, calibration fit, phase-slope and autofocus estimation |
| `mrisim/motion.py` | rigid-motion simulation, navigator and self-navigation estimation, correction |
| `mrisim/device.py` | GPU selection (CPU only with `MRISIM_ALLOW_CPU=1`) |
| `steps/step1_reconstruction.py` ... `step4_motion.py` | the four steps (each one's docstring explains it in detail) |
| `steps/summary.py` | builds `summary.csv` and `summary.md` from the step results |
| `steps/common.py` | shared options, CSV writing, figures |
| `run_all.py` | runs all steps, saves logs, makes `results.zip` |
| `make_colab_bundle.py` | makes `colab_bundle.zip` for Colab |
| `data/subject05.npz` | BrainWeb phantom (from the MRzero-Core repository) |

---

## 11. Output files and their columns

`outputs/` and `results.zip` have the same layout.

| Folder | Files |
|---|---|
| `step1_reconstruction/` | `step1_results.csv`, `step1_images.png` |
| `step2_b0/` | `step2_results.csv`, `step2_field_maps.png`, `step2_images.png` |
| `step3_gradients/` | `step3_results.csv`, `step3_estimates.csv` (true vs estimated parameters), `step3_images.png` |
| `step4_motion/` | `step4_results.csv`, `step4_images.png`, `step4_motion.png` (true vs estimated motion) |
| `summary/` | `summary.csv`, `summary.md` (all main tables) |
| `logs/` | the printed output of every step |
| `seq/` | the `.seq` sequence files used |

### CSV columns
| Column | Meaning |
|---|---|
| `design` | cartesian, radial or spiral |
| `dcf` (step 1) | density compensation: fft, ramp, analytic, voronoi, pipe-menon |
| `peak_hz` / `level` / `motion_mm_deg` | severity of the imperfection (steps 2 / 3 / 4) |
| `noise` | clean or noisy |
| `smoothing` | none, mild or hamming |
| `state` | uncorrected, corrected, calibrated, data-only, navigator, self-nav or ideal |
| `nrmse_own_pct`, `nrmse_common_pct` | NRMSE in % vs own / common truth (lower is better) |
| `ssim_own`, `ssim_common` | structural similarity (1 = perfect) |
| `psnr_own_db`, `psnr_common_db` | peak signal-to-noise ratio in dB (higher is better) |
| `image_snr` (step 1) | mean brain signal / noise standard deviation of the image |
| `TE_ms`, `readout_ms`, `scan_s` | echo time, readout per TR, scan time |
| `field_map_rms_err_hz` (step 2) | error of the measured field map inside the head |
| `traj_err_rms_dk` (step 3) | RMS error of the k-space path used, in k-space steps |
| `est_delay_x_us`, `est_delay_y_us`, `est_eddy_pct` (step 3) | parameters found by the data-only correction |
| `rot_err_rms_deg`, `shift_err_rms_mm` (step 4) | RMS error of the estimated rotation and shift |

---

## 12. References

- Andre JB, Bresnahan BW, Mossa-Basha M, et al. Toward quantifying the prevalence, severity, and cost associated with patient motion during clinical MR examinations. *J Am Coll Radiol* 2015;12(7):689-695.
- Zaitsev M, Maclaren J, Herbst M. Motion artifacts in MRI: a complex problem with many partial solutions. *J Magn Reson Imaging* 2015;42(4):887-901. [PMC4517972](https://pmc.ncbi.nlm.nih.gov/articles/PMC4517972/)
- Godenschweger F, et al. Motion correction in MRI of the brain. *Phys Med Biol* 2016;61(5):R32-R56. doi:10.1088/0031-9155/61/5/R32. [PMC4930872](https://pmc.ncbi.nlm.nih.gov/articles/PMC4930872)
- Schenck JF. The role of magnetic susceptibility in magnetic resonance imaging: MRI magnetic compatibility of the first and second kinds. *Med Phys* 1996;23(6):815-850. doi:10.1118/1.597854
- Haskell MW, Nielsen JF, Noll DC. Off-resonance artifact correction for MRI: a review. *NMR Biomed* 2023;36(5):e4867. [arXiv:2205.01028](https://arxiv.org/abs/2205.01028)
- Block KT, Frahm J. Spiral imaging: a critical appraisal. *J Magn Reson Imaging* 2005;21(6):657-668.
- Duyn JH, Yang Y, Frank JA, van der Veen JW. Simple correction method for k-space trajectory deviations in MRI. *J Magn Reson* 1998;132(1):150-153. doi:10.1006/jmre.1998.1396
- Layton KJ et al. Pulseq: a rapid and hardware-independent pulse sequence prototyping framework. *Magn Reson Med* 2017.
- Ravi KS, Geethanath S, Vaughan JT. PyPulseq: a Python package for MRI pulse sequence design. *J Open Source Softw* 2019.
- Cocosco CA et al. BrainWeb: online interface to a 3D MRI simulated brain database. *NeuroImage* 1997.
- Pipe JG, Menon P. Sampling density compensation in MRI: rationale and an iterative numerical solution. *Magn Reson Med* 1999.
- Hoge RD, Kwan RK, Pike GB. Density compensation functions for spiral MRI. *Magn Reson Med* 1997.
- Beatty PJ, Nishimura DG, Pauly JM. Rapid gridding reconstruction with a minimal oversampling ratio. *IEEE Trans Med Imaging* 2005.
- Man LC, Pauly JM, Macovski A. Multifrequency interpolation for fast off-resonance correction. *Magn Reson Med* 1997.
- Vannesjo SJ et al. Gradient system characterization by impulse response measurements with a dynamic field camera. *Magn Reson Med* 2013.
- Peters DC, Derbyshire JA, McVeigh ER. Centering the projection reconstruction trajectory: reducing gradient delay errors. *Magn Reson Med* 2003.
- Fu ZW et al. Orbital navigator echoes for motion measurements in magnetic resonance imaging. *Magn Reson Med* 1995.
- Atkinson D et al. Automatic correction of motion artifacts in magnetic resonance images using an entropy focus criterion. *IEEE Trans Med Imaging* 1997.
- [MRzero Core](https://github.com/MRsources/MRzero-Core) provides the simulator and the BrainWeb phantom file `subject05.npz`.
