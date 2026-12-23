<h1 align="center">MRI Artifacts and Their Correction</h1>

<p align="center"><strong>Cartesian, radial and spiral reconstruction, from pulse sequence to corrected image</strong></p>

<p align="center">
  <a href="https://github.com/Ahmed7Saker/mri-recon-artifact-correction/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/Ahmed7Saker/mri-recon-artifact-correction/actions/workflows/tests.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-257de0"></a>
  <a href="requirements.txt"><img alt="Python 3.10 or newer" src="https://img.shields.io/badge/python-3.10%2B-257de0"></a>
  <a href="https://colab.research.google.com/github/Ahmed7Saker/mri-recon-artifact-correction/blob/main/notebooks/run_on_colab.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
</p>

![Cartesian, radial and spiral sampling above the same brain slice, half uncorrected and half corrected](docs/images/hero.png)

An MRI scanner is never perfect: the main field is not uniform, the gradient coils play their waveforms late and
distorted, and patients move. Each of these leaves its own **artifact** in the image, and how strong it is depends on the
way the scanner samples the data. This project answers three questions for **Cartesian, radial and spiral** MRI:

1. How accurate is each reconstruction when nothing goes wrong?
2. How much damage does each real-world error do to each of them?
3. Can the damage be repaired, using only what a real scanner can measure?

The whole chain is in this repository: pulse sequences written as Pulseq files, a Bloch simulation of a brain slice with
[MRzero Core](https://github.com/MRsources/MRzero-Core), gridding reconstruction written from scratch for the GPU, three
artifacts at several strengths, a correction for each of them, and 954 images scored against a known ground truth.

## Results at a glance

Error of the image (NRMSE in %, lower is better) at the strongest level of each artifact, uncorrected → corrected:

<!-- table: headline -->
| Artifact, and what corrects it | Design | No noise | Ideal | Noisy | Ideal |
| :-- | :-: | :-: | :-: | :-: | :-: |
| **B0 off-resonance, 200 Hz**<br>measured field map | Cartesian | 0.99 → **0.38** | 0.39 | 4.20 → **4.10** | 4.10 |
|  | Radial | 1.32 → **0.67** | 0.68 | 3.26 → **3.04** | 3.05 |
|  | Spiral | 2.79 → **0.91** | 0.91 | 5.69 → **5.01** | 5.01 |
| **Gradient delay + eddy currents, strong**<br>calibration scan | Cartesian | 1.91 → **0.12** | 0.11 | 4.45 → **4.09** | 4.09 |
|  | Radial | 31.43 → **0.74** | 0.67 | 31.53 → **3.06** | 3.04 |
|  | Spiral | 23.76 → **0.86** | 0.86 | 24.07 → **4.97** | 4.97 |
| **Head motion, 4 mm and 4°**<br>orbital navigator | Cartesian | 12.13 → **0.76** | 0.75 | 12.83 → **4.19** | 4.17 |
|  | Radial | 18.34 → **2.05** | 2.05 | 18.57 → **3.63** | 3.56 |
|  | Spiral | 15.95 → **1.53** | 1.53 | 16.70 → **5.23** | 5.18 |
<!-- end table -->

*No noise* shows the artifact alone, *noisy* adds receiver noise (SNR 30). *Ideal* is the same correction with the true
field, gradients or motion, which no real scanner knows: it is the target, not a method.

- **Each sampling pattern has its own weak point.** Field errors hurt spiral most, because its readout is three times
  longer. Gradient errors ruin radial and spiral and barely touch Cartesian. Motion damages all three.
- **All three artifacts can be repaired in all three designs** once the right extra measurement is made: a field map, a
  gradient calibration or a motion navigator. At the strongest level every correction ends within 0.1 percentage points
  of the ideal one.
- **The image data alone can go a long way, but not all the way.** Without any calibration scan, the gradient error of
  radial drops from 31.43 % to 2.16 % and that of spiral from 23.76 % to 4.98 %. Without a navigator, radial motion
  correction works only if the spokes are acquired in golden-angle order (14.76 % → 3.56 %).

## Contents

1. [How it works](#1-how-it-works)
2. [Step 1: three reconstructions](#2-step-1-three-reconstructions)
3. [The three artifacts](#3-the-three-artifacts)
4. [Step 2: B0 off-resonance](#4-step-2-b0-off-resonance)
5. [Step 3: gradient delay and eddy currents](#5-step-3-gradient-delay-and-eddy-currents)
6. [Step 4: head motion](#6-step-4-head-motion)
7. [Run it](#7-run-it)
8. [The viewer](#8-the-viewer)
9. [Repository guide](#9-repository-guide)
10. [Limitations](#10-limitations)
11. [References](#11-references)
12. [Authors, licence and citation](#12-authors-licence-and-citation)

## 1. How it works

```mermaid
flowchart LR
    A["Pulse sequence<br/>(PyPulseq .seq file)"] --> B["k-space path<br/>and timing"]
    B --> C["Bloch simulation<br/>of a brain slice<br/>(MRzero Core, GPU)"]
    X["Artifact:<br/>field map, gradient errors<br/>or head motion"] -.-> C
    C --> D["Receiver<br/>noise"]
    D --> E["Reconstruction<br/>(FFT or gridding)"]
    M["What a scanner can measure:<br/>field map, calibration,<br/>navigator"] -.-> E
    E --> F["Score against<br/>the ground truth"]
```

### The phantom

The object is axial slice 64 of the [BrainWeb](https://brainweb.bic.mni.mcgill.ca/) head (subject 05), with maps of proton
density, T1 and T2. It is resampled to a 256 × 256 grid with one spin per voxel, 28,611 spins in all. The images are
reconstructed on 128 × 128 pixels, so the simulation and the reconstruction never share a grid. Sharing one would hide
errors and make the results look better than they are (the "inverse crime").

### The pulse sequences

All three designs are RF-spoiled [[15]](#11-references) gradient-echo sequences with the same contrast settings: TR 10 ms, flip
angle 15°, field of view 220 mm, 128 × 128 matrix (1.72 mm pixels). They respect real hardware limits (40 mT/m,
150 T/m/s, 10 µs raster).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/designs-dark.png">
  <img alt="k-space trajectories and pulse sequence diagrams of the three designs" src="docs/images/designs-light.png">
</picture>

*Top: the k-space path of each design, one shot in orange. Bottom: the RF pulse, gradients and data acquisition (ADC) of
that shot.*

| | Cartesian | Radial | Spiral |
| :-- | :-: | :-: | :-: |
| k-space path | 128 parallel lines | 201 spokes through the centre | 20 interleaves, from the centre outwards |
| ADC samples | 32,768 | 51,456 | 44,340 |
| Readout in every TR | 1.28 ms | 1.28 ms | 3.77 ms |
| Echo time (TE) | 1.28 ms | 1.28 ms | 0.13 ms |
| Imaging time | 1.28 s | 2.01 s | 0.20 s |
| Covered k-space | square | disk | disk |
| Reconstruction | inverse FFT | density compensation + gridding | density compensation + gridding |

- The spiral is time-optimal: it runs as fast as the gradient limits allow, with a margin of 5 %. Its turns are spaced for
  a 1.25 times larger field of view, which pushes the aliasing ring out of the image.
- 350 dummy pulses come before the first measurement. They bring even the slowest tissue (CSF, T1 4.16 s) to within
  0.004 % of its steady state.
- Every sequence is written with PyPulseq [[22]](#11-references) and saved as a [Pulseq](https://pulseq.github.io/) `.seq` file
  [[21]](#11-references), an open format that real scanners can play. The simulator reads the k-space path and the timing
  back from that file, so it only sees what a scanner would play.

### The signal simulation

[MRzero Core](https://pypi.org/project/MRzeroCore/1.6.0/) [[17]](#11-references) follows the magnetisation of every spin through
every RF pulse, starting from thermal equilibrium, so the approach to steady state comes out of the simulation and not from
a formula. The signal is the sum over all spins, each with its own relaxation and, in step 2, its own frequency offset:

```math
s(t) = \sum_j m_j(t)\; e^{-i 2\pi\, \mathbf{k}(t)\cdot \mathbf{r}_j}\; e^{-i 2\pi\, \Delta f_j\, t}
```

where *t* is the time since the last RF pulse. Gradient errors change the path **k**(t), and head motion changes both the
path and the phase of the signal.

### The reconstruction

- **Cartesian:** the samples already lie on a grid, so an inverse FFT gives the image.
- **Radial and spiral:** every sample is weighted by the area of k-space it stands for (*density compensation*), spread
  onto a two times finer grid with a Kaiser-Bessel kernel four grid points wide (*gridding* [[11, 12]](#11-references)),
  transformed by an FFT and divided by the image of the kernel. The gridding is written as sparse matrices that run on the
  GPU.

Four density compensations are included: the *ramp* formula for radial, an *analytic* formula for spiral
[[13, 14]](#11-references), *Voronoi* cell areas, and the iterative *Pipe-Menon* method [[10]](#11-references). No iterative or
learned image reconstruction is used: plain gridding shows each artifact as it is.

### Noise and smoothing

Complex Gaussian noise is added to every sample, sized so that the Cartesian image has an SNR of 30 (mean brain signal
divided by the standard deviation of the noise). All designs share this receiver. The noise per sample grows as
1/√(dwell time), so spiral, which samples every 1.7 µs instead of every 5 µs, gets noisier samples. The seeds are fixed, so
every run gives the same numbers.

Smoothing means a window on the k-space data before the reconstruction: *none*, *mild* (flat up to 70 % of the k-space
radius, then a cosine taper to zero) or *Hamming* (strong).

### How an image is scored

```math
\mathrm{NRMSE} = \frac{\lVert\, a\,|I| - T \,\rVert}{\lVert T \rVert} \times 100\,\%
```

*I* is the reconstructed image, *T* the ground truth, and *a* a least-squares factor, because the overall signal scale is
arbitrary. The CSV files also hold SSIM and PSNR. There are two ground truths, both made from the simulated signal of every
voxel at the echo time of the design:

- **own truth:** what this design can give at best, square k-space for Cartesian and a disk for radial and spiral. It
  isolates the error of the reconstruction or the artifact. Tables use it unless they say otherwise.
- **common truth:** full square k-space for all three. It adds the detail that a disk cannot see, for a fair comparison
  between designs.

## 2. Step 1: three reconstructions

*How accurate is each reconstruction when nothing goes wrong?* Code: [step1_reconstruction.py](steps/step1_reconstruction.py)

![Ground truth, clean, noisy and smoothed reconstructions of the three designs, with error maps](results/step1_reconstruction/step1_images.png)

**Density compensation** (no smoothing):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/step1-density-dark.png">
  <img alt="Error of every density compensation, without and with noise" src="docs/images/step1-density-light.png">
</picture>

<!-- table: step1-density -->
| Design | Density compensation | No noise: own truth | common truth | Noisy: own truth | common truth | SSIM (no noise) | Image SNR |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Cartesian | none needed (FFT) | 0.11 | 0.11 | 4.09 | 4.09 | 1.000 | 29.5 |
| Radial | ramp | 3.27 | 3.67 | 4.39 | 4.70 | 0.709 | 42.3 |
| Radial | Voronoi | 3.27 | 3.67 | 4.39 | 4.70 | 0.709 | 42.4 |
| Radial | Pipe-Menon | 0.43 | 1.72 | 2.97 | 3.39 | 0.996 | 40.3 |
| Spiral | analytic | 0.91 | 1.90 | 5.10 | 5.36 | 0.992 | 24.1 |
| Spiral | Voronoi | 0.68 | 1.83 | 4.89 | 5.17 | 0.998 | 24.9 |
| Spiral | Pipe-Menon | 0.80 | 1.88 | 5.00 | 5.26 | 0.978 | 24.5 |
<!-- end table -->

**Smoothing** (Cartesian with FFT, radial and spiral with Pipe-Menon):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/step1-smoothing-dark.png">
  <img alt="Error against the strength of the smoothing window, without and with noise" src="docs/images/step1-smoothing-light.png">
</picture>

<!-- table: step1-smoothing -->
| Design | No noise: none | mild | Hamming | Noisy: none | mild | Hamming | Image SNR: none | mild | Hamming |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Cartesian | 0.11 | 2.88 | 5.69 | 4.09 | 4.05 | 5.88 | 29.5 | 40.9 | 73.9 |
| Radial | 0.43 | 2.29 | 5.46 | 2.97 | 3.07 | 5.52 | 40.3 | 55.7 | 121.4 |
| Spiral | 0.80 | 2.42 | 5.66 | 5.00 | 4.42 | 5.90 | 24.5 | 32.3 | 66.0 |
<!-- end table -->

**Findings**

- Without noise all three reconstructions are accurate, with errors below 1 %.
- For radial the choice of density compensation matters: Pipe-Menon reaches 0.43 %, the ramp and Voronoi weights stay at
  3.27 %. For spiral the three methods are close, and Voronoi is slightly ahead (0.68 %). Steps 2 to 4 use Pipe-Menon for
  both, so that they share one method.
- With noise, radial has the lowest error (2.97 %) because it spends the most time collecting data, and spiral the highest
  (5.00 %) because it spends the least.
- Smoothing always raises the SNR, but it trades noise for blur. The mild window clearly pays off only for noisy spiral
  data (5.00 % → 4.42 %). The Hamming window makes the error larger in every case.

## 3. The three artifacts

| | B0 off-resonance | Gradient delay + eddy currents | Head motion |
| :-- | :-- | :-- | :-- |
| **What goes wrong** | The field is not uniform, mostly near air and bone, so spins precess at a slightly wrong frequency | The gradients arrive late and distorted, so the data are sampled at the wrong k-space positions | The head shifts and rotates during the scan |
| **Cartesian** | small shift and blur | mild blur | ghosts along the phase-encode direction |
| **Radial** | blur | severe shading and streaks | streaks |
| **Spiral** | the strongest blur | severe shading and blur | blur and rings |
| **Extra measurement** | two-echo field map | calibration scan, once per scanner | navigator readout in every TR |
| **Correction** | reconstruct at many frequencies, and take every pixel at its own | reconstruct on the path that was really played | undo the shift and rotation of every shot |
| **From the data alone** | - | phase slope of the spokes, autofocus | self-navigation |

Why these three:

- **Motion** is one of the most common artifacts in clinical MRI. One hospital found significant motion artifacts in 7.5 %
  of outpatient and 29.4 % of inpatient and emergency exams, and estimated the cost at about $115,000 per scanner per
  year [[1]](#11-references). A well-known review calls it "a complex problem with many partial solutions"
  [[2, 3]](#11-references).
- **Off-resonance** comes from the tissue itself and cannot be avoided [[4]](#11-references). Trajectories with long
  readouts, spiral above all, are much more sensitive to it than Cartesian imaging [[5, 6]](#11-references).
- **Gradient errors** are mostly harmless for Cartesian imaging but misplace the samples of radial and spiral scans, which
  is why many correction methods exist for them [[6, 7, 8, 9]](#11-references).

Every artifact is simulated at several strengths. Every correction uses only measured data and never sees the true values.

## 4. Step 2: B0 off-resonance

*Code: [step2_b0.py](steps/step2_b0.py), [b0.py](mrisim/b0.py)*

**The artifact.** The field map has one strong hot spot and two weaker ones near the edge of the head, like the sinuses
and ear canals, plus a smooth shim error. It is scaled to a peak of 0, 50, 100 or 200 Hz (at 3 T, 1 ppm is 128 Hz). Every
spin gets the field at its own position. A wrong frequency shifts the signal along a Cartesian readout and blurs radial and
spiral images, the more the longer the readout.

**The measurement.** A Cartesian scan is repeated with an echo time 2 ms longer, with the same field and its own noise. The
phase difference between the two images gives the field, which is then masked, smoothed and extended beyond the head:

```math
\Delta f(\mathbf{r}) = -\frac{\angle\left(I_2(\mathbf{r})\, I_1^*(\mathbf{r})\right)}{2\pi\,\Delta T_E}
```

![True field map, measured field map and measurement error](results/step2_b0/step2_field_maps.png)

**The correction.** Multiplying the data by $e^{+i2\pi f t}$ cancels the off-resonance of every spin at frequency *f*. The
image is reconstructed this way for frequencies 10 Hz apart, and every pixel is taken from the image at its own measured
frequency (*frequency-segmented reconstruction* [[16]](#11-references)). The method is the same for all three designs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/step2-errors-dark.png">
  <img alt="Error against peak off-resonance for the three designs, uncorrected, corrected and ideal" src="docs/images/step2-errors-light.png">
</picture>

*No noise. The corrected and the ideal curves lie on top of each other.*

<!-- table: step2 -->
| Design | Peak | No noise: not corrected | corrected | ideal | Noisy: not corrected | corrected | ideal |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Cartesian | 0 Hz | 0.11 | **0.11** | 0.11 | 4.05 | **4.05** | 4.05 |
|  | 50 Hz | 0.27 | **0.14** | 0.14 | 4.08 | **4.07** | 4.07 |
|  | 100 Hz | 0.51 | **0.22** | 0.22 | 4.05 | **4.03** | 4.03 |
|  | 200 Hz | 0.99 | **0.38** | 0.39 | 4.20 | **4.10** | 4.10 |
| Radial | 0 Hz | 0.43 | **0.43** | 0.43 | 3.00 | **3.00** | 3.00 |
|  | 50 Hz | 0.54 | **0.46** | 0.46 | 2.99 | **2.98** | 2.98 |
|  | 100 Hz | 0.76 | **0.51** | 0.51 | 3.02 | **2.97** | 2.97 |
|  | 200 Hz | 1.32 | **0.67** | 0.68 | 3.26 | **3.04** | 3.05 |
| Spiral | 0 Hz | 0.80 | **0.80** | 0.80 | 5.04 | **5.03** | 5.04 |
|  | 50 Hz | 0.87 | **0.80** | 0.80 | 5.05 | **5.03** | 5.03 |
|  | 100 Hz | 1.32 | **0.82** | 0.82 | 5.12 | **4.98** | 4.98 |
|  | 200 Hz | 2.79 | **0.91** | 0.91 | 5.69 | **5.01** | 5.01 |
<!-- end table -->

![Uncorrected, corrected and ideal images at 200 Hz with noise, and their error maps](results/step2_b0/step2_images.png)

**Findings**

- Spiral suffers most (0.80 % → 2.79 % at 200 Hz). Its readout is three times longer, so the wrong frequency acts three
  times longer.
- The correction with the measured map is as good as the ideal one for all three designs. The map is accurate to 1.2 Hz
  rms without noise and 1.4 Hz with noise, at a peak of 200 Hz.
- 0.1 to 0.3 percentage points remain at 200 Hz, also with the true map, so the measurement is not to blame. Where the
  field is steep, it also stretches the image locally, which changes the brightness (by up to 2 % for Cartesian).
  Frequency-segmented reconstruction puts the signal back in its place but does not correct that.
- With noise, most of the effect hides below the noise, but spiral still gains (5.69 % → 5.01 %).

## 5. Step 3: gradient delay and eddy currents

*Code: [step3_gradients.py](steps/step3_gradients.py), [gradient_system.py](mrisim/gradient_system.py)*

**The artifact.** On each axis the gradient that is really played is the demanded one, arriving late by τ, minus eddy
currents: every change of the gradient induces an opposing field that decays with a short (0.1 ms) and a long (1 ms) time
constant. The k-space path is the integral of what was played:

```math
G_\mathrm{played}(t) = G(t-\tau) - \sum_{n=1}^{2} \alpha_n \int_0^t \frac{dG(t'-\tau)}{dt'}\, e^{-(t-t')/T_n}\, dt',
\qquad \mathbf{k}(t) = \bar\gamma \int_0^t \mathbf{G}_\mathrm{played}(t')\, dt'
```

| Level | Delay x / y | Short eddy term x / y | Long eddy term x / y |
| :-- | :-: | :-: | :-: |
| none | 0 / 0 µs | - | - |
| mild | 1.0 / 0.6 µs | 0.20 / 0.15 % | 0.10 / 0.08 % |
| moderate | 2.5 / 1.5 µs | 0.40 / 0.30 % | 0.25 / 0.20 % |
| strong | 5.0 / 3.0 µs | 0.80 / 0.60 % | 0.50 / 0.40 % |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/gradient-errors-dark.png">
  <img alt="Centre of k-space with the demanded and the really played sample positions" src="docs/images/gradient-errors-light.png">
</picture>

*The centre of k-space at the strong level. Every Cartesian line shifts by the same amount, which only adds a phase ramp to
the image. Every radial spoke shifts along its own direction, so the spokes no longer meet in the centre.*

**Correction A: calibration scan.** Seven test gradients (four triangles, three trapezoids) are played on each axis and
the resulting gradient is measured with noise, as with a field camera [[9]](#11-references). A model with one delay and two
eddy-current terms is fitted to the measurement. It then predicts the path of any sequence, and the image is gridded on
that path. At the strong level the fit returns delays of 5.02 / 3.01 µs (true: 5 / 3 µs).

**Correction B: data only.** No calibration: the parameters come from the scan itself, with a simpler model of one delay
per axis and one eddy-current term.

- *Radial:* a shifted spoke has a phase ramp across its projection. The slope gives the delay of every spoke, and a fit
  over all spokes gives the delay of each axis.
- *Cartesian and spiral:* autofocus. The image is reconstructed for many trial values, and the sharpest one (lowest
  entropy [[19]](#11-references)) wins. Every trial path gets its own density weights.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/step3-errors-dark.png">
  <img alt="Error against the level of the gradient errors for the three designs" src="docs/images/step3-errors-light.png">
</picture>

*No noise. For Cartesian the data-only curve lies on the uncorrected one.*

<!-- table: step3 -->
| Design | Level | No noise: not corrected | calibrated | data only | ideal | Noisy: not corrected | calibrated | data only | ideal |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Cartesian | none | 0.11 | **0.12** | 0.14 | 0.14 | 4.09 | **4.09** | 4.08 | 4.09 |
|  | mild | 0.40 | **0.11** | 0.42 | 0.11 | 4.08 | **4.06** | 4.07 | 4.06 |
|  | moderate | 0.97 | **0.10** | 0.98 | 0.09 | 4.14 | **4.04** | 4.13 | 4.04 |
|  | strong | 1.91 | **0.12** | 1.92 | 0.11 | 4.45 | **4.09** | 4.45 | 4.09 |
| Radial | none | 0.43 | **0.43** | 0.43 | 0.43 | 2.97 | **2.98** | 2.97 | 2.97 |
|  | mild | 5.04 | **0.71** | 0.74 | 0.57 | 5.92 | **3.10** | 3.08 | 3.05 |
|  | moderate | 14.05 | **0.61** | 1.16 | 0.60 | 14.36 | **2.98** | 3.19 | 2.98 |
|  | strong | 31.43 | **0.74** | 2.16 | 0.67 | 31.53 | **3.06** | 3.73 | 3.04 |
| Spiral | none | 0.80 | **0.81** | 1.23 | 0.80 | 5.00 | **5.00** | 6.22 | 5.00 |
|  | mild | 5.44 | **0.80** | 1.79 | 0.80 | 7.24 | **5.00** | 6.66 | 5.00 |
|  | moderate | 12.81 | **0.81** | 2.83 | 0.81 | 13.60 | **4.99** | 7.37 | 4.99 |
|  | strong | 23.76 | **0.86** | 4.98 | 0.86 | 24.07 | **4.97** | 8.36 | 4.97 |
<!-- end table -->

![Uncorrected, calibrated, data-only and ideal images at the strong level with noise](results/step3_gradients/step3_images.png)

RMS error of the k-space path used for the reconstruction, at the strong level, in steps of the k-space grid:

<!-- table: step3-path -->
| Design | Not corrected | Calibrated: no noise | noisy | Data only: no noise | noisy |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Cartesian | 0.680 | 0.004 | 0.004 | 0.868 | 0.857 |
| Radial | 0.572 | 0.003 | 0.003 | 0.134 | 0.140 |
| Spiral | 1.106 | 0.004 | 0.004 | 0.286 | 0.358 |
<!-- end table -->

**Findings**

- Gradient errors ruin radial (31.43 %) and spiral (23.76 %) and hardly touch Cartesian (1.91 %).
- The calibration scan repairs all three designs at every level. The remaining path error is below 0.01 k-space steps.
- The data-only correction removes most of the error for radial (2.16 %) and spiral (4.98 %). It finds the spiral delays
  almost exactly (5.07 / 2.96 µs), but neither design recovers the eddy currents: radial hides them in longer delays
  (6.74 / 4.38 µs) and spiral misses them.
- It has a price when nothing is wrong: on perfect gradients, autofocus makes spiral slightly worse (0.80 % → 1.23 %).
- For Cartesian it does not work. A delay shared by all lines does not change the magnitude image, so there is nothing for
  autofocus to see.

## 6. Step 4: head motion

*Code: [step4_motion.py](steps/step4_motion.py), [motion.py](mrisim/motion.py)*

**The artifact.** The head drifts slowly and makes one sudden movement after 55 % of the scan, up to a peak shift of 0, 1,
2 or 4 mm and a peak rotation of 0, 1, 2 or 4°. The pose changes from shot to shot. If the head is rotated by
$R_p$ and shifted by $\mathbf{d}_p$ during shot *p*, the scanner measures

```math
s_p(\mathbf{k}) = S\left(R_p^T \mathbf{k}\right)\, e^{-i 2\pi\, \mathbf{k}\cdot\mathbf{d}_p}
```

where *S* is the k-space of the head at rest. Once the pose is known, the phase undoes the shift, the rotated path undoes
the rotation, and gridding makes the image.

**Orbital navigator** [[18]](#11-references). After the imaging readout of every shot, the sequence reads a small circle
around the centre of k-space (radius 6 steps, 1.28 ms). It fits into the idle time of the TR, so the scan takes no longer.
The magnitude on the circle turns with the head and gives the rotation. The remaining phase gives the shift.

**Self-navigation.** No extra readout: every spoke and interleave passes the centre of k-space, so it can be compared with
a reference image that improves from one iteration to the next. This works only if the acquisition order is right:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/golden-angle-dark.png">
  <img alt="21 successive spokes in linear order and in golden-angle order" src="docs/images/golden-angle-light.png">
</picture>

In linear order, each direction of k-space is seen only once, at one moment of the scan. The reference image contains that
same spoke, so it always agrees with "no motion". In golden-angle order [[20]](#11-references) the angles are the same, but
every stretch of time covers all directions, and a moved spoke disagrees with its neighbours.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/step4-errors-dark.png">
  <img alt="Error against the size of the motion for the three designs" src="docs/images/step4-errors-light.png">
</picture>

*No noise. Uncorrected, navigator and ideal are the scans in linear order.*

Without noise:

<!-- table: step4-clean -->
| Design | Motion | Not corrected | Navigator | Self-navigation | Ideal | Golden-angle order: not corrected | self-navigation | ideal |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Cartesian | 0 mm, 0° | 0.11 | **0.12** | - | 0.14 | - | - | - |
|  | 1 mm, 1° | 5.16 | **0.32** | - | 0.31 | - | - | - |
|  | 2 mm, 2° | 8.28 | **0.46** | - | 0.45 | - | - | - |
|  | 4 mm, 4° | 12.13 | **0.76** | - | 0.75 | - | - | - |
| Radial | 0 mm, 0° | 0.43 | **0.44** | 0.81 | 0.43 | 0.43 | **0.47** | 0.43 |
|  | 1 mm, 1° | 7.13 | **0.60** | 6.20 | 0.60 | 6.26 | **2.56** | 2.69 |
|  | 2 mm, 2° | 12.03 | **0.99** | 10.89 | 0.99 | 10.01 | **1.86** | 1.86 |
|  | 4 mm, 4° | 18.34 | **2.05** | 17.32 | 2.05 | 14.76 | **3.56** | 3.43 |
| Spiral | 0 mm, 0° | 0.80 | **0.80** | 1.59 | 0.80 | 0.80 | **0.84** | 0.80 |
|  | 1 mm, 1° | 6.22 | **0.86** | 3.63 | 0.85 | 7.00 | **2.77** | 1.63 |
|  | 2 mm, 2° | 10.44 | **1.01** | 7.52 | 1.01 | 11.80 | **5.61** | 3.08 |
|  | 4 mm, 4° | 15.95 | **1.53** | 13.92 | 1.53 | 18.07 | **10.08** | 6.07 |
<!-- end table -->

With noise (SNR 30):

<!-- table: step4-noisy -->
| Design | Motion | Not corrected | Navigator | Self-navigation | Ideal | Golden-angle order: not corrected | self-navigation | ideal |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Cartesian | 0 mm, 0° | 4.12 | **4.18** | - | 4.11 | - | - | - |
|  | 1 mm, 1° | 6.52 | **4.12** | - | 4.08 | - | - | - |
|  | 2 mm, 2° | 9.21 | **4.21** | - | 4.16 | - | - | - |
|  | 4 mm, 4° | 12.83 | **4.19** | - | 4.17 | - | - | - |
| Radial | 0 mm, 0° | 2.96 | **3.01** | 3.07 | 2.96 | 2.98 | **2.99** | 2.98 |
|  | 1 mm, 1° | 7.74 | **3.06** | 6.51 | 3.02 | 6.92 | **3.76** | 3.71 |
|  | 2 mm, 2° | 12.39 | **3.13** | 11.25 | 3.08 | 10.43 | **3.46** | 3.40 |
|  | 4 mm, 4° | 18.57 | **3.63** | 17.63 | 3.56 | 15.07 | **4.48** | 4.21 |
| Spiral | 0 mm, 0° | 4.97 | **5.24** | 5.25 | 4.97 | 4.99 | **5.00** | 4.99 |
|  | 1 mm, 1° | 7.99 | **5.20** | 6.45 | 5.02 | 8.57 | **5.66** | 5.23 |
|  | 2 mm, 2° | 11.59 | **5.20** | 9.03 | 5.11 | 12.83 | **6.96** | 5.90 |
|  | 4 mm, 4° | 16.70 | **5.23** | 14.82 | 5.18 | 18.73 | **10.66** | 7.83 |
<!-- end table -->

Cartesian has no self-navigation: its lines do not all pass the centre of k-space.

![Uncorrected, navigator, self-navigation and ideal images at 4 mm and 4 degrees with noise](results/step4_motion/step4_images.png)

![True and estimated motion over the scan](results/step4_motion/step4_motion.png)

*True and estimated head pose at the largest motion, in linear order, with noise.*

RMS error of the estimated pose at 4 mm and 4°, with noise:

<!-- table: step4-poses -->
| Design | Navigator | Self-navigation, linear order | Self-navigation, golden-angle order |
| :-- | :-: | :-: | :-: |
| Cartesian | 0.04° / 0.03 mm | - | - |
| Radial | 0.07° / 0.03 mm | 2.30° / 1.10 mm | 0.18° / 0.12 mm |
| Spiral | 0.09° / 0.07 mm | 2.33° / 1.66 mm | 1.16° / 0.43 mm |
<!-- end table -->

**Findings**

- Motion damages all three designs, by 12 % to 18 % at the largest level.
- The navigator repairs all three. It finds the pose to better than 0.1° and 0.1 mm (rms), and the images come within 0.1
  percentage points of the ideal correction.
- Self-navigation in linear order fails: 17.32 % remain for radial and 13.92 % for spiral.
- Golden-angle order makes it work for radial (14.76 % → 3.56 %), with no extra measurement at all.
- For spiral it helps only partly (18.07 % → 10.08 %). With 20 interleaves there is little data at any moment, and the
  corrected turns end up unevenly spaced: even the true motion leaves 6.07 %.
- When the head does not move, the navigator costs almost nothing without noise. With noise, small false movements cost
  spiral 0.3 percentage points.

<details>
<summary><strong>More metrics: SSIM and PSNR of every correction at the strongest level</strong></summary>

With noise, no smoothing, against the own truth. SSIM is averaged over the whole image, and the noise in the empty
background, more than half of the pixels, pulls it down.

<!-- table: quality -->
| Artifact | Design | SSIM: not corrected | corrected | ideal | PSNR (dB): not corrected | corrected | ideal |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **B0 off-resonance** | Cartesian | 0.700 | 0.701 | 0.701 | 34.6 | 34.8 | 34.8 |
|  | Radial | 0.760 | 0.761 | 0.761 | 36.6 | 37.1 | 37.1 |
|  | Spiral | 0.654 | 0.660 | 0.660 | 31.8 | 32.9 | 32.9 |
| **Gradient errors** | Cartesian | 0.699 | 0.698 | 0.698 | 34.1 | 34.8 | 34.8 |
|  | Radial | 0.453 | 0.756 | 0.759 | 16.9 | 37.1 | 37.2 |
|  | Spiral | 0.436 | 0.662 | 0.662 | 19.2 | 32.9 | 32.9 |
| **Head motion** | Cartesian | 0.597 | 0.695 | 0.696 | 24.9 | 34.6 | 34.7 |
|  | Radial | 0.526 | 0.748 | 0.749 | 21.4 | 35.6 | 35.8 |
|  | Spiral | 0.484 | 0.653 | 0.654 | 22.4 | 32.5 | 32.6 |
<!-- end table -->

</details>

## 7. Run it

The full study needs an NVIDIA GPU. It took 16 minutes on an A100 (80 GB).

**In the browser (no installation).** Open the [Colab notebook](https://colab.research.google.com/github/Ahmed7Saker/mri-recon-artifact-correction/blob/main/notebooks/run_on_colab.ipynb),
choose a GPU under *Runtime > Change runtime type*, and run all cells. The last cell downloads `results.zip`.

**On your own computer** (Python 3.10 or newer):

```bash
git clone https://github.com/Ahmed7Saker/mri-recon-artifact-correction.git
cd mri-recon-artifact-correction
python -m pip install -r requirements.txt

python run_all.py                    # the four steps and the summary
python -m steps.step2_b0             # or one step at a time
```

On Windows, first install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/), because
`pip` installs the CPU build there by default. The results are written to `outputs/` and packed into `results.zip`.

**Without a GPU**, test that everything runs on a small phantom with fewer cases. The numbers are not results:

```bash
python run_all.py --quick --cpu
```

**Tests:**

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

They check the sequences against the hardware limits, the gridding against the exact Fourier sum, every correction on an
object with a known image, the MRzero simulation against the closed-form signal of a spoiled gradient echo, the viewer, and
that every table in this README matches the CSV files.

## 8. The viewer

![The viewer: radial scan with gradient errors, uncorrected and calibrated](docs/images/viewer.png)

```bash
python -m viewer                     # opens http://127.0.0.1:8765
```

A local web app for exploring the study and presenting it:

| Tab | What it does |
| :-- | :-- |
| **Case studies** | One case per step. Pick a design, a severity, noise and smoothing, and watch k-space fill up while the image forms. Compare any two images side by side with a shared zoom. *Present* turns the four cases into a slide show, and *Export* saves an image or a short clip. |
| **Live scan** | Any combination of design, artifact, severity, noise and reconstruction, shown shot by shot: the k-space path, the image so far, the pulse waveforms or the motion, and all final images. |
| **Phantom** | The tissue maps and ground truths of the scanned slice, and how the dummy pulses bring each tissue to its steady state. |
| **Sequences** | Every `.seq` file of the study as a pulse diagram with its k-space path. You can open your own files too. |
| **Pulse designer** | Draw a k-space path, see the gradients it needs, check them against the hardware limits, export a `.seq` file or scan the phantom with it. |

The viewer needs no web framework and no build step. New scans need a CUDA GPU (or `--cpu` and patience) and are cached, so
they replay at once. The published results, the `.seq` files and the designer also work without one. Keys: `P` present, `←` `→` change case, `Space` play, `F` full screen, `Esc` leave.

## 9. Repository guide

```text
mrisim/        the library
  config.py            all shared parameters
  sequences.py         Cartesian, radial and spiral sequences in PyPulseq, orbital navigator
  seq_io.py            .seq file -> k-space path and timing
  designs.py           the three designs, every ADC sample indexed by shot
  phantom.py           BrainWeb slice, spins and ground-truth images
  mrzero.py            signal simulation with MRzero Core
  noise.py             receiver noise with fixed seeds
  gridding.py          Kaiser-Bessel gridding as sparse GPU matrices, Pipe-Menon weights
  dcf.py               ramp, analytic and Voronoi density compensation
  recon.py             inverse FFT and gridding reconstruction, smoothing windows
  b0.py                field map: model, measurement, frequency-segmented correction
  gradient_system.py   delay and eddy currents: model, calibration fit, data-only estimate
  motion.py            head motion: simulation, navigator, self-navigation, correction
  metrics.py           NRMSE, SSIM, PSNR, image SNR, entropy
steps/         the four experiments and the summary
viewer/        the web viewer
tests/         the test suite
tools/         draw the README figures, fill the README tables
notebooks/     the Colab notebook
data/          the brain phantom, its source and terms
results/       the published run: tables, figures, .seq files and logs
docs/images/   the README figures
run_all.py     all steps, the summary, and results.zip
```

### Output files

`outputs/` (your own run) and [results/](results/README.md) (the published run) have the same layout:

| Folder | Files |
| :-- | :-- |
| `step1_reconstruction/` | `step1_results.csv`, `step1_images.png` |
| `step2_b0/` | `step2_results.csv`, `step2_field_maps.png`, `step2_images.png` |
| `step3_gradients/` | `step3_results.csv`, `step3_estimates.csv` (true and estimated parameters), `step3_images.png` |
| `step4_motion/` | `step4_results.csv`, `step4_images.png`, `step4_motion.png` |
| `summary/` | `summary.csv`, `summary.md`: the main tables of all steps |
| `seq/`, `logs/` | the `.seq` files, and the printed output of every step |

<details>
<summary><strong>Columns of the CSV files</strong></summary>

| Column | Meaning |
| :-- | :-- |
| `design` | cartesian, radial or spiral |
| `dcf` (step 1) | density compensation: fft, ramp, analytic, voronoi or pipe-menon |
| `peak_hz`, `level`, `motion_mm_deg` | strength of the artifact in steps 2, 3 and 4 |
| `noise` | clean or noisy (SNR 30) |
| `smoothing` | none, mild or hamming |
| `state` | uncorrected; corrected, calibrated, data-only, navigator or self-nav; ideal; the same with "golden" for golden-angle order |
| `nrmse_own_pct`, `nrmse_common_pct` | NRMSE in % against the own and the common truth |
| `ssim_own`, `ssim_common` | structural similarity (1 is perfect) |
| `psnr_own_db`, `psnr_common_db` | peak signal-to-noise ratio in dB |
| `image_snr` (step 1) | mean brain signal divided by the standard deviation of the image noise |
| `TE_ms`, `readout_ms`, `scan_s` | echo time, readout of one shot, imaging time |
| `field_map_rms_err_hz` (step 2) | error of the measured field map inside the head |
| `traj_err_rms_dk` (step 3) | RMS error of the k-space path used, in k-space steps |
| `est_delay_x_us`, `est_delay_y_us`, `est_eddy_pct` (step 3) | what the data-only correction found |
| `rot_err_rms_deg`, `shift_err_rms_mm` (step 4) | RMS error of the estimated rotation and shift |

</details>

## 10. Limitations

- Everything is simulated: one slice of one digital brain, one receive coil, no measurement on a real scanner.
- RF pulses act instantly and on the whole object, and the spoiling is perfect. T2′ decay and diffusion are left out. To
  scan a slice on a real scanner, the sequences would need a slice-selective pulse.
- The artifacts are studied one at a time. In a real scan they come together.
- The gradient errors follow a linear model per axis, and the calibration fits a model of the same form. Real gradient
  systems also have cross terms and more time constants, so a real calibration would be somewhat less accurate.
- Motion is rigid and stays inside the slice. The same movement is stretched over each scan, so the designs are compared by
  the order in which they fill k-space. A real 0.2 s spiral scan would simply see less motion.
- The reconstruction is plain gridding. Iterative methods could handle uneven sampling better, for example after motion
  correction in golden-angle order.

## 11. References

**The artifacts**

1. Andre JB, Bresnahan BW, Mossa-Basha M, et al. Toward quantifying the prevalence, severity, and cost associated with
   patient motion during clinical MR examinations. *J Am Coll Radiol* 2015;12(7):689-695. [doi](https://doi.org/10.1016/j.jacr.2015.03.007)
2. Zaitsev M, Maclaren J, Herbst M. Motion artifacts in MRI: a complex problem with many partial solutions.
   *J Magn Reson Imaging* 2015;42(4):887-901. [doi](https://doi.org/10.1002/jmri.24850)
3. Godenschweger F, Kägebein U, Stucht D, et al. Motion correction in MRI of the brain. *Phys Med Biol*
   2016;61(5):R32-R56. [doi](https://doi.org/10.1088/0031-9155/61/5/R32)
4. Schenck JF. The role of magnetic susceptibility in magnetic resonance imaging: MRI magnetic compatibility of the first
   and second kinds. *Med Phys* 1996;23(6):815-850. [doi](https://doi.org/10.1118/1.597854)
5. Haskell MW, Nielsen JF, Noll DC. Off-resonance artifact correction for MRI: a review. *NMR Biomed* 2023;36(5):e4867.
   [doi](https://doi.org/10.1002/nbm.4867)
6. Block KT, Frahm J. Spiral imaging: a critical appraisal. *J Magn Reson Imaging* 2005;21(6):657-668.
   [doi](https://doi.org/10.1002/jmri.20320)
7. Duyn JH, Yang Y, Frank JA, van der Veen JW. Simple correction method for k-space trajectory deviations in MRI.
   *J Magn Reson* 1998;132(1):150-153. [doi](https://doi.org/10.1006/jmre.1998.1396)
8. Peters DC, Derbyshire JA, McVeigh ER. Centering the projection reconstruction trajectory: reducing gradient delay
   errors. *Magn Reson Med* 2003;50(1):1-6. [doi](https://doi.org/10.1002/mrm.10501)
9. Vannesjo SJ, Haeberlin M, Kasper L, et al. Gradient system characterization by impulse response measurements with a
   dynamic field camera. *Magn Reson Med* 2013;69(2):583-593. [doi](https://doi.org/10.1002/mrm.24263)

**The methods**

10. Pipe JG, Menon P. Sampling density compensation in MRI: rationale and an iterative numerical solution. *Magn Reson Med*
    1999;41(1):179-186.
11. Beatty PJ, Nishimura DG, Pauly JM. Rapid gridding reconstruction with a minimal oversampling ratio. *IEEE Trans Med
    Imaging* 2005;24(6):799-808. [doi](https://doi.org/10.1109/TMI.2005.848376)
12. Jackson JI, Meyer CH, Nishimura DG, Macovski A. Selection of a convolution function for Fourier inversion using
    gridding. *IEEE Trans Med Imaging* 1991;10(3):473-478. [doi](https://doi.org/10.1109/42.97598)
13. Hoge RD, Kwan RK, Pike GB. Density compensation functions for spiral MRI. *Magn Reson Med* 1997;38(1):117-128.
    [doi](https://doi.org/10.1002/mrm.1910380117)
14. Meyer CH, Hu BS, Nishimura DG, Macovski A. Fast spiral coronary artery imaging. *Magn Reson Med* 1992;28(2):202-213.
    [doi](https://doi.org/10.1002/mrm.1910280204)
15. Zur Y, Wood ML, Neuringer LJ. Spoiling of transverse magnetization in steady-state sequences. *Magn Reson Med*
    1991;21(2):251-263. [doi](https://doi.org/10.1002/mrm.1910210210)
16. Man LC, Pauly JM, Macovski A. Multifrequency interpolation for fast off-resonance correction. *Magn Reson Med*
    1997;37(5):785-792. [doi](https://doi.org/10.1002/mrm.1910370523)
17. Loktyushin A, Herz K, Dang N, et al. MRzero: automated discovery of MRI sequences using supervised learning. *Magn Reson
    Med* 2021;86(2):709-724. [doi](https://doi.org/10.1002/mrm.28727)
18. Fu ZW, Wang Y, Grimm RC, et al. Orbital navigator echoes for motion measurements in magnetic resonance imaging. *Magn
    Reson Med* 1995;34(5):746-753. [doi](https://doi.org/10.1002/mrm.1910340514)
19. Atkinson D, Hill DL, Stoyle PN, et al. Automatic correction of motion artifacts in magnetic resonance images using an
    entropy focus criterion. *IEEE Trans Med Imaging* 1997;16(6):903-910. [doi](https://doi.org/10.1109/42.650886)
20. Winkelmann S, Schaeffter T, Koehler T, et al. An optimal radial profile order based on the golden ratio for
    time-resolved MRI. *IEEE Trans Med Imaging* 2007;26(1):68-76. [doi](https://doi.org/10.1109/TMI.2006.885337)
21. Layton KJ, Kroboth S, Jia F, et al. Pulseq: a rapid and hardware-independent pulse sequence prototyping framework.
    *Magn Reson Med* 2017;77(4):1544-1552. [doi](https://doi.org/10.1002/mrm.26235)
22. Ravi KS, Geethanath S, Vaughan JT. PyPulseq: a Python package for MRI pulse sequence design. *J Open Source Softw*
    2019;4(42):1725. [doi](https://doi.org/10.21105/joss.01725)

The papers behind the BrainWeb phantom are listed in [data/README.md](data/README.md).

## 12. Authors, licence and citation

**Ziad Nassif, Sief Sameh, Ahmed Saker and Ahmed Farahat**: Team 3, Systems and Biomedical Engineering (SBME 28), Cairo
University. Project of the courses Medical Imaging I (SBE 4120) and Medical Imaging MRI (SBEG 473), Fall 2026.

The code is released under the [MIT licence](LICENSE). Two things have their own terms: the brain phantom
([data/README.md](data/README.md)), and MRzero Core, which is installed separately and licensed under the AGPL-3.0. To cite
this project, use [CITATION.cff](CITATION.cff) or GitHub's *Cite this repository* button.
