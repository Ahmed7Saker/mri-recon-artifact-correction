# Results explained (Colab A100 run)

This file repeats every table of `summary.md` and explains what each column, row and number means.

---

## Part 0: words you need first

### What is the number in every table cell?
**Every number in the tables is an NRMSE error in percent (%)**, except the column **"image SNR"** in Step 1.

**NRMSE** = how different our reconstructed image is from the perfect image (the ground truth):

    NRMSE = size of (our image - perfect image) / size of (perfect image) x 100 %

- **0 %** = our image is exactly the perfect image
- **5 %** = the difference is 5 % of the image
- **Lower is better.**

(The CSV files also have SSIM and PSNR, two other quality numbers. The tables here only show NRMSE.)

### Why are there two numbers with "/" between them?
Every image is compared with **two different perfect images (two ground truths)**, so each cell has two NRMSE values:

    own truth NRMSE  /  common truth NRMSE

| Truth | What it is | Why we use it |
|---|---|---|
| **own** (the number BEFORE "/") | the best image **this method** could ever give. Cartesian measures a square area of k-space, radial and spiral measure a circle (disk). So the own truth of radial/spiral contains only the disk of k-space. | Measures the error of the reconstruction and the imperfection only. It is not punished for the method's shape. |
| **common** (the number AFTER "/") | the same perfect image for all three methods (full square k-space, the same as Cartesian's) | A fair comparison of all three methods against one single reference |

- For **Cartesian** both numbers are always the same, because its own truth IS the common truth.
- For **radial and spiral** the second number is always a little higher, because a disk of k-space misses the 4 corners of the square, so they lose a little fine detail.

**Example:** radial `0.5 / 1.739` means 0.5 % error vs radial's own perfect image, and 1.739 % vs the common perfect image.

### Clean and noisy
| Word | Meaning |
|---|---|
| **clean** | simulated data with **no noise**. Shows only the error of the reconstruction or of the imperfection. |
| **noisy** | the same data **plus random receiver noise**, like a real scanner (image SNR about 30). More realistic. |

Noise alone gives about 3-5 % error, so in noisy tables no corrected value can go below that "noise floor".

### Smoothing
Smoothing is a filter applied before the image is made. It removes noise but makes the image blurrier.

| Name | Meaning |
|---|---|
| **none** | no smoothing |
| **mild** | light smoothing: only the outer 30 % of k-space (the finest details) is faded out |
| **hamming** | strong smoothing (the classic Hamming window): all of k-space is faded gradually |

### The three methods (the rows called "design")
| Row | Meaning |
|---|---|
| **cartesian** | k-space measured line by line (128 straight lines), image made with an FFT |
| **radial** | k-space measured along 201 straight lines through the centre (like spokes of a wheel) |
| **spiral** | k-space measured along 20 spiral arms starting at the centre |

### The column names in Steps 2, 3, 4
Each imperfection is reconstructed several ways:

| Column | Meaning |
|---|---|
| **uncorrected** | the imperfection is present and we do **nothing** about it: the normal reconstruction. Shows how much damage the imperfection does. |
| **corrected / calibrated / navigator / data-only / self-nav** | the imperfection is present and we **fix it** with a correction method. Each fix uses only measured data, **never the true values of the imperfection**. (Each method is explained in its step.) |
| **ideal** | the imperfection is present and we fix it using the **true values** that the simulation used. This is impossible on a real scanner. It is here only as a **target**: the best any correction could reach. |

**How to read a row:** if the corrected number is close to **ideal**, the correction is as good as possible. If it is close to **uncorrected**, the correction did not help.

---

## Step 1: the three reconstructions, no imperfection

**Question:** how good is each reconstruction on its own, and does smoothing reduce the error?

### Columns
| Column | Meaning |
|---|---|
| design | Cartesian, radial or spiral |
| DCF | **density compensation**: how the reconstruction corrects for some k-space areas being measured more densely than others (radial and spiral measure the centre many times). Cartesian needs none, so it says **fft**. Radial: **ramp** (simple formula), **voronoi** (geometric areas), **pipe-menon** (iterative, most accurate). Spiral: **analytic** (formula), **voronoi**, **pipe-menon**. |
| smoothing | none / mild / hamming (see Part 0) |
| clean own / common | NRMSE (%) with no noise, vs own truth / common truth |
| noisy own / common | NRMSE (%) with noise, vs own truth / common truth |
| image SNR | **NOT an error.** Signal-to-noise ratio of the image = average brain brightness / noise level. **Higher is better.** 30 means the noise is about 1/30 of the signal. |

### Rows
One row per method + DCF + smoothing (3 x 3 combinations for radial and spiral, 3 for Cartesian).

| design | DCF | smoothing | clean own / common | noisy own / common | image SNR |
|---|---|---|---|---|---|
| cartesian | fft | none | 0.147 / 0.147 | 4.088 / 4.088 | 29.5 |
| cartesian | fft | mild | 2.887 / 2.887 | 4.055 / 4.055 | 40.9 |
| cartesian | fft | hamming | 5.71 / 5.71 | 5.905 / 5.905 | 74.0 |
| radial | ramp | none | 3.295 / 3.689 | 4.406 / 4.711 | 42.3 |
| radial | ramp | mild | 3.961 / 4.334 | 4.507 / 4.841 | 57.5 |
| radial | ramp | hamming | 6.545 / 6.779 | 6.622 / 6.854 | 125.5 |
| radial | voronoi | none | 3.294 / 3.691 | 4.4 / 4.708 | 42.5 |
| radial | voronoi | mild | 3.96 / 4.333 | 4.507 / 4.84 | 57.5 |
| radial | voronoi | hamming | 6.545 / 6.779 | 6.622 / 6.854 | 125.5 |
| radial | pipe-menon | none | 0.5 / 1.739 | 2.975 / 3.397 | 40.4 |
| radial | pipe-menon | mild | 2.3 / 2.897 | 3.08 / 3.548 | 55.8 |
| radial | pipe-menon | hamming | 5.482 / 5.754 | 5.547 / 5.816 | 121.6 |
| spiral | analytic | none | 0.967 / 1.931 | 5.085 / 5.347 | 24.3 |
| spiral | analytic | mild | 2.451 / 3.016 | 4.507 / 4.839 | 31.8 |
| spiral | analytic | hamming | 5.573 / 5.84 | 5.843 / 6.099 | 65.0 |
| spiral | voronoi | none | 1.166 / 2.059 | 4.961 / 5.231 | 25.1 |
| spiral | voronoi | mild | 2.589 / 3.13 | 4.45 / 4.786 | 33.0 |
| spiral | voronoi | hamming | 5.909 / 6.162 | 6.131 / 6.378 | 67.3 |
| spiral | pipe-menon | none | 1.14 / 2.045 | 5.042 / 5.304 | 24.7 |
| spiral | pipe-menon | mild | 2.559 / 3.114 | 4.485 / 4.82 | 32.6 |
| spiral | pipe-menon | hamming | 5.825 / 6.085 | 6.061 / 6.311 | 66.5 |

### What it shows
- **Without noise, all three are very accurate:** Cartesian 0.15 %, radial 0.5 % (Pipe-Menon), spiral about 1 %.
- **For radial, Pipe-Menon is clearly the best DCF** (0.5 % vs 3.3 % for ramp and Voronoi). For spiral all three DCFs are similar.
- **Smoothing raises the SNR** (less noise: 29.5 becomes 74 with Hamming) **but usually raises the error**, because the blur costs more than the noise it removes. The only clear win is **mild smoothing for spiral with noise** (5.04 % becomes 4.49 %), because spiral has the most noise.
- **Hamming is always worse.** Its blur is too strong.

---

## Step 2: B0 off-resonance (magnetic field not uniform)

**The imperfection:** the magnet's field is not perfectly the same everywhere, especially near air (sinuses, ears). Spins there spin at a slightly wrong frequency, which blurs and shifts the image. Strongest level tested: **200 Hz** off-resonance at the worst spot.

**The columns:**
| Column | Meaning |
|---|---|
| uncorrected | normal reconstruction, field error ignored |
| corrected | fixed using a **field map that we measured** with an extra short scan (two echoes), noise included. Never the true map. |
| ideal | fixed using the **true** field map (the target) |

### Clean data, no smoothing (NRMSE own / common, %)
| design | uncorrected | corrected | ideal |
|---|---|---|---|
| cartesian | 0.998 / 0.998 | 0.393 / 0.393 | 0.398 / 0.398 |
| radial | 1.357 / 2.137 | 0.719 / 1.796 | 0.724 / 1.799 |
| spiral | 2.936 / 3.397 | 1.229 / 2.06 | 1.234 / 2.062 |

### Noisy data, no smoothing (NRMSE own / common, %)
| design | uncorrected | corrected | ideal |
|---|---|---|---|
| cartesian | 4.202 / 4.202 | 4.102 / 4.102 | 4.103 / 4.103 |
| radial | 3.267 / 3.653 | 3.052 / 3.458 | 3.053 / 3.459 |
| spiral | 5.745 / 5.989 | 5.053 / 5.307 | 5.056 / 5.309 |

### Noisy data, effect of smoothing on the corrected image (NRMSE own, %, one number only)
| design | none | mild | hamming |
|---|---|---|---|
| cartesian (corrected) | 4.102 | 4.055 | 5.892 |
| radial (corrected) | 3.052 | 3.125 | 5.544 |
| spiral (corrected) | 5.053 | 4.501 | 6.058 |

This last table takes the **corrected** image with noise and shows its error with each smoothing strength.

### What it shows
- **Spiral is hurt the most** (error 1.14 % with no imperfection becomes 2.94 %), because its readout is 3× longer, so the wrong frequency has more time to act.
- **The fix works fully:** corrected = ideal for all three. The measured field map is good enough (only 1.4 Hz error).
- With noise the effect is smaller, because the noise floor (about 3-5 %) hides part of it.

---

## Step 3: gradient delay + eddy currents (together)

**The imperfection:** the gradient coils do not play exactly what was asked. They are a few microseconds **late (delay)**, and switching them creates small opposite currents in the scanner metal (**eddy currents**). So k-space is measured at slightly wrong positions. Strongest level: delay 5 µs (x) / 3 µs (y), eddy currents up to 0.8 %.

**The columns:**
| Column | Meaning |
|---|---|
| uncorrected | normal reconstruction: assumes the planned k-space positions |
| calibrated (A) | fix A: a separate **calibration measurement** of the gradients (done once per scanner, with noise). A delay + eddy-current model is fitted to it, and it predicts the real k-space positions. |
| data-only (B) | fix B: **no calibration**. The errors are guessed from this scan's image data alone, with a simpler model. |
| ideal | reconstruction with the **true** k-space positions (the target) |

### Clean data, no smoothing (NRMSE own / common, %)
| design | uncorrected | calibrated | data-only | ideal |
|---|---|---|---|---|
| cartesian | 1.889 / 1.889 | 0.136 / 0.136 | 1.899 / 1.899 | 0.137 / 0.137 |
| radial | 31.484 / 31.53 | 0.773 / 1.86 | 2.432 / 2.954 | 0.708 / 1.838 |
| spiral | 23.587 / 23.657 | 1.176 / 2.097 | 18.309 / 18.403 | 1.172 / 2.095 |

### Noisy data, no smoothing (NRMSE own / common, %)
| design | uncorrected | calibrated | data-only | ideal |
|---|---|---|---|---|
| cartesian | 4.438 / 4.438 | 4.093 / 4.093 | 4.434 / 4.434 | 4.094 / 4.094 |
| radial | 31.584 / 31.631 | 3.065 / 3.489 | 3.826 / 4.178 | 3.041 / 3.468 |
| spiral | 23.903 / 23.973 | 5.012 / 5.295 | 18.775 / 18.87 | 5.009 / 5.293 |

### Noisy data, effect of smoothing on the calibrated image (NRMSE own, %)
| design | none | mild | hamming |
|---|---|---|---|
| cartesian (calibrated) | 4.093 | 4.021 | 5.877 |
| radial (calibrated) | 3.065 | 3.158 | 5.59 |
| spiral (calibrated) | 5.012 | 4.477 | 6.074 |

### What it shows
- **Radial (31.5 %) and spiral (23.6 %) are badly damaged. Cartesian barely is (1.9 %)**, because a Cartesian delay only shifts every line the same way, which does not blur the image.
- **Calibration (A) fixes everything:** equal to ideal for all three. It recovered delay 5.02 µs (true 5) and eddy 0.773 % (true 0.8 %).
- **Data-only (B) works only for radial** (31.5 % becomes 2.4 %). For spiral it helps little (23.6 % becomes 18.3 %) and for Cartesian not at all. Without a calibration the image alone cannot reveal these errors well, which is why real scanners are calibrated.

---

## Step 4: head motion

**The imperfection:** the head moves during the scan: a slow drift plus one sudden movement in the middle. Strongest level: **4 mm shift and 4° rotation**.

**The columns:**
| Column | Meaning |
|---|---|
| uncorrected | normal reconstruction, motion ignored |
| navigator | fix: every TR also measures a small circle in k-space (the **navigator**, 1.3 ms). Comparing the navigators tells how much the head moved, then the data are corrected. Used for all three methods. |
| self-nav | fix without a navigator (radial and spiral only): the motion is guessed from the imaging data itself. "-" for Cartesian = not possible there, not tested. |
| ideal | corrected with the **true** motion (the target) |

### Clean data, no smoothing (NRMSE own / common, %)
| design | uncorrected | navigator | self-nav | ideal |
|---|---|---|---|---|
| cartesian | 12.142 / 12.142 | 0.869 / 0.869 | - | 0.736 / 0.736 |
| radial | 18.342 / 18.412 | 2.112 / 2.673 | 17.297 / 17.388 | 2.063 / 2.634 |
| spiral | 15.991 / 16.08 | 1.747 / 2.425 | 13.936 / 14.042 | 1.74 / 2.42 |

### Noisy data, no smoothing (NRMSE own / common, %)
| design | uncorrected | navigator | self-nav | ideal |
|---|---|---|---|---|
| cartesian | 12.837 / 12.837 | 4.194 / 4.194 | - | 4.166 / 4.166 |
| radial | 18.565 / 18.635 | 3.652 / 4.0 | 17.598 / 17.69 | 3.57 / 3.925 |
| spiral | 16.738 / 16.827 | 5.262 / 5.52 | 14.827 / 14.93 | 5.22 / 5.478 |

### Noisy data, effect of smoothing on the navigator image (NRMSE own, %)
| design | none | mild | hamming |
|---|---|---|---|
| cartesian (navigator) | 4.194 | 4.129 | 5.79 |
| radial (navigator) | 3.652 | 3.71 | 5.85 |
| spiral (navigator) | 5.262 | 4.748 | 6.207 |

### What it shows
- **Motion damages all three a lot** (12-18 %). Cartesian shows ghosts, radial streaks, spiral blur.
- **The navigator fixes all three** almost to ideal. The motion plot `step4_motion.png` shows the navigator following the true motion almost exactly.
- **Self-navigation does not work** for a sudden movement with these k-space orders (radial 18.3 % becomes only 17.3 %).

---

## Part 5: the whole project in one table

Clean data, no smoothing, strongest level, NRMSE vs own truth (%). "Can it be fixed?" compares the best correction with ideal.

| Imperfection | Method | Uncorrected | Best correction | Ideal | Can it be fixed? |
|---|---|---|---|---|---|
| none (Step 1) | Cartesian / radial / spiral | 0.15 / 0.50 / 1.14 | - | - | - |
| B0 off-resonance 200 Hz | Cartesian | 1.00 | 0.39 (measured map) | 0.40 | yes, fully |
| | radial | 1.36 | 0.72 | 0.72 | yes, fully |
| | spiral | 2.94 | 1.23 | 1.23 | yes, fully |
| Delay + eddy currents (strong) | Cartesian | 1.89 | 0.14 (calibration) | 0.14 | yes, fully |
| | radial | 31.5 | 0.77 | 0.71 | yes, fully |
| | spiral | 23.6 | 1.18 | 1.17 | yes, fully |
| Motion 4 mm / 4° | Cartesian | 12.1 | 0.87 (navigator) | 0.74 | yes, almost fully |
| | radial | 18.3 | 2.11 | 2.06 | yes, almost fully |
| | spiral | 16.0 | 1.75 | 1.74 | yes, almost fully |

**Bottom line:** all three imperfections can be fixed for all three methods, **as long as the right extra information is measured**: a field map for B0, a gradient calibration for delays and eddy currents, and a navigator for motion. Using the image data alone (data-only, self-nav) works only partly.
