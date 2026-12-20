# Summary

## How to read the tables

- Every number is an **NRMSE error in %** (lower is better), except the column *image SNR* (signal / noise, higher is better).
- **a / b** = NRMSE against the design's **own** truth / against the **common** truth. Own truth: the best image this design can give (square k-space for Cartesian, disk for radial and spiral). Common truth uses full square k-space at each design's TE. For Cartesian, a = b.
- **clean** = no noise (shows only the imperfection); **noisy** = with receiver noise (SNR about 30), which alone gives an error of a few percent.
- **smoothing**: none / mild (fades the outer 30 % of k-space) / hamming (strong). Less noise, more blur.
- **uncorrected** = imperfection present, nothing done. **ideal** = corrected with the TRUE values (impossible on a real scanner, only the target). Every other column is a real correction that uses only measured data: *corrected* (B0, measured field map), *calibrated* (gradient calibration scan), *data-only* (this scan's data only), *navigator* (extra navigator readout), *self-nav* (imaging data only).
- A correction close to *ideal* is as good as possible; close to *uncorrected* means it did not help.

## Step 1: reconstructions without imperfections

| design | DCF | smoothing | clean own / common | noisy own / common | image SNR |
|---|---|---|---|---|---|
| cartesian | fft | none | 0.108 / 0.108 | 4.088 / 4.088 | 29.5 |
| cartesian | fft | mild | 2.884 / 2.884 | 4.053 / 4.053 | 40.9 |
| cartesian | fft | hamming | 5.689 / 5.689 | 5.885 / 5.885 | 73.9 |
| radial | ramp | none | 3.274 / 3.671 | 4.392 / 4.698 | 42.3 |
| radial | ramp | mild | 3.942 / 4.317 | 4.492 / 4.827 | 57.4 |
| radial | ramp | hamming | 6.515 / 6.751 | 6.593 / 6.826 | 125.3 |
| radial | voronoi | none | 3.274 / 3.673 | 4.387 / 4.695 | 42.4 |
| radial | voronoi | mild | 3.942 / 4.317 | 4.492 / 4.827 | 57.4 |
| radial | voronoi | hamming | 6.516 / 6.751 | 6.593 / 6.827 | 125.3 |
| radial | pipe-menon | none | 0.435 / 1.724 | 2.967 / 3.39 | 40.3 |
| radial | pipe-menon | mild | 2.292 / 2.89 | 3.069 / 3.539 | 55.7 |
| radial | pipe-menon | hamming | 5.459 / 5.731 | 5.518 / 5.788 | 121.4 |
| spiral | analytic | none | 0.905 / 1.901 | 5.096 / 5.358 | 24.1 |
| spiral | analytic | mild | 2.423 / 2.994 | 4.505 / 4.838 | 31.6 |
| spiral | analytic | hamming | 5.432 / 5.706 | 5.709 / 5.972 | 64.5 |
| spiral | voronoi | none | 0.682 / 1.83 | 4.892 / 5.166 | 24.9 |
| spiral | voronoi | mild | 2.41 / 2.984 | 4.359 / 4.703 | 32.7 |
| spiral | voronoi | hamming | 5.724 / 5.985 | 5.952 / 6.207 | 66.8 |
| spiral | pipe-menon | none | 0.799 / 1.878 | 4.999 / 5.263 | 24.5 |
| spiral | pipe-menon | mild | 2.425 / 3.005 | 4.422 / 4.762 | 32.3 |
| spiral | pipe-menon | hamming | 5.654 / 5.922 | 5.896 / 6.154 | 66.0 |

## Step 2 B0 off-resonance: strongest level (200 Hz)

**clean data, no smoothing** (NRMSE own / common, %)

| design | uncorrected | corrected | ideal |
|---|---|---|---|
| cartesian | 0.987 / 0.987 | 0.384 / 0.384 | 0.39 / 0.39 |
| radial | 1.319 / 2.114 | 0.669 / 1.778 | 0.676 / 1.781 |
| spiral | 2.789 / 3.271 | 0.906 / 1.886 | 0.908 / 1.886 |

**noisy data, no smoothing** (NRMSE own / common, %)

| design | uncorrected | corrected | ideal |
|---|---|---|---|
| cartesian | 4.201 / 4.201 | 4.103 / 4.103 | 4.103 / 4.103 |
| radial | 3.256 / 3.643 | 3.045 / 3.451 | 3.047 / 3.454 |
| spiral | 5.691 / 5.938 | 5.007 / 5.263 | 5.008 / 5.264 |

**noisy data, effect of smoothing on the corrected image** (NRMSE own, %)

| design | none | mild | hamming |
|---|---|---|---|
| cartesian (corrected) | 4.103 | 4.054 | 5.873 |
| radial (corrected) | 3.045 | 3.116 | 5.515 |
| spiral (corrected) | 5.007 | 4.435 | 5.891 |

## Step 3 gradient delay + eddy: strongest level (strong)

**clean data, no smoothing** (NRMSE own / common, %)

| design | uncorrected | calibrated | data-only | ideal |
|---|---|---|---|---|
| cartesian | 1.913 / 1.913 | 0.116 / 0.116 | 1.922 / 1.922 | 0.11 / 0.11 |
| radial | 31.431 / 31.477 | 0.744 / 1.849 | 2.468 / 2.983 | 0.674 / 1.826 |
| spiral | 23.755 / 23.825 | 0.858 / 1.938 | 18.47 / 18.562 | 0.857 / 1.938 |

**noisy data, no smoothing** (NRMSE own / common, %)

| design | uncorrected | calibrated | data-only | ideal |
|---|---|---|---|---|
| cartesian | 4.449 / 4.449 | 4.094 / 4.094 | 4.445 / 4.445 | 4.094 / 4.094 |
| radial | 31.532 / 31.578 | 3.059 / 3.483 | 3.851 / 4.2 | 3.035 / 3.463 |
| spiral | 24.069 / 24.139 | 4.97 / 5.256 | 18.934 / 19.027 | 4.969 / 5.255 |

**noisy data, effect of smoothing on the corrected image** (NRMSE own, %)

| design | none | mild | hamming |
|---|---|---|---|
| cartesian (calibrated) | 4.094 | 4.019 | 5.857 |
| radial (calibrated) | 3.059 | 3.151 | 5.562 |
| spiral (calibrated) | 4.97 | 4.417 | 5.912 |

## Step 4 motion: strongest level (4 mm/deg)

**clean data, no smoothing** (NRMSE own / common, %)

| design | uncorrected | navigator | self-nav | ideal |
|---|---|---|---|---|
| cartesian | 12.131 / 12.131 | 0.757 / 0.757 | - | 0.751 / 0.751 |
| radial | 18.343 / 18.413 | 2.046 / 2.62 | 17.324 / 17.415 | 2.046 / 2.621 |
| spiral | 15.947 / 16.036 | 1.527 / 2.272 | 13.92 / 14.027 | 1.528 / 2.272 |

**noisy data, no smoothing** (NRMSE own / common, %)

| design | uncorrected | navigator | self-nav | ideal |
|---|---|---|---|---|
| cartesian | 12.827 / 12.827 | 4.188 / 4.188 | - | 4.171 / 4.171 |
| radial | 18.566 / 18.636 | 3.629 / 3.979 | 17.627 / 17.718 | 3.562 / 3.917 |
| spiral | 16.704 / 16.793 | 5.226 / 5.484 | 14.821 / 14.925 | 5.178 / 5.438 |

**noisy data, effect of smoothing on the corrected image** (NRMSE own, %)

| design | none | mild | hamming |
|---|---|---|---|
| cartesian (navigator) | 4.188 | 4.119 | 5.759 |
| radial (navigator) | 3.629 | 3.686 | 5.812 |
| spiral (navigator) | 5.226 | 4.695 | 6.048 |

