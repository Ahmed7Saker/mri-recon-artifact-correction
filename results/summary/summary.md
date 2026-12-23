# Summary

## How to read the tables

- Every number is an **NRMSE error in %** (lower is better), except the column *image SNR* (higher is better).
- **a / b** = NRMSE against the design's **own** truth / against the **common** truth. Own truth: the best image
  this design can give (square k-space for Cartesian, disk for radial and spiral). Common truth: full square
  k-space at each design's TE. For Cartesian, a = b.
- **clean** = no noise (shows only the imperfection); **noisy** = with receiver noise (Cartesian image SNR 30),
  which alone gives an error of about 3 to 5 %.
- **smoothing**: none / mild (fades the outer 30 % of k-space) / hamming (strong). Less noise, more blur.
- **uncorrected** = imperfection present, nothing done. **ideal** = corrected with the true values (impossible on
  a real scanner, only the target). Every other column is a real correction that uses only measured data:
  *corrected* (B0, measured field map), *calibrated* (gradient calibration scan), *data-only* (this scan's data
  only), *navigator* (extra navigator readout), *self-nav* (imaging data only). *golden* = the same scan acquired
  in golden-angle order.
- A correction close to *ideal* is as good as possible; close to *uncorrected* means it did not help.

## Step 1: reconstructions without imperfections

| design | DCF | smoothing | clean own / common | noisy own / common | image SNR |
| --- | --- | --- | --- | --- | --- |
| cartesian | fft | none | 0.108 / 0.108 | 4.088 / 4.088 | 29.5 |
| cartesian | fft | mild | 2.884 / 2.884 | 4.053 / 4.053 | 40.9 |
| cartesian | fft | hamming | 5.69 / 5.69 | 5.885 / 5.885 | 73.9 |
| radial | ramp | none | 3.275 / 3.672 | 4.393 / 4.699 | 42.3 |
| radial | ramp | mild | 3.943 / 4.318 | 4.492 / 4.828 | 57.4 |
| radial | ramp | hamming | 6.517 / 6.752 | 6.594 / 6.827 | 125.3 |
| radial | voronoi | none | 3.274 / 3.674 | 4.387 / 4.696 | 42.4 |
| radial | voronoi | mild | 3.943 / 4.318 | 4.492 / 4.828 | 57.4 |
| radial | voronoi | hamming | 6.517 / 6.752 | 6.594 / 6.828 | 125.3 |
| radial | pipe-menon | none | 0.435 / 1.724 | 2.967 / 3.39 | 40.3 |
| radial | pipe-menon | mild | 2.292 / 2.89 | 3.069 / 3.539 | 55.7 |
| radial | pipe-menon | hamming | 5.459 / 5.732 | 5.519 / 5.789 | 121.4 |
| spiral | analytic | none | 0.905 / 1.901 | 5.096 / 5.358 | 24.1 |
| spiral | analytic | mild | 2.423 / 2.994 | 4.505 / 4.838 | 31.6 |
| spiral | analytic | hamming | 5.433 / 5.707 | 5.709 / 5.972 | 64.5 |
| spiral | voronoi | none | 0.683 / 1.83 | 4.892 / 5.166 | 24.9 |
| spiral | voronoi | mild | 2.41 / 2.984 | 4.359 / 4.703 | 32.7 |
| spiral | voronoi | hamming | 5.725 / 5.986 | 5.953 / 6.207 | 66.8 |
| spiral | pipe-menon | none | 0.799 / 1.878 | 4.999 / 5.263 | 24.5 |
| spiral | pipe-menon | mild | 2.425 / 3.006 | 4.422 / 4.762 | 32.3 |
| spiral | pipe-menon | hamming | 5.655 / 5.923 | 5.897 / 6.154 | 66.0 |

## Step 2 B0 off-resonance: strongest level (200 Hz)

**clean data, no smoothing** (NRMSE own / common, %)

| design | uncorrected | corrected | ideal |
| --- | --- | --- | --- |
| cartesian | 0.988 / 0.988 | 0.384 / 0.384 | 0.39 / 0.39 |
| radial | 1.319 / 2.114 | 0.669 / 1.778 | 0.676 / 1.781 |
| spiral | 2.79 / 3.272 | 0.906 / 1.886 | 0.908 / 1.887 |

**noisy data, no smoothing** (NRMSE own / common, %)

| design | uncorrected | corrected | ideal |
| --- | --- | --- | --- |
| cartesian | 4.201 / 4.201 | 4.103 / 4.103 | 4.103 / 4.103 |
| radial | 3.256 / 3.643 | 3.045 / 3.451 | 3.047 / 3.454 |
| spiral | 5.691 / 5.938 | 5.007 / 5.263 | 5.008 / 5.264 |

**noisy data, effect of smoothing on the corrected image** (NRMSE own, %)

| design | none | mild | hamming |
| --- | --- | --- | --- |
| cartesian (corrected) | 4.103 | 4.054 | 5.873 |
| radial (corrected) | 3.045 | 3.116 | 5.516 |
| spiral (corrected) | 5.007 | 4.436 | 5.892 |

## Step 3 gradient delay + eddy: strongest level (strong)

**clean data, no smoothing** (NRMSE own / common, %)

| design | uncorrected | calibrated | data-only | ideal |
| --- | --- | --- | --- | --- |
| cartesian | 1.912 / 1.912 | 0.116 / 0.116 | 1.921 / 1.921 | 0.109 / 0.109 |
| radial | 31.431 / 31.477 | 0.744 / 1.849 | 2.164 / 2.741 | 0.674 / 1.826 |
| spiral | 23.756 / 23.825 | 0.859 / 1.939 | 4.979 / 5.279 | 0.857 / 1.938 |

**noisy data, no smoothing** (NRMSE own / common, %)

| design | uncorrected | calibrated | data-only | ideal |
| --- | --- | --- | --- | --- |
| cartesian | 4.449 / 4.449 | 4.094 / 4.094 | 4.445 / 4.445 | 4.094 / 4.094 |
| radial | 31.532 / 31.578 | 3.059 / 3.483 | 3.732 / 4.09 | 3.035 / 3.463 |
| spiral | 24.07 / 24.139 | 4.97 / 5.256 | 8.355 / 8.547 | 4.969 / 5.255 |

**noisy data, effect of smoothing on the corrected image** (NRMSE own, %)

| design | none | mild | hamming |
| --- | --- | --- | --- |
| cartesian (calibrated) | 4.094 | 4.019 | 5.858 |
| radial (calibrated) | 3.059 | 3.151 | 5.563 |
| spiral (calibrated) | 4.97 | 4.418 | 5.913 |

## Step 4 motion: strongest level (4 mm/deg)

**clean data, no smoothing** (NRMSE own / common, %)

| design | uncorrected | navigator | self-nav | ideal | golden uncorrected | golden self-nav | golden ideal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cartesian | 12.132 / 12.132 | 0.756 / 0.756 | - | 0.75 / 0.75 | - | - | - |
| radial | 18.343 / 18.414 | 2.046 / 2.62 | 17.325 / 17.416 | 2.046 / 2.621 | 14.756 / 14.848 | 3.556 / 3.934 | 3.431 / 3.824 |
| spiral | 15.948 / 16.037 | 1.527 / 2.272 | 13.921 / 14.028 | 1.528 / 2.272 | 18.066 / 18.148 | 10.078 / 10.235 | 6.074 / 6.301 |

**noisy data, no smoothing** (NRMSE own / common, %)

| design | uncorrected | navigator | self-nav | ideal | golden uncorrected | golden self-nav | golden ideal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cartesian | 12.828 / 12.828 | 4.188 / 4.188 | - | 4.171 / 4.171 | - | - | - |
| radial | 18.566 / 18.636 | 3.629 / 3.98 | 17.628 / 17.719 | 3.562 / 3.917 | 15.067 / 15.157 | 4.478 / 4.79 | 4.205 / 4.536 |
| spiral | 16.705 / 16.794 | 5.226 / 5.484 | 14.822 / 14.926 | 5.178 / 5.438 | 18.731 / 18.809 | 10.659 / 10.807 | 7.834 / 8.011 |

**noisy data, effect of smoothing on the corrected image** (NRMSE own, %)

| design | none | mild | hamming |
| --- | --- | --- | --- |
| cartesian (navigator) | 4.188 | 4.119 | 5.76 |
| radial (navigator) | 3.629 | 3.686 | 5.813 |
| spiral (navigator) | 5.226 | 4.695 | 6.049 |
