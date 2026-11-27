# Summary

NRMSE in % against the design's own truth / the common square truth (lower is better).

## Step 1: reconstructions without imperfections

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

## Step 2 B0 off-resonance: strongest level (200 Hz)

**clean data, no smoothing** (NRMSE own / common, %)

| design | uncorrected | corrected | ideal |
|---|---|---|---|
| cartesian | 0.998 / 0.998 | 0.393 / 0.393 | 0.398 / 0.398 |
| radial | 1.357 / 2.137 | 0.719 / 1.796 | 0.724 / 1.799 |
| spiral | 2.936 / 3.397 | 1.229 / 2.06 | 1.234 / 2.062 |

**noisy data, no smoothing** (NRMSE own / common, %)

| design | uncorrected | corrected | ideal |
|---|---|---|---|
| cartesian | 4.202 / 4.202 | 4.102 / 4.102 | 4.103 / 4.103 |
| radial | 3.267 / 3.653 | 3.052 / 3.458 | 3.053 / 3.459 |
| spiral | 5.745 / 5.989 | 5.053 / 5.307 | 5.056 / 5.309 |

**noisy data, effect of smoothing on the corrected image** (NRMSE own, %)

| design | none | mild | hamming |
|---|---|---|---|
| cartesian (corrected) | 4.102 | 4.055 | 5.892 |
| radial (corrected) | 3.052 | 3.125 | 5.544 |
| spiral (corrected) | 5.053 | 4.501 | 6.058 |

## Step 3 gradient delay + eddy: strongest level (strong )

**clean data, no smoothing** (NRMSE own / common, %)

| design | uncorrected | calibrated | data-only | ideal |
|---|---|---|---|---|
| cartesian | 1.889 / 1.889 | 0.136 / 0.136 | 1.899 / 1.899 | 0.137 / 0.137 |
| radial | 31.484 / 31.53 | 0.773 / 1.86 | 2.432 / 2.954 | 0.708 / 1.838 |
| spiral | 23.587 / 23.657 | 1.176 / 2.097 | 18.309 / 18.403 | 1.172 / 2.095 |

**noisy data, no smoothing** (NRMSE own / common, %)

| design | uncorrected | calibrated | data-only | ideal |
|---|---|---|---|---|
| cartesian | 4.438 / 4.438 | 4.093 / 4.093 | 4.434 / 4.434 | 4.094 / 4.094 |
| radial | 31.584 / 31.631 | 3.065 / 3.489 | 3.826 / 4.178 | 3.041 / 3.468 |
| spiral | 23.903 / 23.973 | 5.012 / 5.295 | 18.775 / 18.87 | 5.009 / 5.293 |

**noisy data, effect of smoothing on the corrected image** (NRMSE own, %)

| design | none | mild | hamming |
|---|---|---|---|
| cartesian (calibrated) | 4.093 | 4.021 | 5.877 |
| radial (calibrated) | 3.065 | 3.158 | 5.59 |
| spiral (calibrated) | 5.012 | 4.477 | 6.074 |

## Step 4 motion: strongest level (4 mm/deg)

**clean data, no smoothing** (NRMSE own / common, %)

| design | uncorrected | navigator | self-nav | ideal |
|---|---|---|---|---|
| cartesian | 12.142 / 12.142 | 0.869 / 0.869 | - | 0.736 / 0.736 |
| radial | 18.342 / 18.412 | 2.112 / 2.673 | 17.297 / 17.388 | 2.063 / 2.634 |
| spiral | 15.991 / 16.08 | 1.747 / 2.425 | 13.936 / 14.042 | 1.74 / 2.42 |

**noisy data, no smoothing** (NRMSE own / common, %)

| design | uncorrected | navigator | self-nav | ideal |
|---|---|---|---|---|
| cartesian | 12.837 / 12.837 | 4.194 / 4.194 | - | 4.166 / 4.166 |
| radial | 18.565 / 18.635 | 3.652 / 4.0 | 17.598 / 17.69 | 3.57 / 3.925 |
| spiral | 16.738 / 16.827 | 5.262 / 5.52 | 14.827 / 14.93 | 5.22 / 5.478 |

**noisy data, effect of smoothing on the corrected image** (NRMSE own, %)

| design | none | mild | hamming |
|---|---|---|---|
| cartesian (navigator) | 4.194 | 4.129 | 5.79 |
| radial (navigator) | 3.652 | 3.71 | 5.85 |
| spiral (navigator) | 5.262 | 4.748 | 6.207 |

