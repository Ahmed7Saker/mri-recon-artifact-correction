"""Seif's additions used only by the experiments (Exp A-H).

The core simulator lives in mrisim/ and is not changed by anything here. Each file below adds the extra
pieces one or more experiments need, named after the core module it extends:

  bloch_offres.py   simulate() with a per-spin B0 off-resonance (Exp E)
  sequences.py      undersampled Cartesian GRE (Exp A); spiral GRE with the TR set to fit (Exp A)
  recon.py          undersampled Cartesian FFT, direct adjoint, B0-corrected and CG reconstructions
  imperfections.py  gradient amplitude limit and combined amplitude + slew limit (Exp B)
  phantom.py        smooth off-resonance map and its resampling to the image grid (Exp E)
  metrics.py        shared NRMSE, SSIM, PSNR and background-energy metrics
"""
