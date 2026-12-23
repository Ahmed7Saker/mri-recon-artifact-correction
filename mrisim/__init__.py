"""MRI artifacts and their correction: Cartesian, radial and spiral scans, from pulse sequence to corrected image.

    config           every shared parameter
    sequences        PyPulseq gradient-echo sequences -> .seq files
    seq_io           .seq file -> trajectory and timing
    designs          the three designs, with every ADC sample indexed by shot
    phantom          BrainWeb slice, its spins and the ground-truth images
    mrzero           signal simulation with MRzero Core (the only module that needs MRzeroCore)
    noise            receiver noise with fixed seeds
    recon            inverse FFT and gridding reconstruction
    gridding, dcf    Kaiser-Bessel gridding and density compensation
    b0               off-resonance: field map, measurement, correction
    gradient_system  gradient delay and eddy currents: model, calibration, data-only estimate
    motion           rigid head motion: simulation, navigator, self-navigation, correction
    metrics          NRMSE, SSIM, PSNR, image SNR, entropy
"""

__version__ = "1.0.0"
