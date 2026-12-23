// The settings a scan can have, and the names shown for them.

import { capitalize } from './dom.js';

export const DESIGNS = ['cartesian', 'radial', 'spiral'];
export const SHOTS = { cartesian: 'lines', radial: 'spokes', spiral: 'interleaves' };
export const IMPERFECTIONS = ['none', 'b0', 'gradients', 'motion'];
export const SEVERITIES = {
  none: [null], b0: [200, 100, 50, 0], gradients: ['strong', 'moderate', 'mild', 'none'], motion: [4, 2, 1, 0],
};
export const WEIGHTS = {
  cartesian: ['fft'], radial: ['pipe-menon', 'voronoi', 'ramp'], spiral: ['pipe-menon', 'voronoi', 'analytic'],
};
export const NOISE = ['clean', 'noisy'];
export const SMOOTHING = ['none', 'mild', 'hamming'];

export const LABELS = {
  // images of a scan
  truth: 'Ground truth', recon: 'Reconstruction', uncorrected: 'Uncorrected', corrected: 'Field-map correction',
  calibrated: 'Calibrated', navigator: 'Navigator correction', ideal: 'Ideal correction', field_map: 'Measured B₀ map',
  error_recon: 'Error map', error_uncorrected: 'Uncorrected error', error_corrected: 'Corrected error',
  error_calibrated: 'Calibrated error', error_navigator: 'Navigator error',
  // corrections that only the batch results have
  'data-only': 'Data only', 'self-nav': 'Self-navigation', 'golden uncorrected': 'Golden · uncorrected',
  'golden self-nav': 'Golden · self-nav', 'golden ideal': 'Golden · ideal',
  // density compensation
  'pipe-menon': 'Pipe-Menon', fft: 'Inverse FFT', analytic: 'Analytic', ramp: 'Ramp', voronoi: 'Voronoi',
};
export const IMPERFECTION_LABELS = {
  none: 'None', b0: 'B₀ off-resonance', gradients: 'Gradient delay + eddy currents', motion: 'Head motion',
};
export const noiseLabel = noise => (noise === 'clean' ? 'Clean' : 'Noisy · SNR 30');
export const smoothingLabel = kind => (kind === 'mild' ? 'Mild · Tukey' : capitalize(kind));

export function severityLabel(imperfection, value) {
  if (imperfection === 'b0') return `${value} Hz`;
  if (imperfection === 'motion') return `${value} mm / ${value}°`;
  return capitalize(String(value));
}

/** A setting that exists for this design: the same weights if possible, else the design's first choice. */
export const validWeights = (design, dcf) => (WEIGHTS[design].includes(dcf) ? dcf : WEIGHTS[design][0]);
