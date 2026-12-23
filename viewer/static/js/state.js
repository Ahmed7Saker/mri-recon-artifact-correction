// What several tabs need: the scanner settings and the study's results, both loaded by main.js.

export const state = {
  config: null,       // {fov, matrix, max_grad, max_slew, sequences}
  results: null,      // {steps: {name: {source, rows, images, log}}, summary: {...}}
};
