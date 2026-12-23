// Pulse designer: draw a k-space path or the gradient waveforms, check the hardware limits, scan the phantom with it.

import { postJSON } from './api.js';
import { download } from './capture.js';
import { $, COLORS, canvas2d, dot, fixed1, imageCard, polyline } from './dom.js';
import { drawLanes, laneAt, timeAt, valueAt } from './lanes.js';
import { HZ_PER_MT, writeSeq } from './pulseq.js';
import { state } from './state.js';
import { registerTab } from './tabs.js';
import { kspaceFrame } from './trajectory.js';

const DT = 10e-6;                                                     // gradient raster [s]
const RF_STEPS = 40;                                                  // the RF block: 0.4 ms
const LANES = ['rf', 'gx', 'gy', 'gz'];
const LANE_LIMIT = 42;                                                // full scale of the gradient lanes [mT/m]
const MARGIN = 6;                                                     // room around the sampled square [k-space steps]

// rf: relative amplitude; gx, gy, gz: [mT/m]; kx, ky: [k-space steps], where the path is after each raster step
const pulse = { rf: new Float64Array(RF_STEPS) };
let target = 'kspace', tool = 'free', played = 1, stroke = null;

const half = () => state.config.matrix / 2;
const perStep = () => 1 / (state.config.fov * DT * HZ_PER_MT);        // mT/m that move k by one step in one raster time
const fill = (n, f) => Float64Array.from({ length: n }, (_, i) => f(i / (n - 1)));
const ease = u => 0.5 - 0.5 * Math.cos(Math.PI * u);

/** Progress from 0 to 1 at constant speed, with a gentle start and stop, so that the slew rate stays low. */
function glide(u, ramp = 0.1) {
  const speed = 1 / (1 - ramp);
  if (u < ramp) return speed * u ** 2 / (2 * ramp);
  if (u > 1 - ramp) return 1 - speed * (1 - u) ** 2 / (2 * ramp);
  return speed * (u - ramp / 2);
}

// ------------------------------------------------------------------ the pulse
/** Each template gives (kx, ky) for u = 0 to 1, in units of the k-space half width. */
const TEMPLATES = {
  spiral: u => {                                                      // slow near the centre, then at constant slew rate
    const r = 1.08 * u ** 2 / (u ** (4 / 3) + 0.08), angle = 6.4 * Math.PI * r;
    return [0.97 * r * Math.cos(angle), 0.97 * r * Math.sin(angle)];
  },
  rosette: u => {
    const s = glide(u), r = 0.94 * Math.sin(Math.PI * s) * Math.cos(4 * Math.PI * s);
    return [r * Math.cos(2 * Math.PI * s), r * Math.sin(2 * Math.PI * s)];
  },
  radial: u => (u < 0.18 ? [-ease(u / 0.18), 0] : [2 * glide((u - 0.18) / 0.82) - 1, 0]),
  cartesian: u => (u < 0.2 ? [-ease(u / 0.2), 0.375 * ease(u / 0.2)] : [2 * glide((u - 0.2) / 0.8) - 1, 0.375]),
  clear: () => [0, 0],
};

function loadTemplate(name) {
  const n = Math.round(1e-3 * Math.max(0.8, Number($('draw-duration').value) || 3.6) / DT);
  if (name === 'custom') {                                            // keep the drawing, change its duration
    for (const key of ['kx', 'ky', 'gz']) pulse[key] = resample(pulse[key], n);
  } else {
    pulse.rf = Float64Array.from({ length: RF_STEPS }, (_, i) => (i >= 10 && i < 30 ? 1 : 0));
    pulse.kx = fill(n, u => half() * TEMPLATES[name](u)[0]);
    pulse.ky = fill(n, u => half() * TEMPLATES[name](u)[1]);
    pulse.gz = new Float64Array(n);
  }
  gradientsFromPath();
  draw();
}

function resample(values, n) {
  return fill(n, u => {
    const position = u * (values.length - 1), i = Math.min(values.length - 2, Math.floor(position));
    return values[i] + (position - i) * (values[i + 1] - values[i]);
  });
}

function gradientsFromPath() {
  for (const [g, k] of [['gx', 'kx'], ['gy', 'ky']]) {
    pulse[g] = pulse[k].map((v, i, path) => (v - (path[i - 1] ?? 0)) * perStep());
  }
}

function pathFromGradients() {
  for (const [g, k] of [['gx', 'kx'], ['gy', 'ky']]) {
    let sum = 0;
    pulse[k] = pulse[g].map(v => (sum += v / perStep()));
  }
}

/** Turn the points of a drawn stroke into a path that is followed at constant speed. */
function pathFromStroke(points) {
  const near = Math.hypot(...points[0]) < 2.5;                        // k = 0 right after the pulse: start there
  if (near || $('draw-prephase').checked) points = [[0, 0], ...points.slice(near ? 1 : 0)];
  if (points.length === 1) points = [points[0], points[0]];
  const length = [0];
  for (let i = 1; i < points.length; i++) {
    length.push(length[i - 1] + Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]));
  }
  const at = axis => fill(pulse.kx.length, u => {
    const s = glide(u) * length.at(-1);
    const i = Math.max(1, length.findIndex(l => l >= s));
    const f = (s - length[i - 1]) / Math.max(1e-6, length[i] - length[i - 1]);
    return points[i - 1][axis] + f * (points[i][axis] - points[i - 1][axis]);
  });
  [pulse.kx, pulse.ky] = [at(0), at(1)];
  gradientsFromPath();
}

/** Highest gradient [mT/m] and slew rate [T/m/s]. */
function hardwareLoad() {
  let gradient = 0, slew = 0, last = [0, 0, 0];
  for (let i = 0; i < pulse.gx.length; i++) {
    const g = [pulse.gx[i], pulse.gy[i], pulse.gz[i]];
    gradient = Math.max(gradient, Math.hypot(...g));
    slew = Math.max(slew, Math.hypot(...g.map((v, a) => v - last[a])) * 1e-3 / DT);
    last = g;
  }
  return { gradient, slew };
}

// ------------------------------------------------------------------ drawing the plots
const shots = () => Math.max(1, Math.min(128, Number($('draw-shots').value) || 20));
const steps = () => RF_STEPS + pulse.gx.length;                       // samples on the time axis

function draw() {
  if (!pulse.kx) return;
  const { max_grad: maxGrad, max_slew: maxSlew } = state.config, { gradient, slew } = hardwareLoad();
  $('draw-limits').textContent = `${gradient.toFixed(1)} / ${maxGrad} mT/m · ${slew.toFixed(0)} / ${maxSlew} T/m/s`;
  $('draw-limits').classList.toggle('bad', gradient > 1.01 * maxGrad || slew > 1.03 * maxSlew);
  $('draw-shots-label').textContent = shots();

  const until = Math.floor(played * steps());
  const before = new Float64Array(RF_STEPS), after = new Float64Array(pulse.gx.length);
  const waves = canvas2d($('draw-waves'));
  drawLanes(waves.ctx, waves.w, waves.h, LANES.map(key => ({
    label: key === 'rf' ? 'RF' : `G${key[1]}`, color: COLORS[key], positive: key === 'rf', selected: key === target,
    limit: key === 'rf' ? 1 : LANE_LIMIT, traces: [key === 'rf' ? [...pulse.rf, ...after] : [...before, ...pulse[key]]],
  })), steps(), steps() * DT, until);

  const { ctx, w, h } = canvas2d($('draw-path'));
  const plot = kspaceFrame(ctx, w, h, half(), MARGIN);
  const n = Math.max(1, Math.min(pulse.kx.length, until - RF_STEPS));
  for (let shot = Math.min(36, shots()) - 1; shot >= 0; shot--) {
    const angle = 2 * Math.PI * shot / shots(), c = Math.cos(angle), s = Math.sin(angle);
    const points = [[plot.x(0), plot.y(0)]];
    for (let i = 0; i < n; i += shot ? 2 : 1) {
      points.push([plot.x(c * pulse.kx[i] - s * pulse.ky[i]), plot.y(s * pulse.kx[i] + c * pulse.ky[i])]);
    }
    polyline(ctx, points, shot ? 'rgba(66, 228, 212, 0.2)' : COLORS.now, shot ? 1 : 2.4);
  }
  dot(ctx, plot.x(pulse.kx[n - 1]), plot.y(pulse.ky[n - 1]), COLORS.marker, 4.5);
}

function play() {
  const start = performance.now();
  const step = now => {
    played = Math.min(1, Math.max(0, now - start) / 1600);
    draw();
    if (played < 1) requestAnimationFrame(step);
  };
  if (played === 1) requestAnimationFrame(step);
}

// ------------------------------------------------------------------ drawing with the pointer
function kspaceAt(event) {
  const box = $('draw-path').getBoundingClientRect();
  const scale = (Math.min(box.width, box.height) / 2 - 12) / (half() + MARGIN), limit = half() + 2;
  const position = [event.clientX - box.left - box.width / 2, box.top + box.height / 2 - event.clientY];
  return position.map(v => Math.max(-limit, Math.min(limit, v / scale)));
}

function strokePath(event) {
  const point = kspaceAt(event), { points } = stroke, last = points.at(-1);
  if (tool === 'line') stroke.points = [points[0], point];
  else if (points.length === 1 || Math.hypot(point[0] - last[0], point[1] - last[1]) > 0.4) points.push(point);
  pathFromStroke(stroke.points);
}

function strokeWave(event) {
  const values = pulse[target], isRf = target === 'rf';
  const lane = LANES.indexOf(target);
  const time = Math.round(timeAt(event, $('draw-waves')) * steps()) - (isRf ? 0 : RF_STEPS);
  const i = Math.max(0, Math.min(values.length - 1, time));
  const { max_grad: maxGrad } = state.config;
  const value = valueAt(event, $('draw-waves'), LANES.length, lane, isRf);
  const v = isRf ? value : Math.max(-maxGrad, Math.min(maxGrad, value * LANE_LIMIT));
  const from = stroke.from ?? { i, v };
  if (tool === 'line') values.set(stroke.before);
  for (let j = Math.min(from.i, i); j <= Math.max(from.i, i); j++) {
    values[j] = i === from.i ? v : from.v + (v - from.v) * (j - from.i) / (i - from.i);
  }
  if (tool === 'free' || !stroke.from) stroke.from = { i, v };
  if (!isRf) pathFromGradients();
}

function drawWith(canvas, begin, move) {
  canvas.onpointerdown = event => {
    event.preventDefault();
    canvas.setPointerCapture(event.pointerId);
    begin(event);
    move(event);
    $('draw-template').value = 'custom';
    draw();
  };
  canvas.onpointermove = event => {
    if (canvas === $('draw-path')) {
      $('draw-position').textContent = `(${kspaceAt(event).map(fixed1).join(', ')}) Δk`;
    }
    if (!stroke) return;
    move(event);
    draw();
  };
  canvas.onpointerup = canvas.onpointercancel = () => { stroke = null; };
}

function choose(kind, value) {
  if (kind === 'target') target = value;
  else tool = value;
  for (const button of document.querySelectorAll(`[data-${kind}]`)) {
    button.classList.toggle('active', button.dataset[kind] === value);
  }
}

// ------------------------------------------------------------------ tools and the scan
function smooth() {
  const blur = values => values.map((v, i) => (
    i && i < values.length - 1 ? 0.25 * values[i - 1] + 0.5 * v + 0.25 * values[i + 1] : v));
  const keys = target === 'kspace' ? ['kx', 'ky'] : target === 'rf' ? ['rf'] : ['gx', 'gy', 'gz'];
  for (const key of keys) for (let pass = 0; pass < 3; pass++) pulse[key] = blur(pulse[key]);
  if (target === 'kspace') gradientsFromPath();
  else if (target !== 'rf') pathFromGradients();
  $('draw-template').value = 'custom';
  draw();
}

async function scanPhantom() {
  $('draw-scan').disabled = true;
  $('draw-score').textContent = 'Simulating…';
  try {
    const scan = await postJSON('/api/custom_scan', {
      kx: Array.from(pulse.kx), ky: Array.from(pulse.ky), n_shots: shots(), duration_ms: 1e3 * pulse.kx.length * DT,
      flip_deg: Number($('draw-flip').value) || 15, noise: $('draw-noise').value,
    });
    $('draw-score').textContent = `NRMSE ${scan.metrics.nrmse_own_pct} %`;
    $('draw-result').replaceChildren(
      imageCard('Reconstruction', scan.recon_img, `SSIM ${scan.metrics.ssim_own} · PSNR ${scan.metrics.psnr_own_db} dB`),
      imageCard('Image − truth (±20 %)', scan.error_img,
        `${scan.n_samples.toLocaleString('en-US')} samples · ${scan.elapsed_s} s`));
  } catch (error) {
    $('draw-score').textContent = `Scan unavailable: ${error.message}`;
  } finally {
    $('draw-scan').disabled = false;
  }
}

/** Save the pulse as a Pulseq file. After the readout the gradients return to zero within the slew limit. */
function exportSeq() {
  const names = ['gx', 'gy', 'gz'], last = names.map(g => pulse[g].at(-1));
  const steps = Math.max(1, Math.ceil(Math.hypot(...last) * 1e-3 / DT / state.config.max_slew));
  const rampDown = value => Array.from({ length: steps }, (_, i) => value * (1 - (i + 1) / steps));
  const gradients = names.map((g, a) => [...pulse[g], ...rampDown(last[a])]);
  const text = writeSeq({
    name: 'drawn_pulse', fov: state.config.fov, flipDeg: Number($('draw-flip').value) || 15, rf: pulse.rf, gradients,
    samples: pulse.gx.length,
  });
  download(new Blob([text], { type: 'text/plain' }), 'drawn_pulse.seq');
}

function setUp() {
  for (const kind of ['target', 'tool']) {
    for (const button of document.querySelectorAll(`[data-${kind}]`)) {
      button.onclick = () => { choose(kind, button.dataset[kind]); draw(); };
    }
  }
  $('draw-template').onchange = $('draw-duration').onchange = () => loadTemplate($('draw-template').value);
  $('draw-clear').onclick = () => { $('draw-template').value = 'clear'; loadTemplate('clear'); };
  $('draw-shots').oninput = draw;
  $('draw-smooth').onclick = smooth;
  $('draw-play').onclick = play;
  $('draw-export').onclick = exportSeq;
  $('draw-scan').onclick = scanPhantom;
  drawWith($('draw-path'), event => { choose('target', 'kspace'); stroke = { points: [kspaceAt(event)] }; }, strokePath);
  drawWith($('draw-waves'), event => {
    choose('target', LANES[laneAt(event, $('draw-waves'), LANES.length)]);
    stroke = { before: pulse[target].slice() };
  }, strokeWave);
  registerTab('designer', { show: () => (pulse.kx ? draw() : loadTemplate('spiral')), resize: draw });
}
setUp();
