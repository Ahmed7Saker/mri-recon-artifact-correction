// Live scan: any combination of settings, shown shot by shot with the pulses or the head motion beside it.

import { getScan } from './api.js';
import { $, COLORS, MONO, canvas2d, capitalize, dot, enlargeOnClick, fillSelect, imageCard, polyline, show } from './dom.js';
import { icon } from './icons.js';
import { drawLanes } from './lanes.js';
import {
  DESIGNS, IMPERFECTIONS, IMPERFECTION_LABELS, LABELS, NOISE, SEVERITIES, SHOTS, SMOOTHING, WEIGHTS, noiseLabel,
  severityLabel, smoothingLabel,
} from './options.js';
import { loadSequence, showSequence } from './sequence.js';
import { registerTab } from './tabs.js';
import { sampleTR } from './pulseq.js';
import { drawTrajectory, trajectoryLegend } from './trajectory.js';

const MOTION_CURVES = [
  ['rotation', 'rotation (°)', COLORS.gz], ['x', 'shift x (mm)', COLORS.gx], ['y', 'shift y (mm)', COLORS.gy],
];

let scan = null, sequence = null, frame = 0, timer = null, request = 0;
const lastFrame = () => scan.frames.length - 1;

const chosen = () => ({
  design: $('live-design').value,
  imperfection: $('live-imperfection').value,
  severity: SEVERITIES[$('live-imperfection').value][$('live-severity').selectedIndex],
  noise: $('live-noise').value,
  smoothing: $('live-smoothing').value,
  dcf: $('live-dcf').value,
});

/** Show only the severities of this imperfection and the density compensations of this design. */
function fitOptions(severity, dcf) {
  const imperfection = $('live-imperfection').value;
  fillSelect($('live-severity'), SEVERITIES[imperfection], v => severityLabel(imperfection, v), severity);
  show('live-severity-label', imperfection !== 'none');
  fillSelect($('live-dcf'), WEIGHTS[$('live-design').value], v => LABELS[v], dcf);
}

async function load(refresh = false) {
  const token = ++request;
  stop();
  $('live-run').disabled = $('live-refresh').disabled = true;
  $('live-status').textContent = refresh ? 'Simulating…' : 'Loading the scan, or simulating it if it is new…';
  try {
    const loaded = await getScan(chosen(), refresh);
    const loadedSequence = await loadSequence(loaded.seq_file);
    if (token !== request) return;
    [scan, sequence, frame] = [loaded, loadedSequence, 0];
    drawScan();
    play();
  } catch (error) {
    if (token === request) $('live-status').textContent = `Scan unavailable: ${error.message}`;
  } finally {
    if (token === request) $('live-run').disabled = $('live-refresh').disabled = false;
  }
}

function drawScan() {
  $('live-status').textContent = [capitalize(scan.design), IMPERFECTION_LABELS[scan.imperfection],
    scan.severity === null ? '' : severityLabel(scan.imperfection, scan.severity), noiseLabel(scan.noise),
    LABELS[scan.dcf], scan.from_cache ? 'saved scan' : `simulated in ${scan.elapsed_s} s`].filter(Boolean).join('  /  ');
  $('live-log').textContent = scan.log.join('\n');
  $('live-key').innerHTML = trajectoryLegend(scan);
  $('live-facts').textContent = `${scan.n_samples.toLocaleString('en-US')} samples · TE ${scan.TE_ms} ms · ${scan.scan_s} s`;
  $('live-progress').max = lastFrame();
  $('live-images').replaceChildren(...scan.comparisons.map(({ id, img, metrics, caption }) => imageCard(LABELS[id], img,
    metrics ? `NRMSE ${metrics.nrmse_own_pct} % · SSIM ${metrics.ssim_own} · PSNR ${metrics.psnr_own_db} dB` : caption)));
}

function drawFrame() {
  if (!scan) return;
  const f = scan.frames[frame];
  $('live-progress').value = frame;
  $('live-image').src = f.img;
  $('live-shot').textContent = `TR ${f.shots_done} / ${scan.n_shots}`;
  $('live-error').textContent = `NRMSE ${f.nrmse_own_pct} %`;
  const { ctx, w, h } = canvas2d($('live-path'));
  drawTrajectory(ctx, w, h, scan, f.shots_done);

  const side = canvas2d($('live-side'));
  if (scan.extra.motion) {
    $('live-side-title').textContent = 'Head motion and navigator';
    $('live-side-caption').textContent = 'Lines: true pose of the head. Dots: pose measured by the navigator.';
    drawMotion(side, scan.extra.motion, f.shots_done);
  } else {
    $('live-side-title').textContent = 'Pulse sequence';
    $('live-side-caption').textContent = scan.extra.system ? `True gradient system: ${scan.extra.system}`
      : `${scan.seq_file} · ${sequence.nDummies} dummy TRs, then ${scan.n_shots} ${SHOTS[scan.design]}`;
    drawPulses(side, sampleTR(sequence, sequence.trs[currentTR()]));
  }
}

const currentTR = () => sequence.firstImaging + scan.frames[frame].shots_done - 1;

function drawPulses({ ctx, w, h }, tr) {
  const seconds = Math.min(tr.duration, 1.08 * tr.active), count = Math.ceil(seconds / tr.dt);
  const lane = (key, label, limit, positive = false) => ({
    label, color: COLORS[key], limit, positive, traces: [tr[key]],
  });
  const lanes = [lane('rf', 'RF', 240, true), lane('gx', 'Gx', 42), lane('gy', 'Gy', 42), lane('adc', 'ADC', 1.3, true)];
  drawLanes(ctx, w, h, lanes, count, seconds);
}

function drawMotion({ ctx, w, h }, { true: real, navigator }, done) {
  const n = real.rotation.length;
  const limit = 1.15 * Math.max(1, ...MOTION_CURVES.flatMap(([key]) => real[key].map(Math.abs)));
  const x = i => 40 + i / (n - 1) * (w - 54), y = v => h / 2 + 4 - v / limit * (h / 2 - 28);
  polyline(ctx, [[x(0), y(0)], [x(n - 1), y(0)]], COLORS.axis);
  ctx.font = `11px ${MONO}`;
  ctx.fillStyle = COLORS.text;
  for (const v of [-1, 1]) ctx.fillText((v * limit / 1.15).toFixed(0), 14, y(v * limit / 1.15) + 4);
  MOTION_CURVES.forEach(([key, label, color], j) => {
    polyline(ctx, real[key].map((v, i) => [x(i), y(v)]), color);
    for (let i = 0; i < done; i += Math.ceil(n / 45)) dot(ctx, x(i), y(navigator[key][i]), color, 2.4);
    ctx.fillText(label, 40 + j * 105, 14);
  });
  polyline(ctx, [[x(done - 1), 22], [x(done - 1), h - 10]], COLORS.marker, 1, [3, 3]);
}

// ------------------------------------------------------------------ player
function drawButton(label, name) {
  $('live-play').innerHTML = icon(name) + label;
}

function stop() {
  clearInterval(timer);
  timer = null;
  drawButton(scan && frame < lastFrame() ? 'Resume' : 'Replay', 'play');
}

function play() {
  stop();
  if (!scan) return;
  if (frame === lastFrame()) frame = 0;
  drawFrame();
  drawButton('Pause', 'pause');
  timer = setInterval(() => {
    frame += 1;
    drawFrame();
    if (frame === lastFrame()) stop();
  }, Number($('live-speed').value));
}

function setUp() {
  fillSelect($('live-design'), DESIGNS, capitalize, 'spiral');
  fillSelect($('live-imperfection'), IMPERFECTIONS, v => IMPERFECTION_LABELS[v]);
  fillSelect($('live-noise'), NOISE, noiseLabel);
  fillSelect($('live-smoothing'), SMOOTHING, smoothingLabel);
  fitOptions();
  $('live-design').onchange = $('live-imperfection').onchange = () => {
    const { severity, dcf } = chosen();
    fitOptions(severity, dcf);
  };
  $('live-run').onclick = () => load();
  $('live-refresh').onclick = () => load(true);
  $('live-play').onclick = () => (timer ? stop() : play());
  $('live-speed').onchange = () => { if (timer) play(); };
  $('live-progress').oninput = event => {
    frame = Number(event.target.value);
    stop();
    drawFrame();
  };
  $('live-inspect').onclick = () => { if (scan) showSequence(scan.seq_file, currentTR()); };
  enlargeOnClick($('live-image'));
  registerTab('live', { show: open, hide: stop, resize: drawFrame });
}
setUp();

/** Open the tab, optionally with the settings of a case study. */
function open(settings) {
  if (!settings) return scan ? drawFrame() : load();
  for (const key of ['design', 'imperfection', 'noise', 'smoothing']) $(`live-${key}`).value = settings[key];
  fitOptions(settings.severity, settings.dcf);
  return load();
}
