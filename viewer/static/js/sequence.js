// Pulseq viewer: the waveforms and the k-space path of any repetition (TR) of a .seq file.

import { getJSON } from './api.js';
import { $, COLORS, canvas2d, dot, fixed1, polyline } from './dom.js';
import { drawLanes, timeAt } from './lanes.js';
import { parseSeq, sampleTR } from './pulseq.js';
import { state } from './state.js';
import { registerTab, switchTab } from './tabs.js';
import { kspaceFrame } from './trajectory.js';

const OVERLAY_TRS = 14, PLAY_MS = 1800;
const LANES = [['rf', 'RF', 240, true], ['gx', 'Gx', 42], ['gy', 'Gy', 42], ['gz', 'Gz', 42], ['adc', 'ADC', 1.3, true]];

const loaded = new Map();
let name = 'cartesian.seq', index = null;                             // the open file and TR (null = first imaging TR)
let played = 1, cursor = null, animating = false;                     // fraction drawn, pointer position (0 to 1)

export async function loadSequence(file) {
  if (!loaded.has(file)) loaded.set(file, parseSeq((await getJSON(`/api/seq/${encodeURIComponent(file)}`)).text));
  return loaded.get(file);
}

export function showSequence(file, tr = null) {
  [name, index, cursor] = [file, tr, null];
  switchTab('sequence');
}

async function open() {
  try {
    await loadSequence(name);
    draw();
  } catch (error) {
    $('seq-facts').textContent = `Sequence unavailable: ${error.message}`;
  }
}

function draw() {
  const seq = loaded.get(name);
  if (!seq) return;
  index = Math.max(0, Math.min(seq.trs.length - 1, index ?? seq.firstImaging));
  $('seq-files').replaceChildren(...new Set([...state.config.sequences, ...loaded.keys()]).values().map(file => {
    const button = Object.assign(document.createElement('button'), { textContent: file });
    button.className = file === name ? 'btn active' : 'btn';
    button.onclick = () => showSequence(file);
    return button;
  }));
  const tr = seq.trs[index];
  $('seq-tr').max = $('seq-slider').max = seq.trs.length;
  $('seq-tr').value = $('seq-slider').value = index + 1;
  $('seq-kind').textContent = tr.imaging ? `Imaging ${tr.number} / ${seq.nImaging}` : `Dummy ${tr.number} / ${seq.nDummies}`;
  $('seq-facts').textContent = `${seq.nDummies} dummy + ${seq.nImaging} imaging TRs · FOV ${(1e3 * seq.fov).toFixed(0)} mm`;
  drawPlots(seq);
}

/** Up to OVERLAY_TRS imaging TRs, evenly spread over the scan. */
function overlay(seq) {
  const imaging = seq.trs.filter(tr => tr.imaging), n = Math.min(OVERLAY_TRS, imaging.length);
  return Array.from({ length: n }, (_, i) => imaging[Math.round(i * (imaging.length - 1) / Math.max(1, n - 1))]);
}

function drawPlots(seq) {
  const main = sampleTR(seq, seq.trs[index]);
  const others = $('seq-overlay').checked ? overlay(seq).map(tr => sampleTR(seq, tr)) : [];
  const seconds = $('seq-trim').checked ? Math.min(main.duration, 1.08 * main.active) : main.duration;
  const count = Math.ceil(seconds / main.dt), until = Math.max(1, Math.floor(count * played));

  const waves = canvas2d($('seq-waves'));
  const lanes = LANES.map(([key, label, limit, positive = false]) => (
    { label, color: COLORS[key], limit, positive, traces: [...others.map(tr => tr[key]), main[key]] }));
  const x = drawLanes(waves.ctx, waves.w, waves.h, lanes, count, seconds, until);

  const { ctx, w, h } = canvas2d($('seq-path'));
  const half = state.config.matrix / 2, plot = kspaceFrame(ctx, w, h, half);
  const path = tr => Array.from({ length: Math.min(until, tr.n) }, (_, i) => [plot.x(tr.kx[i]), plot.y(tr.ky[i])]);
  for (const tr of others) polyline(ctx, path(tr), 'rgba(56, 189, 248, 0.45)', 1.2);
  const points = path(main);
  polyline(ctx, points, '#64748b', 1.2, [3, 3]);
  for (let i = 0, start = -1; i <= points.length; i++) {              // solid where the ADC samples
    if (i < points.length && main.adc[i]) start = start < 0 ? i : start;
    else if (start >= 0) { polyline(ctx, points.slice(start, i), COLORS.path, 2.4); start = -1; }
  }

  const at = cursor === null ? points.length - 1 : Math.min(points.length - 1, Math.floor(cursor * count));
  dot(ctx, ...points[at], COLORS.marker, 4.5);
  $('seq-k').textContent = `k = (${fixed1(main.kx[at])}, ${fixed1(main.ky[at])}) Δk`;
  if (cursor === null) {
    $('seq-cursor').textContent = 'Point at a waveform to read it';
  } else {
    polyline(waves.ctx, [[x(at + 0.5), 8], [x(at + 0.5), waves.h - 24]], COLORS.marker, 1, [3, 3]);
    $('seq-cursor').textContent = `${(1e3 * (at + 0.5) * main.dt).toFixed(2)} ms · `
      + ['gx', 'gy', 'gz'].map(key => `${key[0].toUpperCase()}${key[1]} ${fixed1(main[key][at])}`).join(' · ') + ' mT/m';
  }
}

function playTR() {
  if (animating) return;
  animating = true;
  const start = performance.now();
  const step = now => {
    played = Math.min(1, Math.max(0, now - start) / PLAY_MS);
    animating = played < 1;
    drawPlots(loaded.get(name));
    if (animating) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function setUp() {
  const go = i => { index = i; draw(); };
  $('seq-prev').onclick = () => go(index - 1);
  $('seq-next').onclick = () => go(index + 1);
  $('seq-slider').oninput = $('seq-tr').onchange = event => go(Number(event.target.value) - 1);
  $('seq-overlay').onchange = $('seq-trim').onchange = draw;
  $('seq-play').onclick = playTR;
  for (const button of document.querySelectorAll('[data-jump]')) {
    button.onclick = () => {
      const { firstImaging, nImaging } = loaded.get(name);
      go({ dummy: 0, first: firstImaging, middle: firstImaging + Math.floor(nImaging / 2) }[button.dataset.jump]);
    };
  }
  const pointAt = time => {
    cursor = time;
    if (loaded.has(name)) drawPlots(loaded.get(name));
  };
  $('seq-waves').onpointermove = event => pointAt(timeAt(event, $('seq-waves')));
  $('seq-waves').onpointerleave = () => pointAt(null);
  $('seq-open').onchange = async event => {
    const [file] = event.target.files;
    if (!file) return;
    const seq = parseSeq(await file.text());
    event.target.value = '';
    if (!seq.trs.length) { $('seq-facts').textContent = `${file.name} has no sequence blocks.`; return; }
    loaded.set(file.name, seq);
    showSequence(file.name);
  };
  registerTab('sequence', { show: open, resize: draw });
}
setUp();
