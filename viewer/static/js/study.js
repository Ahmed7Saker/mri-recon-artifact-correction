// Case studies: four prepared scans, one per step, with their movie, scores and the results of the full run.

import { getScan } from './api.js';
import { analyse, summarise } from './analysis.js';
import { saveClip, saveSlide } from './capture.js';
import { $, canvas2d, capitalize, enlargeOnClick, fillSelect, show } from './dom.js';
import { icon } from './icons.js';
import {
  DESIGNS, LABELS, NOISE, SEVERITIES, SHOTS, SMOOTHING, WEIGHTS, noiseLabel, severityLabel, smoothingLabel, validWeights,
} from './options.js';
import { state } from './state.js';
import { activeTab, registerTab, switchTab } from './tabs.js';
import { drawTrajectory, trajectoryLegend } from './trajectory.js';

// pair: the two images shown at first; moving: the one that builds up while the scan plays.
const CASES = [
  { step: 'step1_reconstruction', imperfection: 'none', design: 'spiral', title: 'Image reconstruction',
    short: 'Reconstruction', pair: ['recon', 'truth'], moving: 'recon' },
  { step: 'step2_b0', imperfection: 'b0', design: 'spiral', title: 'B₀ off-resonance', short: 'B₀ off-resonance',
    column: 'peak_hz', label: 'Peak field offset', pair: ['uncorrected', 'corrected'], moving: 'uncorrected',
    insight: 'The dual-echo field map estimates local frequency offsets. Compare the edges before and after correction.' },
  { step: 'step3_gradients', imperfection: 'gradients', design: 'radial', title: 'Gradient delay & eddy currents',
    short: 'Gradient errors', column: 'level', label: 'Gradient error', pair: ['uncorrected', 'calibrated'],
    moving: 'calibrated',
    insight: 'Gradient delays shift the sampled path. Calibration estimates where the scanner actually sampled.' },
  { step: 'step4_motion', imperfection: 'motion', design: 'cartesian', title: 'Head motion', short: 'Head motion',
    column: 'motion_mm_deg', label: 'Motion amplitude', pair: ['uncorrected', 'navigator'], moving: 'navigator',
    insight: 'The orbital navigator measures rotation and translation for each shot. Compare the ghosting at the edges.' },
];
const RECONSTRUCTION_INSIGHT = {
  cartesian: 'Parallel lines cover a square in k-space. The inverse FFT reconstructs the image directly.',
  radial: 'Spokes cross the centre repeatedly. Density compensation reduces the weight of those oversampled points.',
  spiral: 'Each interleave winds out from the centre. Density compensation balances the dense centre and the outer turns.',
};
const SLOTS = ['middle', 'right'];                                  // the two image panes
const MOVIE_MS = 5000, TOUR_PAUSE_MS = 4500;

const defaults = c => ({
  design: c.design, imperfection: c.imperfection, severity: SEVERITIES[c.imperfection][0], noise: 'clean',
  smoothing: 'none', dcf: WEIGHTS[c.design][0],
});
const settings = CASES.map(defaults);
const number = i => String(i + 1).padStart(2, '0');

let index = 0, scan = null, frame = 0, zoom = 1, request = 0;
let timer = null, touring = false, presenting = false;
const picture = id => scan.comparisons.find(c => c.id === id);
const lastFrame = () => scan.frames.length - 1;

// ------------------------------------------------------------------ opening a case
async function openCase(i, fromTour = false) {
  if (!fromTour) pause();
  clearTimeout(timer);
  const token = ++request;
  index = i;
  scan = null;
  $('summary').classList.remove('active');
  [...$('cases').children].forEach((button, j) => button.setAttribute('aria-pressed', i === j));
  showOverview(false);
  drawControls();
  analyse(CASES[index], settings[index]);
  setZoom(1);
  $('export').disabled = true;
  for (const id of ['exports', 'scores', 'finding']) show(id, false);
  $('stage').classList.add('loading');
  $('scan-status').textContent = `Preparing the ${settings[i].design} scan…`;
  try {
    const loaded = await getScan(settings[i]);
    if (token !== request) return;                                   // another case was opened meanwhile
    scan = loaded;
    drawScan();
    if (fromTour && touring) play(true);
  } catch (error) {
    if (token !== request) return;
    pause();
    const retry = Object.assign(document.createElement('button'), { className: 'btn', textContent: 'Reset this case' });
    retry.onclick = $('reset').onclick;
    $('scan-status').replaceChildren(`Scan unavailable: ${error.message} `, retry);
  }
}

function drawControls() {
  const c = CASES[index], s = settings[index];
  $('case-title').textContent = c.title;
  $('position').textContent = `CASE ${number(index)} / ${number(CASES.length - 1)}`;
  $('protocol').textContent = protocol();
  [...$('designs').children].forEach((button, j) => button.setAttribute('aria-pressed', DESIGNS[j] === s.design));
  $('scan-settings').replaceChildren();
  if (c.column) addSetting(c.label, 'severity', SEVERITIES[c.imperfection], v => severityLabel(c.imperfection, v));
  else if (s.design !== 'cartesian') addSetting('Density compensation', 'dcf', WEIGHTS[s.design], v => LABELS[v]);
  addSetting('Receiver noise', 'noise', NOISE, noiseLabel);
  addSetting('Smoothing', 'smoothing', SMOOTHING, smoothingLabel);
}

function addSetting(title, key, values, label) {
  const wrap = document.createElement('label'), select = document.createElement('select');
  const position = $('scan-settings').children.length;
  fillSelect(select, values, label, settings[index][key]);
  select.onchange = () => {
    settings[index][key] = values[select.selectedIndex];
    openCase(index);
    $('scan-settings').children[position].querySelector('select').focus();
  };
  wrap.append(title, select);
  $('scan-settings').append(wrap);
}

function protocol() {
  const c = CASES[index], s = settings[index], n = state.config.matrix;
  return ['BrainWeb 05', 'Axial slice 64', `${n} × ${n}`, capitalize(s.design),
    c.column ? severityLabel(c.imperfection, s.severity) : LABELS[s.dcf], s.noise === 'clean' ? 'Clean' : 'SNR 30',
    s.smoothing === 'none' ? '' : `${capitalize(s.smoothing)} smoothing`].filter(Boolean).join('  ·  ');
}

function drawScan() {
  $('stage').classList.remove('loading');
  $('scan-status').textContent = '';
  $('export').disabled = false;
  $('progress').max = lastFrame();
  $('path-name').textContent = capitalize(scan.design);
  $('path-key').innerHTML = trajectoryLegend(scan);
  SLOTS.forEach((slot, j) => {
    const select = $(slot), other = $(SLOTS[1 - j]);
    fillSelect(select, scan.comparisons.map(c => c.id), id => LABELS[id], CASES[index].pair[j]);
    select.dataset.last = select.value;
    select.onchange = () => {
      pause();
      if (select.value === other.value) other.value = select.dataset.last;   // swap instead of showing one twice
      for (const id of SLOTS) $(id).dataset.last = $(id).value;
      drawFrame(lastFrame());
    };
  });
  drawScores();
  drawFrame(lastFrame());
}

function drawScores() {
  const c = CASES[index], design = settings[index].design;
  const result = picture(index === 0 ? 'recon' : c.pair[1]).metrics;
  const before = picture('uncorrected')?.metrics;
  $('scores').innerHTML = [
    ['Final NRMSE', result.nrmse_own_pct, '%', 'Normalised error against the design’s own reference · lower is better'],
    ['Final SSIM', result.ssim_own, '', 'Structural similarity · closer to 1 is better'],
    ['Final PSNR', result.psnr_own_db, 'dB', 'Peak signal-to-noise ratio · higher is better'],
    ['Scan time', scan.scan_s.toFixed(2), 's', 'Imaging time without the dummy pulses'],
    ['Samples', scan.n_samples.toLocaleString('en-US'), '', 'Imaging samples'],
  ].map(([label, value, unit, help]) =>
    `<div title="${help}"><span>${label}</span><b>${value} <small>${unit}</small></b></div>`).join('');
  $('insight').innerHTML = before
    ? `<strong>Final NRMSE ${before.nrmse_own_pct} % → ${result.nrmse_own_pct} %</strong> ${c.insight}`
    : `<strong>${scan.n_shots} ${SHOTS[design]} in ${scan.scan_s.toFixed(2)} s</strong> ${RECONSTRUCTION_INSIGHT[design]}`;
  show('scores', true);
  show('finding', true);
}

function drawFrame(i) {
  if (!scan) return;
  frame = i;
  const f = scan.frames[i];
  $('shots').textContent = `TR ${f.shots_done} / ${scan.n_shots}`;
  $('progress').value = i;
  $('progress').style.setProperty('--fill', `${100 * i / lastFrame()}%`);
  const { ctx, w, h } = canvas2d($('path'));
  drawTrajectory(ctx, w, h, scan, f.shots_done);
  for (const slot of SLOTS) {
    const shown = picture($(slot).value);
    const building = shown.id === CASES[index].moving && i < lastFrame();
    const img = $(`${slot}-img`);
    img.src = building ? f.img : shown.img;
    img.alt = LABELS[shown.id];
    enlargeOnClick(img);
    $(`${slot}-info`).textContent = building ? `TR ${f.shots_done} · NRMSE ${f.nrmse_own_pct} %`
      : shown.metrics ? `Final NRMSE ${shown.metrics.nrmse_own_pct} %` : shown.caption;
  }
}

// ------------------------------------------------------------------ playing the scan
function drawPlayer(playing) {
  $('play').innerHTML = icon(playing ? 'pause' : 'play');
  $('play').setAttribute('aria-label', playing ? 'Pause scan' : 'Play scan');
  $('tour').innerHTML = icon(touring ? 'pause' : 'play') + (touring ? 'Stop tour' : 'Play tour');
}

function pause() {
  clearTimeout(timer);
  timer = null;
  touring = false;
  drawPlayer(false);
}

function play(fromStart = false) {
  if (!scan) return;
  clearTimeout(timer);
  const c = CASES[index];
  if (!SLOTS.some(slot => $(slot).value === c.moving)) {              // bring the moving image back into view
    const select = $(SLOTS[c.pair.indexOf(c.moving)]);
    select.value = select.dataset.last = c.moving;
  }
  if (fromStart || frame === lastFrame()) drawFrame(0);
  drawPlayer(true);
  const step = () => {
    if (frame === lastFrame()) {
      if (touring && index < CASES.length - 1) timer = setTimeout(openCase, TOUR_PAUSE_MS, index + 1, true);
      else pause();
      return;
    }
    timer = setTimeout(() => { drawFrame(frame + 1); step(); }, MOVIE_MS / lastFrame() / Number($('speed').value));
  };
  step();
}

function setZoom(level) {
  zoom = level;
  $('magnify').innerHTML = `${icon('zoom')}${level}×`;
  for (const slot of SLOTS) {
    $(`${slot}-img`).style.transform = `scale(${level})`;
    $(`${slot}-img`).style.transformOrigin = 'center';
  }
}

/** While zoomed in, both images follow the pointer, so they always show the same place. */
function followPointer(event) {
  if (zoom === 1) return;
  const box = event.currentTarget.getBoundingClientRect(), side = Math.min(box.width, box.height);
  const percent = offset => `${Math.min(100, Math.max(0, 50 + 100 * offset / side))}%`;
  const origin = `${percent(event.clientX - box.x - box.width / 2)} ${percent(event.clientY - box.y - box.height / 2)}`;
  for (const slot of SLOTS) $(`${slot}-img`).style.transformOrigin = origin;
}

// ------------------------------------------------------------------ presentation mode and summary
function present(on) {
  pause();
  if (on && activeTab() !== 'study') switchTab('study');
  if (on && !$('overview').hidden) openCase(index);
  if (on) CASES.forEach(c => getScan(defaults(c)).catch(() => {}));   // have all four scans ready for the tour
  presenting = on;
  document.body.classList.toggle('presenting', on);
  window.scrollTo(0, 0);
  if (!on && document.fullscreenElement) document.exitFullscreen();
  resize();
}

function showOverview(on) {
  show('overview', on);
  show('workspace', !on);
  show('job-run-step', !on);
  document.querySelector('.settings').hidden = on;
}

function openSummary() {
  pause();
  ++request;
  $('summary').classList.add('active');
  for (const button of $('cases').children) button.setAttribute('aria-pressed', false);
  showOverview(true);
  summarise(CASES, i => {
    settings[i] = defaults(CASES[i]);
    openCase(i);
  });
}

function resize() {
  if (scan && $('overview').hidden && activeTab() === 'study') drawFrame(frame);
}

// ------------------------------------------------------------------ export
async function capture(save, message) {
  pause();
  show('exports', false);
  $('export').disabled = true;
  $('capture-status').textContent = message;
  try {
    await save(scan, CASES[index], protocol(), SLOTS.map(slot => $(slot).value));
    $('capture-status').textContent = '';
  } catch (error) {
    $('capture-status').textContent = error.message;
  } finally {
    $('export').disabled = false;
  }
}

// ------------------------------------------------------------------ controls
const KEYS = {
  p: () => present(!presenting),
  f: () => presenting && document.fullscreenEnabled && $('full').click(),
  arrowright: () => $('next').click(),
  arrowleft: () => $('prev').click(),
  ' ': () => $('play').click(),
};

function onKey(event) {
  if (event.altKey || event.metaKey || event.ctrlKey || !$('lightbox').hidden || activeTab() !== 'study') return;
  if (event.key === 'Escape') {
    if (!$('exports').hidden) show('exports', false);
    else if (presenting) present(false);
    return;
  }
  const key = event.key.toLowerCase();
  if (!KEYS[key] || event.repeat || event.target.matches('select, input, textarea')) return;
  if (!$('overview').hidden && key !== 'p') return;
  if (key === ' ') {
    if (!presenting && event.target.matches('button, summary')) return;     // the space bar presses that button
    event.preventDefault();
  }
  KEYS[key]();
}

function setUp() {
  $('cases').innerHTML = CASES.map((c, i) => `<button><span>${number(i)}</span>${c.short}</button>`).join('');
  [...$('cases').children].forEach((button, i) => { button.onclick = () => openCase(i); });
  $('designs').innerHTML = DESIGNS.map(d => `<button>${icon(d)}${capitalize(d)}</button>`).join('');
  [...$('designs').children].forEach((button, i) => {
    button.onclick = () => {
      const s = settings[index], design = DESIGNS[i];
      if (s.design === design) return;
      Object.assign(s, { design, dcf: validWeights(design, s.dcf) });
      openCase(index);
    };
  });

  $('play').onclick = () => (timer ? pause() : play());
  $('restart').onclick = () => { pause(); play(true); };
  $('progress').oninput = event => { pause(); drawFrame(Number(event.target.value)); };
  $('magnify').onclick = () => setZoom(zoom === 4 ? 1 : zoom * 2);
  for (const slot of SLOTS) {
    const screen = $(`${slot}-img`).parentElement;
    screen.onpointermove = followPointer;
    screen.parentElement.querySelector('.zoom').onclick = () => $(`${slot}-img`).click();
  }

  $('reset').onclick = () => { settings[index] = defaults(CASES[index]); openCase(index); };
  $('open-live').onclick = () => switchTab('live', settings[index]);
  $('summary').onclick = openSummary;
  $('metric').onchange = () => analyse(CASES[index], settings[index]);

  $('present').onclick = () => present(true);
  $('exit').onclick = () => present(false);
  $('prev').onclick = () => openCase((index + CASES.length - 1) % CASES.length);
  $('next').onclick = () => openCase((index + 1) % CASES.length);
  $('tour').onclick = () => {
    const start = !touring;
    pause();
    if (!start) return;
    touring = true;
    CASES.forEach((c, i) => { settings[i] = defaults(c); });
    drawPlayer(true);
    openCase(0, true);
  };
  $('full').onclick = () => {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen();
  };
  show('full', document.fullscreenEnabled);

  $('export').onclick = () => show('exports', $('exports').hidden);
  $('export-image').onclick = () => capture(saveSlide, 'Rendering the slide…');
  $('export-video').onclick = () => capture(saveClip, 'Rendering an 8-second clip. Keep this tab visible…');
  const canRecord = window.MediaRecorder?.isTypeSupported('video/webm') && HTMLCanvasElement.prototype.captureStream;
  show('export-video', Boolean(canRecord));
  document.addEventListener('click', event => { if (!event.target.closest('.export-wrap')) show('exports', false); });
  document.addEventListener('keydown', onKey);
  new ResizeObserver(resize).observe($('path'));
  registerTab('study', { show: resize, hide: pause, resize });
  drawPlayer(false);
}
setUp();

/** Called when results have arrived: at the start, and after a batch run. */
export function refreshStudy() {
  $('summary').disabled = false;
  if (!$('overview').hidden) openSummary();
  else if (request) analyse(CASES[index], settings[index]);
  else openCase(0);
}

export const openStep = () => CASES[index].step;
