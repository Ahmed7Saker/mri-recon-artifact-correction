// The lower half of the case studies: the measurements, figures and log of the full run.

import { $, capitalize, enlargeOnClick, show } from './dom.js';
import { icon } from './icons.js';
import { DESIGNS, LABELS } from './options.js';
import { state } from './state.js';

/** Results of one case: the rows that match its settings, as bars and as a table. */
export function analyse(c, settings) {
  const step = state.results.steps[c.step];
  const rows = step.rows.filter(r => r.noise === settings.noise && r.smoothing === settings.smoothing
    && (!c.column || r[c.column] === settings.severity));
  fillPanel(step, rows, 'Compare results', 'Execution log');
  $('metric-help').textContent = 'Own: against the best image this design can give (square or disk of k-space). '
    + 'Common: against the full square for every design. The arrow shows the better direction.';
  show('metric', true);
  show('bars', true);
  if (!rows.length) {
    $('bars').textContent = step.rows.length ? 'This run has no measurement for these settings.'
      : 'No results yet. Start this step under “Batch simulations”.';
    return;
  }
  const metric = $('metric').value;
  const top = metric.startsWith('ssim') ? 1 : Math.max(...rows.map(r => r[metric]), 0.001);
  const chosen = c.column ? c.pair[1] : settings.dcf;
  $('bars').replaceChildren(...DESIGNS.map(design => {
    const block = document.createElement('div');
    block.innerHTML = `<strong>${icon(design)}${capitalize(design)}</strong>`;
    for (const row of rows.filter(r => r.design === design)) {
      const name = row.dcf ?? row.state, bar = document.createElement('div');
      bar.className = design === settings.design && name === chosen ? 'bar selected' : 'bar';
      bar.innerHTML = '<span></span><i><b></b></i><output></output>';
      bar.querySelector('span').textContent = LABELS[name];
      bar.querySelector('b').style.width = `${Math.max(0, 100 * row[metric] / top)}%`;
      bar.querySelector('output').textContent = row[metric];
      block.append(bar);
    }
    return block;
  }));
}

/** The summary page: one card per case with its clean errors, and the whole summary table. */
export function summarise(cases, open) {
  $('summary-grid').replaceChildren(...cases.map((c, i) => {
    const strongest = state.results.steps[c.step].rows.at(-1)?.[c.column];
    const rows = state.results.steps[c.step].rows.filter(r => r.noise === 'clean' && r.smoothing === 'none'
      && (!c.column || r[c.column] === strongest));
    const card = document.createElement('button');
    card.innerHTML = `<strong>${i + 1} · ${c.title}</strong>`;
    card.onclick = () => open(i);
    for (const design of DESIGNS) {
      const names = c.column ? ['uncorrected', c.pair[1]] : [design === 'cartesian' ? 'fft' : 'pipe-menon'];
      const text = names.map(name => {
        const row = rows.find(r => r.design === design && (r.state ?? r.dcf) === name);
        return row ? `${Number(row.nrmse_own_pct).toFixed(2)} %` : '–';
      }).join(' → ');
      card.innerHTML += `<span class="row between">${capitalize(design)}<b>${text}</b></span>`;
    }
    return card;
  }));
  const { summary } = state.results;
  fillPanel(summary, summary.rows, 'Summary data', 'Summary tables');
  $('metric-help').textContent = 'Every case of step 1, and the strongest level of steps 2 to 4.';
  show('metric', false);
  show('bars', false);
}

function fillPanel(step, rows, title, logTitle) {
  $('analysis-title').textContent = title;
  $('analysis-source').textContent = step.source ?? 'No results yet';
  $('log-title').textContent = logTitle;
  $('log-text').textContent = step.log || 'No log.';
  $('data-title').textContent = `All measurements (${rows.length})`;
  const columns = Object.keys(rows[0] ?? {});
  $('data-head').replaceChildren(tableRow('th', columns.map(name => name.replaceAll('_', ' '))));
  $('data-body').replaceChildren(...rows.map(row => tableRow('td', columns.map(name => row[name] ?? '–'))));
  show('figures', Boolean(step.images?.length));
  $('figure-list').replaceChildren(...(step.images ?? []).map(({ url, name }) => {
    const img = Object.assign(new Image(), { className: 'figure', loading: 'lazy', src: url, alt: name });
    enlargeOnClick(img);
    return img;
  }));
}

function tableRow(tag, values) {
  const row = document.createElement('tr');
  row.append(...values.map(value => Object.assign(document.createElement(tag), { textContent: value })));
  return row;
}
