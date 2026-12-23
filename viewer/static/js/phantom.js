// The phantom: tissue maps, ground truths, and how the signal settles during the dummy pulses.

import { getJSON } from './api.js';
import { $, COLORS, MONO, canvas2d, imageCard, polyline } from './dom.js';
import { registerTab } from './tabs.js';

let page = null;

async function open() {
  if (!page) {
    try {
      page = await getJSON('/api/phantom');
    } catch (error) {
      $('phantom-facts').textContent = `Phantom unavailable: ${error.message}`;
      return;
    }
    $('phantom-facts').textContent = page.facts.join(' · ');
    $('phantom-maps').replaceChildren(...page.maps.map(({ label, img }) => imageCard(label, img)));
  }
  drawSignal();
}

/** Signal right after every pulse, from the first dummy on. */
function drawSignal() {
  if (!page) return;
  const { ctx, w, h } = canvas2d($('phantom-signal'));
  const { n_dummy: dummies, curves } = page.steady_state;
  const n = curves[0].signal.length;
  const left = 44, right = 12, top = 26, bottom = 26;
  const limit = 1.08 * Math.max(...curves.flatMap(c => c.signal));
  const x = i => left + i / (n - 1) * (w - left - right), y = v => h - bottom - v / limit * (h - top - bottom);
  ctx.fillStyle = 'rgba(245, 158, 11, 0.08)';
  ctx.fillRect(left, top, x(dummies) - left, h - top - bottom);
  polyline(ctx, [[x(dummies), top], [x(dummies), h - bottom]], COLORS.now, 1, [4, 3]);
  polyline(ctx, [[left, h - bottom], [w - right, h - bottom]], COLORS.axis);
  ctx.font = `11px ${MONO}`;
  ctx.fillStyle = COLORS.now;
  ctx.fillText(`${dummies} dummy pulses`, left + 6, 16);
  ctx.fillStyle = COLORS.text;
  ctx.fillText('imaging', x(dummies) + 4, 16);
  for (const tick of [0, 0.1, 0.2]) ctx.fillText(tick.toFixed(1), 14, y(tick) + 4);
  ctx.fillText('pulse 1', left, h - 8);
  ctx.textAlign = 'right';
  ctx.fillText(`pulse ${n}`, w - right, h - 8);
  curves.forEach(({ label, signal }, j) => {
    const color = [COLORS.gx, COLORS.gy, COLORS.rf][j];
    polyline(ctx, signal.map((v, i) => [x(i), y(v)]), color, 2);
    ctx.fillStyle = color;
    ctx.fillText(label, x(dummies) - 10, top + 18 + 16 * j);
  });
  ctx.textAlign = 'left';
}

registerTab('phantom', { show: open, resize: drawSignal });
