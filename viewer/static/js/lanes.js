// Waveforms drawn in lanes under each other (RF, Gx, Gy, Gz, ADC) over a common time axis.

import { COLORS, MONO } from './dom.js';

const LEFT = 62, RIGHT = 14, TOP = 8, BOTTOM = 24;

/** Where lane j of n sits: its zero line, and the height of a full-scale value. */
function laneBox(h, n, j, positive) {
  const height = (h - TOP - BOTTOM) / n;
  const top = TOP + j * height, bottom = top + height - 6;
  return positive
    ? { top, bottom, zero: bottom - 3, reach: bottom - top - 8 }
    : { top, bottom, zero: (top + bottom) / 2, reach: (bottom - top - 6) / 2 };
}

/**
 * lanes: [{label, color, limit, positive, traces: [values, ...], selected}], limit = the full-scale value.
 * count: samples across the width; until: samples drawn so far; seconds: length of the time axis.
 */
export function drawLanes(ctx, w, h, lanes, count, seconds, until = count) {
  const x = i => LEFT + (i / count) * (w - LEFT - RIGHT);
  ctx.save();
  lanes.forEach((lane, j) => {
    const box = laneBox(h, lanes.length, j, lane.positive);
    if (lane.selected) {
      ctx.fillStyle = 'rgba(85, 225, 206, 0.08)';
      ctx.fillRect(LEFT, box.top, w - LEFT - RIGHT, box.bottom - box.top);
    }
    ctx.lineWidth = 1;
    ctx.strokeStyle = COLORS.axis;
    ctx.beginPath();
    ctx.moveTo(LEFT, box.zero);
    ctx.lineTo(w - RIGHT, box.zero);
    ctx.stroke();
    ctx.fillStyle = ctx.strokeStyle = lane.color;
    ctx.font = `600 12px ${MONO}`;
    ctx.fillText(lane.label, 8, (box.top + box.bottom) / 2 + 4);
    lane.traces.forEach((values, t) => {
      const main = t === lane.traces.length - 1;
      ctx.globalAlpha = main ? 1 : 0.35;
      ctx.lineWidth = main ? 1.9 : 1.1;
      ctx.beginPath();
      for (let i = 0; i < Math.min(until, values.length); i++) {
        ctx.lineTo(x(i + 0.5), box.zero - Math.max(-1.08, Math.min(1.08, values[i] / lane.limit)) * box.reach);
      }
      ctx.stroke();
      ctx.globalAlpha = 1;
    });
  });
  ctx.fillStyle = COLORS.text;
  ctx.font = `11px ${MONO}`;
  for (let tick = 0; tick <= 4; tick++) {
    const text = `${(1e3 * seconds * tick / 4).toFixed(2)} ms`;
    ctx.textAlign = tick === 0 ? 'left' : tick === 4 ? 'right' : 'center';
    ctx.fillText(text, x(count * tick / 4), h - 6);
  }
  ctx.restore();
  return x;
}

/** The sample under the pointer, as a fraction of the time axis (0 to 1). */
export function timeAt(event, canvas) {
  const box = canvas.getBoundingClientRect();
  return Math.max(0, Math.min(1, (event.clientX - box.left - LEFT) / (box.width - LEFT - RIGHT)));
}

/** The lane under the pointer. */
export function laneAt(event, canvas, n) {
  const box = canvas.getBoundingClientRect();
  return Math.max(0, Math.min(n - 1, Math.floor((event.clientY - box.top - TOP) * n / (box.height - TOP - BOTTOM))));
}

/** The value under the pointer in lane j, as a fraction of full scale (-1 to 1). */
export function valueAt(event, canvas, n, j, positive) {
  const box = canvas.getBoundingClientRect();
  const lane = laneBox(box.height, n, j, positive);
  return Math.max(positive ? 0 : -1, Math.min(1, (lane.zero - (event.clientY - box.top)) / lane.reach));
}
