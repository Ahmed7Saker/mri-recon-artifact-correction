// k-space plots. All positions are in k-space steps (1 / FOV).

import { COLORS } from './dom.js';

const PLANNED = '#9c8bea';

/** Axes, the sampled square and the disk inside it. Returns the page position of a k-space position. */
export function kspaceFrame(ctx, w, h, half, margin = 10) {
  const scale = (Math.min(w, h) / 2 - 12) / (half + margin);
  const x = kx => w / 2 + kx * scale;
  const y = ky => h / 2 - ky * scale;
  ctx.save();
  ctx.strokeStyle = COLORS.axis;
  ctx.lineWidth = 1;
  ctx.strokeRect(x(-half), y(half), 2 * half * scale, 2 * half * scale);
  ctx.beginPath();
  ctx.moveTo(x(-half - margin / 2), y(0));
  ctx.lineTo(x(half + margin / 2), y(0));
  ctx.moveTo(x(0), y(-half - margin / 2));
  ctx.lineTo(x(0), y(half + margin / 2));
  ctx.stroke();
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.arc(x(0), y(0), half * scale, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.restore();
  return { x, y, scale };
}

const isShifted = scan => ['gradients', 'motion'].includes(scan.imperfection);

/** The scan after `done` shots: what is still planned, what was sampled, and the current shot. Draws on what is there. */
export function drawTrajectory(ctx, w, h, scan, done) {
  const side = Math.min(w, h);
  const scale = side / 148;
  const trace = (points, color, width) => {
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    ctx.beginPath();
    for (const [x, y] of points) ctx.lineTo(x, y);
    ctx.stroke();
  };
  ctx.save();
  ctx.translate(w / 2, h / 2);
  ctx.scale(scale, -scale);
  for (let i = -64; i <= 64; i += 16) {
    trace([[-64, i], [64, i]], '#19262d', 0.65 / scale);
    trace([[i, -64], [i, 64]], '#19262d', 0.65 / scale);
  }
  trace([[-70, 0], [70, 0]], '#425361', 0.65 / scale);
  trace([[0, -70], [0, 70]], '#425361', 0.65 / scale);

  scan.planned_shots.forEach((points, i) => {
    if (i >= done) trace(points, '#263742', 0.35);
    else if (isShifted(scan)) trace(points, `${PLANNED}99`, 0.36);
  });
  const dense = scan.design !== 'spiral';
  for (const points of scan.actual_shots.slice(0, done - 1)) {
    trace(points, dense ? '#42dccd99' : COLORS.path, dense ? 0.26 : 0.4);
  }
  const current = scan.actual_shots[done - 1];
  trace(current, COLORS.now, 0.86);
  ctx.fillStyle = '#ffd484';
  ctx.beginPath();
  ctx.arc(...current.at(-1), 1.3, 0, 2 * Math.PI);
  ctx.fill();
  ctx.restore();

  ctx.fillStyle = '#9badbc';
  ctx.font = `${Math.max(11, side * 0.041)}px Segoe UI, sans-serif`;
  ctx.fillText('kᵧ', w / 2 + 7, h / 2 - 0.45 * side);
  ctx.fillText('kₓ', w / 2 + 0.445 * side, h / 2 + 16);
}

export const trajectoryLegend = scan =>
  `${isShifted(scan) ? '<i class="planned"></i>Planned' : ''}<i></i>Sampled<i class="now"></i>Current`;
