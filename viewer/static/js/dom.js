// Small helpers shared by every tab.

export const $ = id => document.getElementById(id);
export const capitalize = text => text[0].toUpperCase() + text.slice(1);
export const show = (id, visible) => { $(id).hidden = !visible; };

/** One decimal, and never "-0.0". */
export const fixed1 = value => (Math.abs(value) < 0.05 ? 0 : value).toFixed(1);

export const COLORS = {
  axis: '#263554', text: '#94a3b8', marker: '#f87171', now: '#ffbd67', path: '#42e4d4',
  rf: '#a78bfa', gx: '#38bdf8', gy: '#34d399', gz: '#fbbf24', adc: '#f87171',
};
export const MONO = 'ui-monospace, Consolas, monospace';

/** Fill a <select>. label(value) gives the visible text. */
export function fillSelect(select, values, label, chosen = values[0]) {
  select.replaceChildren(...values.map(value => new Option(label(value), value, false, value === chosen)));
}

/** Match a canvas to its size on the page, clear it, and return a context that works in CSS pixels. */
export function canvas2d(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const box = canvas.getBoundingClientRect();
  const w = Math.max(200, Math.floor(box.width));
  const h = Math.max(150, Math.floor(box.height));
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

/** Stroke a line through points [[x, y], ...]. */
export function polyline(ctx, points, color, width = 1.5, dash = []) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  for (const [x, y] of points) ctx.lineTo(x, y);
  ctx.stroke();
  ctx.restore();
}

export function dot(ctx, x, y, color, radius = 4) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.fill();
}

/** A card with a title, an image that opens enlarged, and a caption. */
export function imageCard(title, src, caption = '') {
  const card = document.createElement('figure');
  const heading = document.createElement('strong');
  const text = document.createElement('figcaption');
  const img = new Image();
  heading.textContent = title;
  text.textContent = caption;
  Object.assign(img, { src, alt: title });
  enlargeOnClick(img);
  card.append(heading, img, text);
  return card;
}

export function enlargeOnClick(img) {
  img.onclick = () => {
    $('lightbox-img').src = img.src;
    show('lightbox', true);
  };
}

$('lightbox').onclick = () => show('lightbox', false);
document.addEventListener('keydown', event => {
  if (event.key !== 'Escape' || $('lightbox').hidden) return;
  show('lightbox', false);
  event.stopImmediatePropagation();
});
