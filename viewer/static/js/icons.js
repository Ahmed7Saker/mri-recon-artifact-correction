// The line icons of the page. An element with data-icon="name" gets its icon from addIcons().

const PATHS = {
  layers: 'M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5',
  pulse: 'M2 12h5l3-9 4 18 3-9h5',
  brain: 'M12 5a3 3 0 0 0-6 1 4 4 0 0 0-2 7 4 4 0 0 0 2 5 3 3 0 0 0 6 1V5a3 3 0 0 1 6 1 4 4 0 0 1 2 7 4 4 0 0 1-2 5'
    + ' 3 3 0 0 1-6 1 M8 10q4 0 4 4m4-4q-4 0-4-4M4 13h3m13 0h-3',
  sequence: 'M2 8h4V3h5v5h11M2 16h8l3-5 4 10 2-5h3',
  pen: 'M4 16L17 3l4 4L8 20l-5 1z M14 6l4 4',
  present: 'M2 4h20M4 4v12h16V4M12 16v3m-4 3 4-3 4 3',
  bars: 'M3 21h18M5 17v-6m7 6V3m7 14V7',
  reset: 'M3 4v6h6M3 10a9 9 0 1 1 2 8',
  back: 'M11 5l-7 7 7 7M4 12h16',
  left: 'M15 5l-7 7 7 7',
  right: 'M9 5l7 7-7 7',
  expand: 'M4 10V4h6m4 0h6v6M4 14v6h6m4 0h6v-6',
  download: 'M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5',
  play: 'M6 4v16l14-8z',
  pause: 'M6 5h4v14H6zM14 5h4v14h-4z',
  image: 'M3 4h18v16H3zM3 17l6-7 5 6 3-3 4 4M16 8h.1',
  video: 'M3 5h13v14H3zM16 10l6-4v12l-6-4',
  zoom: 'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6M7 10h6m-3-3v6',
  bulb: 'M9 18c0-5-4-4-4-9a7 7 0 0 1 14 0c0 5-4 4-4 9zM10 21h4',
  cartesian: 'M3 4h18M3 8h18M3 12h18M3 16h18M3 20h18',
  radial: 'M2 12h20M12 2v20M5 5l14 14M5 19 19 5M3 8l18 8M3 16l18-8M8 3l8 18M8 21l8-18',
  spiral: 'M12 12a2 2 0 1 0 4 0 4 4 0 1 0-8 0 6 6 0 1 0 12 0 8 8 0 1 0-16 0 10 10 0 0 0 10 10',
};
const FILLED = ['play', 'pause'];

export function icon(name) {
  const fill = FILLED.includes(name) ? 'currentColor' : 'none';
  return `<svg class="icon" aria-hidden="true" viewBox="0 0 24 24"><path d="${PATHS[name]}" fill="${fill}"/></svg>`;
}

export function addIcons() {
  document.querySelectorAll('[data-icon]').forEach(el => el.insertAdjacentHTML('afterbegin', icon(el.dataset.icon)));
  document.getElementById('logo').innerHTML = Array.from({ length: 9 }, (_, i) =>
    `<path transform="rotate(${i * 40})" d="M2 1C3-8 22-8 18 6S-8 26-18 8"/>`).join('');
}
