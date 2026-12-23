// Export a case study as a 1920 x 1080 slide (PNG) or a silent 8-second clip (WebM), drawn on a canvas of its own.

import { LABELS } from './options.js';
import { drawTrajectory } from './trajectory.js';

const CLIP_MS = 8000, SCAN_MS = 5500;                                 // the clip ends with the finished image
const MINT = '#56e0cd', WHITE = '#f3f7fc', MUTED = '#a1b1c3';

/** Load the images, then return a canvas and paint(i), which draws movie frame i. */
async function makeSlide(scan, study, protocol, pair, withMovie) {
  const canvas = Object.assign(document.createElement('canvas'), { width: 1920, height: 1080 });
  const ctx = canvas.getContext('2d');
  const picture = id => scan.comparisons.find(c => c.id === id);
  const shown = pair.map(picture);
  const moving = picture(study.moving);
  const scored = picture(study.imperfection === 'none' ? 'recon' : study.pair[1]);
  const images = new Map();
  await Promise.all([...shown, ...(withMovie ? scan.frames : [])].map(async item => {
    const img = Object.assign(new Image(), { src: item.img });
    await img.decode();
    images.set(item, img);
  }));

  const text = (value, x, y, size, color = WHITE, weight = 500) => {
    ctx.fillStyle = color;
    ctx.font = `${weight} ${size}px "Segoe UI", sans-serif`;
    ctx.fillText(value, x, y);
  };
  const rect = (x, y, w, h, color) => {
    ctx.fillStyle = color;
    ctx.fillRect(x, y, w, h);
  };

  function paint(i) {
    const f = scan.frames[i], complete = i === scan.frames.length - 1;
    rect(0, 0, 1920, 1080, '#0b1017');
    text(`MRI ARTIFACT STUDIO     /     CASE 0${study.step[4]}`, 76, 70, 25, MINT, 600);
    text(study.title, 72, 148, 60, WHITE, 600);
    text(protocol, 76, 205, 29, MUTED);
    [null, ...shown].forEach((item, j) => {
      const x = 72 + j * 600, building = item === moving && !complete;
      rect(x, 250, 576, 610, '#020509');
      text(item ? LABELS[item.id] : 'k-space trajectory', x + 24, 302, 31, WHITE, 600);
      ctx.save();
      ctx.translate(x + 50, 320);
      if (item) ctx.drawImage(images.get(building ? f : item), 0, 0, 476, 476);
      else drawTrajectory(ctx, 476, 476, scan, f.shots_done);
      ctx.restore();
      const caption = !item ? `TR ${f.shots_done} / ${scan.n_shots}` : building ? `NRMSE ${f.nrmse_own_pct} %`
        : item.metrics ? `Final NRMSE ${item.metrics.nrmse_own_pct} %` : item.caption;
      text(caption, x + 24, 837, 26, j === 1 ? MINT : MUTED);
    });
    rect(72, 891, 1776, 6, '#24313e');
    rect(72, 891, 1776 * f.shots_done / scan.n_shots, 6, MINT);
    const { nrmse_own_pct: nrmse, ssim_own: ssim, psnr_own_db: psnr } = scored.metrics;
    const result = [`NRMSE ${nrmse} %`, `SSIM ${ssim}`, `PSNR ${psnr} dB`].join('     ·     ');
    text(complete ? `${LABELS[scored.id]}     /     ${result}`
      : `${LABELS[moving.id]} in progress     /     ${f.shots_done} of ${scan.n_shots} imaging shots`,
    74, 990, 33, WHITE, 600);
    text(`${scan.scan_s.toFixed(2)} s scan`, 1590, 990, 32, MINT);
  }
  return { canvas, paint };
}

export async function saveSlide(scan, study, protocol, pair) {
  const { canvas, paint } = await makeSlide(scan, study, protocol, pair, false);
  paint(scan.frames.length - 1);
  download(await new Promise(resolve => canvas.toBlob(resolve, 'image/png')), `MRI-${study.step}-${scan.design}.png`);
}

export async function saveClip(scan, study, protocol) {
  const { canvas, paint } = await makeSlide(scan, study, protocol, study.pair, true);
  const stream = canvas.captureStream(24);
  try {
    const recorder = new MediaRecorder(stream, { mimeType: 'video/webm', videoBitsPerSecond: 8e6 });
    const chunks = [];
    const finished = new Promise((resolve, reject) => {
      recorder.ondataavailable = event => chunks.push(event.data);
      recorder.onstop = () => resolve(new Blob(chunks, { type: 'video/webm' }));
      recorder.onerror = () => reject(new Error('Video recording failed in this browser.'));
    });
    recorder.start();
    const start = await new Promise(requestAnimationFrame);
    for (let elapsed = 0; elapsed < CLIP_MS && recorder.state === 'recording';) {
      paint(Math.min(scan.frames.length - 1, Math.floor(elapsed * scan.frames.length / SCAN_MS)));
      elapsed = Math.max(0, await new Promise(requestAnimationFrame) - start);
    }
    if (recorder.state !== 'inactive') recorder.stop();
    download(await finished, `MRI-${study.step}-${scan.design}.webm`);
  } finally {
    stream.getTracks().forEach(track => track.stop());
  }
}

export function download(blob, name) {
  if (!blob?.size) throw new Error('The browser returned an empty file.');
  const link = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: name });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
}
