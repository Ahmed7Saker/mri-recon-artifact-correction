// Read, sample and write Pulseq .seq files (versions 1.4 and 1.5, the parts that this project uses).

export const HZ_PER_MT = 42577.478;             // 1 mT/m of gradient in Hz/m

/** Pulseq stores the differences of a shape, run-length encoded: a value written twice is followed by its repeats. */
function decompress(packed, n) {
  if (packed.length === n) return Float64Array.from(packed);
  const out = new Float64Array(n);
  for (let i = 0, j = 0; i < packed.length; i++) {
    out[j++] = packed[i];
    if (packed[i] === packed[i + 1]) {
      for (let repeat = 0; repeat <= packed[i + 2]; repeat++) out[j++] = packed[i];
      i += 2;
    }
  }
  for (let i = 1; i < n; i++) out[i] += out[i - 1];
  return out;
}

/** Parse the text of a .seq file. A repetition (TR) starts at every block with an RF pulse. */
export function parseSeq(text) {
  const seq = { definitions: {}, blocks: [], rf: {}, gradients: {}, traps: {}, adcs: {}, shapes: {}, trs: [] };
  let section = '', shape = null;
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    if (line.startsWith('[')) { section = line.slice(1, -1); continue; }
    const words = line.split(/\s+/);
    const [id, ...v] = words.map(Number);
    if (section === 'DEFINITIONS') seq.definitions[words[0]] = words.slice(1);
    else if (section === 'BLOCKS') seq.blocks.push({ duration: v[0], rf: v[1], gx: v[2], gy: v[3], gz: v[4], adc: v[5] });
    else if (section === 'TRAP') seq.traps[id] = { amplitude: v[0], rise: v[1], flat: v[2], fall: v[3], delay: v[4] };
    else if (section === 'ADC') seq.adcs[id] = { samples: v[0], dwell: v[1], delay: v[2] };
    else if (section === 'RF') {
      const [center, delay] = words.length >= 12 ? [v[4], v[5]] : [null, v[4]];
      seq.rf[id] = { amplitude: v[0], shape: v[1], times: v[3], center, delay };
    } else if (section === 'GRADIENTS') {
      const [values, times, delay] = words.length >= 7 ? v.slice(3, 6) : v.slice(1, 4);
      seq.gradients[id] = { amplitude: v[0], shape: values, times, delay };
    } else if (section === 'SHAPES') {
      if (words[0] === 'shape_id') { shape = { id: words[1], packed: [] }; seq.shapes[shape.id] = shape; }
      else if (words[0] === 'num_samples') shape.n = Number(words[1]);
      else shape.packed.push(id);
    }
  }
  for (const [id, { packed, n }] of Object.entries(seq.shapes)) seq.shapes[id] = decompress(packed, n);
  const raster = (name, fallback) => Number(seq.definitions[name]?.[0] ?? fallback);
  seq.blockRaster = raster('BlockDurationRaster', 1e-5);
  seq.gradRaster = raster('GradientRasterTime', 1e-5);
  seq.rfRaster = raster('RadiofrequencyRasterTime', 1e-6);
  seq.fov = raster('FOV', 0.22);

  for (const block of seq.blocks) {
    if (block.rf || !seq.trs.length) seq.trs.push({ blocks: [], duration: 0, active: 0, imaging: false });
    const tr = seq.trs.at(-1);
    tr.blocks.push(block);
    tr.duration += block.duration * seq.blockRaster;
    tr.imaging ||= block.adc > 0;
    if (block.rf || block.gx || block.gy || block.gz || block.adc) tr.active = tr.duration;
  }
  const count = { true: 0, false: 0 };
  for (const tr of seq.trs) tr.number = ++count[tr.imaging];       // counts imaging and dummy TRs separately
  seq.nImaging = count.true;
  seq.nDummies = count.false;
  seq.firstImaging = Math.max(0, seq.trs.findIndex(tr => tr.imaging));
  return seq;
}

/** A shape on the raster centres (i + 0.5) dt of its block, linearly interpolated. */
function sampleShape(seq, event, raster, n, dt) {
  const out = new Float64Array(n);
  const values = seq.shapes[event.shape];
  const times = event.times ? seq.shapes[event.times] : values.map((_, j) => j + 0.5);
  for (let i = 0, j = 0; i < n; i++) {
    const t = ((i + 0.5) * dt - event.delay * 1e-6) / raster;
    if (t < times[0] - 1e-6 || t > times.at(-1) + 1e-6) continue;
    while (j < times.length - 2 && times[j + 1] < t) j++;
    const u = Math.max(0, Math.min(1, (t - times[j]) / (times[j + 1] - times[j])));
    out[i] = event.amplitude * (values[j] + u * (values[j + 1] - values[j]));
  }
  return out;
}

function sampleGradient(seq, id, n, dt) {
  if (seq.gradients[id]) return sampleShape(seq, seq.gradients[id], seq.gradRaster, n, dt);
  const out = new Float64Array(n);
  const trap = seq.traps[id];
  if (!trap) return out;
  for (let i = 0; i < n; i++) {
    const t = (i + 0.5) * dt * 1e6 - trap.delay;
    const end = trap.rise + trap.flat + trap.fall;
    if (t > 0 && t < end) out[i] = trap.amplitude * Math.min(1, t / trap.rise, (end - t) / trap.fall);
  }
  return out;
}

/** One TR on the gradient raster: RF [Hz], gradients [mT/m], ADC (0 or 1) and k-space position [steps of 1 / FOV]. */
export function sampleTR(seq, tr) {
  const dt = seq.gradRaster;
  const n = Math.max(1, Math.round(tr.duration / dt));
  const out = { dt, n, duration: tr.duration, active: tr.active };
  for (const key of ['rf', 'gx', 'gy', 'gz', 'adc', 'kx', 'ky']) out[key] = new Float64Array(n);
  let start = 0, excited = 0;
  for (const block of tr.blocks) {
    const length = Math.round(block.duration * seq.blockRaster / dt);
    const rf = seq.rf[block.rf], adc = seq.adcs[block.adc];
    if (rf) {
      const pulse = sampleShape(seq, rf, seq.rfRaster, length, dt);
      out.rf.set(pulse, start);
      const center = rf.center ?? pulse.findLastIndex(v => v) * dt * 0.5e6;
      excited = start + Math.round((rf.delay + center) * 1e-6 / dt);
    }
    for (const axis of ['gx', 'gy', 'gz']) {
      out[axis].set(sampleGradient(seq, block[axis], length, dt).map(g => g / HZ_PER_MT), start);
    }
    if (adc) {
      for (let i = 0; i < length; i++) {
        const t = (i + 0.5) * dt - adc.delay * 1e-6;
        if (t >= 0 && t <= adc.samples * adc.dwell * 1e-9) out.adc[start + i] = 1;
      }
    }
    start += length;
  }
  let kx = 0, ky = 0;
  for (let i = excited; i < n; i++) {
    out.kx[i] = kx += out.gx[i] * HZ_PER_MT * dt * seq.fov;
    out.ky[i] = ky += out.gy[i] * HZ_PER_MT * dt * seq.fov;
  }
  return out;
}

/**
 * The text of a Pulseq 1.5 file with one RF pulse and one readout, all on a 10 us raster.
 * rf: relative amplitudes; gradients: [gx, gy, gz] in mT/m; samples: ADC samples, from the start of the gradients.
 */
export function writeSeq({ name, fov, flipDeg, rf, gradients, samples }) {
  const peak = values => Math.max(1e-6, ...Array.from(values, Math.abs));
  const area = Array.from(rf).reduce((sum, v) => sum + v, 0) * 10e-6 / peak(rf);      // [s], of a pulse with peak 1
  const amplitude = area > 0 ? flipDeg / 360 / area : 0;                               // [Hz]
  const shape = (id, values) => [`shape_id ${id}`, `num_samples ${values.length}`, ...Array.from(values, String), ''];
  const relative = values => {
    const top = peak(values);
    return Array.from(values, v => (v / top).toFixed(7));
  };
  return [
    '# Pulseq sequence file', '# Drawn in the pulse designer of MRI Artifact Studio', '',
    '[VERSION]', 'major 1', 'minor 5', 'revision 0', '',
    '[DEFINITIONS]', 'AdcRasterTime 1e-07', 'BlockDurationRaster 1e-05', `FOV ${fov} ${fov} 0.005`,
    'GradientRasterTime 1e-05', `Name ${name}`, 'RadiofrequencyRasterTime 1e-06', '',
    '# NUM DUR RF GX GY GZ ADC EXT', '[BLOCKS]', `1 ${rf.length} 1 0 0 0 0 0`, `2 ${gradients[0].length} 0 1 2 3 1 0`, '',
    '# id amplitude mag_id phase_id time_id center delay freqPPM phasePPM freq phase use', '[RF]',
    `1 ${amplitude.toFixed(4)} 1 2 3 ${5 * rf.length} 0 0 0 0 0 e`, '',
    '# id amplitude first last amp_shape_id time_shape_id delay', '[GRADIENTS]',
    ...gradients.map((g, i) => `${i + 1} ${(peak(g) * HZ_PER_MT).toFixed(3)} 0 0 ${i + 4} 0 0`), '',
    '# id num dwell delay freqPPM phasePPM freq phase phase_id', '[ADC]', `1 ${samples} 10000 0 0 0 0 0 0`, '',
    '[SHAPES]', '',
    ...shape(1, relative(rf)), ...shape(2, Array.from(rf, () => 0)), ...shape(3, Array.from(rf, (_, i) => 10 * i + 5)),
    ...gradients.flatMap((g, i) => shape(i + 4, relative(g))),
    '',                                                         // PyPulseq needs an empty line after the last shape
  ].join('\n');
}
