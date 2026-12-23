// Start of the page: load the settings and results from the server, then open the first case study.

import { getJSON } from './api.js';
import { $ } from './dom.js';
import { addIcons } from './icons.js';
import { watchJobs } from './jobs.js';
import { state } from './state.js';
import { refreshStudy } from './study.js';
import './designer.js';
import './live.js';
import './phantom.js';
import './sequence.js';

async function loadResults() {
  state.results = await getJSON('/api/results');
  refreshStudy();
}

addIcons();
try {
  const { device, config, job } = await getJSON('/api/status');
  state.config = config;
  const [color, text] = device.cuda ? ['good', 'GPU ready'] : ['busy', 'No GPU'];
  $('device').innerHTML = `<span class="dot ${color}"></span>${text}`;
  $('device').title = device.name;
  await loadResults();
  watchJobs(job, loadResults);
} catch (error) {
  $('scan-status').textContent = `The viewer could not load: ${error.message}`;
}
