// Batch runs of the step scripts, started from the case studies and followed in a drawer under the header.

import { getJSON, postJSON } from './api.js';
import { $, show } from './dom.js';
import { openStep } from './study.js';

const POLL_MS = 900;
let onFinish = () => {};

async function start(target) {
  show('job-drawer', true);
  try {
    follow(await postJSON('/api/job/start', { target, quick: $('job-quick').checked }));
  } catch (error) {
    $('job-title').textContent = `Could not start: ${error.message}`;
  }
}

/** Show a running job, and ask again until it has finished. */
async function follow(job) {
  const name = `${job.target === 'all' ? 'all steps' : job.target}${job.quick ? ' (quick mode)' : ''}`;
  const failed = !job.running && job.returncode !== 0;
  $('job-title').textContent = job.running ? `Running ${name}` : failed ? `Stopped: ${name}` : `Finished: ${name}`;
  $('job-timer').textContent = `${job.duration_s} s`;
  $('job-dot').className = `dot ${job.running ? 'busy' : failed ? 'bad' : 'good'}`;
  $('job-stop').disabled = !job.running;
  $('job-log').textContent = job.lines.join('\n');
  $('job-log').scrollTop = $('job-log').scrollHeight;
  if (!job.running) return onFinish();
  await new Promise(resolve => setTimeout(resolve, POLL_MS));
  return follow(await getJSON('/api/job'));
}

$('job-run-step').onclick = () => start(openStep());
$('job-run-all').onclick = () => start('all');
$('job-stop').onclick = () => postJSON('/api/job/stop');
$('job-hide').onclick = () => show('job-drawer', false);

/** Continue to follow a job that was started before the page was (re)loaded. */
export function watchJobs(job, finished) {
  onFinish = finished;
  if (!job.running) return;
  show('job-drawer', true);
  follow(job);
}
