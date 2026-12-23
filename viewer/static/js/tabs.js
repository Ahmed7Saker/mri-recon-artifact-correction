// The five tabs. Each one registers what to do when it is shown, hidden or resized.

import { $ } from './dom.js';

const tabs = new Map();
let active = 'study';

export const activeTab = () => active;

export function registerTab(name, handlers) {
  tabs.set(name, handlers);
}

export function switchTab(name, ...details) {
  tabs.get(active).hide?.();
  active = name;
  window.scrollTo(0, 0);
  for (const button of $('main-tabs').children) button.classList.toggle('active', button.dataset.tab === name);
  for (const key of tabs.keys()) $(`tab-${key}`).hidden = key !== name;
  tabs.get(name).show?.(...details);
}

for (const button of $('main-tabs').children) button.onclick = () => switchTab(button.dataset.tab);
window.addEventListener('resize', () => tabs.get(active).resize?.());
