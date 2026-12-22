// Changing settings: shown at once, sent to the server in order.
import { $, S, api, fail, notice, toast } from './core.js';
import { drawChoices, field } from './choices.js';
import { restart } from './listening.js';
import { drawPanel } from './panel.js';

const queue = {};
export let sending = Promise.resolve();

export function change(patch) {
  Object.assign(S.settings, patch);
  Object.assign(queue, patch);
  redraw(patch);
  sending = sending.then(async () => {
    if (!Object.keys(queue).length) return;
    const batch = { ...queue };
    Object.keys(queue).forEach(k => delete queue[k]);
    let r;
    try { r = await api('settings', batch); } catch (e) { fail(e); return; }
    S.saved_keys = r.saved_keys;
    S.settings = { ...r.settings, ...queue };
    for (const [key, why] of Object.entries(r.refused)) notice(`${field(key)?.label || 'That'}: ${why}.`);
    if (r.forgotten.length) toast('New address, so the old key was removed. Type the key again.');
    if (r.restart) notice('This starts working after a restart.', 'Restart now', restart);
    redraw({ ...batch, ...r.refused }, true);
  });
  return sending;
}

// Settings that other settings or lists depend on: draw everything again.
function redraw(patch, sent) {
  const keys = Object.keys(patch);
  drawChoices();
  const shape = keys.some(k => ['seg', 'cards', 'bool', 'choice', 'secret'].includes(field(k)?.type));
  if (!$('panel').hidden && (shape || sent && Object.keys(S.saved_keys).length)) {
    // Not while somebody is typing or dragging.
    const at = document.activeElement;
    if (!(sent && at?.closest?.('#fields') && at.matches('input:not([type=checkbox]):not([type=radio]), textarea'))) drawPanel();
  }
}
