// Opens the page and keeps it up to date. The server says what there is to
// choose (/api/boot) and what is going on (/state); nothing here decides what
// somebody may do.
import { $, S, api, call, copy, fail, h, notice, plain, setOnline, setS, setState, state, toast } from './core.js';
import { drawChoices } from './choices.js';
import { audio, busy, friendly, paint, start } from './listening.js';
import { drawPanel, openPanel, tab } from './panel.js';
import { captions, drawLines, rev } from './said.js';
import { forget, memory, ownerForm } from './session.js';
import { startWave } from './wave.js';

// A server that fails: said once, and gone again when it works.
let problem = '';
function showProblem(p) {
  const text = p ? p.text : '';
  if (text === problem) return;
  if (text) notice(text, 'Open settings', () => openPanel(p.part));
  else if ($('notice').querySelector('p').textContent === problem) notice('');
  problem = text;
}

let pollTimer;
let resumed = false;
async function poll() {
  let wait = 1000;
  try {
    const looking = !$('panel').hidden && tab === 'look';
    const was = state.running;
    const d = await api(`state?since=${rev}&look=${captions.key}${looking ? '&sample=true' : ''}`);
    setOnline(true);
    if (busy) d.running = was;
    setState(d);
    if (was && !d.running && !busy) {
      audio.stop();
      if (d.stop_reason) notice(plain(d.stop_reason).text, 'Start again', start);
    }
    showProblem(d.running && d.problem);
    captions.look(d.look);
    captions.show(d);
    drawLines(d);
    // The page was reloaded while listening: take the microphone up again.
    if (!resumed) {
      resumed = true;
      if (d.running && !d.audio_client && d.audio_mode === 'browser_mic') {
        audio.stream('browser_mic', `/ws/${encodeURIComponent(S.session)}`).catch(e => notice(friendly(e)));
      }
    }
    wait = document.hidden ? 1000 : d.running ? 120 : d.testing ? 80 : looking ? 250 : 800;
  } catch (e) {
    if (e.status === 403) { denied(e.message); return; }
    setOnline(e.status > 0);
    if (e.status > 0) fail(e);
    wait = 2000;
  }
  paint();
  pollTimer = setTimeout(poll, wait);
}

function drawPopout() {
  $('popout-url').value = S.popout.url;
  $('popout-open').href = S.popout.url;
}
$('popout-url').onfocus = e => e.target.select();
$('popout-copy').onclick = () => copy(S.popout.url, 'Address copied');
async function setPopout(id) {
  try { S.popout = await api('popout', { id }); drawPopout(); $('popout-id').value = ''; toast('New address. Change it in OBS too.'); } catch (e) { fail(e); }
}
$('popout-form').onsubmit = e => { e.preventDefault(); const v = $('popout-id').value.trim(); if (v) setPopout(v); };
$('popout-random').onclick = () => setPopout('');

function denied(why) {
  clearTimeout(pollTimer);
  audio.stop();
  document.body.dataset.phase = 'idle';
  document.body.classList.add('denied');
  $('status').textContent = 'Private';
  $('hello').hidden = false;
  $('captions').hidden = true;
  $('hello').replaceChildren(
    h('p', { class: 'big' }, why),
    h('p', null, 'Start your own, or open it with the owner key.'),
    h('div', { class: 'ask' }, h('button', { type: 'button', class: 'btn', onclick: () => { forget(); location.href = '/'; } }, 'Start my own'), ownerForm()));
}

export function drawAll() {
  $('session-name').textContent = S.visitor && /^[\w-]{16}$/.test(S.session) ? 'Private session' : S.session;
  $('session-btn').title = 'Your session';
  drawChoices();
  drawPopout();
  if (!$('panel').hidden) drawPanel();
  paint();
}

async function boot() {
  const url = new URLSearchParams(location.search);
  const asked = url.get('session') || memory.get();
  try {
    setS(await call(`/api/boot?session=${encodeURIComponent(asked)}`));
  } catch (e) {
    if (e.status === 403 && url.get('session')) { denied(e.message); return; }
    if (e.status === 403) { forget(); boot(); return; }
    notice(e.message, 'Try again', boot);
    return;
  }
  if (S.session !== 'main') memory.set(S.session); else forget();
  // Keep the name in the address bar, so the page can be bookmarked.
  url.set('session', S.session);
  history.replaceState(null, '', `/?${url}${location.hash}`);
  drawAll();
  poll();
}

startWave();
boot();
