// Start, stop, and what is going on now.
import { BrowserAudio } from '/static/audio.js';
import { $, S, api, attr, fail, notice, online, plain, state, toast, write } from './core.js';
import { using } from './choices.js';
import { captions } from './said.js';
import { sending } from './settings.js';
import { level, threshold } from './wave.js';

export let busy = '';  // 'start' | 'stop' while we wait for the server
let sound = 'off';     // what BrowserAudio last said

const browserSource = mode => mode === 'browser_mic' || mode === 'browser_display';
export const friendly = e => e?.name === 'NotAllowedError' ? 'The browser may not use the microphone. Allow it next to the address bar, then press Start.'
  : e?.name === 'NotFoundError' ? 'No microphone found on this device.'
  : e?.name === 'NotReadableError' ? 'Another program is using the microphone.' : e?.message || 'That didn’t work.';

export const audio = new BrowserAudio({
  onState: s => { sound = s; paint(); },
  onLost: why => api('stop', { ended: why }).catch(() => {}),
  onStopped: (why, moved) => { if (moved) notice(why); },
});

let turn = 0;                     // goes up at every Start and Stop
let asked = Promise.resolve();    // the server's answer to the last Start

export async function start() {
  if (busy) return;
  const mine = ++turn;
  notice('');
  busy = 'start';
  state.stop_reason = null;
  paint();
  try {
    await sending;
    const mode = S.settings.audio_mode;
    // Ask for the microphone first: the click is what allows it.
    if (mine === turn && browserSource(mode)) await audio.stream(mode, `/ws/${encodeURIComponent(S.session)}`);
    if (mine !== turn) return;  // Stop was pressed while the browser asked
    const answer = api('start', {});
    asked = answer.catch(() => {});
    const r = await answer;
    if (mine !== turn) return;
    const m = plain(r.message);
    if (!r.running || m.bad) { audio.stop(); notice(m.text); }
    state.running = r.running;
  } catch (e) {
    if (mine !== turn) return;
    audio.stop();
    notice(friendly(e));
  } finally {
    if (mine === turn) { busy = ''; paint(); }
  }
}
async function stop() {
  if (busy === 'stop') return;
  turn++;
  busy = 'stop';
  audio.stop();
  paint();
  await asked;  // or the server could get Stop before Start
  try { await api('stop', {}); state.running = false; } catch (e) { fail(e); }
  busy = '';
  paint();
}
export async function restart() { await stop(); await start(); }
$('go').onclick = () => {
  if (busy === 'start') stop();
  else if (state.running && browserSource(state.audio_mode) && !audio.wanted && !state.audio_client) start();  // running, but nobody sends sound
  else if (state.running) stop();
  else start();
};
$('notice-x').onclick = () => notice('');

export async function testMic() {
  try {
    await sending;
    if (state.testing) { state.testing = (await api('test-mic', { on: false })).testing; }
    else if (audio.testing) audio.stopTest();
    else if (state.running) toast('It’s already listening: watch the bar.');
    else if (S.settings.audio_mode === 'discord') toast('Press Start to hear the Discord call.');
    else if (S.settings.audio_mode === 'hardware') {
      const r = await api('test-mic', { on: true });
      state.testing = r.testing;
      if (!r.testing) notice(plain(r.message).text);
    } else await audio.test(S.settings.audio_mode);
  } catch (e) { notice(friendly(e)); }
  const b = $('test-btn');
  if (b) b.textContent = audio.testing || state.testing ? 'Stop the test' : 'Test the sound';
}

function phase() {
  if (!S) return ['loading', 'Loading'];
  if (!online) return ['trouble', 'No connection. Trying again…'];
  if (busy === 'stop') return ['starting', 'Stopping…'];
  if (sound === 'asking') return ['starting', S.settings.audio_mode === 'browser_display' ? 'Pick a tab or screen, with its sound' : 'Allow the microphone'];
  if (busy === 'start' || state.starting || sound === 'connecting' && state.running) return ['starting', S.settings.audio_mode === 'discord' ? 'Joining the call…' : 'Getting ready…'];
  if (!state.running) return audio.testing || state.testing ? ['live', 'Testing the sound'] : ['idle', 'Ready'];
  if (browserSource(state.audio_mode)) {
    if (sound === 'paused') return ['trouble', 'Click anywhere to go on listening'];
    if (sound === 'reconnecting') return ['trouble', 'Lost the connection. Reconnecting…'];
    if (!audio.wanted && !state.audio_client) return ['trouble', 'No sound coming in. Press Start.'];
  }
  if (state.problem) return ['trouble', state.problem.part === 'speech' ? 'Can’t write it down' : 'Captions work, translating doesn’t'];
  if (state.hearing || level > threshold()) return ['live', 'Hearing you'];
  if (state.translating) return ['work', 'Translating…'];
  if (state.writing) return ['work', 'Writing it down…'];
  return ['live', 'Listening'];
}

export function paint() {
  const [name, text] = phase();
  attr(document.body, 'data-phase', name);
  write($('status'), text);
  const lost = state.running && browserSource(state.audio_mode) && !audio.wanted && !state.audio_client;
  const on = !!((state.running || busy === 'start') && !lost);
  $('go').disabled = !S || busy === 'stop';
  $('go').classList.toggle('on', on);
  write($('go').querySelector('span'), on ? 'Stop' : 'Start');
  attr($('go').querySelector('use'), 'href', on ? '#i-stop' : '#i-mic');
  const showing = !!(state.running || state.sample || state.recognized || state.translated || !captions.empty);
  $('hello').hidden = showing;
  $('captions').hidden = !showing;
  const area = showing && state.look ? state.look.area : '';
  $('screen').classList.toggle('see-through', area === 'transparent');
  $('screen').style.background = area === 'transparent' ? '' : area;
  $('sample-badge').hidden = !state.sample;
  const secs = state.running && state.since ? Math.max(0, Math.round(state.now - state.since)) : 0;
  write($('clock'), secs ? `${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, '0')}` : '');
  write($('using'), using());
  write($('left'), state.minutes_left != null && state.minutes_left <= 10 ? `${Math.max(1, Math.ceil(state.minutes_left))} min left`
    : !state.running && S?.limits.places && state.listeners ? `${state.listeners} of ${S.limits.places} places in use` : '');
}
