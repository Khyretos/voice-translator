// The wave: how loud it really is.
import { $, S, calm, state } from './core.js';
import { audio } from './listening.js';

export let level = 0;
export const threshold = () => 10 ** ((S?.settings.vad_threshold ?? -30) / 20);
const loud = rms => Math.max(0, Math.min(1, (20 * Math.log10(Math.max(rms, 1e-6)) + 60) / 60));
const bars = new Float32Array(48);
const wave = $('wave');
let colours = {};
let dirty = true;         // something changed since it was last drawn
let width = 0, height = 0;

function frame(t) {
  requestAnimationFrame(frame);
  if (t - lastPush > 45) { lastPush = t; push(); }
  // Waiting for the server: a ripple, since there's no sound to show yet.
  const ripple = document.body.dataset.phase === 'starting';
  if (ripple && !calm.matches || dirty) draw(t, ripple);
  dirty = ripple;  // once more after it, to wipe it out
}
let lastPush = 0;

function push() {
  const last = level;
  level = audio.active ? audio.readLevel() || level * .6 : state.running || state.testing ? state.level || 0 : 0;
  const m = $('meter');
  if (m) {
    m.style.setProperty('--level', `${loud(level) * 100}%`);
    m.style.setProperty('--mark-at', `${(S.settings.vad_threshold + 60) / 60 * 100}%`);
    m.classList.toggle('over', level > threshold());
  }
  // Silent all the way: nothing moves.
  if (!level && !last && !bars.some(b => b)) return;
  bars.copyWithin(1, 0);
  bars[0] = loud(level);
  $('ring').style.setProperty('--loud', bars[0].toFixed(3));
  dirty = true;
}

function draw(t, ripple) {
  const c = wave.getContext('2d');
  c.setTransform(1, 0, 0, 1, 0, 0);
  c.clearRect(0, 0, wave.width, wave.height);
  c.scale(wave.width / (width || 1), wave.height / (height || 1));
  const step = Math.max(8, width / 2 / bars.length);
  // Loud enough to count as speech is one colour, everything quieter another.
  const speech = new Path2D(), rest = new Path2D();
  const enough = loud(threshold());
  for (let i = 0; i < bars.length && i * step < width / 2; i++) {
    let v = bars[i] ** 1.6;
    if (ripple && !calm.matches) v = Math.max(v, .22 * Math.max(0, Math.sin(t / 170 - i * .55)));
    const tall = Math.max(3, v * height * .92);
    for (const x of i ? [width / 2 + i * step, width / 2 - i * step] : [width / 2]) {
      (bars[i] > enough || ripple ? speech : rest).roundRect(x - 1.75, (height - tall) / 2, 3.5, tall, 1.75);
    }
  }
  c.fillStyle = colours.rest || 'transparent';
  c.fill(rest);
  c.fillStyle = colours.speech || 'transparent';
  c.fill(speech);
}

function readColours() {
  const css = getComputedStyle(wave);
  colours = { speech: css.color, rest: css.outlineColor };
  dirty = true;
}
function measure() {
  const dpr = devicePixelRatio || 1;
  width = wave.clientWidth;
  height = wave.clientHeight;
  wave.width = Math.round(width * dpr);
  wave.height = Math.round(height * dpr);
  dirty = true;
}

export function startWave() {
  addEventListener('kk-theme', readColours);
  new ResizeObserver(measure).observe(wave);
  readColours();
  requestAnimationFrame(frame);
}
