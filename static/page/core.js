// What every part of the page uses: what the server said, small helpers for
// drawing, and calls to the server.
export const $ = id => document.getElementById(id);
export const calm = matchMedia('(prefers-reduced-motion: reduce)');

export let S = null;      // what there is to choose, and what is chosen (/api/boot)
export let state = {};    // what is going on (/state)
export let online = true;
export const setS = v => { S = v; };
export const setState = v => { state = v; };
export const setOnline = v => { online = v; };

export function h(tag, props, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (k === 'class') e.className = v;
    else if (k === 'value') e.value = v;
    else if (k === 'checked') e.checked = v;
    else e.setAttribute(k, v === true ? '' : v);
  }
  e.append(...kids.flat().filter(c => c != null && c !== false));
  return e;
}
export function icon(name) {
  const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  s.setAttribute('class', 'ic');
  s.setAttribute('aria-hidden', 'true');
  const u = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  u.setAttribute('href', `#i-${name}`);
  s.append(u);
  return s;
}
class Refused extends Error { constructor(status, text) { super(text); this.status = status; } }

export async function call(path, body) {
  let r;
  try {
    r = await fetch(path, body === undefined ? { cache: 'no-store' }
      : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  } catch {
    throw new Refused(0, 'No connection to the server.');
  }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Refused(r.status, typeof data.detail === 'string' ? data.detail : 'That didn’t work. Try again.');
  return data;
}
export const api = (what, body) => call(`/api/session/${encodeURIComponent(S.session)}/${what}`, body);

// The server marks its messages with a sign in front. Here colour and shape do that.
export function plain(message) {
  const text = String(message || '');
  return { bad: /^(❌|🔌|⚠|⏳)/u.test(text), text: text.replace(/^[\p{Extended_Pictographic}\uFE0F\s]+/u, '') };
}

let toastTimer;
export function toast(text) {
  $('toast').textContent = text;
  $('toast').classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('toast').classList.remove('show'), 4000);
}
export function notice(text, label, act) {
  $('notice').hidden = !text;
  if (!text) return;
  $('notice').querySelector('p').textContent = text;
  const b = $('notice-act');
  b.hidden = !label;
  b.textContent = label || '';
  b.onclick = act ? () => { notice(''); act(); } : null;
}
export const fail = e => notice(e.message);

export async function copy(text, done) {
  try {
    await navigator.clipboard.writeText(text);
    toast(done);
  } catch {
    toast('Couldn’t copy. Select it and copy by hand.');
  }
}

export const opt = (value, text) => h('option', { value }, text);

// A button that asks to be clicked again before it does something.
export function twice(label, sure, act) {
  const b = h('button', { type: 'button', class: 'kk-pill' }, label);
  let timer;
  b.onclick = () => {
    if (b.dataset.sure) { clearTimeout(timer); delete b.dataset.sure; b.textContent = label; act(); return; }
    b.dataset.sure = '1';
    b.textContent = sure;
    timer = setTimeout(() => { delete b.dataset.sure; b.textContent = label; }, 4000);
  };
  return b;
}

// Setting something to what it is already still costs the browser work.
export function write(e, text) {
  if (e.textContent !== text) e.textContent = text;
}
export function attr(e, name, value) {
  if (e.getAttribute(name) !== value) e.setAttribute(name, value);
}
