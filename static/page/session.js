// The Session tab: this session, other ones, and the owner's side.
import { S, api, call, copy, fail, h, icon, setS, toast, twice } from './core.js';
import { drawAll } from './main.js';

// This tab's session, else the one this browser had last. Tabs can differ.
export const memory = {
  get: () => { try { return sessionStorage.getItem('vt_session') || localStorage.getItem('vt_session') || ''; } catch { return ''; } },
  set: v => { try { sessionStorage.setItem('vt_session', v); localStorage.setItem('vt_session', v); } catch { /* private mode */ } },
};
export function forget() { try { sessionStorage.removeItem('vt_session'); localStorage.removeItem('vt_session'); } catch { /* fine */ } }
const randomName = () => btoa(String.fromCharCode(...crypto.getRandomValues(new Uint8Array(12)))).replace(/\+/g, '-').replace(/\//g, '_');

const go = name => { location.href = `/?session=${encodeURIComponent(name)}`; };
export function ownerForm() {
  const key = h('input', { class: 'field', type: 'password', autocomplete: 'current-password', 'aria-label': 'Owner key', placeholder: 'Owner key' });
  return h('form', { class: 'copyline', onsubmit: async e => {
    e.preventDefault();
    try { await call('/api/owner', { key: key.value }); } catch (err) { fail(err); return; }
    forget();
    // Back to the session that was asked for, or to main.
    const asked = new URLSearchParams(location.search).get('session');
    location.href = S || !asked ? '/' : `/?session=${encodeURIComponent(asked)}`;
  } }, key, h('button', { class: 'kk-pill' }, 'Unlock'));
}

export function sessionTab() {
  const name = h('input', { class: 'field', maxlength: 64, 'aria-label': 'Name', placeholder: 'my-stream', autocomplete: 'off', pattern: '[A-Za-z0-9_\\-]+', required: true });
  const out = [
    h('div', { class: 'f' }, h('h3', null, 'This session'), h('p', { class: 'mono' }, S.session),
      h('ul', { class: 'bullets' },
        h('li', null, 'Bookmark this page to come back to it'),
        h('li', null, S.visitor ? 'Only this browser can open it' : S.public ? 'Only the owner can open it' : 'Anyone with the name can open it'),
        S.visitor && h('li', null, 'What you say isn’t saved'),
        S.limits.minutes > 0 && h('li', null, `Listens for ${S.limits.minutes} minutes at a time`)),
      h('div', { class: 'row' }, h('button', { type: 'button', class: 'kk-pill small', onclick: () => copy(location.href, 'Address copied') }, icon('copy'), 'Copy address'))),
    h('div', { class: 'f' }, h('h3', null, 'Open or make another'),
      h('form', { class: 'copyline', onsubmit: e => { e.preventDefault(); go(name.value.trim()); } }, name, h('button', { class: 'kk-pill' }, 'Open')),
      h('div', { class: 'row' }, h('button', { type: 'button', class: 'kk-pill small', onclick: () => go(randomName()) }, 'New, with a random name'))),
  ];
  if (S.owner) {
    const list = h('ul', { class: 'sessions' }, h('li', { class: 'muted' }, 'Loading'));
    const load = async () => {
      let all;
      try { all = (await call('/api/sessions')).sessions; } catch (e) { fail(e); return; }
      list.replaceChildren(...all.map(x => h('li', null,
        h('span', { class: `dot${x.running ? ' live' : ''}` }),
        h('span', { class: 'who' }, x.visitor ? 'Visitor' : x.name, h('small', null, x.name === S.session ? 'this one' : x.running ? 'listening' : 'stopped')),
        x.name !== S.session && h('a', { class: 'kk-pill small', href: `/?session=${encodeURIComponent(x.name)}` }, 'Open'),
        x.name !== S.session && h('button', { type: 'button', class: 'kk-pill small', onclick: () => closeOne(x.name).then(load) }, 'Close'))));
      if (all.length > 1) list.append(h('li', null, twice('Close all others', 'Sure? Click again', async () => {
        for (const x of all) if (x.name !== S.session) await closeOne(x.name);
        load();
      })));
    };
    const closeOne = n => call(`/api/session/${encodeURIComponent(n)}/close`, {}).catch(fail);
    load();
    out.push(h('div', { class: 'f' }, h('h3', null, 'Open sessions'), list));
  }
  if (S.public) {
    out.push(S.owner
      ? h('div', { class: 'f' }, h('h3', null, 'You are the owner here'), h('div', { class: 'row' }, h('button', { type: 'button', class: 'kk-pill small', onclick: async () => { await call('/api/owner', { leave: true }).catch(fail); forget(); location.href = '/'; } }, 'Leave owner mode')))
      : h('details', { class: 'more' }, h('summary', null, 'Is this your site?'), ownerForm()));
  }
  const log = h('pre', { tabindex: 0 });
  const box = h('details', { class: 'more' }, h('summary', null, 'Log'), log);
  let timer;
  const read = async () => {
    if (!box.open || !box.isConnected) { clearInterval(timer); return; }
    try { log.textContent = (await api('log')).log; log.scrollTop = log.scrollHeight; } catch { /* next time */ }
  };
  box.ontoggle = () => { clearInterval(timer); if (box.open) { read(); timer = setInterval(read, 2000); } };
  out.push(box, h('div', { class: 'f' }, twice('Reset all settings', 'Sure? Click again', async () => {
    try { setS(await api('reset', {})); drawAll(); toast('Everything is back to how it came.'); } catch (e) { fail(e); }
  })));
  return out;
}
