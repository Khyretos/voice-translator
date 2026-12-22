// The captions, and everything that was said.
import { Captions } from '/static/captions.js';
import { $, api, copy, fail, h } from './core.js';

export const captions = new Captions($('captions'), $('captions-look'));
export let rev = 0;         // how much of what was said we have
const lines = new Map();    // by id

export function drawLines(d) {
  rev = d.rev;
  if (!d.lines) return;
  const list = $('said');
  const end = list.scrollHeight - list.scrollTop - list.clientHeight < 40;
  const oldest = d.oldest ?? Infinity;
  for (const [id, l] of lines) if (id < oldest) { l.el.remove(); lines.delete(id); }
  for (const line of d.lines) {
    const el = h('li', null,
      h('time', null, new Date(line.at * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })),
      h('div', null, line.who && h('b', null, line.who), h('p', null, line.text), line.translated && h('p', { class: 'tr' }, line.translated)));
    const had = lines.get(line.id);
    if (had) had.el.replaceWith(el); else { el.classList.add('new'); list.append(el); }
    lines.set(line.id, { ...line, el });
  }
  $('said-empty').hidden = lines.size > 0;
  for (const b of ['said-copy', 'said-save', 'said-clear']) $(b).disabled = !lines.size;
  if (end) list.scrollTop = list.scrollHeight;
}
const asText = () => [...lines.values()].map(l =>
  `[${new Date(l.at * 1000).toLocaleTimeString()}] ${l.who ? `${l.who}: ` : ''}${l.text}${l.translated ? `\n    ${l.translated}` : ''}`).join('\n');
$('said-copy').onclick = () => copy(asText(), 'Copied');
$('said-save').onclick = () => {
  const a = h('a', { href: URL.createObjectURL(new Blob([asText() + '\n'], { type: 'text/plain' })), download: `captions-${new Date().toISOString().slice(0, 10)}.txt` });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
$('said-clear').onclick = async () => { try { drawLines({ ...await api('clear', {}), lines: [] }); } catch (e) { fail(e); } };

