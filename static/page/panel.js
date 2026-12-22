// The settings panel. The server describes every setting (settings_schema.py);
// this draws them.
import { $, S, api, fail, h, opt, plain, state } from './core.js';
import { field } from './choices.js';
import { lang } from './languages.js';
import { audio, testMic } from './listening.js';
import { sessionTab } from './session.js';
import { change, sending } from './settings.js';

export let tab = 'speech';

const LOOKS = [
  ['Subtitles', { background_mode: 'text', background_color: '#000000', background_opacity: 70, vertical_alignment: 'bottom', text_alignment: 'center', recognized_color: '#FFFFFF', translated_color: '#FFFFFF', recognized_font_size: 44, translated_font_size: 36, outline_width: 0, translated_outline_width: 0 }],
  ['Chat box', { background_mode: 'text', background_color: '#000000', background_opacity: 85, vertical_alignment: 'bottom', text_alignment: 'left', recognized_color: '#FFFFFF', translated_color: '#CCCCCC', recognized_font_size: 28, translated_font_size: 24, outline_width: 0, translated_outline_width: 0 }],
  ['Outline only', { background_mode: 'text', background_color: '#000000', background_opacity: 0, vertical_alignment: 'bottom', text_alignment: 'center', recognized_color: '#FFFFFF', translated_color: '#FFFFFF', recognized_font_size: 48, translated_font_size: 38, outline_width: 3, translated_outline_width: 3, outline_color: '#000000', translated_outline_color: '#000000' }],
  ['Green screen', { background_mode: 'full', background_color: '#00FF00', background_opacity: 100, vertical_alignment: 'middle', text_alignment: 'center', recognized_color: '#FFFFFF', translated_color: '#FFFFFF', recognized_font_size: 48, translated_font_size: 32, outline_width: 3, translated_outline_width: 3, outline_color: '#000000', translated_outline_color: '#000000' }],
];

const shown = f => f.type !== 'hidden'
  && Object.entries(f.when || {}).every(([k, vs]) => vs.includes(S.settings[k] ?? field(k)?.default ?? 'own'));

function choicesFor(f) {
  if (f.source === 'fonts') return S.choices.fonts;
  if (f.source === 'moonshine_languages') return S.choices.moonshine_languages;
  if (f.source === 'microphones') return S.choices.microphones;
  const models = S.choices.vosk_models;
  return models.length ? models : [['No models installed', '']];
}

function control(f) {
  const v = S.settings[f.key];
  const id = `f-${f.key}`;
  const help = f.help && h('small', { id: `${id}-h` }, f.help);
  const about = help ? `${id}-h` : null;
  if (f.type === 'bool') {
    return h('div', { class: 'f' }, h('label', { class: 'switch' }, h('span', null, f.label),
      h('input', { type: 'checkbox', role: 'switch', id, checked: v, 'aria-describedby': about, onchange: e => change({ [f.key]: e.target.checked }) })), help);
  }
  if (f.type === 'cards' || f.type === 'seg') {
    const off = o => f.key === 'recognition_engine' && !S.engines[o] || f.key === 'translation_mode' && o === 'argos' && !S.engines.argos;
    return h('fieldset', { class: `f ${f.type}` }, h('legend', null, f.label), h('div', { class: 'opts' }, f.options.filter(o => S.owner || !off(o[0]) || v === o[0]).map(o =>
      h('label', null,
        h('input', { type: 'radio', name: id, value: o[0], checked: v === o[0], disabled: off(o[0]), onchange: () => change({ [f.key]: o[0] }) }),
        h('span', null, h('b', null, o[1]), f.type === 'cards' && h('small', null, off(o[0]) ? 'Not installed on this server' : o[2]))))), help);
  }
  if (f.type === 'range') {
    const show = n => String(+Number(n).toFixed(2));
    const out = h('output', { for: id }, show(v));
    const input = h('input', { type: 'range', id, min: f.min, max: f.max, step: f.step, 'aria-describedby': about });
    input.value = v;
    const fill = () => input.style.setProperty('--at', `${(input.value - f.min) / (f.max - f.min) * 100}%`);
    fill();
    let wait;
    input.oninput = () => {
      out.textContent = show(input.value);
      fill();
      S.settings[f.key] = +input.value;
      clearTimeout(wait);
      wait = setTimeout(() => change({ [f.key]: +input.value }), 150);
    };
    return h('div', { class: 'f' }, h('div', { class: 'lab' }, h('label', { for: id }, f.label), out), input, help);
  }
  if (f.type === 'choice') {
    const list = choicesFor(f);
    const value = f.key === 'font_family' ? S.settings.custom_font || v : v;
    const select = h('select', { id, class: 'field', 'aria-describedby': about }, list.map(c => opt(c[1], c[0])));
    select.value = value;
    select.onchange = () => {
      if (f.key === 'font_family') {
        const own = /\.(ttf|otf|woff2?)$/i.test(select.value);
        change(own ? { custom_font: select.value } : { font_family: select.value, custom_font: '' });
      } else change({ [f.key]: f.source === 'microphones' ? +select.value : select.value });
    };
    return h('div', { class: 'f' }, h('label', { for: id }, f.label), select, help);
  }
  if (f.type === 'color') {
    return h('label', { class: 'f colour' }, h('input', { type: 'color', id, value: String(v).slice(0, 7), onchange: e => change({ [f.key]: e.target.value }) }), h('span', null, f.label));
  }
  const input = f.type === 'area'
    ? h('textarea', { id, class: 'field', rows: f.key.includes('body') ? 8 : 4, spellcheck: 'false', 'aria-describedby': about })
    : h('input', { id, class: 'field', type: f.type === 'secret' ? 'password' : 'text', autocomplete: f.type === 'secret' ? 'new-password' : 'off', spellcheck: 'false', inputmode: f.type === 'url' ? 'url' : null, 'aria-describedby': about });
  input.placeholder = f.type === 'secret' ? '' : f.placeholder_from ? S.placeholders[f.placeholder_from] : f.placeholder || '';
  if (f.type !== 'secret') input.value = v ?? '';
  input.onchange = () => { if (f.type !== 'secret' || input.value) change({ [f.key]: input.value }); };
  const remove = f.type === 'secret' && h('button', { type: 'button', class: 'kk-pill small', onclick: () => change({ [f.key]: '' }) }, 'Remove');
  if (remove) showSaved(f, input, remove);
  return h('div', { class: 'f' }, h('label', { for: id }, f.label), h('div', { class: 'copyline' }, input, remove), help);
}

function showSaved(f, input, remove) {
  const saved = S.saved_keys.includes(f.key);
  input.placeholder = saved ? 'Saved. Type to replace it.' : f.placeholder || '';
  remove.hidden = !saved;
}
// Also while somebody is typing in another field, when the panel isn't drawn again.
export function drawSaved() {
  for (const f of S.panel.fields) {
    const input = f.type === 'secret' && $(`f-${f.key}`);
    if (input) showSaved(f, input, input.nextElementSibling);
  }
}

const openGroups = new Set();
function drawFields(section) {
  const out = [];
  const groups = new Map();
  let row = null;
  for (const f of S.panel.fields.filter(x => x.section === section && shown(x))) {
    if (f.group) {
      if (!groups.has(f.group)) {
        const d = h('details', { class: 'more', open: openGroups.has(f.group) }, h('summary', null, f.group));
        d.ontoggle = () => { d.open ? openGroups.add(f.group) : openGroups.delete(f.group); };
        groups.set(f.group, d);
      }
      groups.get(f.group).append(control(f));
    } else if (f.row) {
      if (!row) out.push(row = h('div', { class: 'colours' }));
      row.append(control(f));
    } else {
      out.push(control(f));
      if (f.key === 'vad_threshold') out.push(meter());
    }
  }
  return [...out, ...groups.values()];
}

function meter() {
  const box = h('div', { class: 'meter', id: 'meter' }, h('i'), h('b'));
  const testing = () => audio.testing || state.testing;
  const button = h('button', { type: 'button', class: 'kk-pill small', id: 'test-btn', onclick: testMic },
    testing() ? 'Stop the test' : 'Test the sound');
  return h('div', { class: 'f' }, box, h('div', { class: 'row' }, button,
    h('small', null, 'Speak: the bar should pass the marker.')));
}

const checkButton = (what, label) => h('button', { type: 'button', class: 'kk-pill', onclick: async e => {
  const b = e.currentTarget;
  b.disabled = true;
  b.classList.add('busy');
  try {
    await sending;
    const m = plain((await api('check', { what })).message);
    b.parentElement.querySelector('.answer')?.remove();
    const box = h('p', { class: `answer${m.bad ? ' bad' : ''}`, role: 'status' });
    // The answer may hold the link that invites the bot.
    m.text.split(/(https:\/\/discord\.com\/\S+)/).forEach(t => box.append(t.startsWith('https://discord.com/')
      ? h('a', { href: t, target: '_blank', rel: 'noopener' }, 'Invite the bot') : t));
    b.after(box);
  } catch (err) { fail(err); }
  b.disabled = false;
  b.classList.remove('busy');
} }, label);

export function drawPanel() {
  const tabs = [...S.panel.sections, ['session', 'Session']];
  $('tabs').replaceChildren(...tabs.map(([id, label]) => h('button', {
    type: 'button', role: 'tab', id: `t-${id}`, 'aria-selected': String(id === tab), 'aria-controls': 'fields', tabindex: id === tab ? 0 : -1,
    onclick: () => { tab = id; drawPanel(); $('fields').scrollTop = 0; },
  }, label)));
  $('fields').setAttribute('aria-labelledby', `t-${tab}`);
  const at = document.activeElement?.closest?.('#fields') ? document.activeElement : null;
  const back = at && (at.type === 'radio' ? `input[name="${at.name}"]:checked` : at.id && `#${at.id}`);
  const y = $('fields').scrollTop;
  let body;
  if (tab === 'session') body = sessionTab();
  else {
    body = drawFields(tab);
    if (tab === 'speech' && S.settings.recognition_engine === 'whisper') body.push(h('div', { class: 'f' }, checkButton('whisper', 'Test the server')));
    if (tab === 'sound' && S.settings.audio_mode === 'discord') {
      const n = body.findIndex(e => e.querySelector?.('#f-discord_ignore_ids'));
      body.splice(n + 1, 0, h('div', { class: 'f' }, checkButton('discord', 'Test the bot')));
    }
    if (tab === 'translation' && S.settings.enable_translation && S.settings.translation_mode === 'argos') {
      const from = [...new Set(S.choices.argos_pairs.map(p => `${lang(p[0])} → ${lang(p[1])}`))];
      body.push(h('div', { class: 'f' }, h('h3', null, 'Installed'), from.length ? h('ul', { class: 'tags' }, from.map(t => h('li', null, t)))
        : h('p', { class: 'muted' }, 'No languages yet. Add them with download_argos_model.py.')));
    }
    if (tab === 'look') {
      body.unshift(h('div', { class: 'f' }, h('h3', null, 'Quick looks'), h('div', { class: 'row chips' },
        LOOKS.map(([name, patch]) => h('button', { type: 'button', class: 'kk-pill small', onclick: () => { change(patch).then(drawPanel); drawPanel(); } }, name)))));
    }
  }
  $('fields').replaceChildren(...body);
  $('fields').scrollTop = y;
  if (back) $('fields').querySelector(back)?.focus({ preventScroll: true });
}

$('tabs').addEventListener('keydown', e => {
  const all = [...$('tabs').children], i = all.findIndex(t => t.id === `t-${tab}`);
  const to = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: all.length - 1 }[e.key];
  if (to === undefined) return;
  e.preventDefault();
  all[(to + all.length) % all.length].click();
  $(`t-${tab}`).focus();
});

export function openPanel(which) {
  if (which) tab = which;
  $('panel').hidden = false;
  document.body.classList.add('with-panel');
  $('settings-btn').setAttribute('aria-expanded', 'true');
  drawPanel();
  $(`t-${tab}`).focus({ preventScroll: true });
}
function closePanel() {
  audio.stopTest();
  $('panel').hidden = true;
  document.body.classList.remove('with-panel');
  $('settings-btn').setAttribute('aria-expanded', 'false');
  $('settings-btn').focus({ preventScroll: true });
}
$('settings-btn').onclick = () => $('panel').hidden ? openPanel() : closePanel();
$('panel-x').onclick = closePanel;
$('look-btn').onclick = () => openPanel('look');
$('session-btn').onclick = () => openPanel('session');
$('panel').addEventListener('keydown', e => { if (e.key === 'Escape') closePanel(); });
