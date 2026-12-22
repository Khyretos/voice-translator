// The page. The server says what there is to choose (/api/boot) and what is
// going on (/state); nothing here decides what somebody may do.
import { BrowserAudio } from '/static/audio.js';

const $ = id => document.getElementById(id);
const calm = matchMedia('(prefers-reduced-motion: reduce)');
let S = null;               // everything from /api/boot
let state = {};             // the latest /state
let busy = '';              // 'start' | 'stop' while we wait for the server
let sound = 'off';          // what BrowserAudio last said
let tab = 'speech';
let rev = 0;
let online = true;
let resumed = false;
const lines = new Map();    // transcript, by id

// ── Small helpers ───────────────────────────────────────────────────────────
function h(tag, props, ...kids) {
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
function icon(name) {
  const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  s.setAttribute('class', 'ic');
  s.setAttribute('aria-hidden', 'true');
  const u = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  u.setAttribute('href', `#i-${name}`);
  s.append(u);
  return s;
}
class Refused extends Error { constructor(status, text) { super(text); this.status = status; } }

async function call(path, body) {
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
const api = (what, body) => call(`/api/session/${encodeURIComponent(S.session)}/${what}`, body);

// The server marks its messages with a sign in front. Here colour and shape do that.
function plain(message) {
  const text = String(message || '');
  return { bad: /^(❌|🔌|⚠|⏳)/u.test(text), text: text.replace(/^[\p{Extended_Pictographic}\uFE0F\s]+/u, '') };
}

let toastTimer;
function toast(text) {
  $('toast').textContent = text;
  $('toast').classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('toast').classList.remove('show'), 4000);
}
function notice(text, label, act) {
  $('notice').hidden = !text;
  if (!text) return;
  $('notice').querySelector('p').textContent = text;
  const b = $('notice-act');
  b.hidden = !label;
  b.textContent = label || '';
  b.onclick = act ? () => { notice(''); act(); } : null;
}
const fail = e => notice(e.message);

async function copy(text, done) {
  try {
    await navigator.clipboard.writeText(text);
    toast(done);
  } catch {
    toast('Couldn’t copy. Select it and copy by hand.');
  }
}

// ── Languages ───────────────────────────────────────────────────────────────
const WHISPER = ('af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo fr gl gu ha haw he hi hr ht hu hy id is '
  + 'it ja jw ka kk km kn ko la lb ln lo lt lv mg mi mk ml mn mr ms mt my ne nl nn no oc pa pl ps pt ro ru sa sd si sk sl sn so '
  + 'sq sr su sv sw ta te tg th tk tl tr tt uk ur uz vi yi yo zh').split(' ');
const names = new Intl.DisplayNames(['en'], { type: 'language', fallback: 'none' });
function lang(code) {
  if (!code) return '';
  try { return names.of(code === 'jw' ? 'jv' : code) || code; } catch { return code; }
}
const short = code => String(code || '').split('-')[0].toLowerCase();
// Yours and the site's own first, the rest by name.
const first = [...new Set([...navigator.languages.map(short), 'en', 'es', 'nl'])];
function byName(codes) {
  const place = c => { const i = first.indexOf(c); return i < 0 ? 99 : i; };
  return [...new Set(codes)].sort((a, b) => place(a) - place(b) || lang(a).localeCompare(lang(b)));
}
function modelLang(name) {
  const m = /^vosk-model(?:-(?:small|big|spk|tl))*-([a-z]{2,3})(?:-([a-z]{2}))?(?=-|$)/.exec(name);
  return m ? (m[1] === 'cn' ? 'zh' : m[1]) : '';
}
function modelLabel(name, all) {
  const code = modelLang(name);
  if (!code) return name;
  return all.filter(m => modelLang(m[0]) === code).length < 2 ? lang(code)
    : `${lang(code)} (${name.replace(/^vosk-model-/, '')})`;
}

// ── The choices on top ──────────────────────────────────────────────────────
const SOURCE_ICON = { browser_mic: 'mic', browser_display: 'screen', discord: 'people', hardware: 'plug' };
const opt = (value, text) => h('option', { value }, text);
const field = key => S.panel.fields.find(f => f.key === key);
const optionOf = (key, value) => field(key)?.options.find(o => o[0] === value) || [value, value, ''];
// A server that can be used without setting anything up first.
const ready = service => !!field(`${service}_server`) || (service === 'ai' ? !!S.settings.ai_model
  : service === 'whisper' && S.settings.whisper_host !== field('whisper_host').default);

// How each speech engine keeps its language: the list to pick from, the value
// that is set, the language code of a value, and the settings a value stands for.
const ENGINES = {
  vosk: {
    list: () => S.choices.vosk_models.map(m => [m[1], modelLabel(m[0], S.choices.vosk_models)]),
    value: s => s.vosk_model || S.choices.vosk_models[0]?.[1] || '',
    code: v => modelLang(S.choices.vosk_models.find(m => m[1] === v)?.[0] || ''),
    set: v => ({ vosk_model: v }),
    about: n => n === 1 ? '1 language installed' : `${n} languages installed`,
  },
  whisper: {
    list: () => [['', 'Any (Whisper guesses)'], ...byName(WHISPER).map(c => [c, lang(c)])],
    value: s => s.whisper_language,
    code: v => v,
    set: v => ({ whisper_language: v }),
    about: n => `${n - 1} languages`,
  },
  moonshine: {
    list: () => S.choices.moonshine_languages.map(l => [l[1], l[0]]),
    value: s => s.moonshine_language,
    code: v => v,
    set: v => ({ moonshine_language: v }),
    about: n => `${n} languages`,
  },
};
// The settings for hearing `value` with `engine`; the translator follows.
function hear(engine, value) {
  const code = ENGINES[engine].code(value);
  return { recognition_engine: engine, ...ENGINES[engine].set(value),
    ...(code ? { source_language: code, argos_source_lang: code } : engine === 'whisper' ? { source_language: 'auto' } : {}) };
}

function drawSource() {
  const now = S.settings.audio_mode;
  $('source').replaceChildren(...field('audio_mode').options.map(([value, label, about]) => h('button', {
    type: 'button', class: 'kk-pill source', 'data-value': value, 'aria-pressed': String(value === now), title: about,
    onclick: () => pickSource(value),
  }, icon(SOURCE_ICON[value]), h('span', null, label), value === now && icon('check'))));
}
function drawEngine() {
  const s = S.settings, now = s.recognition_engine;
  $('engine').replaceChildren(...field('recognition_engine').options
    .filter(o => S.engines[o[0]] || o[0] === now).map(o => opt(o[0], o[1])), opt('more', 'Engine settings…'));
  $('engine').value = now;
  $('engine-about').textContent = optionOf('recognition_engine', now)[2].split(',')[0];

  const engine = ENGINES[now], list = engine.list(), value = engine.value(s);
  $('spoken-about').textContent = engine.about(list.length);
  if (!list.length) list.push(['', 'No language installed']);
  if (!list.some(o => o[0] === value)) list.push([value, lang(value)]);
  $('spoken').replaceChildren(...list.map(o => opt(...o)));
  $('spoken').value = value;
}
function drawTarget() {
  const s = S.settings, mode = s.translation_mode;
  const target = [opt('off', 'Don’t translate')];
  const argos = S.choices.argos_pairs.filter(p => p[0] === s.argos_source_lang).map(p => p[1]);
  const all = service => byName(WHISPER).map(c => opt(`${service}:${c}`, lang(c)));
  const mine = mode === 'argos' ? byName(argos).map(c => opt(`argos:${c}`, lang(c)))
    : mode === 'whisper' ? [opt('whisper:en', 'English')] : all(mode);
  const now = mode === 'argos' ? `argos:${s.argos_target_lang}` : mode === 'whisper' ? 'whisper:en' : `${mode}:${s.target_language}`;
  let missing = false;
  if (s.enable_translation && !mine.some(o => o.value === now)) {
    missing = mode === 'argos';
    mine.push(opt(now, lang(now.slice(now.indexOf(':') + 1)) + (missing ? ' (not installed)' : '')));
  }
  if (mode === 'argos' && ready('ai')) {
    const group = (label, options) => h('optgroup', { label }, options);
    if (mine.length) target.push(group('With Argos', mine));
    target.push(group('With the AI model', all('ai')));
  } else target.push(...mine);
  target.push(opt('more', 'More ways to translate…'));
  $('target').replaceChildren(...target);
  $('target').value = s.enable_translation ? now : 'off';
  $('target-about').textContent = s.enable_translation ? `With ${optionOf('translation_mode', mode)[1]}` : 'Captions only';
}
// With four sources there is a fourth card below them, so both rows line up.
function drawWith() {
  const s = S.settings, four = field('audio_mode').options.length > 3;
  document.querySelector('.setup').classList.toggle('four', four);
  $('with-card').hidden = !four;
  if (four) {
    const languages = s.enable_translation ? $('target').options.length - 2 : 0;
    $('target-about').textContent = languages ? `${languages} language${languages > 1 ? 's' : ''}` : 'Captions only';
  }
  $('with').replaceChildren(...field('translation_mode').options
    .filter(o => o[0] !== 'argos' || S.engines.argos || s.translation_mode === 'argos').map(o => opt(o[0], o[1])));
  $('with').value = s.translation_mode;
  $('with').disabled = !s.enable_translation;
  $('with-about').textContent = s.enable_translation ? optionOf('translation_mode', s.translation_mode)[2].split(',')[0] : 'Not in use';
}
function drawChoices() { drawSource(); drawEngine(); drawTarget(); drawWith(); }

async function pickSource(value) {
  const again = $('source').contains(document.activeElement);
  const saved = change({ audio_mode: value });
  if (again) $('source').querySelector('[aria-pressed="true"]')?.focus({ preventScroll: true });
  await saved;
  if (S.settings.audio_mode === 'discord' && !state.running && !S.settings.discord_user_id) openPanel('sound');
}
$('engine').onchange = e => {
  const to = e.target.value;
  if (to === 'more') { drawChoices(); openPanel('speech'); return; }
  // Keep the spoken language when the new engine knows it.
  const s = S.settings, from = ENGINES[s.recognition_engine], next = ENGINES[to];
  const code = short(from.code(from.value(s)));
  const same = code && next.list().find(o => short(next.code(o[0])) === code);
  change(hear(to, same ? same[0] : next.value(s)));
  if (to === 'whisper' && !ready('whisper')) openPanel('speech');
};
$('spoken').onchange = e => change(hear(S.settings.recognition_engine, e.target.value));
$('target').onchange = e => {
  const [mode, value] = e.target.value.split(':');
  if (mode === 'more') { drawChoices(); openPanel('translation'); return; }
  if (mode === 'off') { change({ enable_translation: false }); return; }
  change({ enable_translation: true, translation_mode: mode,
    ...(mode === 'argos' ? { argos_target_lang: value } : mode === 'whisper' ? {} : { target_language: value }) });
};

$('with').onchange = e => {
  const mode = e.target.value, s = S.settings;
  const to = short(s.translation_mode === 'argos' ? s.argos_target_lang : s.target_language);
  change({ translation_mode: mode, ...(mode === 'argos' ? { argos_target_lang: to } : mode === 'whisper' ? {} : { target_language: to }) });
  if (mode !== 'whisper' && mode !== 'argos' && !ready(mode)) openPanel('translation');
};

// What this run was started with, next to the status.
function using() {
  if (!state.running || !state.engine) return '';
  const s = S.settings, engine = ENGINES[state.engine];
  const from = lang(engine.code(engine.value(s))) || 'any language';
  const to = s.translation_mode === 'argos' ? s.argos_target_lang : s.translation_mode === 'whisper' ? 'en' : s.target_language;
  return [optionOf('audio_mode', state.audio_mode)[1], optionOf('recognition_engine', state.engine)[1],
    s.enable_translation ? `${from} → ${lang(to)}` : from].join(' · ');
}

// ── Changing settings ───────────────────────────────────────────────────────
const queue = {};
let sending = Promise.resolve();

function change(patch) {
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

// ── Settings panel ──────────────────────────────────────────────────────────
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
  const saved = f.type === 'secret' && S.saved_keys.includes(f.key);
  const input = f.type === 'area'
    ? h('textarea', { id, class: 'field', rows: f.key.includes('body') ? 8 : 4, spellcheck: 'false', 'aria-describedby': about })
    : h('input', { id, class: 'field', type: f.type === 'secret' ? 'password' : 'text', autocomplete: f.type === 'secret' ? 'new-password' : 'off', spellcheck: 'false', inputmode: f.type === 'url' ? 'url' : null, 'aria-describedby': about });
  input.placeholder = saved ? 'Saved. Type to replace it.' : f.placeholder_from ? S.placeholders[f.placeholder_from] : f.placeholder || '';
  if (f.type !== 'secret') input.value = v ?? '';
  input.onchange = () => { if (f.type !== 'secret' || input.value) change({ [f.key]: input.value }); };
  const remove = saved && h('button', { type: 'button', class: 'kk-pill small', onclick: () => change({ [f.key]: '' }) }, 'Remove');
  return h('div', { class: 'f' }, h('label', { for: id }, f.label), h('div', { class: 'copyline' }, input, remove), help);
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

function drawPanel() {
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

function openPanel(which) {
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

// ── Session tab ─────────────────────────────────────────────────────────────
const go = name => { location.href = `/?session=${encodeURIComponent(name)}`; };
function twice(label, sure, act) {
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

function ownerForm() {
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

function sessionTab() {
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
    try { S = await api('reset', {}); drawAll(); toast('Everything is back to how it came.'); } catch (e) { fail(e); }
  })));
  return out;
}

// ── Start and stop ──────────────────────────────────────────────────────────
const browserSource = mode => mode === 'browser_mic' || mode === 'browser_display';
const friendly = e => e?.name === 'NotAllowedError' ? 'The browser may not use the microphone. Allow it next to the address bar, then press Start.'
  : e?.name === 'NotFoundError' ? 'No microphone found on this device.'
  : e?.name === 'NotReadableError' ? 'Another program is using the microphone.' : e?.message || 'That didn’t work.';

const audio = new BrowserAudio({
  onState: s => { sound = s; paint(); },
  onLost: why => api('stop', { ended: why }).catch(() => {}),
  onStopped: (why, moved) => { if (moved) notice(why); },
});

async function start() {
  if (busy) return;
  notice('');
  busy = 'start';
  state.stop_reason = null;
  paint();
  try {
    await sending;
    const mode = S.settings.audio_mode;
    // Ask for the microphone first: the click is what allows it.
    if (browserSource(mode)) {
      try { await audio.stream(mode, `/ws/${encodeURIComponent(S.session)}`); } catch (e) { notice(friendly(e)); return; }
    }
    const r = await api('start', {});
    const m = plain(r.message);
    if (!r.running || m.bad) { audio.stop(); notice(m.text); }
    state.running = r.running;
  } catch (e) {
    audio.stop();
    fail(e);
  } finally {
    busy = '';
    paint();
  }
}
async function stop() {
  if (busy === 'stop') return;
  busy = 'stop';
  audio.stop();
  paint();
  try { await api('stop', {}); state.running = false; } catch (e) { fail(e); }
  busy = '';
  paint();
}
async function restart() { await stop(); await start(); }
$('go').onclick = () => {
  if (state.running && browserSource(state.audio_mode) && !audio.wanted && !state.audio_client) start();  // running, but nobody sends sound
  else if (state.running) stop();
  else start();
};
$('notice-x').onclick = () => notice('');

async function testMic() {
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

// ── What is going on ────────────────────────────────────────────────────────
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

function paint() {
  const [name, text] = phase();
  document.body.dataset.phase = name;
  if ($('status').textContent !== text) $('status').textContent = text;
  const lost = state.running && browserSource(state.audio_mode) && !audio.wanted && !state.audio_client;
  const on = (state.running || busy === 'start') && !lost;
  $('go').disabled = !S || busy === 'stop';
  $('go').classList.toggle('on', !!on);
  $('go').querySelector('span').textContent = on ? 'Stop' : 'Start';
  $('go').querySelector('use').setAttribute('href', on ? '#i-stop' : '#i-mic');
  const quiet = !state.recognized && !state.translated;
  $('hello').hidden = !!(state.running || state.sample || !quiet || fading);
  $('captions').hidden = !$('hello').hidden;
  $('screen').classList.toggle('see-through', $('hello').hidden && state.area === 'transparent');
  $('screen').style.background = $('hello').hidden && state.area !== 'transparent' ? state.area : '';
  $('sample-badge').hidden = !state.sample;
  const secs = state.running && state.since ? Math.max(0, Math.round(state.now - state.since)) : 0;
  $('clock').textContent = secs ? `${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, '0')}` : '';
  const run = using();
  if ($('using').textContent !== run) $('using').textContent = run;
  $('left').textContent = state.minutes_left != null && state.minutes_left <= 10 ? `${Math.max(1, Math.ceil(state.minutes_left))} min left`
    : !state.running && S?.limits.places && state.listeners ? `${state.listeners} of ${S.limits.places} places in use` : '';
}

let drawn = null;
let fading = false;
function drawCaptions(d) {
  const box = $('captions');
  const empty = !d.recognized && !d.translated && !d.sample;
  const old = box.querySelector('.vt-lines');
  if (empty && drawn && old) {
    // Fade the last caption as a whole, instead of emptying it at once.
    old.style.opacity = '0';
    drawn = null;
    fading = true;
    setTimeout(() => { fading = false; paint(); }, 500);
  } else if (!empty && d.html !== drawn) {
    box.innerHTML = d.html;  // made by the server, with everything said escaped
    drawn = d.html;
    fading = false;
  } else if (empty && !old) box.innerHTML = d.html;
}

function drawLines(d) {
  if (!d.lines) return;
  const list = $('said');
  const end = list.scrollHeight - list.scrollTop - list.clientHeight < 40;
  const oldest = d.ids?.[0] ?? Infinity;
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
$('said-clear').onclick = async () => { try { rev = (await api('clear', {})).rev; drawLines({ lines: [], ids: [] }); } catch (e) { fail(e); } };

// A server that fails: said once, and gone again when it works.
let problem = '';
function showProblem(p) {
  const text = p ? p.text : '';
  if (text === problem) return;
  if (text) notice(text, 'Open settings', () => openPanel(p.part));
  else if ($('notice').querySelector('p').textContent === problem) notice('');
  problem = text;
}

async function poll() {
  let wait = 1000;
  try {
    const looking = !$('panel').hidden && tab === 'look';
    const was = state.running;
    const d = await api(`state?since=${rev}${looking ? '&sample=true' : ''}`);
    online = true;
    if (busy) { d.running = was; }
    state = d;
    rev = d.rev;
    if (was && !d.running && !busy) {
      audio.stop();
      if (d.stop_reason) notice(plain(d.stop_reason).text, 'Start again', start);
    }
    showProblem(d.running && d.problem);
    drawCaptions(d);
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
    online = e.status > 0;
    if (online) fail(e);
    wait = 2000;
  }
  paint();
  pollTimer = setTimeout(poll, wait);
}
let pollTimer;

// ── The wave: how loud it really is ─────────────────────────────────────────
let level = 0;
const threshold = () => 10 ** ((S?.settings.vad_threshold ?? -30) / 20);
const loud = rms => Math.max(0, Math.min(1, (20 * Math.log10(Math.max(rms, 1e-6)) + 60) / 60));
const bars = new Float32Array(48);
const wave = $('wave');
let colours = {};
function readColours() {
  const css = getComputedStyle(wave);
  colours = { speech: css.color, rest: css.outlineColor };
}
window.addEventListener('kk-theme', readColours);

let lastPush = 0;
function frame(t) {
  requestAnimationFrame(frame);
  if (t - lastPush > 45) {
    lastPush = t;
    level = audio.active ? audio.readLevel() || level * .6 : state.running || state.testing ? state.level || 0 : 0;
    bars.copyWithin(1, 0);
    bars[0] = loud(level);
    const m = $('meter');
    if (m) {
      m.style.setProperty('--level', `${loud(level) * 100}%`);
      m.style.setProperty('--mark-at', `${(S.settings.vad_threshold + 60) / 60 * 100}%`);
      m.classList.toggle('over', level > threshold());
    }
    $('ring').style.setProperty('--loud', bars[0].toFixed(3));
  }
  const dpr = devicePixelRatio || 1;
  const w = wave.clientWidth, hgt = wave.clientHeight;
  if (wave.width !== Math.round(w * dpr) || wave.height !== Math.round(hgt * dpr)) { wave.width = Math.round(w * dpr); wave.height = Math.round(hgt * dpr); }
  const c = wave.getContext('2d');
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.clearRect(0, 0, w, hgt);
  const now = document.body.dataset.phase;
  const running = audio.active || state.running || state.testing;
  const step = Math.max(8, w / 2 / bars.length);
  // Loud enough to count as speech is one colour, everything quieter another.
  const speech = new Path2D(), rest = new Path2D();
  const enough = loud(threshold());
  for (let i = 0; i < bars.length && i * step < w / 2; i++) {
    let v = running ? bars[i] ** 1.6 : 0;
    // Waiting for the server: a ripple, since there's no sound to show yet.
    if (now === 'starting' && !calm.matches) v = Math.max(v, .22 * Math.max(0, Math.sin(t / 170 - i * .55)));
    const tall = Math.max(3, v * hgt * .92);
    for (const x of i ? [w / 2 + i * step, w / 2 - i * step] : [w / 2]) {
      (running && bars[i] > enough || now === 'starting' ? speech : rest).roundRect(x - 1.75, (hgt - tall) / 2, 3.5, tall, 1.75);
    }
  }
  c.fillStyle = colours.rest || 'transparent';
  c.fill(rest);
  c.fillStyle = colours.speech || 'transparent';
  c.fill(speech);
}

// ── Popout ──────────────────────────────────────────────────────────────────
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

// ── Opening the page ────────────────────────────────────────────────────────
// This tab's session, else the one this browser had last. Tabs can differ.
const memory = {
  get: () => { try { return sessionStorage.getItem('vt_session') || localStorage.getItem('vt_session') || ''; } catch { return ''; } },
  set: v => { try { sessionStorage.setItem('vt_session', v); localStorage.setItem('vt_session', v); } catch { /* private mode */ } },
};
function forget() { try { sessionStorage.removeItem('vt_session'); localStorage.removeItem('vt_session'); } catch { /* fine */ } }
const randomName = () => btoa(String.fromCharCode(...crypto.getRandomValues(new Uint8Array(12)))).replace(/\+/g, '-').replace(/\//g, '_');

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

function drawAll() {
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
    S = await call(`/api/boot?session=${encodeURIComponent(asked)}`);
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

readColours();
requestAnimationFrame(frame);
boot();
