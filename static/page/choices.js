// The cards on top: what to listen to, the speech engine, the language, and
// what to translate to.
import { $, S, h, icon, opt, state } from './core.js';
import { WHISPER, byName, lang, modelLabel, modelLang, short } from './languages.js';
import { openPanel } from './panel.js';
import { change } from './settings.js';

const SOURCE_ICON = { browser_mic: 'mic', browser_display: 'screen', discord: 'people', hardware: 'plug' };
export const field = key => S.panel.fields.find(f => f.key === key);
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
export function drawChoices() { drawSource(); drawEngine(); drawTarget(); drawWith(); }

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
export function using() {
  if (!state.running || !state.engine) return '';
  const s = S.settings, engine = ENGINES[state.engine];
  const from = lang(engine.code(engine.value(s))) || 'any language';
  const to = s.translation_mode === 'argos' ? s.argos_target_lang : s.translation_mode === 'whisper' ? 'en' : s.target_language;
  return [optionOf('audio_mode', state.audio_mode)[1], optionOf('recognition_engine', state.engine)[1],
    s.enable_translation ? `${from} → ${lang(to)}` : from].join(' · ');
}
