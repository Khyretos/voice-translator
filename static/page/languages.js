// Language codes and their names.

export const WHISPER = ('af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo fr gl gu ha haw he hi hr ht hu hy id is '
  + 'it ja jw ka kk km kn ko la lb ln lo lt lv mg mi mk ml mn mr ms mt my ne nl nn no oc pa pl ps pt ro ru sa sd si sk sl sn so '
  + 'sq sr su sv sw ta te tg th tk tl tr tt uk ur uz vi yi yo zh').split(' ');
const names = new Intl.DisplayNames(['en'], { type: 'language', fallback: 'none' });
export function lang(code) {
  if (!code) return '';
  try { return names.of(code === 'jw' ? 'jv' : code) || code; } catch { return code; }
}
export const short = code => String(code || '').split('-')[0].toLowerCase();
// Yours and the site's own first, the rest by name.
const first = [...new Set([...navigator.languages.map(short), 'en', 'es', 'nl'])];
export function byName(codes) {
  const place = c => { const i = first.indexOf(c); return i < 0 ? 99 : i; };
  return [...new Set(codes)].sort((a, b) => place(a) - place(b) || lang(a).localeCompare(lang(b)));
}
export function modelLang(name) {
  const m = /^vosk-model(?:-(?:small|big|spk|tl))*-([a-z]{2,3})(?:-([a-z]{2}))?(?=-|$)/.exec(name);
  return m ? (m[1] === 'cn' ? 'zh' : m[1]) : '';
}
export function modelLabel(name, all) {
  const code = modelLang(name);
  if (!code) return name;
  return all.filter(m => modelLang(m[0]) === code).length < 2 ? lang(code)
    : `${lang(code)} (${name.replace(/^vosk-model-/, '')})`;
}
