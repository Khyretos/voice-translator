// Draws captions, on the page and in the popout for OBS. The server decides what
// is on screen; a line that is gone fades out with its outline and its box, and
// is only taken away after that.
const FADE = 500;

export class Captions {
  constructor(box, style) {
    this.box = box;      // where the lines go
    this.style = style;  // the <style> with the look
    this.key = '';       // which look that is
    this.rows = new Map();
  }

  look({ key, css }) {
    if (css == null || key === this.key) return;
    this.style.textContent = css;
    this.key = key;
  }

  // One line for everybody, or one for each speaker in a call.
  show({ recognized, translated, speakers }) {
    const now = speakers || (recognized || translated ? [{ id: '', rec: recognized, tra: translated }] : []);
    for (const r of now) {
      let row = this.rows.get(r.id);
      if (!row) this.rows.set(r.id, row = this.add(r, !!speakers));
      clearTimeout(row.leaving);
      row.leaving = 0;
      row.el.classList.remove('fade');
      if (speakers) {
        if (r.avatar && r.avatar !== row.src) { const p = picture(r); row.picture.replaceWith(p); row.picture = p; row.src = r.avatar; }
        put(row.who, r.name);
      }
      put(row.rec, r.rec);
      put(row.tra, r.tra);
    }
    const here = new Set(now.map(r => r.id));
    for (const [id, row] of this.rows) {
      if (here.has(id) || row.leaving) continue;
      row.el.classList.add('fade');
      row.leaving = setTimeout(() => { row.el.remove(); this.rows.delete(id); }, FADE);
    }
  }

  get empty() { return !this.rows.size; }

  add(r, person) {
    const row = { leaving: 0, src: r.avatar, el: div(`vt-row fade${person ? ' person' : ''}`),
      who: div('who'), rec: div('rec'), tra: div('tra') };
    const text = div('vt-text');
    text.append(row.who, row.rec, row.tra);
    if (person) row.el.append(row.picture = picture(r));
    row.el.append(text);
    this.box.append(row.el);
    row.el.getBoundingClientRect();  // so that it fades in
    return row;
  }
}

function div(name) {
  const e = document.createElement('div');
  e.className = name;
  return e;
}
function put(e, text) {
  if (e.textContent !== (text || '')) e.textContent = text || '';
}
function picture(r) {
  if (!r.avatar) {
    const letter = div('picture');
    letter.textContent = (r.name || '?').charAt(0).toUpperCase();
    return letter;
  }
  const img = document.createElement('img');
  img.className = 'picture';
  img.src = r.avatar;
  img.alt = '';
  return img;
}
