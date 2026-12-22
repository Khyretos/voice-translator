// The popout for OBS: captions and nothing else.
import { Captions } from '/static/captions.js';

const id = location.pathname.split('/').pop();
const captions = new Captions(document.getElementById('captions'), document.getElementById('look'));
let page = null;

async function update() {
  try {
    const r = await fetch(`/popout_data/${id}?look=${captions.key}`, { cache: 'no-store' });
    if (r.ok) {
      const d = await r.json();
      // The server has a newer version of this page.
      if (page && page !== d.style_key) { location.reload(); return; }
      page = d.style_key;
      captions.look(d.look);
      document.body.style.background = d.look.area;
      captions.show(d);
    }
  } catch { /* the server restarts: keep trying */ }
  setTimeout(update, 150);
}
update();
