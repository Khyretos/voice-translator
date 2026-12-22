/* Kreative Kompas effects (kk-fx), by our designer. Shared by the main site and the tool pages.
   Load with <script defer src="kk-fx.js">, together with kk-fx.css. Every part does nothing on a
   page that has no use for it:
   - soft light behind .hero or [data-kk-hero], which moves a little with the mouse
   - light that follows the mouse on buttons, pills, cards and [data-kk-glow]
   - tilt on .card and [data-kk-tilt]
   - blocks that arrive while scrolling: only the ones named in the script tag,
     data-reveal=".head, .card". Do not name lists that redraw themselves. */
(() => {
  if (window.__kkfx) return;
  window.__kkfx = true;

  const tag = document.currentScript;
  /* follows the system's "reduce motion"; ?kkmotion in the address turns movement on for a test */
  const reduce = !/[?&]kkmotion\b/.test(location.search) && matchMedia('(prefers-reduced-motion: reduce)').matches;
  const mouse = matchMedia('(hover: hover) and (pointer: fine)').matches;
  const root = document.documentElement;
  root.classList.add('kk-fx');
  if (reduce) root.classList.add('kk-still');

  /* ── The top of the page: light, and a smooth mouse position from -1 to 1.
        Other scripts can use it: the "kk-point" event on the element, detail {x, y}. ── */
  const hero = document.querySelector('.hero, [data-kk-hero]');
  if (hero) {
    const aurora = document.createElement('div');
    aurora.className = 'kk-aurora';
    aurora.setAttribute('aria-hidden', 'true');
    hero.prepend(aurora);
  }
  if (hero && mouse && !reduce) {
    const cur = { x: 0, y: 0 }, to = { x: 0, y: 0 };
    let raf = 0;
    const paint = () => {
      cur.x += (to.x - cur.x) * 0.09;
      cur.y += (to.y - cur.y) * 0.09;
      const { x, y } = cur;
      hero.style.setProperty('--ax', (x * -26).toFixed(1) + 'px');
      hero.style.setProperty('--ay', (y * -18).toFixed(1) + 'px');
      hero.dispatchEvent(new CustomEvent('kk-point', { detail: { x, y } }));
      raf = Math.abs(to.x - x) + Math.abs(to.y - y) > 0.002 ? requestAnimationFrame(paint) : 0;
    };
    const kick = () => { if (!raf) raf = requestAnimationFrame(paint); };
    hero.addEventListener('pointermove', e => {
      const r = hero.getBoundingClientRect();
      to.x = ((e.clientX - r.left) / r.width) * 2 - 1;
      to.y = ((e.clientY - r.top) / r.height) * 2 - 1;
      kick();
    }, { passive: true });
    hero.addEventListener('pointerleave', () => { to.x = 0; to.y = 0; kick(); });
  }

  /* ── Light that follows the mouse, and tilt ── */
  if (mouse) {
    const TILT = '.card, [data-kk-tilt]';
    const GLOW = '.btn, .kk-btn, .points button, .chips button, .kk-pill, .kk-card, [data-kk-glow], ' + TILT;
    document.addEventListener('pointermove', e => {
      /* every element under the mouse: a button inside a card, and the card */
      for (let t = e.target.closest && e.target.closest(GLOW); t; t = t.parentElement && t.parentElement.closest(GLOW)) {
        const r = t.getBoundingClientRect();
        const px = (e.clientX - r.left) / r.width, py = (e.clientY - r.top) / r.height;
        t.style.setProperty('--mx', (px * 100).toFixed(1) + '%');
        t.style.setProperty('--my', (py * 100).toFixed(1) + '%');
        if (!reduce && t.matches(TILT)) {
          t.style.setProperty('--rx', ((0.5 - py) * 7).toFixed(2) + 'deg');
          t.style.setProperty('--ry', ((px - 0.5) * 9).toFixed(2) + 'deg');
        }
      }
    }, { passive: true });
    document.addEventListener('pointerout', e => {
      const t = e.target.closest && e.target.closest(TILT);
      if (t && !t.contains(e.relatedTarget)) {
        t.style.setProperty('--rx', '0deg');
        t.style.setProperty('--ry', '0deg');
      }
    }, { passive: true });
  }

  /* ── Blocks that arrive while scrolling ── */
  const reveal = tag && tag.dataset.reveal;
  if (reveal && !reduce && 'IntersectionObserver' in window) {
    const io = new IntersectionObserver(entries => {
      entries.forEach(en => {
        if (!en.isIntersecting) return;
        const el = en.target;
        el.classList.add('kk-in');
        io.unobserve(el);
        setTimeout(() => el.classList.remove('kk-rv', 'kk-in'), 1600);   // hand the element back to its hover effect
      });
    }, { rootMargin: '0px 0px -8% 0px', threshold: 0.08 });
    const place = new Map();
    document.querySelectorAll(reveal).forEach(el => {
      if (el.getBoundingClientRect().top < innerHeight * 0.9) return;     // what is already in view is not hidden
      if (el.parentElement.closest('.kk-rv')) return;                     // it arrives with the block around it
      const n = place.get(el.parentNode) || 0;                            // neighbours follow each other
      place.set(el.parentNode, n + 1);
      el.style.setProperty('--d', Math.min(n, 6) * 0.07 + 's');
      el.classList.add('kk-rv');
      io.observe(el);
    });
  }
})();
