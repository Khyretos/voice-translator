// Kreative Kompas theme switcher. Shared by the main site and the tool pages.
// Load it in <head> without defer, so the page is drawn in the right theme at once.
// Put <div data-kk-picker></div> where the button should be.
// Remembered per browser. "auto" follows the device, in Kreative Kompas colours.
// Other scripts can listen for the "kk-theme" event on window, or call kkTheme.set("dark").
(function () {
  "use strict";
  var KEY = "kk-theme";
  var THEMES = [
    ["auto", "Follow my device", "#5c398e", "#f3941f"],
    ["kompas-light", "Kompas light", "#f2eff6", "#5c398e"],
    ["kompas-dark", "Kompas dark", "#0c0917", "#f3941f"],
    ["light", "Light", "#ffffff", "#5c398e"],
    ["dark", "Dark", "#1d1d1b", "#f3941f"]
  ];
  var root = document.documentElement;
  var os = window.matchMedia("(prefers-color-scheme: light)");
  var chosen = "auto";

  function known(t) { return THEMES.some(function (x) { return x[0] === t; }); }
  try {
    var saved = localStorage.getItem(KEY);
    if (known(saved)) chosen = saved;
    else if (localStorage.getItem("theme") === "light") chosen = "kompas-light";   // chosen on the site before the four themes
  } catch (e) { /* private mode: not remembered */ }

  function shown() { return chosen === "auto" ? (os.matches ? "kompas-light" : "kompas-dark") : chosen; }

  function apply() {
    var now = shown();
    root.dataset.kk = now;
    root.classList.toggle("dark", now.indexOf("dark") >= 0);   // for style sheets that only know light and dark
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.content = getComputedStyle(root).backgroundColor;
    document.querySelectorAll(".kk-menu button").forEach(function (b) {
      b.setAttribute("aria-checked", String(b.dataset.t === chosen));
    });
    window.dispatchEvent(new CustomEvent("kk-theme", { detail: { theme: now, light: now.indexOf("light") >= 0 } }));
  }

  function set(t) {
    if (!known(t)) return;
    chosen = t;
    try { localStorage.setItem(KEY, t); } catch (e) { /* not remembered */ }
    apply();
  }

  function build(host) {
    // A page can translate the names: data-labels='{"dark":"Oscuro"}' and data-label="Tema".
    var names = {};
    try { names = JSON.parse(host.dataset.labels || "{}"); } catch (e) { /* keep the English names */ }
    host.classList.add("kk-pick");
    var btn = document.createElement("button");
    btn.type = "button";
    btn.setAttribute("aria-label", host.dataset.label || "Theme");
    btn.setAttribute("aria-haspopup", "menu");
    btn.setAttribute("aria-expanded", "false");
    btn.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="2"/><path d="M12 3a9 9 0 0 1 0 18z" fill="currentColor"/></svg>';
    var menu = document.createElement("div");
    menu.className = "kk-menu";
    menu.setAttribute("role", "menu");
    menu.hidden = true;
    THEMES.forEach(function (t) {
      var b = document.createElement("button");
      b.type = "button";
      b.dataset.t = t[0];
      b.setAttribute("role", "menuitemradio");
      b.innerHTML = '<i><b style="background:' + t[2] + '"></b><b style="background:' + t[3] + '"></b></i>';
      b.append(names[t[0]] || t[1]);
      b.addEventListener("click", function () { set(t[0]); open(false); btn.focus(); });
      menu.appendChild(b);
    });
    function open(yes) {
      menu.hidden = !yes;
      btn.setAttribute("aria-expanded", String(yes));
      if (yes) (menu.querySelector('[aria-checked="true"]') || menu.firstChild).focus();
    }
    btn.addEventListener("click", function () { open(menu.hidden); });
    document.addEventListener("pointerdown", function (e) { if (!host.contains(e.target)) open(false); });
    host.addEventListener("focusout", function (e) { if (e.relatedTarget && !host.contains(e.relatedTarget)) open(false); });
    host.addEventListener("keydown", function (e) {
      if (menu.hidden) return;
      if (e.key === "Escape") { open(false); btn.focus(); }
      var all = Array.prototype.slice.call(menu.children), i = all.indexOf(document.activeElement);
      var to = { ArrowDown: i + 1, ArrowUp: i - 1, Home: 0, End: all.length - 1 }[e.key];
      if (to !== undefined) { e.preventDefault(); all[(to + all.length) % all.length].focus(); }
    });
    host.append(btn, menu);
  }

  apply();
  os.addEventListener("change", apply);
  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll("[data-kk-picker]").forEach(build);
    apply();
  });
  window.kkTheme = { set: set, get: function () { return chosen; }, shown: shown };
})();
