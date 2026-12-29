"use strict";
const $ = id => document.getElementById(id);
const TEST = new URLSearchParams(location.search).has("test");          // ?test=1: stored, but marked as test
const KEY = TEST ? "hk_vote_test" : "hk_vote";                         // a test never mixes with a real session
const ROLES = {
  independent: ["Valoras tu independencia", "Imagina que vives con este robot y que valoras tu autonomía: te gusta tener tu espacio y pedir ayuda cuando la necesitas."],
  companion: ["Valoras la compañía", "Imagina que vives con este robot y que valoras la compañía: te gusta sentir que hay alguien cerca y pendiente de ti."],
};
// Shown before some pairs. Neutral on purpose: never about what the robot does or what was chosen.
const CHEERS = { 5: "Vas muy bien. Ya llevas un tercio.", 10: "Dos tercios hechos. Gracias por fijarte.", 14: "¡Esta es la última!" };
const store = { get: () => { try { return localStorage.getItem(KEY); } catch { return null; } }, set: v => { try { localStorage.setItem(KEY, v); } catch { /* private mode: works without resuming */ } } };
const show = id => { for (const s of ["intro", "role", "trial", "end", "error"]) $(s).hidden = s !== id; scrollTo(0, 0); };
const wait = ms => new Promise(r => setTimeout(r, ms));

async function api(path, data, tries = 4) {
  for (let i = 1; ; i++) {
    let r;
    try { r = await fetch("/api/" + path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) }); } catch { /* offline */ }
    if (r?.ok) return r.json();
    if (r && r.status < 500) throw Object.assign(new Error((await r.json().catch(() => ({}))).error || "error"), { status: r.status });
    if (i >= tries) throw new Error("offline");
    await wait(700 * i);
  }
}
const fail = e => { $("error-text").textContent = e.status === 429 ? "Hay mucha gente participando ahora mismo. Prueba dentro de un rato." : "Comprueba tu conexión. Lo que ya has contestado está guardado."; show("error"); };

/* whole clips are downloaded first: smooth on slow phones and both start together */
const cache = new Map();
function clip(url) {
  if (!cache.has(url)) cache.set(url, (async () => {
    for (let i = 1; ; i++) {
      try { const r = await fetch(url); if (r.ok) return URL.createObjectURL(await r.blob()); } catch { /* retry */ }
      if (i >= 4) { cache.delete(url); throw new Error("clip"); }
      await wait(700 * i);
    }
  })());
  return cache.get(url);
}
const preload = item => { if (item) for (const u of [item.left, item.right]) clip(u).catch(() => {}); };

let s = null, k = 0, watched = false, shownAt = 0, ended = new Set();
const videos = [$("left"), $("right")];

function enter(session, skipRole) {
  s = session; k = 0; store.set(s.token);
  $("test-banner").hidden = !s.test;
  if (!s.items.length) return finish();
  $("role-title").textContent = ROLES[s.profile][0]; $("role-text").textContent = ROLES[s.profile][1];
  $("reminder").textContent = "Tu punto de vista: " + ROLES[s.profile][0].toLowerCase() + ".";
  preload(s.items[0]);
  if (skipRole) trial(); else show("role");
}
function finish() { $("bar").style.width = "100%"; show("end"); }

async function trial() {
  const item = s.items[k];
  if (!item) return finish();
  watched = false; ended.clear(); enable(false);
  const done = s.total - s.items.length + k;
  $("count").textContent = `${done + 1} de ${s.total}`;
  $("bar").style.width = 100 * done / s.total + "%";
  $("bar").parentElement.setAttribute("aria-valuemax", s.total); $("bar").parentElement.setAttribute("aria-valuenow", done);
  $("situation").textContent = item.text;
  const cheer = s.total === 15 ? CHEERS[done] : null;
  $("cheer").hidden = !cheer; $("cheer").lastElementChild.textContent = cheer || "";
  $("fig-left").classList.remove("picked"); $("fig-right").classList.remove("picked");
  $("play").disabled = true; $("play").textContent = "Reproducir"; $("status").textContent = "Cargando vídeos…";
  videos.forEach(v => { v.removeAttribute("src"); v.load(); });
  show("trial");
  try {
    const urls = await Promise.all([clip(item.left), clip(item.right)]);
    await Promise.all(videos.map((v, i) => new Promise((ok, no) => {
      v.oncanplaythrough = ok; v.onerror = () => no(new Error("clip")); v.src = urls[i]; v.load(); setTimeout(ok, 4000);
    })));
  } catch (e) { return fail(e); }
  shownAt = performance.now(); $("play").disabled = false;
  preload(s.items[k + 1]);
  play();
}
async function play() {
  ended.clear(); videos.forEach(v => { v.pause(); v.currentTime = 0; });
  try {
    await Promise.all(videos.map(v => v.play()));
    $("play").textContent = "Ver otra vez"; $("status").textContent = watched ? "" : "Podrás elegir cuando terminen.";
  } catch { $("status").textContent = "Pulsa «Reproducir» para ver los dos vídeos."; }   // e.g. phone in low-power mode
}
videos.forEach(v => v.addEventListener("ended", () => {
  ended.add(v.id);
  if (ended.size === 2 && !watched) { watched = true; enable(true); $("status").textContent = "¿Cuál prefieres?"; }
}));
const enable = on => document.querySelectorAll("#answers button").forEach(b => { b.disabled = !on; });

$("answers").addEventListener("click", async e => {
  const b = e.target.closest("button"); if (!b || b.disabled) return;
  const item = s.items[k], choice = b.dataset.choice;
  enable(false); videos.forEach(v => v.pause());
  if (choice === "left" || choice === "right") $("fig-" + choice).classList.add("picked");
  $("status").textContent = "Guardando…";
  try {
    await api("answer", { token: s.token, presentation_id: item.id, choice, response_ms: Math.round(performance.now() - shownAt), watched_fully: watched });
  } catch (err) { return fail(err); }
  for (const u of [item.left, item.right]) if (!s.items.slice(k + 1).some(x => x.left === u || x.right === u)) { cache.get(u)?.then(URL.revokeObjectURL, () => {}); cache.delete(u); }
  k++; await wait(250); trial();
});
$("play").addEventListener("click", play);
$("go").addEventListener("click", trial);
$("retry").addEventListener("click", () => location.reload());
$("begin").addEventListener("click", async () => { $("begin").disabled = true; try { enter(await api("start", { test: TEST })); } catch (e) { fail(e); } $("begin").disabled = false; });
$("more").addEventListener("click", async () => {
  $("more").disabled = true;
  try {
    const r = await api("start", { token: s.token });
    if (r.empty) { $("more").hidden = true; $("more-text").textContent = "Ya has visto todas las parejas que hay por ahora."; } else enter(r, true);
  } catch (e) { fail(e); }
  $("more").disabled = false;
});

(async () => {                        // coming back on the same device continues where it was left
  $("test-banner").hidden = !TEST;
  const token = store.get();
  if (!token) return;
  try { enter(await api("resume", { token })); } catch (e) { if (e.status !== 404) fail(e); }
})();
