"use strict";
const $ = id => document.getElementById(id);
let key = sessionStorage.getItem("hk_admin") || "";                    // forgotten when the tab is closed
const call = (path, opts = {}) => fetch("/api/admin/" + path, { ...opts, headers: { Authorization: "Bearer " + key } });
const NAMES = { independent: "Independent", companion: "Companion" };
function table(id, head, rows) {
  const t = $(id); t.replaceChildren();
  const add = (cells, tag) => { const tr = t.insertRow(); for (const c of cells) { const el = document.createElement(tag); if (c instanceof Node) el.append(c); else el.textContent = c; if (typeof c === "number") el.className = "n"; tr.append(el); } };
  add(head, "th"); rows.forEach(r => add(r, "td"));
  if (!rows.length) add(["Todavía no hay datos"], "td");
}
async function load() {
  const r = await call("stats");
  if (!r.ok) { $("panel").hidden = true; $("login").hidden = false; $("msg").textContent = r.status === 401 ? "Clave incorrecta." : "Error del servidor (" + r.status + ")."; return; }
  sessionStorage.setItem("hk_admin", key); $("login").hidden = true; $("panel").hidden = false;
  const d = await r.json(), real = d.participants.filter(p => p.vote_type === "real");
  const sum = (a, f) => a.reduce((n, x) => n + f(x), 0), ch = Object.fromEntries(d.choices.map(c => [c.choice, c.n]));
  const sides = (ch.left || 0) + (ch.right || 0);
  $("summary").textContent = `${sum(real, p => p.votes)} votos reales de ${real.filter(p => p.votes).length} personas; ${real.filter(p => p.complete).length} han terminado y ${real.filter(p => !p.complete).length} no. ` +
    `Parejas con algún voto: ${d.pairs_covered.independent} de ${d.pairs_available} en Independent y ${d.pairs_covered.companion} en Companion.` + (sides ? ` Eligen A el ${Math.round(100 * ch.left / sides || 0)} % de las veces.` : "");
  table("profiles", ["Perfil", "Tipo", "Personas", "Votos", "A o B", "Empates", "No claros"], d.profiles.map(p => [NAMES[p.profile], p.vote_type === "real" ? "Real" : "Prueba", p.participants, p.votes, p.decisive, p.equal, p.unsure]));
  const n = (s, p) => d.scenarios.find(x => x.scenario === s && x.profile === p)?.votes || 0;
  table("scenarios", ["Escenario", "Independent", "Companion"], [...new Set([...d.scenarios_available, ...d.scenarios.map(x => x.scenario)])].map(s => [s, n(s, "independent"), n(s, "companion")]));
  table("participants", ["Código", "Perfil", "Tipo", "Sesión", "Votos", "Segundos por voto", "Inicio", ""], d.participants.map(p => {
    const b = document.createElement("button"), to = p.vote_type === "real" ? "test" : "real";
    b.textContent = to === "test" ? "Marcar como prueba" : "Marcar como real";
    b.onclick = async () => { b.disabled = true; await call("vote_type", { method: "POST", body: JSON.stringify({ participant: p.participant, vote_type: to }) }); load(); };
    return [p.participant, NAMES[p.profile], p.vote_type === "real" ? "Real" : "Prueba", p.complete ? "Completa" : "Incompleta", `${p.votes} de ${p.target}`, p.mean_seconds ? Math.round(p.mean_seconds) : "", new Date(p.started * 1000).toLocaleString("es-ES", { dateStyle: "short", timeStyle: "short" }), b];
  }));
}
$("login").addEventListener("submit", e => { e.preventDefault(); key = $("key").value.trim(); $("msg").textContent = ""; load(); });
$("refresh").addEventListener("click", load);
$("export").addEventListener("click", async () => {
  const r = await call("export.csv"); if (!r.ok) return load();
  const a = document.createElement("a"); a.href = URL.createObjectURL(await r.blob()); a.download = `votes_web_${new Date().toISOString().slice(0, 10)}.csv`; a.click();
});
if (key) load();
