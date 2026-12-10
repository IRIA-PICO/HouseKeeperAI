"use strict";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const api = async (url, opts) => { const r = await fetch(url, opts); return r.json(); };
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/* anonymous participant: random id kept only in this browser */
let participant = localStorage.getItem("hk_participant");
if (!participant) { participant = "p_" + crypto.randomUUID().replace(/-/g, "").slice(0, 12); localStorage.setItem("hk_participant", participant); }
let profile = localStorage.getItem("hk_profile");
const synthetic = new URLSearchParams(location.search).get("synthetic") === "1";   // pipeline tests only

/* ------------------------------------------------------------- navigation */
$("#nav").addEventListener("click", e => { const b = e.target.closest("button"); if (b) show(b.dataset.view); });
function show(view) {
  $$("#nav button").forEach(b => b.classList.toggle("on", b.dataset.view === view));
  $$(".view").forEach(v => v.classList.toggle("on", v.id === "view-" + view));
  ({ lab: loadLab, dna: loadDna, learning: loadLearning, ba: loadBA })[view]?.();
}

/* ------------------------------------------------------------- Teach your robot */
const vl = $("#video-left"), vr = $("#video-right");
let current = null, watched = false, ended = { l: false, r: false }, shownAt = 0, driftTimer = null;

$$(".profile").forEach(b => b.addEventListener("click", () => { profile = b.dataset.profile; localStorage.setItem("hk_profile", profile); startTrial(); }));
$("#switch-profile").addEventListener("click", () => { localStorage.removeItem("hk_profile"); profile = null; showOnly("onboarding"); });

function showOnly(id) { ["onboarding", "trial", "finished"].forEach(x => $("#" + x).hidden = x !== id); }

async function startTrial() {
  if (!profile) return showOnly("onboarding");
  const s = await api(`/api/session?participant=${participant}&profile=${profile}${synthetic ? "&synthetic=1" : ""}`);
  if (s.error) { alert(s.error); return; }
  if (s.done) return showOnly("finished");
  current = s; watched = false; ended = { l: false, r: false }; shownAt = performance.now();
  showOnly("trial");
  const chip = $("#profile-chip");
  chip.textContent = profile === "independent" ? "Independent point of view" : "Companion point of view";
  chip.classList.toggle("warm", profile === "companion");
  $("#scenario-text").textContent = s.scenario_text;
  $("#progress-text").textContent = `Pair ${Math.min(s.answered + 1, s.total)} of ${s.total}`;
  $("#progress-bar").style.width = `${100 * s.answered / s.total}%`;
  vl.src = s.left.video; vr.src = s.right.video;
  $$(".clip").forEach(c => c.classList.remove("picked"));
  setAnswersEnabled(false);
  $("#watch-hint").textContent = "Watch both clips once to answer"; $("#watch-hint").className = "hint";
  Promise.all([vl, vr].map(v => new Promise(r => v.readyState > 3 ? r() : v.addEventListener("canplaythrough", r, { once: true })))).then(playBoth);
}

function playBoth() { vl.currentTime = vr.currentTime = 0; ended = { l: false, r: false }; vl.play(); vr.play(); $("#play").textContent = "↻ Replay both"; }
$("#play").addEventListener("click", playBoth);
vl.addEventListener("ended", () => { ended.l = true; check(); });
vr.addEventListener("ended", () => { ended.r = true; check(); });
function check() {
  if (ended.l && ended.r && !watched) { watched = true; setAnswersEnabled(true); const h = $("#watch-hint"); h.textContent = "Now choose"; h.className = "hint ok"; }
}
function setAnswersEnabled(on) { $$(".ans").forEach(b => b.disabled = !on); }
setInterval(() => {   /* keep both clips in step and drive the scrubber */
  if (!vl.paused && !vr.paused && Math.abs(vl.currentTime - vr.currentTime) > 0.15) vr.currentTime = vl.currentTime;
  const d = vl.duration || 0;
  if (d) { $("#scrub").value = 1000 * vl.currentTime / d; $("#time").textContent = `${vl.currentTime.toFixed(1)} / ${d.toFixed(1)} s`; }
}, 100);
$("#scrub").addEventListener("input", e => { const t = vl.duration * e.target.value / 1000; vl.pause(); vr.pause(); vl.currentTime = vr.currentTime = t; });

$("#answers").addEventListener("click", e => { const b = e.target.closest(".ans"); if (b && !b.disabled) answer(b.dataset.choice); });
document.addEventListener("keydown", e => {
  if (!$("#view-teach").classList.contains("on") || $("#trial").hidden) return;
  const map = { "1": "left", "ArrowLeft": "left", "2": "equal", "3": "right", "ArrowRight": "right", "4": "unsure" };
  if (map[e.key] && !$(".ans").disabled) answer(map[e.key]);
  if (e.key === " ") { e.preventDefault(); playBoth(); }
});
async function answer(choice) {
  setAnswersEnabled(false);
  if (choice === "left") $("#clip-left").classList.add("picked");
  if (choice === "right") $("#clip-right").classList.add("picked");
  await api("/api/answer", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({
    participant, presentation_id: current.presentation_id, choice, response_ms: Math.round(performance.now() - shownAt), watched_fully: watched }) });
  setTimeout(startTrial, 450);
}
if (profile) startTrial();

/* ------------------------------------------------------------- Simulation Lab */
const ACTION_COLORS = ["#7c9cff", "#5eead4", "#475569", "#fbbf24", "#a78bfa", "#fb7185", "#94a3b8"];
let lab = null;
async function loadLab() {
  if (!lab) lab = await api("/api/lab");
  const sel = $("#lab-scenario");
  if (!sel.options.length) {
    lab.scenarios.forEach(s => sel.add(new Option(s.id, s.id)));
    sel.addEventListener("change", renderLab);
  }
  renderLab();
}
function renderLab() {
  const id = $("#lab-scenario").value, sc = lab.scenarios.find(s => s.id === id);
  $("#lab-scenario-text").textContent = sc ? `${sc.description}  (seed ${sc.seed}, spot: ${sc.person_spot}, tags: ${sc.tags.join(", ")}${sc.provisional ? "; provisional scenario" : ""})` : "";
  const legend = `<div class="legend" style="grid-column:1/-1">${lab.action_names.map((n, i) => `<span style="--c:${ACTION_COLORS[i]}">${n}</span>`).join("")}</div>`;
  $("#lab-grid").innerHTML = legend + lab.clips.filter(c => c.scenario_id === id).sort((a, b) => a.behaviour_id.localeCompare(b.behaviour_id)).map(c => `
    <div class="card"><video src="${c.video}" controls muted loop preload="metadata"></video>
      <h4>${esc(c.behaviour_id)}</h4><small>${esc(c.provenance.kind === "ppo" ? "PPO " + c.provenance.model.split("/").pop() : "scripted: " + c.provenance.idle + ", delay " + c.provenance.reaction_delay + " s")}</small>
      <div class="timeline">${c.sequence.map(a => `<i title="${lab.action_names[a]}" style="background:${ACTION_COLORS[a]}"></i>`).join("")}</div>
      <div class="facts"><span>mean distance <b>${c.summary.mean_distance_to_person.toFixed(2)} m</b></span><span>closest <b>${c.summary.min_distance_to_person.toFixed(2)} m</b></span>
      <span>help <b>${c.summary.help_delivered}/${c.summary.help_requests}</b></span><span>offers <b>${c.summary.help_offers}</b> (${c.summary.unwanted_offers} unwanted)</span>
      <span>changes <b>${c.summary.behaviour_changes}</b></span><span>driven <b>${c.summary.distance_travelled_m.toFixed(1)} m</b></span>
      <span>collisions <b>${c.summary.safety.collisions}</b></span><span>${esc(c.trajectory_id)}</span></div></div>`).join("");
}

/* ------------------------------------------------------------- Preference DNA */
const AXES = [
  ["companionship", "Autonomy ↔ Companionship", "Prefers being left alone", "Prefers company"],
  ["proximity", "Space ↔ Proximity", "Prefers distance", "Prefers closeness"],
  ["initiative", "Reactive ↔ Initiative", "Prefers waiting to be asked", "Prefers the robot to take the lead"]];
async function loadDna() {
  const d = await api("/api/dna");
  $("#dna-body").innerHTML = `<p class="muted">${esc(d.source)}</p>` + Object.entries(d.profiles).map(([p, axes]) => `
    <h3 style="margin-top:28px">${p === "independent" ? "Independent" : "Companion"} point of view</h3>` + AXES.map(([k, title, lo, hi]) => {
      const a = axes[k];
      const body = a.enough_data ? `<div class="track"><div class="ci" style="left:${100 * a.ci95[0]}%;width:${100 * (a.ci95[1] - a.ci95[0])}%"></div><div class="dot" style="left:${100 * a.share_higher}%"></div></div>
        <div class="ends"><span>${lo}</span><span><b>${(100 * a.share_higher).toFixed(0)} %</b> chose "${hi.toLowerCase()}" (95 % interval ${(100 * a.ci95[0]).toFixed(0)}–${(100 * a.ci95[1]).toFixed(0)} %)</span><span>${hi}</span></div>`
        : `<div class="empty">Not enough data yet — ${a.decisive} decisive answers so far (at least 5 needed).</div>`;
      return `<div class="axis"><h3>${title}</h3><small class="muted">${a.decisive} decisive answers · ${a.ties} "equally good" · ${a.unsure} "not sure"</small>${body}</div>`;
    }).join("")).join("");
}

/* ------------------------------------------------------------- Learning Lab */
async function loadLearning() {
  const s = await api("/api/learning");
  const pct = v => v == null ? "—" : (100 * v).toFixed(0) + " %";
  const kpi = (v, t) => `<div class="kpi"><b>${v}</b><span>${t}</span></div>`;
  const rm = s.reward_models;
  $("#learning-body").innerHTML = `<div class="kpis">${kpi(s.judgments, "judgements")}${kpi(s.participants, "participants")}
    ${kpi(`${s.pairs_with_feedback}/${s.pairs_total}`, "pairs with feedback")}${kpi(s.median_response_s ? s.median_response_s.toFixed(1) + " s" : "—", "median response time")}
    ${kpi(pct(s.left_share_among_decisive), "chose the LEFT clip (≈ 50 % = no position bias)")}
    ${kpi(s.pairs_with_2plus_votes ? `${s.unanimous_pairs}/${s.pairs_with_2plus_votes}` : "—", "pairs with unanimous votes")}</div>
    <h3>Feedback over time</h3>${timeline(s.timeline)}
    <h3>Answers</h3><div class="row">${Object.entries(s.choices).map(([c, n]) => `<span class="badge">${c}: ${n}</span>`).join("") || '<span class="muted">No answers yet.</span>'}
      ${Object.entries(s.by_profile).map(([p, n]) => `<span class="badge warm">${p}: ${n}</span>`).join("")}</div>
    <h3>Reward model</h3><div class="empty">${rm.status === "trained" ? "Trained models: " + rm.models.join(", ") : esc(rm.status) + " — " + esc(rm.note || "")}</div>
    <p><a class="ghost" style="text-decoration:none;display:inline-block" href="/api/export.csv">Download judgements (CSV)</a></p>`;
}
function timeline(points) {
  if (points.length < 2) return '<div class="empty">The curve appears after a few answers.</div>';
  const w = 900, h = 160, t0 = points[0].t, t1 = points[points.length - 1].t || t0 + 1, n = points.length;
  const path = points.map((p, i) => `${i ? "L" : "M"}${(40 + (w - 60) * (p.t - t0) / Math.max(t1 - t0, 1)).toFixed(1)},${(h - 20 - (h - 40) * p.n / n).toFixed(1)}`).join(" ");
  return `<svg viewBox="0 0 ${w} ${h}" style="width:100%;background:var(--panel);border:1px solid var(--line);border-radius:12px"><path d="${path}" fill="none" stroke="#5eead4" stroke-width="3"/>
    <text x="8" y="22" fill="#97a3c7" font-size="12">${n}</text><text x="8" y="${h - 22}" fill="#97a3c7" font-size="12">0</text></svg>`;
}

/* ------------------------------------------------------------- Before & After */
async function loadBA() {
  const d = await api("/api/before_after");
  $("#ba-body").innerHTML = `<div class="empty" style="margin-bottom:16px">Status: ${esc(d.status)}.</div>
    <div class="slots">${d.slots.map(s => `<div class="slot"><h3>${esc(s)}</h3><p>Clips and metrics will appear here once this policy exists.</p></div>`).join("")}</div>`;
}
