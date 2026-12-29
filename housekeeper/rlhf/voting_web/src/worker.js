// Public voting site: Cloudflare Worker + D1. The static page lives in public/; everything here is server side.
import PAIRS from "./data.json";

const ROUND = 15;                       // comparisons per participant
const CHOICES = ["left", "right", "equal", "unsure"];
const ID_OFFSET = 100000;               // keeps web ids apart from those of the local judgments.sqlite
const PAIR = new Map(PAIRS.map(p => [p.id, p]));
export const COLUMNS = ["judgment_id", "presentation_id", "set_name", "participant", "profile", "pair_id", "left_trajectory",
  "right_trajectory", "choice", "preferred_trajectory", "response_ms", "watched_fully", "answered_at", "synthetic",
  "vote_type", "session_complete"];

const now = () => Date.now() / 1000;
const hex = n => [...crypto.getRandomValues(new Uint8Array(n))].map(b => b.toString(16).padStart(2, "0")).join("");
const rand = n => crypto.getRandomValues(new Uint32Array(1))[0] % n;
const shuffle = a => { for (let i = a.length - 1; i > 0; i--) { const j = rand(i + 1); [a[i], a[j]] = [a[j], a[i]]; } return a; };
const json = (obj, status = 200) => Response.json(obj, { status, headers: { "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff" } });
class Bad extends Error { constructor(message, status = 400) { super(message); this.status = status; } }

export default {
  async fetch(request, env) {
    const path = new URL(request.url).pathname;
    if (!path.startsWith("/api/")) return env.ASSETS.fetch(request);
    try {
      if (path.startsWith("/api/admin/")) {
        await requireAdmin(request, env);
        if (path === "/api/admin/stats" && request.method === "GET") return json(await stats(env.DB));
        if (path === "/api/admin/export.csv" && request.method === "GET") return exportCsv(env.DB);
        if (path === "/api/admin/vote_type" && request.method === "POST") return json(await setVoteType(env.DB, await body(request)));
      } else if (request.method === "POST") {
        if (path === "/api/start") return json(await start(env.DB, await body(request)));
        if (path === "/api/resume") return json(await resume(env.DB, await body(request)));
        if (path === "/api/answer") return json(await answer(env.DB, await body(request)));
      }
      return json({ error: "not found" }, 404);
    } catch (e) {
      if (e instanceof Bad) return json({ error: e.message }, e.status);
      console.error(e);
      return json({ error: "server error" }, 500);
    }
  },
};

async function body(request) {
  const text = await request.text();
  if (text.length > 2000) throw new Bad("too large", 413);
  try { const b = JSON.parse(text); if (b && typeof b === "object") return b; } catch { /* below */ }
  throw new Bad("invalid JSON");
}

async function requireAdmin(request, env) {
  const digest = async s => new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(s)));
  const given = (request.headers.get("Authorization") || "").replace(/^Bearer /, "");
  if (!env.ADMIN_KEY) throw new Bad("admin key not configured", 503);
  const [a, b] = await Promise.all([digest(given), digest(env.ADMIN_KEY)]);
  if (!crypto.subtle.timingSafeEqual(a, b)) throw new Bad("unauthorized", 401);
}

/* ---------------------------------------------------------------- participants */
async function start(db, { test, token }) {
  let participant, profile, type = test === true ? "test" : "real", seen = new Set();
  const t = now();
  if (token) {                          // another round: same person, same profile, only pairs not seen yet
    const s = await session(db, token);
    if (!s.completed_at) return resume(db, { token });
    ({ participant, profile } = s);
    type = s.vote_type;
    const rows = await db.prepare("SELECT p.pair_id FROM presentations p JOIN sessions s ON s.id=p.session_id WHERE s.participant=?").bind(participant).all();
    seen = new Set(rows.results.map(r => r.pair_id));
  } else {
    const recent = await db.prepare("SELECT COUNT(*) n FROM sessions WHERE created_at > ?").bind(t - 3600).first("n");
    if (recent >= 300) throw new Bad("too many sessions, try later", 429);
    participant = "p_" + hex(6);
    // the profile with fewer finished (or probably still running) sessions of this kind; random when equal
    const { results } = await db.prepare("SELECT profile, COUNT(*) n FROM sessions WHERE vote_type=? AND (completed_at IS NOT NULL OR created_at > ?) GROUP BY profile")
      .bind(type, t - 1800).all();
    const n = Object.fromEntries(results.map(r => [r.profile, r.n]));
    const diff = (n.independent || 0) - (n.companion || 0);
    profile = diff < 0 || (diff === 0 && rand(2)) ? "independent" : "companion";
  }
  const { results } = await db.prepare("SELECT p.pair_id, COUNT(*) n FROM judgments j JOIN presentations p ON p.id=j.presentation_id JOIN sessions s ON s.id=p.session_id WHERE s.profile=? AND s.vote_type='real' GROUP BY p.pair_id").bind(profile).all();
  const chosen = plan(PAIRS.filter(p => !seen.has(p.id)), new Map(results.map(r => [r.pair_id, r.n])));
  if (!chosen.length) return { empty: true };
  const newToken = hex(16);
  const insert = db.prepare("INSERT INTO presentations (session_id, position, set_name, pair_id, scenario_id, left_trajectory, right_trajectory) SELECT id,?,?,?,?,?,? FROM sessions WHERE token=?");
  await db.batch([
    db.prepare("INSERT INTO sessions (token, participant, profile, vote_type, target, created_at) VALUES (?,?,?,?,?,?)").bind(newToken, participant, profile, type, chosen.length, t),
    ...chosen.map((p, i) => { const [l, r] = rand(2) ? [p.a, p.b] : [p.b, p.a]; return insert.bind(i, p.set, p.id, p.scenario, l, r, newToken); }),
  ]);
  return resume(db, { token: newToken });
}

// Take turns between scenarios, always the least-voted pair of each. Random order, but similar situations are kept apart.
function plan(pairs, counts) {
  const groups = new Map();
  for (const p of shuffle([...pairs])) { if (!groups.has(p.scenario)) groups.set(p.scenario, []); groups.get(p.scenario).push(p); }
  for (const g of groups.values()) g.sort((x, y) => (counts.get(x.id) || 0) - (counts.get(y.id) || 0));
  const votes = g => g.reduce((s, p) => s + (counts.get(p.id) || 0), 0) / g.length;
  const queue = shuffle([...groups.values()]).sort((x, y) => votes(x) - votes(y)), chosen = [];
  while (chosen.length < ROUND && queue.some(g => g.length)) for (const g of queue) if (g.length && chosen.length < ROUND) chosen.push(g.shift());
  const family = p => p.scenario.split("_")[0], left = shuffle(chosen), order = [];
  while (left.length) {
    const size = f => left.filter(p => family(p) === f).length, last = order.length ? family(order.at(-1)) : null;
    const options = left.filter(p => family(p) !== last), pool = options.length ? options : left;
    const biggest = Math.max(...pool.map(p => size(family(p))));      // only forced when one family would be left over
    const pick = biggest * 2 > left.length ? pool.find(p => size(family(p)) === biggest) : pool[0];
    order.push(...left.splice(left.indexOf(pick), 1));
  }
  return order;
}

async function session(db, token) {
  const s = typeof token === "string" ? await db.prepare("SELECT * FROM sessions WHERE token=?").bind(token).first() : null;
  if (!s) throw new Bad("unknown session", 404);
  return s;
}

async function resume(db, { token }) {
  const s = await session(db, token);
  const { results } = await db.prepare("SELECT p.id, p.pair_id, p.left_trajectory l, p.right_trajectory r FROM presentations p LEFT JOIN judgments j ON j.presentation_id=p.id WHERE p.session_id=? AND j.id IS NULL ORDER BY p.position").bind(s.id).all();
  return { token, participant: s.participant, profile: s.profile, test: s.vote_type === "test", total: s.target, answered: s.target - results.length,
    items: results.map(x => ({ id: x.id, left: `/v/${x.l}.mp4`, right: `/v/${x.r}.mp4`, text: PAIR.get(x.pair_id)?.text || "" })) };
}

async function answer(db, { token, presentation_id, choice, response_ms, watched_fully }) {
  if (!CHOICES.includes(choice)) throw new Bad("invalid choice");
  const s = await session(db, token);
  const p = Number.isInteger(presentation_id) && await db.prepare("SELECT id FROM presentations WHERE id=? AND session_id=?").bind(presentation_id, s.id).first();
  if (!p) throw new Bad("unknown presentation", 404);
  const ms = Number.isFinite(response_ms) && response_ms >= 0 ? Math.min(Math.round(response_ms), 86400000) : null;
  const t = now();
  await db.batch([                      // repeated sends (bad connection) keep the first answer
    db.prepare("INSERT OR IGNORE INTO judgments (presentation_id, choice, response_ms, watched_fully, answered_at) VALUES (?,?,?,?,?)").bind(p.id, choice, ms, watched_fully === true ? 1 : 0, t),
    db.prepare("UPDATE sessions SET completed_at=? WHERE id=? AND completed_at IS NULL AND target <= (SELECT COUNT(*) FROM judgments j JOIN presentations p ON p.id=j.presentation_id WHERE p.session_id=sessions.id)").bind(t, s.id),
  ]);
  return { ok: true };
}

/* ---------------------------------------------------------------- researchers */
const VOTES = "FROM judgments j JOIN presentations p ON p.id=j.presentation_id JOIN sessions s ON s.id=p.session_id";

async function stats(db) {
  const q = sql => db.prepare(sql);
  const [profiles, scenarios, participants, choices, pairs] = (await db.batch([
    q(`SELECT s.vote_type, s.profile, COUNT(*) votes, SUM(j.choice IN ('left','right')) decisive, SUM(j.choice='equal') equal, SUM(j.choice='unsure') unsure, COUNT(DISTINCT s.participant) participants ${VOTES} GROUP BY 1,2`),
    q(`SELECT p.scenario_id scenario, s.profile, COUNT(*) votes ${VOTES} WHERE s.vote_type='real' GROUP BY 1,2`),
    q("SELECT s.participant, s.profile, s.vote_type, COUNT(DISTINCT s.id) rounds, MIN(s.created_at) started, SUM(s.completed_at IS NULL)=0 complete, (SELECT SUM(target) FROM sessions x WHERE x.participant=s.participant) target, (SELECT COUNT(*) FROM judgments j JOIN presentations p ON p.id=j.presentation_id JOIN sessions y ON y.id=p.session_id WHERE y.participant=s.participant) votes, (SELECT AVG(response_ms)/1000.0 FROM judgments j JOIN presentations p ON p.id=j.presentation_id JOIN sessions y ON y.id=p.session_id WHERE y.participant=s.participant) mean_seconds FROM sessions s GROUP BY s.participant ORDER BY started DESC"),
    q(`SELECT j.choice, COUNT(*) n ${VOTES} WHERE s.vote_type='real' GROUP BY 1`),
    q(`SELECT s.profile, p.pair_id, COUNT(*) n ${VOTES} WHERE s.vote_type='real' GROUP BY 1,2`),
  ])).map(r => r.results);
  return { pairs_available: PAIRS.length, scenarios_available: [...new Set(PAIRS.map(p => p.scenario))].sort(), round: ROUND,
    profiles, scenarios, participants, choices,
    pairs_covered: Object.fromEntries(["independent", "companion"].map(x => [x, pairs.filter(r => r.profile === x && PAIR.has(r.pair_id)).length])) };
}

async function setVoteType(db, { participant, vote_type }) {
  if (!["real", "test"].includes(vote_type) || typeof participant !== "string") throw new Bad("invalid request");
  const r = await db.prepare("UPDATE sessions SET vote_type=? WHERE participant=?").bind(vote_type, participant).run();
  if (!r.meta.changes) throw new Bad("unknown participant", 404);
  return { ok: true };
}

async function exportCsv(db) {
  const { results } = await db.prepare(`SELECT j.id+${ID_OFFSET} judgment_id, p.id+${ID_OFFSET} presentation_id, p.set_name, s.participant, s.profile, p.pair_id, p.left_trajectory, p.right_trajectory, j.choice, CASE j.choice WHEN 'left' THEN p.left_trajectory WHEN 'right' THEN p.right_trajectory END preferred_trajectory, j.response_ms, j.watched_fully, j.answered_at, 0 synthetic, s.vote_type, s.completed_at IS NOT NULL session_complete ${VOTES} ORDER BY j.id`).all();
  const csv = [COLUMNS.join(","), ...results.map(r => COLUMNS.map(c => r[c] ?? "").join(","))].join("\r\n") + "\r\n";
  return new Response(csv, { headers: { "Content-Type": "text/csv; charset=utf-8", "Content-Disposition": "attachment; filename=votes_web.csv", "Cache-Control": "no-store" } });
}
