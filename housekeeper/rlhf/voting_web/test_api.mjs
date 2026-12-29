// End-to-end check of the API: node test_api.mjs <base url> <admin key> [--test-only]
// --test-only (for the published site) creates only sessions marked as test.
const [base, key, flag] = process.argv.slice(2), testOnly = flag === "--test-only", N = 15;
let failed = 0; const ok = (c, m) => { console.log((c ? "ok   " : "FAIL ") + m); if (!c) failed++; };
const post = async (p, b, h = {}) => { const r = await fetch(base + "/api/" + p, { method: "POST", headers: h, body: typeof b === "string" ? b : JSON.stringify(b) }); return [r.status, await r.json()]; };
const admin = (p, k = key) => fetch(base + "/api/admin/" + p, { headers: { Authorization: "Bearer " + k } });
const rows = async () => { const [h, ...r] = (await (await admin("export.csv")).text()).trim().split("\r\n"); return r.map(l => Object.fromEntries(l.split(",").map((v, i) => [h.split(",")[i], v]))); };
const COLS = "judgment_id,presentation_id,set_name,participant,profile,pair_id,left_trajectory,right_trajectory,choice,preferred_trajectory,response_ms,watched_fully,answered_at,synthetic,vote_type,session_complete";

const finish = async (s, n = s.items.length) => { for (const [i, it] of s.items.slice(0, n).entries()) { const [c, r] = await post("answer", { token: s.token, presentation_id: it.id, choice: ["left", "right", "equal", "unsure"][i % 4], response_ms: 15000.4, watched_fully: true }); if (c !== 200) ok(false, `answer ${i + 1} got ${c} ${JSON.stringify(r)}`); } };
const [, a] = await post("start", { test: true }), [, b] = await post("start", { test: true });
ok(a.test && a.items.length === N && a.total === N, "test session with 15 pairs");
ok(new Set(a.items.map(i => i.id)).size === N && a.items.every(i => i.left !== i.right && i.text), "distinct pairs with text");
ok([a, b].every(x => x.items.every((it, i) => !i || it.text !== x.items[i - 1].text)), "no two equal situations in a row");
ok(!/behaviour|contrast|dimension|scenario/.test(JSON.stringify(a)), "nothing revealing sent to participants");
if (!testOnly) ok(a.profile !== b.profile, "profiles are balanced");
ok((await post("answer", { token: b.token, presentation_id: a.items[0].id, choice: "left" }))[0] === 404, "cannot answer for somebody else");
ok((await post("answer", { token: a.token, presentation_id: a.items[0].id, choice: "x" }))[0] === 400, "invalid choice rejected");
ok((await post("start", "{bad"))[0] === 400 && (await post("resume", { token: "nope" }))[0] === 404, "bad input rejected");
await finish(a); await finish(b, 5);
await post("answer", { token: a.token, presentation_id: a.items[0].id, choice: "right", watched_fully: true });
const [, back] = await post("resume", { token: b.token });
ok(back.answered === 5 && back.items[0].id === b.items[5].id, "an interrupted session resumes at pair 6");
const [, a2] = await post("start", { token: a.token });
ok(a2.participant === a.participant && a2.profile === a.profile && a2.test, "another round keeps person, profile and type");
const pics = s => new Set(s.items.map(i => [i.left, i.right].sort().join()));
ok([...pics(a2)].every(p => !pics(a).has(p)), "another round has no repeated pairs");
if (!testOnly) { const [, r] = await post("start", {}); ok(!r.test, "normal link is real"); await finish(r, 3); }

for (const p of ["stats", "export.csv"]) ok((await admin(p, "wrong")).status === 401 && (await fetch(base + "/api/admin/" + p)).status === 401, p + " needs the key");
ok((await (await admin("export.csv")).text()).split("\r\n")[0] === COLS, "CSV columns match the contract");
const all = await rows(), mine = all.filter(r => r.participant === a.participant), other = all.filter(r => r.participant === b.participant);
ok(mine.length === N && mine[0].choice === "left", "15 votes stored, repeated send ignored");
ok(mine.every(r => r.vote_type === "test" && r.synthetic === "0" && r.watched_fully === "1" && r.session_complete === "1") && other.every(r => r.session_complete === "0") && other.length === 5, "type and completeness exported");
ok(all.every(r => r.preferred_trajectory === ({ left: r.left_trajectory, right: r.right_trajectory }[r.choice] ?? "")), "preferred trajectory is right");
const st = await (await admin("stats")).json(), pa = st.participants.find(p => p.participant === a.participant), pb = st.participants.find(p => p.participant === b.participant);
ok(pa.votes === N && pb.votes === 5 && !pb.complete && pb.target === N, "stats per participant");
for (const f of ["src/data.json", "data.json", "src/worker.js", "wrangler.jsonc", ".dev.vars", "../src/data.json"]) { const r = await fetch(base + "/" + f); ok(r.status === 404, f + " is not public"); }
const v = await fetch(base + a.items[0].left); ok(v.ok && v.headers.get("content-type") === "video/mp4", "clips are served");
ok(!(await (await admin("export.csv")).text()).includes(a.token), "session tokens never exported");
console.log(failed ? failed + " FAILED" : "all passed"); process.exit(failed ? 1 : 0);
