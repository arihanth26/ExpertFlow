// Home: engine step player. Plays a recorded replay (timeline, requests, routes from the recorded hash run) together with
// per-policy assignment counts that site_data.py recomputed exactly from the same recorded routes. The browser only
// looks values up and draws them; it never invents or estimates a number.
import { markSVG, esc, reduceMotion } from './ids.js';

const $ = (id) => document.getElementById(id);
const root = $('ep');
const state = { scen: 'burst', rec: null, pol: null, t: 0, playing: false, speed: 0.25, layer: null, pa: 'hash', pb: 'waterfill', rid: 'R1' };
const cache = {};
const flowCache = {};
let lastFrame = null;
let lastKey = '';

// ------------------------------------------------------------------ data access
function steps() { return state.rec.arms.baseline.steps; }
function endTime() {
  const reqs = state.rec.arms.baseline.requests;
  return Math.max(...reqs.map((q) => q.token_times[q.token_times.length - 1])) + 0.02;
}
function stepAt(t) {
  const st = steps();
  let lo = 0, hi = st.length - 1, ans = -1;
  while (lo <= hi) {
    const m = (lo + hi) >> 1;
    if (st[m][0] <= t) { ans = m; lo = m + 1; } else hi = m - 1;
  }
  return ans;
}
function expand(rows, world) {
  if (rows === 0 || rows === undefined) return Array.from({ length: world }, () => new Array(world).fill(0));
  return rows.map((r) => (r === 0 ? new Array(world).fill(0) : r));
}
function stats(m) {
  const w = m.length;
  const load = new Array(w).fill(0), send = new Array(w).fill(0), recv = new Array(w).fill(0);
  for (let s = 0; s < w; s++) for (let d = 0; d < w; d++) {
    load[d] += m[s][d];
    if (s !== d) { send[s] += m[s][d]; recv[d] += m[s][d]; }
  }
  const total = load.reduce((a, b) => a + b, 0);
  const peak = Math.max(...load);
  return { load, send, recv, total, peak, remote: send.reduce((a, b) => a + b, 0), imb: total ? peak / (total / w) : null };
}
function flowAt(policy, L, s) {
  if (s < 0) return null;
  const f = state.pol.flows[L][policy][s];
  return expand(f, state.pol.world);
}
function series(policy, L) {
  const key = `${state.scen}|${policy}|${L}`;
  if (!flowCache[key]) {
    flowCache[key] = state.pol.flows[L][policy].map((f) => (f === 0 ? null : stats(expand(f, state.pol.world))));
  }
  return flowCache[key];
}
function polLabel(id) { return (state.pol.policies.find((p) => p.id === id) || { label: id }).label; }
function isRecorded(id) { return !!(state.pol.policies.find((p) => p.id === id) || {}).recorded; }
function owners(L) {
  const key = `own|${state.scen}|${L}`;
  if (!cache[key]) {
    const own = new Map();
    state.rec.arms.baseline.placement_slots[L].forEach((slots, g) => slots.forEach((e) => { if (e >= 0 && !own.has(e)) own.set(e, g); }));
    cache[key] = own;
  }
  return cache[key];
}

// ------------------------------------------------------------------ loading
async function load(scen) {
  const get = async (f) => {
    if (!cache[f]) {
      const r = await fetch('data/replay/' + f);
      if (!r.ok) throw new Error(f);
      cache[f] = await r.json();
    }
    return cache[f];
  };
  const [rec, pol] = await Promise.all([get(`${scen}.json`), get(`policies-${scen}.json`)]);
  state.scen = scen;
  state.rec = rec;
  state.pol = pol;
  if (!pol.layers.includes(String(state.layer))) state.layer = pol.layers[Math.min(1, pol.layers.length - 1)];
  if (!rec.requests.some((r) => r.rid === state.rid)) state.rid = rec.requests[0].rid;
  state.t = Math.min(state.t, endTime());
  setupStatic();
  draw(true);
}

function setupStatic() {
  const P = state.pol;
  $('ep-layer').innerHTML = P.layers.map((L) => `<option value="${L}">Layer ${L} of ${P.n_layers}</option>`).join('');
  $('ep-layer').value = state.layer;
  const opts = P.policies.map((p) => `<option value="${p.id}">${esc(p.label)}</option>`).join('');
  $('ep-pa').innerHTML = opts;
  $('ep-pb').innerHTML = opts;
  $('ep-pa').value = state.pa;
  $('ep-pb').value = state.pb;
  $('ep-time').max = endTime().toFixed(3);
  document.querySelectorAll('#ep-scen button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === state.scen)));
  const wf = P.checks.waterfill_vs_recorded_gpu_run;
  const wfTxt = wf && wf.assignments ? ` The same reference reproduces ${wf.equal.toLocaleString()} of ${wf.assignments.toLocaleString()} destinations recorded in the GPU water-fill run.` : '';
  $('ep-note').innerHTML = '<span class="badge badge-measured">recorded</span> Timeline, step times, requests, router choices and hash destinations come from the recorded hash run. ' +
    '<span class="badge badge-derived">recomputed</span> Other policies are exact assignment counts for the same recorded router choices, computed with the reference dispatch code ' +
    `(the hash recomputation matches all ${P.checks.hash_assignments.toLocaleString()} recorded destinations).${wfTxt} ` +
    '<b>They are counts, not measured speedups:</b> only hash and water-fill were timed, and water-fill took longer (see <a href="results.html">Results</a>).';
}

// ------------------------------------------------------------------ drawing
function reqState(q, t) {
  const n = q.token_times.filter((x) => x <= t).length;
  if (t < q.arrival) return { code: 'future', label: 'not arrived yet', n };
  if (t < q.admitted) return { code: 'queue', label: `waiting for GPU ${q.gpu}`, n };
  if (n === 0) return { code: 'prefill', label: `reading its prompt on GPU ${q.gpu}`, n };
  if (n >= q.token_times.length) return { code: 'done', label: 'done', n };
  return { code: 'decode', label: `writing token ${n + 1} of ${q.token_times.length} on GPU ${q.gpu}`, n };
}

function drawRequests(t) {
  const reqs = state.rec.arms.baseline.requests;
  const tim = Object.fromEntries(state.pol.requests.map((r) => [r.rid, r]));
  const prompts = Object.fromEntries(state.rec.requests.map((r) => [r.rid, r.prompt]));
  const box = $('ep-reqs');
  if (box.dataset.scen !== state.scen) {
    box.dataset.scen = state.scen;
    box.innerHTML = reqs.map((q) => `<button type="button" class="ep-req" data-rid="${q.rid}" aria-pressed="false">
      <span class="r1">${markSVG(q.rid, 12)} <b>${q.rid}</b> <span class="gpu">GPU ${q.gpu}</span></span>
      <span class="pr">${esc(prompts[q.rid] || '')}</span><span class="st"></span><span class="bar"><i></i></span></button>`).join('');
    box.querySelectorAll('.ep-req').forEach((b) => b.addEventListener('click', () => { state.rid = b.dataset.rid; draw(true); }));
  }
  let queued = 0, running = 0, done = 0;
  box.querySelectorAll('.ep-req').forEach((b) => {
    const q = reqs.find((x) => x.rid === b.dataset.rid);
    const s = reqState(q, t);
    const m = tim[q.rid];
    if (s.code === 'queue') queued++;
    if (s.code === 'prefill' || s.code === 'decode') running++;
    if (s.code === 'done') done++;
    let extra = '';
    if (s.code === 'queue') extra = ` (${(t - q.arrival).toFixed(2)} s so far)`;
    if (s.n > 0) extra = `. TTFT ${m.ttft_s.toFixed(2)} s${m.queue_s > 0.01 ? `, of which ${m.queue_s.toFixed(2)} s queued` : ''}`;
    if (s.code === 'done' && m.itl_mean_ms !== null) extra += `, mean ITL ${m.itl_mean_ms.toFixed(0)} ms`;
    b.querySelector('.st').textContent = s.label + extra;
    b.querySelector('.bar i').style.width = `${(s.n / q.token_times.length * 100).toFixed(1)}%`;
    b.classList.toggle('future', s.code === 'future');
    b.classList.toggle('queued', s.code === 'queue');
    b.setAttribute('aria-pressed', String(q.rid === state.rid));
    b.setAttribute('aria-label', `${q.rid}, on GPU ${q.gpu}: ${s.label}${extra}`);
  });
  const arrived = reqs.filter((q) => q.arrival <= t).length;
  $('ep-queue').textContent = `${arrived} of ${reqs.length} arrived. Queue: ${queued} waiting, ${running} running, ${done} done.`;
}

function rowsAt(s) { return s >= 0 ? state.rec.arms.baseline.routes[state.layer][s] : []; }

function drawBatch(s) {
  const box = $('ep-batch');
  if (s < 0) { box.innerHTML = '<p class="small muted">No engine step has started yet.</p>'; return; }
  const st = steps()[s];
  const rows = rowsAt(s);
  const byGpu = new Map();
  const src = Object.fromEntries(state.rec.arms.baseline.requests.map((q) => [q.rid, q.gpu]));
  rows.forEach((r) => {
    const g = src[r[0]];
    if (!byGpu.has(g)) byGpu.set(g, new Map());
    const m = byGpu.get(g);
    if (!m.has(r[0])) m.set(r[0], { prompt: 0, answer: 0, pos: r[2] });
    const e = m.get(r[0]);
    if (r[1] === 0) e.prompt++; else { e.answer++; e.pos = r[2]; }
  });
  const phase = st[2].includes(1) ? 'prefill (reading prompts)' : (st[2].includes(2) ? 'decode (writing answers)' : 'idle');
  const tok = rows.length;
  const k = state.pol.top_k;
  const lines = [...byGpu.entries()].sort((a, b) => a[0] - b[0]).map(([g, m]) => `<li><b>GPU ${g}</b>: ` + [...m.entries()].map(([rid, e]) =>
    `${markSVG(rid, 10)} ${rid} ${e.prompt ? `prompt, ${e.prompt} tokens` : `answer token ${e.pos + 1}`}`).join('; ') + '</li>').join('');
  box.innerHTML = `<p class="small"><b>Step ${s + 1} of ${steps().length}</b>, ${phase}. Started at ${st[0].toFixed(3)} s and took <b>${st[1].toFixed(0)} ms</b> for all ${state.pol.n_layers} layers <span class="badge badge-measured">recorded</span>.</p>
    <p class="small">The batch in layer ${state.layer}: ${tok} tokens x ${k} experts = <b>${tok * k}</b> token-expert assignments.</p>
    <ul class="ep-batch-list small">${lines || '<li class="muted">No tokens in this step.</li>'}</ul>`;
}

function drawRouter(s) {
  const box = $('ep-router');
  const rows = rowsAt(s).filter((r) => r[0] === state.rid);
  if (!rows.length) {
    box.innerHTML = `<p class="small muted">${esc(state.rid)} has no token in this step. Pick a running request, or step forward.</p>`;
    return;
  }
  const r = rows[rows.length - 1];
  const own = owners(state.layer);
  const what = r[1] === 0 ? `the last of its ${rows.length} prompt tokens` : `the token that writes answer token ${r[2] + 1}`;
  const chips = r[3].map((e, j) => {
    const g = r[4][j];
    const copy = own.get(e) !== g;
    return `<span class="ep-ex${copy ? ' copy' : ''}" title="Expert ${e}: hash sent it to GPU ${g}${copy ? `, a copy (original on GPU ${own.get(e)})` : ''}">${e}<small>GPU ${g}${copy ? ' copy' : ''}</small></span>`;
  }).join('');
  box.innerHTML = `<p class="small">${markSVG(state.rid, 11)} ${esc(state.rid)}, ${what}: experts chosen in layer ${state.layer}, and where hash dispatch sent each one <span class="badge badge-measured">recorded</span>:</p><div class="ep-experts">${chips}</div>`;
}

function flowSVG(m, st, color, label) {
  const w = m.length, W = 240, H = 20 + w * 22, xa = 40, xb = W - 40;
  const y = (g) => 18 + g * 22;
  let max = 1;
  for (let s = 0; s < w; s++) for (let d = 0; d < w; d++) if (s !== d) max = Math.max(max, m[s][d]);
  const anim = state.playing && !reduceMotion();
  const lines = [];
  for (let s = 0; s < w; s++) for (let d = 0; d < w; d++) {
    if (s === d || !m[s][d]) continue;
    const sw = (0.6 + 3.4 * m[s][d] / max).toFixed(2);
    lines.push(`<path d="M${xa} ${y(s)} C ${W / 2} ${y(s)}, ${W / 2} ${y(d)}, ${xb} ${y(d)}" stroke="${color}" stroke-width="${sw}" fill="none" stroke-opacity=".55"${anim ? ' class="flow"' : ''}/>`);
  }
  const nodes = [];
  for (let g = 0; g < w; g++) {
    nodes.push(`<circle cx="${xa}" cy="${y(g)}" r="${st.send[g] ? 5 : 3}" fill="#191919"/><text x="${xa - 9}" y="${y(g) + 4}" text-anchor="end" font-size="10">${g}</text>`);
    nodes.push(`<circle cx="${xb}" cy="${y(g)}" r="${st.recv[g] ? 5 : 3}" fill="${color}"/><text x="${xb + 9}" y="${y(g) + 4}" font-size="10">${g}</text>`);
  }
  return `<svg viewBox="0 0 ${W} ${H}" class="ep-flow" role="img" aria-label="${esc(label)}: ${st.remote} assignments cross from one GPU to another in this layer step">
    <text x="${xa}" y="9" text-anchor="middle" font-size="9" fill="#555">from GPU</text><text x="${xb}" y="9" text-anchor="middle" font-size="9" fill="#555">to GPU</text>
    ${lines.join('')}${nodes.join('')}</svg>`;
}

function drawArm(el, policy, s, scaleMax, color) {
  const m = flowAt(policy, state.layer, s);
  const label = polLabel(policy);
  const badge = isRecorded(policy) ? '<span class="badge badge-measured">recorded</span>' : '<span class="badge badge-derived">recomputed counts</span>';
  if (!m) { el.innerHTML = `<h4>${esc(label)} ${badge}</h4><p class="small muted">No step yet.</p>`; return; }
  const st = stats(m);
  if (!st.total) { el.innerHTML = `<h4>${esc(label)} ${badge}</h4><p class="small muted">No tokens in this layer step.</p>`; return; }
  const busiest = st.load.indexOf(st.peak);
  const bars = st.load.map((v, g) => `<div class="ep-bar${g === busiest ? ' busiest' : ''}"><span class="g">GPU ${g}</span>
      <span class="track"><i style="width:${(v / scaleMax * 100).toFixed(1)}%;background:${color}"></i></span>
      <span class="n">${v}</span><span class="io" title="assignments sent to other GPUs / received from other GPUs">out ${st.send[g]} / in ${st.recv[g]}</span></div>`).join('');
  el.innerHTML = `<h4>${esc(label)} ${badge}</h4>
    <div class="ep-bars" role="img" aria-label="${esc(label)}, layer ${state.layer}, step ${s + 1}: assignments per GPU ${st.load.join(', ')}. Busiest GPU ${busiest} with ${st.peak}.">${bars}</div>
    <p class="small ep-kpi"><span>Busiest GPU: <b>${st.peak}</b> (GPU ${busiest})</span><span>Imbalance: <b>${st.imb.toFixed(2)}</b></span><span>Crossing GPUs: <b>${st.remote}</b> of ${st.total}</span></p>
    ${flowSVG(m, st, color, label)}`;
}

function spark(values, cursor, color, maxV, W, H) {
  const n = values.length;
  const X = (i) => (n > 1 ? i / (n - 1) : 0) * (W - 8) + 4;
  const Y = (v) => H - 4 - (v / (maxV || 1)) * (H - 12);
  let d = '';
  values.forEach((v, i) => { if (v === null) return; d += `${d ? 'L' : 'M'}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`; });
  return { path: `<path d="${d}" fill="none" stroke="${color}" stroke-width="1.8"/>`, cx: X(Math.max(cursor, 0)) };
}

function drawSpark(s) {
  const L = state.layer;
  const A = series(state.pa, L), B = series(state.pb, L);
  const W = 520, H = 70;
  const blocks = [['Busiest GPU load per step', 'peak'], ['Assignments crossing GPUs per step', 'remote']].map(([title, key]) => {
    const a = A.map((x) => (x ? x[key] : null)), b = B.map((x) => (x ? x[key] : null));
    const mx = Math.max(1, ...a.filter((v) => v !== null), ...b.filter((v) => v !== null));
    const pa = spark(a, s, 'var(--base)', mx, W, H), pb = spark(b, s, 'var(--rep)', mx, W, H);
    return `<figure class="ep-sp"><figcaption class="small"><b>${title}</b>, layer ${L}, whole scenario (max ${mx})</figcaption>
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${title} for ${esc(polLabel(state.pa))} and ${esc(polLabel(state.pb))} over ${A.length} steps; current step ${s + 1}">
      <line x1="4" x2="${W - 4}" y1="${H - 4}" y2="${H - 4}" stroke="#c9c9c4"/>${pa.path}${pb.path}
      ${s >= 0 ? `<line x1="${pa.cx}" x2="${pa.cx}" y1="2" y2="${H - 2}" stroke="#191919" stroke-dasharray="3 3"/>` : ''}</svg></figure>`;
  }).join('');
  $('ep-spark').innerHTML = blocks + `<div class="legend-inline"><span><i style="background:var(--base)"></i>${esc(polLabel(state.pa))}</span><span><i style="background:var(--rep)"></i>${esc(polLabel(state.pb))}</span><span>dashed line: current step</span></div>`;
  const ta = state.pol.totals[state.pa], tb = state.pol.totals[state.pb];
  $('ep-totals').innerHTML = `<p><b>Whole scenario, 4 kept layers, ${ta.layer_steps} layer-steps</b> <span class="badge badge-derived">derived counts</span>: summed busiest-GPU load ${ta.peak_sum.toLocaleString()} for ${esc(polLabel(state.pa))} vs ${tb.peak_sum.toLocaleString()} for ${esc(polLabel(state.pb))}; assignments crossing GPUs ${ta.remote.toLocaleString()} vs ${tb.remote.toLocaleString()} (of ${ta.assignments.toLocaleString()}). Lower busiest load means better balance; it is not a time.</p>`;
}

function drawStream(t) {
  const q = state.rec.arms.baseline.requests.find((x) => x.rid === state.rid);
  const n = q.token_times.filter((x) => x <= t).length;
  const txt = q.pieces.slice(0, n).map((p) => esc(p)).join('');
  const s = reqState(q, t);
  $('ep-stream').innerHTML = `<p class="small">${markSVG(q.rid, 12)} <b>${q.rid}</b>: ${esc(s.label)}. ${n} of ${q.token_times.length} answer tokens returned <span class="badge badge-measured">recorded</span>.</p>
    <div class="answer" aria-live="off">${txt || '<span class="muted">No answer tokens yet.</span>'}${s.code === 'decode' || s.code === 'prefill' ? '<span class="cursor" aria-hidden="true"></span>' : ''}</div>`;
}

function draw(force = false) {
  if (!state.rec) return;
  const t = state.t;
  const s = stepAt(t);
  $('ep-time').value = t.toFixed(3);
  $('ep-time').setAttribute('aria-valuetext', `${t.toFixed(2)} seconds of recorded time, engine step ${s + 1}`);
  $('ep-play').setAttribute('aria-label', state.playing ? 'Pause' : 'Play');
  $('ep-play-icon').innerHTML = state.playing ? '<rect x="5" y="4" width="3.5" height="12" fill="currentColor"/><rect x="11.5" y="4" width="3.5" height="12" fill="currentColor"/>' : '<path d="M6 4l10 6-10 6z" fill="currentColor"/>';
  drawRequests(t);
  drawStream(t);
  const key = [state.scen, state.layer, state.pa, state.pb, state.rid, s, state.playing].join('|');
  if (!force && key === lastKey) return;
  lastKey = key;
  const status = $('ep-status');
  status.setAttribute('aria-live', state.playing ? 'off' : 'polite');
  status.textContent = `${t.toFixed(3)} s recorded time, engine step ${Math.max(s + 1, 0)} of ${steps().length}. ${state.speed === 1 ? 'Real time.' : `Slowed down ${Math.round(1 / state.speed)} times.`}`;
  drawBatch(s);
  drawRouter(s);
  let mx = 1;
  [state.pa, state.pb].forEach((p) => { const f = flowAt(p, state.layer, s); if (f) mx = Math.max(mx, stats(f).peak); });
  drawArm($('ep-a'), state.pa, s, mx, 'var(--base)');
  drawArm($('ep-b'), state.pb, s, mx, 'var(--rep)');
  drawSpark(s);
}

// ------------------------------------------------------------------ clock and controls
function tick(ts) {
  if (!state.playing) { lastFrame = null; return; }
  if (lastFrame !== null) {
    state.t += (ts - lastFrame) / 1000 * state.speed;
    if (state.t >= endTime()) { state.t = endTime(); state.playing = false; }
  }
  lastFrame = ts;
  draw();
  if (state.playing) requestAnimationFrame(tick); else draw(true);
}
function play() {
  if (state.t >= endTime() - 1e-3) state.t = 0;
  state.playing = true;
  lastFrame = null;
  requestAnimationFrame(tick);
  draw(true);
}
function pause() { state.playing = false; draw(true); }
function stepBy(dir) {
  pause();
  const st = steps();
  const s = stepAt(state.t);
  if (dir > 0) state.t = s + 1 < st.length ? st[s + 1][0] + 0.0005 : endTime();
  else state.t = s > 0 ? st[s - 1][0] + 0.0005 : 0;
  draw(true);
}

function bind() {
  $('ep-play').addEventListener('click', () => (state.playing ? pause() : play()));
  $('ep-fwd').addEventListener('click', () => stepBy(1));
  $('ep-back').addEventListener('click', () => stepBy(-1));
  $('ep-restart').addEventListener('click', () => { state.playing = false; state.t = 0; draw(true); });
  $('ep-time').addEventListener('input', (e) => { state.playing = false; state.t = parseFloat(e.target.value) || 0; draw(); });
  $('ep-speed').addEventListener('change', (e) => { state.speed = parseFloat(e.target.value); draw(true); });
  $('ep-layer').addEventListener('change', (e) => { state.layer = e.target.value; draw(true); });
  $('ep-pa').addEventListener('change', (e) => { state.pa = e.target.value; draw(true); });
  $('ep-pb').addEventListener('change', (e) => { state.pb = e.target.value; draw(true); });
  document.querySelectorAll('#ep-scen button').forEach((b) => b.addEventListener('click', async () => {
    pause();
    state.t = 0;
    try { await load(b.dataset.v); } catch (err) { $('ep-status').textContent = 'That recording could not be loaded.'; }
  }));
  root.addEventListener('keydown', (e) => {
    const tag = (e.target.tagName || '').toLowerCase();
    if (['input', 'select', 'textarea', 'button'].includes(tag)) return;
    if (e.key === ' ') { e.preventDefault(); state.playing ? pause() : play(); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); stepBy(1); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); stepBy(-1); }
  });
}

async function main() {
  if (!root) return;
  root.tabIndex = 0;
  try {
    await load(state.scen);
  } catch (e) {
    $('ep-status').textContent = 'The recorded data could not be loaded.';
    $('ep-note').textContent = 'The recorded data could not be loaded. The files are listed on the Reproduce page.';
    root.classList.add('ep-failed');
    return;
  }
  bind();
  // start a little into the recording so the first view already shows a running step
  const st = steps();
  state.t = st[Math.min(st.length - 1, 3)][0] + 0.0005;
  draw(true);
}
main();
