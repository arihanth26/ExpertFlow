// Inside ExpertFlow: synchronized replay of recorded demo runs. One clock (state.t, seconds of recorded time)
// drives every panel. Rendering is a pure function of state, so scrubbing backward never duplicates events.
import { reqColor, markSVG, esc, reduceMotion } from './ids.js';
import { setupTips } from './common.js';

const $ = (id) => document.getElementById(id);
const ARMS = { baseline: 'Hash dispatch (baseline)', replica: 'Water-fill dispatch (ExpertFlow)' };
const ARM_SHORT = { baseline: 'Hash', replica: 'Water-fill' };
const DEFAULTS = { view: 'split', rid: 'R1', layer: null, pin: null, follow: 'all', speed: 0.25, tour: -1, show128: false, illus: false };

const T_START = 0.001; // just after the first request is admitted (all demo runs admit within 0.2 ms)
const state = { scen: null, data: null, t: T_START, playing: false, ...DEFAULTS };
const cache = {};
let site = null;
let index = null;
let lastFrame = null;
let renderKey = '';

// ------------------------------------------------------------------ data helpers
function armList() {
  return state.view === 'split' ? ['baseline', 'replica'] : [state.view];
}
function primaryArm() { return state.view === 'replica' ? 'replica' : 'baseline'; }
function endTime() {
  const d = state.data;
  return Math.max(...['baseline', 'replica'].map((a) => d.arms[a].makespan_s)) + 0.05;
}
function stepAt(arm, t) {
  const st = state.data.arms[arm].steps;
  let lo = 0, hi = st.length - 1, ans = -1;
  while (lo <= hi) {
    const m = (lo + hi) >> 1;
    if (st[m][0] <= t) { ans = m; lo = m + 1; } else hi = m - 1;
  }
  if (ans === -1 && t >= 0 && st[0][0] - t < 0.005) ans = 0; // first step starts within a few ms of the clock origin
  if (ans >= 0) {
    const [t0, ms] = st[ans];
    if (ans === st.length - 1 && t > t0 + ms / 1000) return { s: ans, done: true };
  }
  return { s: ans, done: false };
}
function reqOf(arm, rid) { return state.data.arms[arm].requests.find((q) => q.rid === rid); }
function reqState(arm, rid, t) {
  const q = reqOf(arm, rid);
  const n = q.token_times.filter((x) => x <= t).length;
  if (t < q.arrival) return { code: 'future', label: 'not arrived', n };
  if (t < q.admitted) return { code: 'waiting', label: 'waiting for its GPU', n };
  if (n === 0) return { code: 'prefill', label: 'reading prompt', n };
  if (n >= q.token_times.length) return { code: 'done', label: 'done', n };
  return { code: 'decode', label: `writing ${n}/${q.token_times.length}`, n };
}
// which token of rid does the arm process at step s?  {kind:0 prompt|1 answer, pos}
function tokenAtStep(arm, rid, s) {
  const q = reqOf(arm, rid);
  if (s === q.prefill_step) return { kind: 0, pos: state.data.requests.find((r) => r.rid === rid).prompt_pieces.length - 1 };
  const k = s - q.prefill_step;
  if (k >= 1 && k < q.token_times.length) return { kind: 1, pos: k };
  return null;
}
function routeIndex(arm, L) {
  const key = `${state.scen}|${arm}|${L}`;
  if (cache[key]) return cache[key];
  const m = new Map();
  state.data.arms[arm].routes[L].forEach((rows, s) => rows.forEach((r) => m.set(`${r[0]}|${r[1]}|${r[2]}`, { s, r })));
  cache[key] = m;
  return m;
}
function owners(arm, L) {
  const key = `own|${state.scen}|${arm}|${L}`;
  if (cache[key]) return cache[key];
  const own = new Map();
  const holders = new Map();
  state.data.arms[arm].placement_slots[L].forEach((slots, g) => slots.forEach((e) => {
    if (e < 0) return;
    if (!own.has(e)) own.set(e, g);
    if (!holders.has(e)) holders.set(e, []);
    holders.get(e).push(g);
  }));
  cache[key] = { own, holders };
  return cache[key];
}
function focusToken() {
  if (state.pin) return { ...state.pin, pinned: true };
  const arm = primaryArm();
  const { s } = stepAt(arm, state.t);
  if (s < 0) return null;
  const tok = tokenAtStep(arm, state.rid, s);
  return tok ? { ...tok, pinned: false } : null;
}
function pieceText(rid, tok, arm = 'baseline') {
  if (!tok) return '';
  if (tok.kind === 0) return state.data.requests.find((r) => r.rid === rid).prompt_pieces[tok.pos];
  return reqOf(arm, rid).pieces[tok.pos - 1] ?? '';
}
const vis = (s) => s.replace(/\n/g, '\u21b5').replace(/ /g, '\u00b7');

// ------------------------------------------------------------------ URL state
function writeHash() {
  const p = new URLSearchParams();
  p.set('s', state.scen);
  p.set('t', state.t.toFixed(3));
  p.set('rid', state.rid);
  p.set('layer', state.layer);
  p.set('view', state.view);
  if (state.pin) p.set('tok', (state.pin.kind === 0 ? 'p' : 'a') + state.pin.pos);
  history.replaceState(null, '', '#' + p.toString());
}
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  const o = {};
  if (p.get('s')) o.scen = p.get('s');
  if (p.get('t')) o.t = parseFloat(p.get('t')) || 0;
  if (p.get('rid')) o.rid = p.get('rid');
  if (p.get('layer')) o.layer = p.get('layer');
  if (p.get('view')) o.view = p.get('view');
  const tok = p.get('tok');
  if (tok && /^[pa]\d+$/.test(tok)) o.pin = { kind: tok[0] === 'p' ? 0 : 1, pos: parseInt(tok.slice(1), 10) };
  return o;
}

// ------------------------------------------------------------------ loading
async function loadScenario(id, keep = {}) {
  const meta = index.scenarios.find((s) => s.id === id) || index.scenarios[0];
  if (!cache['file|' + meta.id]) {
    const res = await fetch('data/replay/' + meta.file);
    if (!res.ok) throw new Error('missing replay file');
    cache['file|' + meta.id] = await res.json();
  }
  state.scen = meta.id;
  state.data = cache['file|' + meta.id];
  const rids = state.data.requests.map((r) => r.rid);
  if (!rids.includes(state.rid)) state.rid = rids[0];
  const layers = state.data.layers_kept.map(String);
  if (!layers.includes(String(state.layer))) state.layer = layers[0];
  Object.assign(state, keep);
  state.t = Math.min(Math.max(0, state.t), endTime());
  setupStatic();
  renderKey = '';
  render(true);
}

function setupStatic() {
  const d = state.data;
  $('rp-run').textContent = `${d.run}, block ${d.block}, code ${String(d.code_hash).slice(0, 10)}`;
  $('rp-layers-note').textContent = `${d.layers_kept.join(', ')} of ${d.n_layers} MoE layers (subsampled for file size)`;
  const sel = $('rp-layer');
  sel.innerHTML = d.layers_kept.map((L) => `<option value="${L}">Layer ${L} of ${d.n_layers}</option>`).join('');
  sel.value = state.layer;
  const T = endTime();
  const range = $('rp-time');
  range.max = T.toFixed(3);
  // timeline ticks: arrivals and finishes
  const ticks = [];
  d.requests.forEach((r) => {
    const q = d.arms.baseline.requests.find((x) => x.rid === r.rid);
    ticks.push(`<span class="tick" style="left:${(q.arrival / T * 100).toFixed(2)}%" title="${r.rid} arrives">${markSVG(r.rid, 9)}</span>`);
  });
  ['baseline', 'replica'].forEach((a) => {
    const ms = d.arms[a].makespan_s;
    const right = ms / T > 0.7;
    ticks.push(`<span class="tick done-tick${right ? ' right' : ''}" style="${right ? `right:${(100 - ms / T * 100).toFixed(2)}%` : `left:${(ms / T * 100).toFixed(2)}%`}" title="${ARMS[a]} finishes at ${ms.toFixed(2)} s">${a === 'baseline' ? 'Hash done' : 'Water-fill done'}</span>`);
  });
  $('rp-ticks').innerHTML = ticks.join('');
  document.querySelectorAll('#rp-scen button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === state.scen)));
  buildTour();
}

// ------------------------------------------------------------------ rendering
function render(force = false) {
  if (!state.data) return;
  const T = endTime();
  const range = $('rp-time');
  range.value = state.t.toFixed(3);
  range.setAttribute('aria-valuetext', `${state.t.toFixed(2)} seconds of ${T.toFixed(2)}`);
  const stamp = $('rp-stamp');
  stamp.textContent = `${state.t.toFixed(3)} s`;
  const frac = T ? state.t / T : 0;
  const w = range.clientWidth || 1;
  const sw = stamp.offsetWidth || 60;
  const px = frac * (w - 18) + 9;
  stamp.style.left = `${Math.max(sw / 2, Math.min(w - sw / 2, px)).toFixed(1)}px`;
  $('rp-compress').textContent = state.speed === 1 ? 'Real recorded time' : `Slowed down: 1 s recorded = ${(1 / state.speed).toFixed(0)} s here`;
  document.querySelectorAll('#rp-view button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === state.view)));
  document.querySelectorAll('#rp-follow button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === state.follow)));
  $('rp-speed').value = String(state.speed);
  $('rp-layer').value = state.layer;
  const playBtn = $('rp-play');
  playBtn.setAttribute('aria-label', state.playing ? 'Pause' : 'Play');
  $('rp-play-icon').innerHTML = state.playing ? '<rect x="5" y="4" width="3.5" height="12" fill="currentColor"/><rect x="11.5" y="4" width="3.5" height="12" fill="currentColor"/>' : '<path d="M6 4l10 6-10 6z" fill="currentColor"/>';
  renderRequests();
  renderStrip();
  const steps = armList().map((a) => stepAt(a, state.t).s).join(',');
  const ftok = focusToken();
  const key = [state.scen, state.view, state.rid, state.layer, steps, JSON.stringify(ftok), state.follow, state.show128, state.illus, Math.floor(state.t * 20)].join('|');
  if (force || key !== renderKey) {
    renderKey = key;
    renderTokens(ftok);
    renderChoice(ftok);
    renderGpus(ftok);
    renderAnswers();
    renderDecision();
  }
}

function renderStrip() {
  const arms = armList();
  const parts = arms.map((a) => `${ARM_SHORT[a]}: ${reqState(a, state.rid, state.t).label}`);
  $('rp-strip').innerHTML = `${markSVG(state.rid, 14)} <b>${esc(state.rid)}</b> <span>${esc(parts.join(' · '))}</span> <span style="margin-left:auto;font-family:var(--mono);white-space:nowrap">${state.t.toFixed(2)} s</span>`;
}

function renderRequests() {
  const d = state.data;
  const box = $('rp-reqs');
  if (box.dataset.scen !== state.scen) {
    box.dataset.scen = state.scen;
    box.innerHTML = d.requests.map((r) => `
      <button type="button" class="req" data-rid="${r.rid}" aria-pressed="false">
        <span class="row1">${markSVG(r.rid)} ${r.rid}</span>
        <span class="prompt">${esc(r.prompt)}</span>
        <span class="state"></span>
        <span class="prog"><i class="base"></i><i class="rep"></i></span>
      </button>`).join('');
    box.querySelectorAll('.req').forEach((b) => b.addEventListener('click', () => { selectRequest(b.dataset.rid); }));
  }
  box.querySelectorAll('.req').forEach((b) => {
    const rid = b.dataset.rid;
    b.setAttribute('aria-pressed', String(rid === state.rid));
    const sb = reqState('baseline', rid, state.t);
    const sr = reqState('replica', rid, state.t);
    const arms = armList();
    const lab = arms.length === 2 ? `Hash: ${sb.label}. Water-fill: ${sr.label}.` : `${ARM_SHORT[arms[0]]}: ${arms[0] === 'baseline' ? sb.label : sr.label}.`;
    b.querySelector('.state').textContent = lab;
    b.classList.toggle('waiting', arms.every((a) => ['future'].includes(reqState(a, rid, state.t).code)));
    const nb = reqOf('baseline', rid).token_times.length;
    b.querySelector('.base').style.width = (sb.n / nb * 100) + '%';
    b.querySelector('.rep').style.width = (sr.n / nb * 100) + '%';
    b.querySelector('.base').style.display = arms.includes('baseline') ? '' : 'none';
    b.querySelector('.rep').style.display = arms.includes('replica') ? '' : 'none';
    b.setAttribute('aria-label', `${rid}: ${d.requests.find((r) => r.rid === rid).prompt}. ${lab}`);
  });
}

function renderTokens(ftok) {
  const d = state.data;
  const r = d.requests.find((x) => x.rid === state.rid);
  const arm = primaryArm();
  const q = reqOf(arm, state.rid);
  const n = q.token_times.filter((x) => x <= state.t).length;
  const div = reqOf('replica', state.rid).diverge_at;
  const prompt = r.prompt_pieces.map((p, i) => {
    const sel = ftok && ftok.kind === 0 && ftok.pos === i;
    return `<button type="button" class="tok prompt${sel ? ' sel' : ''}" data-k="0" data-p="${i}" aria-label="Prompt piece ${i + 1}: ${esc(p)}">${esc(vis(p))}</button>`;
  }).join('');
  const ans = q.pieces.map((p, i) => {
    const pos = i + 1; // route row (1, k) reads answer piece k-1 and writes piece k
    const sel = ftok && ftok.kind === 1 && ftok.pos === pos;
    const fut = i >= n;
    const dv = div !== null && div !== undefined && i >= div;
    return `<button type="button" class="tok${sel ? ' sel' : ''}${fut ? ' future' : ''}${dv ? ' div' : ''}" data-k="1" data-p="${pos}" aria-label="Answer piece ${i + 1}: ${esc(p)}${fut ? ', not written yet' : ''}${dv ? ', after outputs diverged' : ''}">${esc(vis(p))}</button>`;
  }).join('');
  $('rp-tokens').innerHTML = `
    <div class="small"><b>${markSVG(state.rid, 12)} ${esc(state.rid)}</b> split into tokenizer pieces <span class="badge badge-measured">measured</span>
      ${state.pin ? '<button type="button" class="btn btn-ghost" id="rp-live" style="padding:2px 10px;font-size:.8rem;margin-left:6px">Follow live token</button>' : '<span class="tiny muted"> following the live token; click a piece to pin it</span>'}</div>
    <div class="phase-key"><span>Grey: prompt, read all at once (prefill){{i}}</span><span>White: answer, written one piece per step (decode)</span><span style="color:#b42d2e">Dashed red: after the two policies' answers diverged</span></div>
    <div class="tok-wrap" role="group" aria-label="Prompt pieces">${prompt}</div>
    <div class="tok-wrap" role="group" aria-label="Answer pieces (${esc(ARM_SHORT[arm])} arm)">${ans}</div>`.replace('{{i}}', '');
  $('rp-tokens').querySelectorAll('.tok').forEach((b) => b.addEventListener('click', () => {
    const pos = parseInt(b.dataset.p, 10);
    const kind = parseInt(b.dataset.k, 10);
    state.pin = { kind, pos };
    stopPlay();
    jumpToToken();
    render(true);
    writeHash();
  }));
  const live = $('rp-live');
  if (live) live.addEventListener('click', () => { state.pin = null; render(true); writeHash(); });
}

function jumpToToken() {
  // move the clock to the step that processes the pinned token in the primary arm
  const tok = state.pin;
  if (!tok) return;
  const hit = routeIndex(primaryArm(), state.layer).get(`${state.rid}|${tok.kind}|${tok.pos}`);
  if (hit) state.t = state.data.arms[primaryArm()].steps[hit.s][0] + 0.0005;
}

function renderChoice(ftok) {
  const box = $('rp-choice');
  if (!ftok) {
    box.innerHTML = `<p class="small muted">${esc(state.rid)} is not being processed at this moment. Press play, scrub, or click one of its pieces.</p>`;
    return;
  }
  const L = state.layer;
  const key = `${state.rid}|${ftok.kind}|${ftok.pos}`;
  const hits = {};
  ['baseline', 'replica'].forEach((a) => { hits[a] = routeIndex(a, L).get(key); });
  const main = hits[primaryArm()] || hits.baseline || hits.replica;
  if (!main) {
    box.innerHTML = '<p class="small muted">This piece was written last, so no step read it back: generation stopped at 40 pieces. Pick an earlier piece.</p>';
    return;
  }
  const experts = main.r[3];
  const word = ftok.kind === 0 ? `prompt piece ${ftok.pos + 1} "${vis(pieceText(state.rid, ftok))}"` : `answer piece ${ftok.pos} "${vis(pieceText(state.rid, ftok, primaryArm()))}" (read back to write the next piece)`;
  // shared experts: other tokens in the same step choosing the same expert
  const stepRows = state.data.arms[primaryArm()].routes[L][main.s];
  const cnt = new Map();
  stepRows.forEach((r) => r[3].forEach((e) => cnt.set(e, (cnt.get(e) || 0) + 1)));
  const strip = experts.map((e) => `<div class="ex${cnt.get(e) > 1 ? ' shared' : ''}" title="Expert ${e}${cnt.get(e) > 1 ? `, also chosen by ${cnt.get(e) - 1} other token(s) in this step` : ''}">${e}<small>${cnt.get(e) > 1 ? 'shared x' + cnt.get(e) : 'expert'}</small></div>`).join('');
  let all = '';
  if (state.show128) {
    const on = new Set(experts);
    all = `<div class="all128" role="img" aria-label="All 128 experts in layer ${L}; the 8 chosen ones are dark">${Array.from({ length: 128 }, (_, e) => `<span class="${on.has(e) ? 'on' : ''}" title="Expert ${e}">${on.has(e) ? e : ''}</span>`).join('')}</div>`;
  }
  const arms = armList();
  const head = `<tr><th scope="col">Expert</th>${arms.map((a) => `<th scope="col">${ARM_SHORT[a]} sent it to</th>`).join('')}</tr>`;
  const rows = experts.map((e, i) => {
    const cells = arms.map((a) => {
      const h = hits[a];
      if (!h) return '<td class="muted">not recorded</td>';
      const j = h.r[3].indexOf(e);
      if (j < 0) return '<td><span class="flag">chose other experts</span></td>';
      const g = h.r[4][j];
      const { own } = owners(a, L);
      const copy = own.get(e) !== g;
      return `<td>GPU ${g} <span class="${copy ? 'copy' : 'orig'}">${copy ? `copy <span class="tiny">(original: GPU ${own.get(e)})</span>` : 'original'}</span></td>`;
    }).join('');
    return `<tr><td><b>${e}</b></td>${cells}</tr>`;
  }).join('');
  let same = '';
  if (hits.baseline && hits.replica) {
    const a = [...hits.baseline.r[3]].sort((x, y) => x - y).join(',');
    const b = [...hits.replica.r[3]].sort((x, y) => x - y).join(',');
    same = a === b ? '<p class="tiny muted">Both policies chose the same 8 experts for this token. Only where the work ran differs.</p>'
      : '<p class="tiny"><span class="flag">Different experts chosen</span> Tiny bf16 rounding differences from a different batching order changed a near-tie in the router at this layer (layer 0 always matches). See the agreement panel.</p>';
  }
  box.innerHTML = `
    <p class="small" style="margin:6px 0 2px">Layer ${L}, ${esc(word)}: the router picked these 8 of 128 experts <span class="badge badge-measured">measured</span></p>
    <div class="experts">${strip}</div>
    <button type="button" class="btn btn-ghost" id="rp-128" aria-pressed="${state.show128}" style="padding:3px 10px;font-size:.8rem">${state.show128 ? 'Hide all 128' : 'Show all 128'}</button>
    ${all}
    <p class="tiny muted" style="margin:6px 0">An expert is a small part of the model, not a topic specialist. Orange cells: another token in the same step picked the same expert. Router weights were not recorded.</p>
    <div class="table-wrap"><table class="route-table"><caption class="tiny">Where each chosen expert's work ran</caption><thead>${head}</thead><tbody>${rows}</tbody></table></div>
    ${same}`;
  $('rp-128').addEventListener('click', () => { state.show128 = !state.show128; render(true); });
}

function gpuUnits(arm, s, L) {
  const rows = s >= 0 ? state.data.arms[arm].routes[L][s] : [];
  const { own } = owners(arm, L);
  const per = Array.from({ length: state.data.world }, () => []);
  rows.forEach((r) => r[3].forEach((e, j) => {
    const g = r[4][j];
    per[g].push({ rid: r[0], kind: r[1], pos: r[2], e, copy: own.get(e) !== g });
  }));
  return per;
}

function renderGpus(ftok) {
  const L = state.layer;
  const out = [];
  armList().forEach((a) => {
    const { s, done } = stepAt(a, state.t);
    const A = state.data.arms[a];
    if (s < 0 || done) {
      out.push(`<div class="gpu-arm"><h4>${ARMS[a]}</h4><p class="small muted">${done ? `Finished all requests at ${A.makespan_s.toFixed(2)} s.` : 'Nothing has started yet.'}</p></div>`);
      return;
    }
    const st = A.steps[s];
    const per = gpuUnits(a, s, L);
    const counts = per.map((u) => u.length);
    const measured = A.work[L][s];
    const ok = counts.every((c, i) => c === measured[i]);
    const total = counts.reduce((x, y) => x + y, 0);
    const busiest = total ? counts.indexOf(Math.max(...counts)) : -1;
    const allL = A.work_all[s];
    const phases = st[2].map((p) => ['idle', 'prefill', 'decode'][p]);
    const ph = phases.includes('prefill') ? 'reading prompts' : (phases.includes('decode') ? 'writing answers' : 'idle');
    const { holders } = owners(a, L);
    const destKey = ftok ? `${state.rid}|${ftok.kind}|${ftok.pos}` : null;
    const rows = per.map((us, g) => {
      const copies = A.placement_slots[L][g].filter((e) => holders.get(e)[0] !== g);
      const many = us.length > 60;
      const units = many ? `<span class="small">${us.length} pieces of work</span>` : us.map((u) => {
        const dim = state.follow === 'one' && u.rid !== state.rid;
        const dest = destKey && `${u.rid}|${u.kind}|${u.pos}` === destKey;
        return `<i class="${u.copy ? 'copy' : ''}${dest ? ' dest' : ''}" style="background:${reqColor(u.rid)};${dim ? 'opacity:.15' : ''}" title="${u.rid} to expert ${u.e}${u.copy ? ' (copy)' : ''}"></i>`;
      }).join('');
      const isDest = destKey && us.some((u) => `${u.rid}|${u.kind}|${u.pos}` === destKey);
      return `<div class="gpu-row${g === busiest ? ' busiest' : ''}${isDest ? ' target' : ''}" title="GPU ${g} holds 16 original experts plus copies of ${copies.join(', ')}">
        <span class="gname">GPU ${g}</span><span class="units">${units}</span><span class="cnt">${counts[g]}</span></div>`;
    }).join('');
    out.push(`<div class="gpu-arm">
      <h4>${ARMS[a]} <span class="badge badge-measured">measured</span></h4>
      <p class="stepinfo">Step ${s + 1} of ${A.steps.length} (${ph}) started at ${st[0].toFixed(3)} s and took <b>${st[1].toFixed(0)} ms</b> for all ${state.data.n_layers} layers. Layer ${L} work: ${total} pieces${ok ? '' : ' (route rows do not match the recorded count)'}; all layers this step: ${allL.reduce((x, y) => x + y, 0)}.${busiest >= 0 ? ` Busiest: GPU ${busiest} <span class="badge badge-derived">derived</span>` : ''}</p>
      ${rows}</div>`);
  });
  $('rp-gpus').innerHTML = out.join('');
  $('rp-legend').innerHTML = state.data.requests.slice(0, 16).map((r) => `<span>${markSVG(r.rid, 11)}${r.rid}</span>`).join('') +
    '<span><i class="copy"></i> ran on a copy</span><span><i style="outline:2px solid #191919"></i> selected token</span><span style="color:#b42d2e;font-weight:700">last</span><span>= most work (finishes last)</span>';
}

function renderAnswers() {
  const rid = state.rid;
  $('rp-ans-rid').innerHTML = `${markSVG(rid, 12)} ${esc(rid)}`;
  const parts = armList().map((a) => {
    const q = reqOf(a, rid);
    const n = q.token_times.filter((x) => x <= state.t).length;
    const div = reqOf('replica', rid).diverge_at;
    const txt = q.pieces.slice(0, n).map((p, i) => (div !== null && div !== undefined && i >= div && state.view === 'split') ? `<span class="d">${esc(p)}</span>` : esc(p)).join('');
    const st = reqState(a, rid, state.t);
    return `<div style="margin-bottom:8px"><div class="small"><b>${ARMS[a]}</b> <span class="muted">${esc(st.label)}${st.code === 'done' ? `, finished at ${q.token_times.at(-1).toFixed(2)} s` : ''}</span></div><div class="answer">${txt || '<span class="muted">No answer text yet.</span>'}</div></div>`;
  });
  $('rp-answers').innerHTML = parts.join('') + '<p class="tiny muted">The model combines the 8 experts\' outputs with the router\'s weights in every layer, then picks the next piece. Answers stop at 40 pieces in this demo.</p>';
  const m = state.data.matched || {};
  const div = m.diverged_requests || [];
  const lay = m.route_rows_same_by_layer || {};
  const layTxt = Object.entries(lay).map(([L, [s, n]]) => `layer ${L}: ${(s / n * 100).toFixed(0)}%`).join(', ');
  const q = site && Object.values(site.runs).find((r) => r.model_key === 'qwen');
  const ck = q && q.correctness.status === 'ok' ? q.correctness.checks.find((c) => c.name === 'waterfill_vs_ep_primary') : null;
  $('rp-agree').innerHTML = `
    <p>Arrivals are identical in both recordings${m.arrivals_identical ? '' : ' (not identical: comparison flagged)'}, so each request saw the same prompt at the same time.</p>
    <p><b>${div.length ? div.length + ' of ' + state.data.requests.length + ' answers diverged' : 'All answers matched'}</b>${div.length ? ` (${div.join(', ')}): after one piece differs, the rest of that answer follows a different path. Divergent pieces are marked in red.` : '.'}</p>
    <p>Same 8 experts chosen for the same input token, before any divergence: ${layTxt}. Layer 0 always matches; deeper layers differ for some tokens because bf16 rounding depends on how work is batched.</p>
    ${ck ? `<p>Controlled check on fixed inputs: water-fill vs primary changed the top token in ${ck.flips} of ${ck.n} positions (bound ${ck.flip_bound}, from measured batching noise): <b>${ck.ok ? 'within the noise floor' : 'over the bound'}</b>. <a href="results.html#q5">Correctness results</a></p>` : ''}`;
}

function payback(sPerStep, M, n) { return n * sPerStep - M; }

function renderDecision() {
  const q = site && Object.values(site.runs).find((r) => r.model_key === 'qwen');
  const box = $('rp-decision');
  if (!q || q.calibration.status !== 'ok') { box.innerHTML = '<p class="small muted">Calibration data pending.</p>'; return; }
  const c = q.calibration;
  const A = state.data.arms.baseline;
  const nSteps = A.steps.length;
  const W = 520, H = 120, pad = 30;
  const xs = Array.from({ length: 41 }, (_, i) => i / 40 * nSteps);
  const ys = xs.map((n) => payback(c.per_step_saving_ms, c.move_ms, n));
  const ymin = -c.move_ms * 1.1, ymax = c.move_ms * 0.25;
  const X = (n) => pad + n / nSteps * (W - pad - 10);
  const Y = (v) => 10 + (ymax - v) / (ymax - ymin) * (H - 30);
  const path = xs.map((n, i) => `${i ? 'L' : 'M'}${X(n).toFixed(1)} ${Y(ys[i]).toFixed(1)}`).join(' ');
  const illus = state.illus ? `<div class="illus-box"><span class="badge badge-illustrative">illustrative</span>
      <svg viewBox="0 0 520 90" width="100%" role="img" aria-label="Illustration: copying an expert's weights from GPU 2 to GPU 5 is a large transfer, unlike a token">
        <rect x="20" y="25" width="90" height="40" rx="8" fill="#fff" stroke="#c9c9c4"/><text x="65" y="50" text-anchor="middle" font-size="13" font-weight="700">GPU 2</text>
        <rect x="410" y="25" width="90" height="40" rx="8" fill="#fff" stroke="#c9c9c4"/><text x="455" y="50" text-anchor="middle" font-size="13" font-weight="700">GPU 5</text>
        <path d="M115 45 H 400" stroke="#f47230" stroke-width="10" stroke-dasharray="14 8"${reduceMotion() ? '' : '><animate attributeName="stroke-dashoffset" from="44" to="0" dur="1s" repeatCount="indefinite"/></path'}/>
        <text x="258" y="20" text-anchor="middle" font-size="12">expert weights: ${(c.cost.expert_bytes / 1048576).toFixed(0)} MB per copy, measured stall ${c.move_ms.toFixed(0)} ms</text>
        <path d="M115 80 H 400" stroke="#257de0" stroke-width="1.5"/><text x="258" y="76" text-anchor="middle" font-size="11">a token's data for comparison: a thin path</text>
      </svg><p class="tiny">This demo recorded no weight moves. The animation only shows the idea; the numbers are calibration measurements.</p></div>` : '';
  box.innerHTML = `
    <div class="decision">
      <div><span class="small muted">Measured cost of one move</span><b>${c.move_ms.toFixed(0)} ms</b><span class="tiny muted">stall to stage, checksum and switch copies</span></div>
      <div><span class="small muted">Predicted saving per step</span><b>${c.per_step_saving_ms.toFixed(4)} ms</b><span class="tiny muted">from the fitted layer-time model</span></div>
      <div><span class="small muted">Decision for this ${esc(state.scen)} traffic</span><b>Stay</b><span class="tiny muted">pays back after ${c.H.toLocaleString()} steps; this run has ${nSteps}, and busy experts change within about 128</span></div>
    </div>
    <svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:600px;display:block" role="img" aria-label="Payback curve over the ${nSteps} steps of this run: starts at minus ${c.move_ms.toFixed(0)} ms and stays below zero.">
      <line x1="${pad}" x2="${W - 10}" y1="${Y(0)}" y2="${Y(0)}" stroke="#6b6b6b" stroke-dasharray="6 4"/><text x="${W - 12}" y="${Y(0) - 4}" text-anchor="end" font-size="11" fill="#555">break-even (0 ms)</text>
      <path d="${path}" fill="none" stroke="#257de0" stroke-width="2.5"/>
      <text x="${pad}" y="${H - 4}" font-size="11" fill="#555">0 steps</text><text x="${W - 12}" y="${H - 4}" text-anchor="end" font-size="11" fill="#555">${nSteps} steps (end of this run)</text>
      <text x="${pad + 4}" y="${Y(ys[0]) - 6}" font-size="11" fill="#191919">${ys[0].toFixed(0)} ms</text>
      <text x="${W - 12}" y="${Y(ys.at(-1)) - 6}" text-anchor="end" font-size="11" fill="#191919">${ys.at(-1).toFixed(0)} ms</text>
    </svg>
    <p class="small">If a move had happened at the start of this run, the cumulative payback would still be below zero at the end: the curve never reaches break-even, so the controller keeps the map unchanged. In development, active controllers ran within 2% of static placement. <a href="design.html#breakeven">How the break-even is computed</a></p>
    <button type="button" class="btn btn-ghost" id="rp-illus" aria-pressed="${state.illus}" style="padding:4px 12px;font-size:.85rem">${state.illus ? 'Hide' : 'Show'} what a weight move would look like (illustrative)</button>
    ${illus}`;
  $('rp-illus').addEventListener('click', () => { state.illus = !state.illus; render(true); });
}

// ------------------------------------------------------------------ guided tour
let TOUR = [];
function buildTour() {
  const hero = site && site.hero && site.hero.status === 'ok' ? site.hero : null;
  const ratios = (index.scenarios || []).map((s) => `${s.id}: ${s.makespan_baseline_s.toFixed(2)} s vs ${s.makespan_replica_s.toFixed(2)} s`).join('; ');
  const skyPos = () => {
    const pp = cache['file|single'] ? cache['file|single'].requests[0].prompt_pieces : [];
    const i = pp.findIndex((p) => p.trim() === 'sky');
    return i >= 0 ? i : 7;
  };
  TOUR = [
    { title: 'Start with R1', scen: 'single', apply: () => ({ view: 'baseline', rid: 'R1', layer: '0', pin: { kind: 0, pos: skyPos() }, t: 0.001 }),
      text: 'R1 asks "Explain why the sky looks blue." The tokenizer splits it into the pieces shown in the middle panel. First the model reads the whole prompt in one pass (prefill). Then it writes the answer one piece per step (decode). Click any piece and pick a layer to follow it.' },
    { title: 'The router picks experts', scen: 'single', apply: () => ({ view: 'baseline', rid: 'R1', layer: '16', pin: { kind: 1, pos: 3 } }), after: () => { state.show128 = true; },
      text: 'In every layer a router picks 8 of Qwen3\'s 128 experts for each token. An expert is just a small part of the model; it has no fixed subject such as math or translation. "Show all 128" puts the 8 choices in context.' },
    { title: 'More requests arrive', scen: 'burst', apply: () => ({ view: 'baseline', rid: 'R1', layer: '16', pin: null, t: 0.8 }),
      text: 'R2, R3 and R4 arrive at 0.25, 0.5 and 0.75 seconds while R1 is still writing (see the marks on the timeline). Their tokens share each step. Orange expert cells mean several tokens in the step picked the same expert. Queue depth was not recorded, so the GPU panel shows assigned work.' },
    { title: 'Fixed baseline: who finishes last', scen: 'burst', apply: () => (hero ? { view: 'baseline', rid: 'R1', layer: String(hero.layer), pin: { kind: 1, pos: hero.token }, t: hero.baseline.t + 0.0005 } : { view: 'baseline' }),
      text: 'With hash dispatch, the GPU with the most work (marked "last") sets the pace: every other GPU waits for it before the layer can finish. Request colors stay visible as each token\'s work splits across GPUs.' },
    { title: 'Replay with copies', scen: 'burst', apply: () => (hero ? { view: 'split', rid: 'R1', layer: String(hero.layer), pin: { kind: 1, pos: hero.token }, t: hero.baseline.t + 0.0005 } : { view: 'split' }),
      text: 'The same arrivals, replayed with ExpertFlow\'s GPU water-fill dispatch. The table shows each chosen expert\'s original GPU and, when used, the identical copy on another GPU. The logical choice of experts is unchanged; only where the work runs moves. Copies show a ring.' },
    { title: 'The slower decision', scen: 'stream', apply: () => ({ view: 'split', rid: 'R1', layer: '16', pin: null, t: 2.0 }), after: () => { state.illus = true; $('rp-decision-wrap').scrollIntoView({ behavior: reduceMotion() ? 'auto' : 'smooth', block: 'center' }); },
      text: 'Separately, a slow controller asks whether moving a copy would pay. One measured move stalls the GPUs for about 2 seconds, and the predicted saving is under a thousandth of a millisecond per step. Even the sustained stream ends long before break-even, so the move is rejected. No move happened in this recording; the weight-copy picture is illustrative.' },
    { title: 'Answers return', scen: 'burst', apply: () => ({ view: 'split', rid: 'R2', layer: '0', pin: null, t: endTime() - 0.01 }),
      text: 'Each layer combines its 8 experts\' outputs, and the last layer picks the next piece, which appears in the request\'s answer. R2\'s answers diverge after a few pieces: a near-tie flipped under different batching. The agreement panel shows how often this happens.' },
    { title: 'Verdict', scen: 'burst', apply: () => ({ view: 'split', rid: 'R1', layer: '0', pin: null, t: endTime() - 0.01 }),
      text: `In every recorded scenario the simpler hash dispatch finished first (${ratios}). On these GPU slices the per-token decision costs more than the imbalance it removes. <a href="results.html">See this run's evidence</a>.` },
  ];
  $('rp-tour-list').innerHTML = TOUR.map((s, i) => `<li><button type="button" data-i="${i}"${state.tour === i ? ' aria-current="step"' : ''}>${i + 1}. ${esc(s.title)}</button></li>`).join('');
  $('rp-tour-list').querySelectorAll('button').forEach((b) => b.addEventListener('click', () => goTour(parseInt(b.dataset.i, 10))));
  renderTourText();
}
function renderTourText() {
  const i = state.tour;
  if (i < 0) {
    $('rp-tour-text').innerHTML = '<h3>Guided tour</h3><p>Eight short stops walk through one request, a burst, the copies, the slower placement decision and the answers. Or explore freely with the controls above.</p><button type="button" class="btn btn-primary" id="rp-tour-start">Start the tour</button>';
    $('rp-tour-start').addEventListener('click', () => goTour(0));
    return;
  }
  const s = TOUR[i];
  $('rp-tour-text').innerHTML = `<h3>${i + 1}. ${esc(s.title)}</h3><p>${s.text}</p>
    <div class="btn-row" style="margin-top:8px">${i > 0 ? '<button type="button" class="btn btn-ghost" id="rp-tprev">Previous</button>' : ''}${i < TOUR.length - 1 ? '<button type="button" class="btn btn-primary" id="rp-tnext">Next</button>' : ''}</div>`;
  if ($('rp-tprev')) $('rp-tprev').addEventListener('click', () => goTour(i - 1));
  if ($('rp-tnext')) $('rp-tnext').addEventListener('click', () => goTour(i + 1));
}
async function goTour(i) {
  stopPlay();
  const s = TOUR[i];
  state.tour = i;
  state.show128 = false;
  state.illus = false;
  if (state.scen !== s.scen) await loadScenario(s.scen);
  const o = s.apply();
  Object.assign(state, o);
  if (o.pin && o.t === undefined) jumpToToken();
  if (s.after) s.after();
  $('rp-tour-list').querySelectorAll('button').forEach((b) => { if (parseInt(b.dataset.i, 10) === i) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current'); });
  renderTourText();
  render(true);
  writeHash();
}

// ------------------------------------------------------------------ clock and controls
function tick(ts) {
  if (!state.playing) { lastFrame = null; return; }
  if (lastFrame !== null) {
    state.t += (ts - lastFrame) / 1000 * state.speed;
    if (state.t >= endTime()) { state.t = endTime(); stopPlay(); }
  }
  lastFrame = ts;
  render();
  if (state.playing) requestAnimationFrame(tick);
  else writeHash();
}
function startPlay() {
  if (state.t >= endTime() - 1e-3) state.t = T_START;
  state.playing = true;
  lastFrame = null;
  requestAnimationFrame(tick);
  render();
}
function stopPlay() { state.playing = false; render(); }
function stepBy(dir) {
  stopPlay();
  const A = state.data.arms[primaryArm()].steps;
  const { s } = stepAt(primaryArm(), state.t);
  if (dir > 0) {
    const n = Math.min(A.length - 1, s + 1);
    state.t = s + 1 >= A.length ? endTime() : A[n][0] + 0.0005;
  } else {
    const cur = s >= 0 ? A[s][0] + 0.0005 : 0;
    state.t = state.t > cur + 0.0006 ? cur : (s > 0 ? A[s - 1][0] + 0.0005 : 0);
  }
  render(true);
  writeHash();
}
function restart() {
  state.playing = false;
  Object.assign(state, { ...DEFAULTS, pin: null, layer: state.data.layers_kept.map(String)[0], t: T_START });
  renderKey = '';
  buildTour();
  render(true);
  writeHash();
}
function selectRequest(rid) {
  state.rid = rid;
  state.pin = null;
  render(true);
  writeHash();
}

function bind() {
  $('rp-play').addEventListener('click', () => (state.playing ? stopPlay() : startPlay()));
  $('rp-restart').addEventListener('click', restart);
  $('rp-back').addEventListener('click', () => stepBy(-1));
  $('rp-fwd').addEventListener('click', () => stepBy(1));
  $('rp-time').addEventListener('input', (e) => { const v = parseFloat(e.target.value); state.playing = false; state.t = v; render(); });
  $('rp-time').addEventListener('change', writeHash);
  $('rp-speed').addEventListener('change', (e) => { state.speed = parseFloat(e.target.value); render(); });
  $('rp-layer').addEventListener('change', (e) => { state.layer = e.target.value; render(true); writeHash(); });
  document.querySelectorAll('#rp-view button').forEach((b) => b.addEventListener('click', () => { state.view = b.dataset.v; render(true); writeHash(); }));
  document.querySelectorAll('#rp-follow button').forEach((b) => b.addEventListener('click', () => { state.follow = b.dataset.v; render(true); }));
  document.querySelectorAll('#rp-scen button').forEach((b) => b.addEventListener('click', async () => {
    stopPlay();
    await loadScenario(b.dataset.v, { t: T_START, pin: null });
    writeHash();
  }));
  $('replay').addEventListener('keydown', (e) => {
    const tag = (e.target.tagName || '').toLowerCase();
    if (['input', 'select', 'textarea'].includes(tag)) return;
    if (e.key === ' ' && tag !== 'button') { e.preventDefault(); state.playing ? stopPlay() : startPlay(); }
    else if (e.key === 'ArrowRight' && tag !== 'button') { e.preventDefault(); stepBy(1); }
    else if (e.key === 'ArrowLeft' && tag !== 'button') { e.preventDefault(); stepBy(-1); }
    else if (e.key === 'Home') { e.preventDefault(); restart(); }
  });
  window.addEventListener('hashchange', () => {
    const o = readHash();
    if (o.scen && o.scen !== state.scen) loadScenario(o.scen, o); else { Object.assign(state, o); render(true); }
  });
}

async function main() {
  try {
    [index, site] = await Promise.all([
      fetch('data/replay/index.json').then((r) => { if (!r.ok) throw new Error('index'); return r.json(); }),
      fetch('data/site.json').then((r) => (r.ok ? r.json() : null)).catch(() => null),
    ]);
  } catch (e) {
    $('replay').innerHTML = '<div class="pending-panel" style="margin:16px">The recorded replay data could not be loaded. It may still be generating; try again later.</div>';
    return;
  }
  if (!index.scenarios || !index.scenarios.length) {
    $('replay').innerHTML = '<div class="pending-panel" style="margin:16px">No recorded demo is available yet.</div>';
    return;
  }
  bind();
  const o = readHash();
  await loadScenario(o.scen || 'burst', o);
  if (o.pin && o.t === undefined) jumpToToken();
  render(true);
  setupTips($('replay'));
}
main();
