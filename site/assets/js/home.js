// Home hero: one recorded layer-step, hash dispatch vs water-fill, on one shared time scale.
import { reqColor, markSVG, esc, reduceMotion } from './ids.js';

const root = document.getElementById('hero-demo');
let timer = null;
let paused = false;

function drawArm(el, arm, world, maxCount) {
  const cols = el.querySelector('.gpu-cols');
  const labels = el.querySelector('.gpu-labels');
  cols.innerHTML = '';
  labels.innerHTML = '';
  const perGpu = Array.from({ length: world }, () => []);
  arm.units.forEach((u) => perGpu[u.gpu].push(u));
  const unitH = Math.max(6, Math.min(13, Math.floor(140 / Math.max(maxCount, 1)) - 2));
  perGpu.forEach((us, g) => {
    const col = document.createElement('div');
    col.className = 'gpu-col' + (g === arm.busiest ? ' busiest' : '');
    us.sort((a, b) => a.rid.localeCompare(b.rid, undefined, { numeric: true }));
    us.forEach((u) => {
      const d = document.createElement('div');
      d.className = 'unit' + (u.copy ? ' copy' : '');
      d.style.height = unitH + 'px';
      d.style.background = reqColor(u.rid);
      d.title = `${u.rid}, expert ${u.expert} on GPU ${g}${u.copy ? ' (copy)' : ' (original)'}`;
      col.appendChild(d);
    });
    cols.appendChild(col);
    const l = document.createElement('span');
    l.textContent = `GPU ${g}: ${us.length}`;
    labels.appendChild(l);
  });
  cols.setAttribute('aria-label', `${el.querySelector('h3').textContent.trim()}: work units per GPU ${arm.counts.join(', ')}; GPU ${arm.busiest} has the most (${arm.counts[arm.busiest]}).`);
}

function animate(on) {
  const units = root.querySelectorAll('.gpu-col .unit');
  if (!on || reduceMotion()) { units.forEach((u) => { u.style.opacity = 1; u.style.transform = 'none'; }); return; }
  units.forEach((u) => { u.style.opacity = 0; u.style.transform = 'translateY(-26px)'; });
  units.forEach((u, i) => setTimeout(() => { if (!paused) { u.style.opacity = 1; u.style.transform = 'none'; } }, 60 + i * 35));
}

function loop() {
  clearInterval(timer);
  animate(true);
  timer = setInterval(() => { if (!paused) animate(true); }, 6500);
}

async function main() {
  if (!root) return;
  let site;
  try {
    site = await (await fetch('data/site.json')).json();
  } catch (e) {
    document.getElementById('hero-note').textContent = 'The recorded data could not be loaded.';
    return;
  }
  const h = site.hero;
  if (!h || h.status !== 'ok') {
    document.getElementById('hero-note').textContent = 'Recorded demo not available yet.';
    return;
  }
  const b = h.baseline, c = h.replica;
  const maxC = Math.max(...b.counts, ...c.counts);
  drawArm(document.getElementById('hero-base'), b, h.world, maxC);
  drawArm(document.getElementById('hero-rep'), c, h.world, maxC);
  document.getElementById('hero-note').textContent = `${h.note}`;
  const maxMs = Math.max(b.ms, c.ms);
  document.getElementById('hero-time').innerHTML = [['Hash', b], ['Water-fill', c]].map(([n, a]) => `
    <div style="margin-bottom:6px"><div class="track"><div class="fill" style="width:${(a.ms / maxMs * 100).toFixed(1)}%;background:#555"></div></div>
    <div class="lbl">${n}: ${a.ms.toFixed(0)} ms for all 48 layers of this step</div></div>`).join('');
  document.getElementById('hero-legend').innerHTML = h.requests.map((r) => `<span>${markSVG(r, 12)} ${esc(r)}</span>`).join('') +
    '<span><i class="copy"></i> work done on a copy</span><span><b style="color:#b42d2e;font-size:.7rem">last</b> busiest GPU</span>';
  const bm = Math.max(...b.counts), cm = Math.max(...c.counts);
  document.getElementById('hero-caption').innerHTML =
    `With hash dispatch the busiest GPU (GPU ${b.busiest}) had ${bm} pieces of work while the average was ${(b.units.length / h.world).toFixed(1)}. ` +
    `Water-fill spread it out (busiest: ${cm}). But choosing copies on the GPU for every token in every layer made this step take ` +
    `<b>${c.ms.toFixed(0)} ms instead of ${b.ms.toFixed(0)} ms</b>. In this setup the simpler policy wins.`;
  const open = document.getElementById('hero-open');
  open.href = `inside.html#s=${h.scenario}&rid=${h.rid}&tok=a${h.token}&layer=${h.layer}&view=split&t=${b.t.toFixed(3)}`;
  const btn = document.getElementById('hero-pause');
  btn.addEventListener('click', () => {
    paused = !paused;
    btn.setAttribute('aria-pressed', String(paused));
    btn.textContent = paused ? 'Play animation' : 'Pause animation';
    root.classList.toggle('paused', paused);
    if (paused) animate(false); else loop();
  });
  if (reduceMotion()) {
    paused = true;
    btn.setAttribute('aria-pressed', 'true');
    btn.textContent = 'Play animation';
    animate(false);
  } else loop();
}
main();
