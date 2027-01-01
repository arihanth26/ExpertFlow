// Browser QA for the ExpertFlow site at the GitHub Pages subpath /ExpertFlow/.
// Usage: node qa/qa.mjs   (build site/dist first). Uses Playwright's Chromium, or system Chrome if that is missing.
import { chromium } from 'playwright';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { start } from './serve.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const SHOTS = path.join(here, 'screenshots');
fs.mkdirSync(SHOTS, { recursive: true });
const PORT = 4173;
const BASE = `http://localhost:${PORT}/ExpertFlow/`;
const PAGES = ['index.html', 'inside.html', 'design.html', 'results.html', 'reproduce.html', '404.html'];
const SIZES = { desktop: { width: 1440, height: 900 }, tablet: { width: 834, height: 1112 }, mobile: { width: 390, height: 844 } };
const results = [];
const check = (name, ok, detail = '') => { results.push({ name, ok: !!ok, detail }); console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  (' + detail + ')' : ''}`); };

async function launch() {
  try { return await chromium.launch(); } catch (e) { return chromium.launch({ channel: 'chrome' }); }
}

function watch(page, bag) {
  // "Failed to load resource" duplicates the response check below, which can tell documents from assets
  page.on('console', (m) => { if (m.type() === 'error' && !m.text().startsWith('Failed to load resource')) bag.push(`console: ${m.text()}`); });
  page.on('pageerror', (e) => bag.push(`pageerror: ${e.message}`));
  page.on('requestfailed', (r) => bag.push(`requestfailed: ${r.url()}`));
  // a 404 status on a navigated document is expected when testing the 404 page; assets must never fail
  page.on('response', (r) => { if (r.status() >= 400 && r.request().resourceType() !== 'document') bag.push(`http ${r.status()}: ${r.url()}`); });
}

async function main() {
  const server = await start(PORT);
  const browser = await launch();

  // 1. screenshots and console errors on every page and size
  for (const [label, vp] of Object.entries(SIZES)) {
    const ctx = await browser.newContext({ viewport: vp, deviceScaleFactor: label === 'mobile' ? 2 : 1 });
    for (const p of PAGES) {
      const page = await ctx.newPage();
      const errs = [];
      watch(page, errs);
      const url = p === '404.html' ? BASE + 'nope/deeper/page' : BASE + p;
      await page.goto(url, { waitUntil: 'networkidle' });
      if (p === 'inside.html') await page.waitForSelector('#rp-gpus .gpu-arm', { timeout: 10000 });
      if (p === 'design.html') await page.waitForSelector('#arch-svg svg');
      if (p === 'index.html') await page.waitForSelector('#ep-a .ep-bars', { timeout: 10000 });
      await page.waitForTimeout(p === 'index.html' ? 2600 : 400);
      const shot = path.join(SHOTS, `${label}-${p.replace('.html', '')}.png`);
      await page.screenshot({ path: shot, fullPage: true });
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
      const wide = overflow > 1 ? await page.evaluate(() => [...document.querySelectorAll('body *')].filter((e) => { const W = window.innerWidth + 1; if (e.getBoundingClientRect().right <= W) return false; for (let p = e.parentElement; p; p = p.parentElement) { const o = getComputedStyle(p).overflowX; if (o !== 'visible') return false; } return e.parentElement.getBoundingClientRect().right <= W; }).slice(0, 4).map((e) => `${e.tagName.toLowerCase()}#${e.id}.${String(e.className).split(' ')[0]}:${Math.round(e.getBoundingClientRect().right)}`).join(' ')) : '';
      check(`${label} ${p}: no console or network errors`, errs.length === 0, errs.slice(0, 3).join(' | '));
      check(`${label} ${p}: no horizontal page overflow`, overflow <= 1, `overflow ${overflow}px ${wide}`);
      await page.close();
    }
    await ctx.close();
  }

  const ctx = await browser.newContext({ viewport: SIZES.desktop });
  const page = await ctx.newPage();
  const errs = [];
  watch(page, errs);

  // 2. text rules: no em or en dashes in rendered text
  for (const p of PAGES.slice(0, 5)) {
    await page.goto(BASE + p, { waitUntil: 'networkidle' });
    if (p === 'inside.html') await page.waitForSelector('#rp-gpus .gpu-arm');
    const txt = await page.evaluate(() => document.body.innerText);
    check(`${p}: no em or en dash in visible text`, !/[\u2013\u2014]/.test(txt));
    const nav = await page.$$eval('#site-nav a', (as) => as.map((a) => a.textContent.trim()));
    check(`${p}: nav order`, JSON.stringify(nav) === JSON.stringify(['Home', 'Inside ExpertFlow', 'System Design', 'Results', 'Reproduce']), nav.join(','));
    const bad = /\b(Lab|Playground|Observatory)\b/.test(nav.join(' ') + ' ' + txt);
    check(`${p}: no forbidden section names in navigation or text`, !bad);
    if (p === 'index.html') {
      await page.waitForSelector('#ep-a .ep-bars');
      const txt2 = await page.evaluate(() => document.body.innerText);
      check('index.html: no em or en dash after the player renders', !/[\u2013\u2014]/.test(txt2));
      check('index.html: no forbidden words after the player renders', !/\b(Lab|Playground|Observatory)\b/.test(txt2));
      const illus = await page.evaluate(() => [...document.querySelectorAll('figure.illus')].every((f) => f.textContent.includes('Illustration (not a measurement)')));
      check('index.html: every illustration is labeled on the element', illus);
    }
  }

  // 3. deep links, refresh and 404 handling under the subpath
  await page.goto(BASE + 'results.html#q3', { waitUntil: 'networkidle' });
  await page.reload({ waitUntil: 'networkidle' });
  check('deep link results.html#q3 survives refresh', (await page.textContent('h1')).includes('Results') && (await page.evaluate(() => location.hash)) === '#q3');
  await page.goto(BASE + 'inside', { waitUntil: 'networkidle' });
  check('clean URL /ExpertFlow/inside serves the replay', (await page.textContent('h1')).includes('Inside ExpertFlow'));
  await page.goto(BASE + 'some/missing/path', { waitUntil: 'networkidle' });
  const css404 = await page.evaluate(() => getComputedStyle(document.body).fontFamily.includes('system-ui'));
  check('404 page styled at nested path (base href works)', css404);
  await page.click('main a[href="results.html"]');
  await page.waitForLoadState('networkidle');
  check('404 links resolve under /ExpertFlow/', page.url() === BASE + 'results.html', page.url());
  await page.goto(BASE + 'system-design', { waitUntil: 'networkidle' });
  check('404 redirect maps /system-design to design.html', page.url().endsWith('/ExpertFlow/design.html'), page.url());

  // 4. keyboard: skip link first, nav reachable
  await page.goto(BASE + 'index.html', { waitUntil: 'networkidle' });
  await page.keyboard.press('Tab');
  check('first Tab focuses the skip link', (await page.evaluate(() => document.activeElement.className)) === 'skip');
  await page.keyboard.press('Enter');
  check('skip link moves to main', (await page.evaluate(() => location.hash)) === '#main');

  // 5. tooltips: focus shows, Escape hides, click pins, close button hides, hover shows
  const btn = page.locator('.info-btn').first();
  await btn.focus();
  const tipId = await btn.getAttribute('aria-describedby');
  check('tooltip opens on focus', await page.isVisible('#' + tipId));
  await page.keyboard.press('Escape');
  check('Escape closes tooltip', !(await page.isVisible('#' + tipId)));
  await btn.click();
  check('tap or click opens tooltip', await page.isVisible('#' + tipId));
  await page.click(`#${tipId} .info-close`);
  check('close control hides tooltip', !(await page.isVisible('#' + tipId)));
  await page.mouse.move(0, 0);
  await btn.hover();
  check('hover opens tooltip', await page.isVisible('#' + tipId));
  check('tooltip button has an accessible name', !!(await btn.getAttribute('aria-label')));

  // 6. math renders with vendored KaTeX
  await page.goto(BASE + 'design.html', { waitUntil: 'networkidle' });
  await page.waitForTimeout(500);
  const math = await page.evaluate(() => ({ ok: document.querySelectorAll('.math.math-ok').length, all: document.querySelectorAll('.math').length }));
  const fbVisible = await page.evaluate(() => [...document.querySelectorAll(".math.math-ok .math-fallback")].filter(e => e.getClientRects().length > 0).length);
  check("rendered math hides its text fallback", fbVisible === 0, `${fbVisible} visible`);
  check('all math rendered by KaTeX', math.ok === math.all && math.all > 5, `${math.ok}/${math.all}`);
  const engineNodes = await page.$$eval('#arch-svg .node', (gs) => gs.map((g) => g.dataset.id));
  const need = ['http', 'api', 'sched', 'fwd', 'router', 'decide', 'pack', 'a2a1', 'compute', 'a2a2', 'combine', 'place', 'ctrl', 'prof', 'bench', 'gate'];
  check('architecture: engine view is the default and shows every required component', need.every((n) => engineNodes.includes(n)), engineNodes.join(','));
  await page.click('.node[data-id="decide"]');
  check('architecture: dispatch decision names its real module', (await page.textContent('#ad-body')).includes('expertflow/dispatch.py'));
  const box = await page.$eval('#arch-svg svg', (s) => { const b = s.getBBox(); const v = s.viewBox.baseVal; return { x: b.x, y: b.y, r: b.x + b.width, btm: b.y + b.height, w: v.width, h: v.height }; });
  check('architecture: engine diagram stays inside its view box', box.x >= -2 && box.y >= -2 && box.r <= box.w + 2 && box.btm <= box.h + 2, JSON.stringify(box));
  await page.click('#v-place');
  await page.click('.node[data-id="check"]');
  check('architecture: placement view and component details', (await page.textContent('#ad-title')).includes('payback'));
  await page.click('#v-req');
  await page.click('#arch-follow');
  await page.click('#arch-follow');
  check('architecture: follow R1 advances', (await page.textContent('#arch-follow-status')).includes('Step 2'));
  await page.focus('.node[data-id="router"]');
  await page.keyboard.press('Enter');
  check('architecture: keyboard selects a component', (await page.textContent('#ad-title')) === 'Router');

  // 7. results: images load, tabs and filters work
  await page.goto(BASE + 'results.html', { waitUntil: 'networkidle' });
  await page.evaluate(async () => { for (const img of document.images) { img.loading = 'eager'; } window.scrollTo(0, document.body.scrollHeight); });
  await page.waitForTimeout(800);
  const imgs = await page.evaluate(() => [...document.querySelectorAll('figure.chart img')].map((i) => ({ src: i.getAttribute('src'), w: i.naturalWidth, alt: i.alt.length })));
  check('every chart image loads', imgs.length > 5 && imgs.every((i) => i.w > 0), imgs.filter((i) => !i.w).map((i) => i.src).join(','));
  check('every chart has alt text', imgs.every((i) => i.alt > 40));
  await page.click('#tab-sealed');
  const sealedStatus = await page.locator('#panel-sealed').innerText();
  const pendingTiles = await page.locator('#panel-sealed .badge-pending').count();
  const siteData = JSON.parse(fs.readFileSync(path.join(here, '..', 'dist', 'data', 'site.json'), 'utf8'));
  const sealed = Object.values(siteData.runs).find((run) => run.model_key === 'qwen').sealed;
  const expected = sealed.decision === 'reject_invalid'
    ? /rejected by the correctness gate/i.test(sealedStatus) && pendingTiles === 0
    : sealed.status === 'pending'
      ? pendingTiles === 6
      : /sealed results are available/i.test(sealedStatus) && pendingTiles === 0;
  check('sealed tab matches the recorded gate status', expected, sealed.decision || sealed.status);
  check('completed sealed quality is not mislabeled pending', !sealed.progress.quality_complete ||
    (await page.locator('body').innerText()).includes('Sealed quality runs are complete.'));
  await page.selectOption('[data-filter="model"]', 'mixtral');
  const rows = await page.$$eval('#all-measures tbody tr', (trs) => trs.filter((t) => !t.hidden).map((t) => t.dataset.model));
  check('model filter shows only Mixtral rows', rows.length > 0 && rows.every((m) => m === 'mixtral'), `${rows.length} rows`);
  const hwRows = await page.locator('#hardware tbody tr').count();
  check('results: hardware table lists every recorded setup', hwRows === siteData.hardware.length && hwRows >= 2, `${hwRows}`);
  const v1Text = await page.locator('#v1').innerText();
  check('results: V1 section says rejected and descriptive', /rejected by its own correctness gate/.test(v1Text) && /descriptive/.test(v1Text));
  const v2ok = siteData.v2_profile.status === 'ok' ? (await page.locator('#v2 svg.v2-profile').count()) === 1 : (await page.locator('#v2 .pending-panel').count()) >= 1;
  check('results: V2 layer breakdown matches its data status', v2ok, siteData.v2_profile.status);
  const pend = await page.locator('#v2').innerText();
  const wantPend = Object.values(siteData.pending_studies).filter((s) => s.status === 'pending').map((s) => `Pending: ${s.title}.`);
  check('results: pending studies rendered from data status', wantPend.every((w) => pend.includes(w)), wantPend.join(' | '));

  // 8. replay: play, restart resets everything, scrubbing backward reconstructs state
  await page.goto(BASE + 'inside.html#s=burst', { waitUntil: 'networkidle' });
  await page.waitForSelector('#rp-gpus .gpu-arm');
  const tval = () => page.$eval('#rp-time', (e) => parseFloat(e.value));
  await page.click('#rp-play');
  await page.waitForTimeout(1200);
  await page.click('#rp-play');
  const t1 = await tval();
  check('play advances the clock', t1 > 0.1, `t=${t1}`);
  const stampMoves = await page.$eval('#rp-stamp', (e) => e.textContent);
  check('timestamp above slider follows the clock', stampMoves.startsWith(t1.toFixed(2).slice(0, 3)), stampMoves);
  await page.click('.req[data-rid="R3"]');
  await page.click('#rp-view button[data-v="replica"]');
  check('selection preserved when switching policy view', (await page.getAttribute('.req[data-rid="R3"]', 'aria-pressed')) === 'true');
  await page.click('#rp-128').catch(() => {});
  await page.click('#rp-restart');
  const after = await page.evaluate(() => ({
    t: parseFloat(document.getElementById('rp-time').value),
    rid: document.querySelector('.req[aria-pressed="true"]').dataset.rid,
    view: document.querySelector('#rp-view [aria-pressed="true"]').dataset.v,
    all128: !!document.querySelector('.all128'),
    pinned: !!document.getElementById('rp-live'),
  }));
  check('restart resets clock, selection, view and panels', after.t <= 0.001 && after.rid === 'R1' && after.view === 'split' && !after.all128 && !after.pinned, JSON.stringify(after));
  // scrub forward then back, compare with a fresh load at the same time
  const setT = async (t) => page.$eval('#rp-time', (e, v) => { e.value = v; e.dispatchEvent(new Event('input', { bubbles: true })); e.dispatchEvent(new Event('change', { bubbles: true })); }, t);
  await setT(3.0);
  await page.waitForTimeout(100);
  await setT(1.2);
  await page.waitForTimeout(150);
  const scrubbed = await page.evaluate(() => ({ g: document.getElementById('rp-gpus').innerHTML, a: document.getElementById('rp-answers').innerHTML }));
  const fresh = await browser.newPage({ viewport: SIZES.desktop });
  await fresh.goto(BASE + 'inside.html#s=burst&t=1.200&rid=R1&layer=0&view=split', { waitUntil: 'networkidle' });
  await fresh.waitForSelector('#rp-gpus .gpu-arm');
  const direct = await fresh.evaluate(() => ({ g: document.getElementById('rp-gpus').innerHTML, a: document.getElementById('rp-answers').innerHTML }));
  check('scrubbing backward reconstructs the same state as a direct load', scrubbed.g === direct.g && scrubbed.a === direct.a);
  await fresh.close();
  // step buttons and keyboard
  const before = await tval();
  await page.click('#rp-fwd');
  const fwd = await tval();
  await page.click('#rp-back');
  check('step forward and back move by engine steps', fwd > before && (await tval()) <= fwd, `${before} -> ${fwd} -> ${await tval()}`);
  // scenario switch and a pinned token deep link
  await page.click('#rp-scen button[data-v="stream"]');
  await page.waitForTimeout(300);
  check('scenario selector loads the stream recording', (await page.locator('.req').count()) === 16);
  await page.goto(BASE + 'inside.html#s=burst&rid=R1&tok=a5&layer=16&view=split', { waitUntil: 'networkidle' });
  await page.waitForSelector('.route-table');
  const routeCells = await page.locator('.route-table tbody tr').count();
  check('pinned token shows its 8 chosen experts in both arms', routeCells === 8);
  // tour
  await page.click('#rp-tour-start');
  await page.click('#rp-tnext');
  check('guided tour advances to step 2', (await page.textContent('#rp-tour-text h3')).startsWith('2.'));
  check('show all 128 experts available', (await page.locator('.all128 span').count()) === 128);

  // 9. home engine player: controls work and the bars show exactly the precomputed counts
  await page.goto(BASE + 'index.html', { waitUntil: 'networkidle' });
  await page.waitForSelector('#ep-a .ep-bars');
  const epT = () => page.$eval('#ep-time', (e) => parseFloat(e.value));
  const stepNo = async () => parseInt((await page.textContent('#ep-status')).match(/engine step (\d+)/)[1], 10);
  const t0 = await epT();
  await page.click('#ep-play');
  await page.waitForTimeout(1200);
  check('player: play changes the button to pause', (await page.getAttribute('#ep-play', 'aria-label')) === 'Pause');
  await page.click('#ep-play');
  const t1p = await epT();
  check('player: play advances the recorded clock', t1p > t0, `${t0} -> ${t1p}`);
  const sBefore = await stepNo();
  await page.click('#ep-fwd');
  const sFwd = await stepNo();
  await page.click('#ep-back');
  check('player: step forward and back move by one engine step', sFwd === sBefore + 1 && (await stepNo()) === sBefore, `${sBefore} ${sFwd}`);
  await page.selectOption('#ep-speed', '1');
  check('player: speed selector reflected in the status', (await page.textContent('#ep-status')).includes('Real time'));
  await page.selectOption('#ep-pa', 'primary');
  await page.selectOption('#ep-pb', 'round_robin');
  await page.selectOption('#ep-layer', '32');
  const heads = await page.$$eval('.ep-arm h4', (hs) => hs.map((h) => h.textContent));
  check('player: policy selectors change both columns', heads[0].includes('Primary') && heads[1].includes('Round robin'), heads.join(' | '));
  const shown = await page.evaluate(() => [...document.querySelectorAll('#ep-a .ep-bar .n')].map((n) => parseInt(n.textContent, 10)));
  const epStep = (await stepNo()) - 1;
  const polBurst = JSON.parse(fs.readFileSync(path.join(here, '..', 'dist', 'data', 'replay', 'policies-burst.json'), 'utf8'));
  const f = polBurst.flows['32'].primary[epStep];
  const m = f === 0 ? Array.from({ length: 8 }, () => Array(8).fill(0)) : f.map((r) => (r === 0 ? Array(8).fill(0) : r));
  const want = m[0].map((_, d) => m.reduce((a, r) => a + r[d], 0));
  check('player: bars equal the precomputed assignment counts for that layer and step', shown.length === 0 ? want.every((x) => x === 0) : JSON.stringify(shown) === JSON.stringify(want), `${shown} vs ${want}`);
  check('player: recomputed columns are labeled as counts, not timings', (await page.locator('#ep-a .badge-derived').count()) === 1 && (await page.textContent('#ep-note')).includes('not measured speedups'));
  await page.click('#ep-scen button[data-v="stream"]');
  await page.waitForFunction(() => document.querySelectorAll('#ep-reqs .ep-req').length === 16);
  check('player: stream scenario loads 16 requests', true);
  const setEpT = async (t) => page.$eval('#ep-time', (e, v) => { e.value = v; e.dispatchEvent(new Event('input', { bubbles: true })); }, t);
  await setEpT(3.0);
  await page.waitForTimeout(100);
  const qtxt = await page.textContent('#ep-queue');
  check('player: queue shows waiting requests in the stream recording', /Queue: [1-9]\d* waiting/.test(qtxt), qtxt);
  await page.click('.ep-req[data-rid="R2"]');
  check('player: selecting a request follows it in the stream panel', (await page.textContent('#ep-stream')).includes('R2'));
  const epInfo = page.locator('#ep .info-btn').first();
  await epInfo.focus();
  check('player: info buttons are keyboard focusable and open', await page.isVisible('#' + (await epInfo.getAttribute('aria-describedby'))));
  await page.keyboard.press('Escape');
  await page.focus('#ep');
  const kb0 = await stepNo();
  await page.keyboard.press('ArrowRight');
  check('player: Right arrow steps forward when the player has focus', (await stepNo()) === kb0 + 1);

  // 10. reduced motion: no animated flows even while playing
  const rm = await browser.newContext({ viewport: SIZES.desktop, reducedMotion: 'reduce' });
  const rp = await rm.newPage();
  await rp.goto(BASE + 'index.html', { waitUntil: 'networkidle' });
  await rp.waitForSelector('#ep-a .ep-bars');
  check('reduced motion: player does not start on its own', (await rp.getAttribute('#ep-play', 'aria-label')) === 'Play');
  await rp.click('#ep-play');
  await rp.waitForTimeout(500);
  const animated = await rp.evaluate(() => [...document.querySelectorAll('.ep-flow path')].filter((p) => getComputedStyle(p).animationName !== 'none').length);
  check('reduced motion: player draws no animated flows', animated === 0, `${animated} animated`);
  check('reduced motion: play still works on request', (await rp.getAttribute('#ep-play', 'aria-label')) === 'Pause');
  await rp.click('#ep-play');
  await rp.screenshot({ path: path.join(SHOTS, 'reduced-motion-home.png') });
  await rm.close();

  // 11. mobile: menu toggle and persistent request strip
  const mob = await browser.newContext({ viewport: SIZES.mobile, deviceScaleFactor: 2, hasTouch: true, isMobile: true });
  const mp = await mob.newPage();
  await mp.goto(BASE + 'inside.html#s=burst', { waitUntil: 'networkidle' });
  await mp.waitForSelector('#rp-gpus .gpu-arm');
  check('mobile: selected-request strip visible', await mp.isVisible('#rp-strip'));
  await mp.click('.nav-toggle');
  check('mobile: menu opens', await mp.isVisible('#site-nav a[href="results.html"]'));
  await mp.goto(BASE + 'index.html', { waitUntil: 'networkidle' });
  await mp.tap('.info-btn');
  check('mobile: tap opens a tooltip', await mp.isVisible('.info-tip:not([hidden])'));
  await mob.close();

  check('no console errors during interaction tests', errs.length === 0, errs.slice(0, 3).join(' | '));
  await browser.close();
  server.close();

  // 12. missing data and slow loading
  const slow = await start(PORT + 1, { delay: 350 });
  const b2 = await launch();
  const sp = await b2.newPage();
  await sp.goto(`http://localhost:${PORT + 1}/ExpertFlow/inside.html`, { waitUntil: 'networkidle' });
  await sp.waitForSelector('#rp-gpus .gpu-arm', { timeout: 15000 });
  check('slow loading: replay still renders', true);
  slow.close();
  const miss = await start(PORT + 2, { block: /\/data\/(site\.json|replay\/)/ });
  const mp2 = await b2.newPage();
  await mp2.goto(`http://localhost:${PORT + 2}/ExpertFlow/inside.html`, { waitUntil: 'networkidle' });
  check('missing data: replay shows a clear message', (await mp2.textContent('#replay')).includes('could not be loaded'));
  await mp2.goto(`http://localhost:${PORT + 2}/ExpertFlow/index.html`, { waitUntil: 'networkidle' });
  check('missing data: home player shows a clear message', (await mp2.textContent('#ep-status')).includes('could not be loaded'));
  miss.close();
  await b2.close();

  const failed = results.filter((r) => !r.ok);
  fs.writeFileSync(path.join(here, 'qa-report.json'), JSON.stringify({ passed: results.length - failed.length, failed: failed.length, results }, null, 1));
  console.log(`\n${results.length - failed.length} passed, ${failed.length} failed. Screenshots in ${SHOTS}`);
  process.exit(failed.length ? 1 : 0);
}
main().catch((e) => { console.error(e); process.exit(2); });
