// Shared behavior: mobile menu, info tooltips (hover, focus, tap, Escape), tab groups, KaTeX rendering.

function setupNav() {
  const btn = document.querySelector('.nav-toggle');
  const nav = document.getElementById('site-nav');
  if (!btn || !nav) return;
  btn.addEventListener('click', () => {
    const open = nav.classList.toggle('open');
    btn.setAttribute('aria-expanded', String(open));
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && nav.classList.contains('open')) {
      nav.classList.remove('open');
      btn.setAttribute('aria-expanded', 'false');
      btn.focus();
    }
  });
}

// Tooltip markup is generated at build time: span.info > button.info-btn + span.info-tip[role=tooltip][hidden]
let openTip = null;
function showTip(info) {
  if (openTip && openTip !== info) hideTip(openTip);
  const tip = info.querySelector('.info-tip');
  const btn = info.querySelector('.info-btn');
  tip.hidden = false;
  btn.setAttribute('aria-expanded', 'true');
  // keep inside the viewport
  tip.style.left = '50%';
  tip.style.transform = 'translateX(-50%)';
  const r = tip.getBoundingClientRect();
  if (r.left < 8) tip.style.transform = `translateX(calc(-50% + ${8 - r.left}px))`;
  else if (r.right > window.innerWidth - 8) tip.style.transform = `translateX(calc(-50% - ${r.right - window.innerWidth + 8}px))`;
  openTip = info;
}
function hideTip(info) {
  const tip = info.querySelector('.info-tip');
  const btn = info.querySelector('.info-btn');
  if (tip) tip.hidden = true;
  if (btn) btn.setAttribute('aria-expanded', 'false');
  if (openTip === info) openTip = null;
}
export function setupTips(root = document) {
  root.querySelectorAll('.info').forEach((info) => {
    if (info.dataset.ready) return;
    info.dataset.ready = '1';
    const btn = info.querySelector('.info-btn');
    const close = info.querySelector('.info-close');
    let pinned = false;
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (openTip === info && pinned) { pinned = false; hideTip(info); } else { pinned = true; showTip(info); }
    });
    btn.addEventListener('focus', () => { if (info.dataset.suppress) { delete info.dataset.suppress; return; } showTip(info); });
    btn.addEventListener('blur', () => setTimeout(() => { if (!info.contains(document.activeElement) && !pinned) hideTip(info); }, 0));
    info.addEventListener('mouseenter', () => showTip(info));
    info.addEventListener('mouseleave', () => { if (!pinned && !info.contains(document.activeElement)) hideTip(info); });
    if (close) close.addEventListener('click', (e) => { e.stopPropagation(); pinned = false; hideTip(info); info.dataset.suppress = '1'; btn.focus(); });
    info.addEventListener('focusout', () => setTimeout(() => { if (!info.contains(document.activeElement)) { pinned = false; hideTip(info); } }, 0));
  });
}
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && openTip) {
    const btn = openTip.querySelector('.info-btn');
    const info = openTip;
    hideTip(openTip);
    if (document.activeElement !== btn) info.dataset.suppress = '1';
    if (btn) btn.focus({ preventScroll: true });
  }
});
document.addEventListener('click', (e) => { if (openTip && !openTip.contains(e.target)) hideTip(openTip); });

// Tabs: [role=tablist] with buttons[role=tab][aria-controls]; arrow keys move between tabs.
export function setupTabs(root = document) {
  root.querySelectorAll('[role="tablist"]').forEach((list) => {
    if (list.dataset.ready) return;
    list.dataset.ready = '1';
    const tabs = [...list.querySelectorAll('[role="tab"]')];
    const select = (tab, focus) => {
      tabs.forEach((t) => {
        const on = t === tab;
        t.setAttribute('aria-selected', String(on));
        t.tabIndex = on ? 0 : -1;
        const p = document.getElementById(t.getAttribute('aria-controls'));
        if (p) p.hidden = !on;
      });
      if (focus) tab.focus();
      list.dispatchEvent(new CustomEvent('tabchange', { detail: tab.dataset }));
    };
    tabs.forEach((t, i) => {
      t.addEventListener('click', () => select(t));
      t.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
          e.preventDefault();
          const n = tabs[(i + (e.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length];
          select(n, true);
        }
      });
    });
  });
}

// Math: elements .math[data-tex] render with vendored KaTeX; the text fallback stays if KaTeX fails to load.
function renderMath() {
  const els = document.querySelectorAll('.math[data-tex]');
  if (!els.length) return;
  const s = document.createElement('script');
  s.src = 'assets/vendor/katex/katex.min.js';
  s.onload = () => {
    els.forEach((el) => {
      try {
        const out = el.querySelector('.math-out') || el.appendChild(document.createElement('span'));
        out.className = 'math-out';
        window.katex.render(el.dataset.tex, out, { displayMode: el.classList.contains('display'), throwOnError: true });
        el.classList.add('math-ok');
      } catch (err) { /* fallback text stays visible */ }
    });
  };
  document.head.appendChild(s);
  const l = document.createElement('link');
  l.rel = 'stylesheet';
  l.href = 'assets/vendor/katex/katex.min.css';
  document.head.appendChild(l);
}

document.documentElement.classList.add("js");
setupNav();
setupTips();
setupTabs();
renderMath();
