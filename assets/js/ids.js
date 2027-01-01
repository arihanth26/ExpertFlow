// Stable identity for demo requests: color (validated categorical order) + shape + always a text label.
export const COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647'];
export const SHAPES = ['circle', 'square', 'triangle', 'diamond'];

export function reqIndex(rid) { return Math.max(0, parseInt(String(rid).slice(1), 10) - 1); }
export function reqColor(rid) { return COLORS[reqIndex(rid) % COLORS.length]; }
export function reqShape(rid) { return SHAPES[Math.floor(reqIndex(rid) / COLORS.length) % SHAPES.length]; }

export function markSVG(rid, size = 14) {
  const c = reqColor(rid);
  const s = reqShape(rid);
  const h = size / 2;
  let body;
  if (s === 'circle') body = `<circle cx="${h}" cy="${h}" r="${h - 1.5}" fill="${c}" stroke="#191919" stroke-width="1"/>`;
  else if (s === 'square') body = `<rect x="1.5" y="1.5" width="${size - 3}" height="${size - 3}" rx="1.5" fill="${c}" stroke="#191919" stroke-width="1"/>`;
  else if (s === 'triangle') body = `<path d="M${h} 1.5 L${size - 1.5} ${size - 1.5} L1.5 ${size - 1.5}Z" fill="${c}" stroke="#191919" stroke-width="1"/>`;
  else body = `<path d="M${h} 1 L${size - 1} ${h} L${h} ${size - 1} L1 ${h}Z" fill="${c}" stroke="#191919" stroke-width="1"/>`;
  return `<svg class="mark" viewBox="0 0 ${size} ${size}" width="${size}" height="${size}" aria-hidden="true">${body}</svg>`;
}

export function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
export const reduceMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;
