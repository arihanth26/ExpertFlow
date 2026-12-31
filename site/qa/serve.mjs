// Tiny static server that mimics GitHub Pages under a project subpath: /ExpertFlow/ -> site/dist.
// Missing files get dist/404.html with status 404, like Pages. Optional delay for slow-loading tests.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(process.env.DIST || path.join(here, '..', 'dist'));
const BASE = process.env.BASE || '/ExpertFlow/';
const PORT = parseInt(process.env.PORT || '4173', 10);
const DELAY = parseInt(process.env.DELAY_MS || '0', 10);
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json',
  '.svg': 'image/svg+xml', '.png': 'image/png', '.woff2': 'font/woff2', '.csv': 'text/csv', '.txt': 'text/plain' };

export function start(port = PORT, opts = {}) {
  const delay = opts.delay ?? DELAY;
  const block = opts.block || null; // RegExp of paths to fail (missing-data tests)
  const srv = http.createServer((req, res) => {
    const url = new URL(req.url, 'http://x');
    let p = decodeURIComponent(url.pathname);
    const send = (code, file) => {
      const body = fs.readFileSync(file);
      res.writeHead(code, { 'content-type': TYPES[path.extname(file)] || 'application/octet-stream' });
      res.end(body);
    };
    const go = () => {
      if (!p.startsWith(BASE)) { res.writeHead(404); res.end('outside base path'); return; }
      if (block && block.test(p)) { send(404, path.join(ROOT, '404.html')); return; }
      let rel = p.slice(BASE.length);
      if (rel === '' || rel.endsWith('/')) rel += 'index.html';
      const f = path.join(ROOT, rel);
      if (!f.startsWith(ROOT)) { res.writeHead(403); res.end(); return; }
      if (fs.existsSync(f) && fs.statSync(f).isFile()) send(200, f);
      else if (fs.existsSync(f + '.html')) send(200, f + '.html');
      else send(404, path.join(ROOT, '404.html'));
    };
    if (delay) setTimeout(go, delay); else go();
  });
  return new Promise((resolve) => srv.listen(port, () => resolve(srv)));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  start().then(() => console.log(`serving ${ROOT} at http://localhost:${PORT}${BASE}`));
}
