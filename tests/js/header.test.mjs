// Regression test for the top bar with the approved project name (Phase G1). The name is longer than the
// previous one, especially in Greek, so at every width from 601 to 1440 px, in English and Greek and in
// Chromium, Firefox and WebKit (Firefox and WebKit are required in CI):
//  - the project name wraps onto no more than two lines;
//  - the theme switch stays on the first row, beside the name;
//  - the header is no taller than the two-row header and nothing in it is wider than the screen.
// Below 601 px the name is hidden, as before.
import { after, test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
let playwright;
try {
  playwright = require(process.env.PLAYWRIGHT_PATH || 'playwright');
} catch {
  try { playwright = require('/opt/node-tools/node_modules/playwright'); } catch { playwright = null; }
}
if (!playwright && process.env.REQUIRE_BROWSER) throw new Error('REQUIRE_BROWSER is set but Playwright is not installed');

const web = fileURLToPath(new URL('../../web/', import.meta.url));
const PREFIX = '/projects/diabetes/';
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.svg': 'image/svg+xml', '.woff2': 'font/woff2' };
function serve() {
  const server = createServer(async (req, res) => {
    const url = new URL(req.url, 'http://x');
    if (!url.pathname.startsWith(PREFIX)) { res.writeHead(404).end(); return; }
    let rel = normalize(url.pathname.slice(PREFIX.length)).replace(/^(\.\.[/\\])+/, '');
    if (rel === '' || rel === '.') rel = 'index.html';
    else if (rel.endsWith('/')) rel = join(rel, 'index.html');
    try {
      res.writeHead(200, { 'content-type': TYPES[extname(rel)] || 'application/octet-stream' }).end(await readFile(join(web, rel)));
    } catch {
      res.writeHead(404).end();
    }
  });
  return new Promise((resolve) => server.listen(0, () => resolve(server)));
}

let shared;
const launched = new Map();
async function base() {
  shared ??= serve();
  return `http://localhost:${(await shared).address().port}${PREFIX}`;
}
async function browserFor(name) {
  if (!launched.has(name)) {
    launched.set(name, playwright[name].launch().catch((e) => {
      if (name === 'chromium' || process.env.REQUIRE_ALL_BROWSERS) throw e;
      console.log(`# ${name} not installed here; skipped (CI runs it)`);
      return null;
    }));
  }
  return launched.get(name);
}
after(async () => {
  for (const b of launched.values()) await (await b.catch(() => null))?.close();
  if (shared) (await shared).close();
});

const HEADER = () => {
  const vw = document.documentElement.clientWidth;
  const brand = document.querySelector('.topbar .brand');
  const toggle = document.querySelector('.theme-toggle').getBoundingClientRect();
  const home = document.querySelector('.home-link').getBoundingClientRect();
  const shown = getComputedStyle(brand).display !== 'none';
  const b = brand.getBoundingClientRect();
  const lineHeight = parseFloat(getComputedStyle(brand).lineHeight);
  return {
    shown,
    lines: shown ? Math.round(b.height / lineHeight) : 0,
    toggleBesideName: shown ? toggle.top < b.bottom && toggle.bottom > b.top : toggle.top < home.bottom,
    height: document.querySelector('.topbar').getBoundingClientRect().height,
    overflow: [...document.querySelectorAll('.topbar > *')].filter((e) => getComputedStyle(e).display !== 'none' && e.getBoundingClientRect().right > vw + 0.5).map((e) => e.className || e.tagName),
  };
};

const WIDTHS = [];
for (let w = 320; w <= 1440; w += 20) WIDTHS.push(w);
WIDTHS.push(600, 601, 860, 861, 920, 921, 1120, 1121);

for (const name of ['chromium', 'firefox', 'webkit']) {
  test(`the top bar holds the project name in ${name}`, { skip: !playwright && 'playwright not installed', timeout: 600000 }, async () => {
    const browser = await browserFor(name);
    if (!browser) return;
    const root = await base();
    for (const lang of ['', 'el/']) {
      const page = await browser.newPage({ viewport: { width: 1440, height: 800 } });
      try {
        await page.goto(root + lang);
        await page.waitForFunction(() => document.fonts.status === 'loaded');
        for (const w of WIDTHS) {
          await page.setViewportSize({ width: w, height: 800 });
          await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
          const h = await page.evaluate(HEADER);
          const at = `${name} ${lang || 'en/'} ${w}px`;
          assert.equal(h.shown, w > 600, `${at}: project name shown only above 600px`);
          assert.ok(h.lines <= 2, `${at}: project name on ${h.lines} lines`);
          assert.ok(h.toggleBesideName, `${at}: theme switch on the first row`);
          assert.ok(h.height <= 122, `${at}: header ${h.height}px tall`);
          assert.deepEqual(h.overflow, [], `${at}: header items wider than the screen`);
        }
      } finally {
        await page.close();
      }
    }
  });
}
