// The whole page fits the screen: both languages, both themes, six widths, Chromium, Firefox and
// WebKit (Firefox and WebKit are required in CI). The page must fit without hiding overflow.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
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

const WIDTHS = [1440, 1280, 1024, 768, 390, 320];

async function launchAll() {
  const browsers = [];
  for (const name of ['chromium', 'firefox', 'webkit']) {
    try {
      browsers.push([name, await playwright[name].launch()]);
    } catch (e) {
      if (name === 'chromium' || process.env.REQUIRE_ALL_BROWSERS) throw e;
      console.log(`# ${name} not installed here; skipped (CI runs it)`);
    }
  }
  return browsers;
}

test('the stylesheet does not hide horizontal overflow on the page', () => {
  const css = readFileSync(`${web}styles.css`, 'utf8');
  assert.doesNotMatch(css, /(^|[\s,}])(html|body|main)\s*\{[^}]*overflow(-x)?\s*:\s*(hidden|clip)/);
});

const MEASURE = () => {
  const table = document.querySelector('#metrics-table');
  const column = table.parentElement.getBoundingClientRect();
  const cells = [...table.querySelectorAll('th, td')];
  return {
    pageWidth: document.documentElement.scrollWidth,
    viewport: document.documentElement.clientWidth,
    overflowX: [getComputedStyle(document.documentElement).overflowX, getComputedStyle(document.body).overflowX],
    wide: [...document.querySelectorAll('body *')]
      .filter((e) => e.getBoundingClientRect().right > document.documentElement.clientWidth + 0.5 && !e.closest('.topbar nav, svg'))
      .map((e) => `${e.tagName.toLowerCase()}.${e.className}`).slice(0, 5),
    table: { right: table.getBoundingClientRect().right, columnRight: column.right, rows: table.rows.length,
      fontSize: parseFloat(getComputedStyle(table).fontSize),
      clipped: cells.filter((c) => c.scrollWidth > c.clientWidth + 1).map((c) => c.textContent) },
  };
};

test('the whole page fits the screen in every language, theme, width and browser',
  { skip: !playwright && 'playwright not installed', timeout: 600000 }, async () => {
    const server = await serve();
    const base = `http://localhost:${server.address().port}${PREFIX}`;
    const browsers = await launchAll();
    try {
      for (const [name, browser] of browsers) {
        for (const path of ['', 'el/']) {
          for (const theme of ['light', 'dark']) {
            const ctx = await browser.newContext({ viewport: { width: WIDTHS[0], height: 900 }, reducedMotion: 'reduce' });
            await ctx.addInitScript((t) => { try { localStorage.setItem('theme', t); } catch {} }, theme);
            const page = await ctx.newPage();
            await page.goto(base + path, { waitUntil: 'networkidle' });
            await page.waitForSelector('#metrics-table tbody tr', { timeout: 15000 });
            for (const width of WIDTHS) {
              await page.setViewportSize({ width, height: 900 });
              const where = `${name} /${path} ${theme} ${width}px`;
              const m = await page.evaluate(MEASURE);
              assert.deepEqual(m.overflowX, ['visible', 'visible'], `${where}: page overflow is not hidden`);
              assert.equal(m.pageWidth, m.viewport, `${where}: page is ${m.pageWidth}px wide; too wide: ${m.wide.join(', ')}`);
              assert.equal(m.table.rows, 6, `${where}: metrics table rows`);
              assert.ok(m.table.right <= m.table.columnRight + 0.5, `${where}: metrics table ends at ${m.table.right}px, column at ${m.table.columnRight}px`);
              // 0.8rem = 12.8px; Firefox stores font sizes in 1/60 px units and reports 12.7969px.
              assert.ok(m.table.fontSize >= 12.75, `${where}: metrics table text ${m.table.fontSize}px`);
              assert.deepEqual(m.table.clipped, [], `${where}: clipped metrics cells`);

              // The longest estimate the cards can show still fits inside its card.
              const fits = await page.evaluate(() => [...document.querySelectorAll('.readout')].every((card) => {
                const v = card.querySelector('.readout-value');
                const before = v.textContent;
                v.textContent = document.documentElement.lang === 'el' ? '>99,99%' : '>99.99%';
                const r = document.createRange();
                r.selectNodeContents(v);
                const ok = r.getBoundingClientRect().right <= card.getBoundingClientRect().right - parseFloat(getComputedStyle(card).paddingRight) + 0.5;
                v.textContent = before;
                return ok;
              }));
              assert.ok(fits, `${where}: longest estimate fits its card`);
            }
            await ctx.close();
          }
        }
      }
    } finally {
      for (const [, b] of browsers) await b.close();
      server.close();
    }
  });
