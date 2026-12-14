// Regression tests for four visual refinements (Phase F4):
//  1. the precision-recall baseline label is clear of every curve;
//  2. the sideways-scrolling section links on narrow screens show an edge fade while more links lie
//     that way, and a focused link is scrolled clear of the fade;
//  3. the grouping section's cards sit in a row below the text and the chart on wide screens;
//  4. recorded-value ticks in the sensitivity chart: every value keeps a tick whose foot is exact, and
//     ticks too close to tell apart fan out at the top.
// Chromium, Firefox and WebKit (Firefox and WebKit are required in CI); English and Greek; both themes.
import { after, test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { fanTicks } from '../../web/js/sensitivity-data.js';

const require = createRequire(import.meta.url);
let playwright;
try {
  playwright = require(process.env.PLAYWRIGHT_PATH || 'playwright');
} catch {
  try { playwright = require('/opt/node-tools/node_modules/playwright'); } catch { playwright = null; }
}
if (!playwright && process.env.REQUIRE_BROWSER) throw new Error('REQUIRE_BROWSER is set but Playwright is not installed');

const coverage = JSON.parse(readFileSync(new URL('../../web/data/coverage.json', import.meta.url)));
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

const MIN_GAP = 3.5;
const LAB = { blood_glucose_level: [80, 300], HbA1c_level: [3.5, 9] };

test('fanned ticks keep every recorded value, with exact feet and readable tops', () => {
  for (const [f, [lo, hi]] of Object.entries(LAB)) {
    const values = coverage.lab[f].values;
    for (let w = 160; w <= 1400; w += 10) {
      const ticks = fanTicks(values, lo, hi, w);
      const scale = w / (hi - lo);
      assert.equal(ticks.length, values.length, `${f} ${w}: one tick per value`);
      assert.deepEqual(ticks.map((t) => t.x), [...values].sort((a, b) => a - b), `${f} ${w}: feet at the exact values`);
      for (let i = 0; i < ticks.length; i++) {
        const t = ticks[i];
        assert.ok(t.top >= lo - 1e-9 && t.top <= hi + 1e-9, `${f} ${w}: top inside the axis`);
        if (i) assert.ok((t.top - ticks[i - 1].top) * scale >= MIN_GAP - 1e-6, `${f} ${w}: tops ${MIN_GAP}px apart`);
        // A value with room on both sides keeps a straight tick.
        const room = (j) => j < 0 || j >= ticks.length || Math.abs(ticks[j].x - t.x) * scale >= 2 * MIN_GAP;
        if (room(i - 1) && room(i + 1)) assert.equal(t.top, t.x, `${f} ${w}: ${t.x} straight`);
      }
    }
  }
  // The crowded glucose values on a phone-sized chart fan out; on a wide chart they stay straight.
  const phone = fanTicks(coverage.lab.blood_glucose_level.values, 80, 300, 270);
  assert.ok(phone.some((t) => t.top !== t.x));
  const wide = fanTicks(coverage.lab.blood_glucose_level.values, 80, 300, 1100);
  assert.ok(wide.every((t) => t.top === t.x));
});

// 1. Every point of every precision-recall curve is outside the baseline label's box.
const PR_LABEL = () => {
  const svg = document.querySelector('#pr-chart svg');
  const label = svg.querySelector('g.mark-baseline-label text');
  if (!label) return ['no baseline label'];
  const r = label.getBoundingClientRect();
  const problems = [];
  for (const path of svg.querySelectorAll('g[class^="curve-"] path')) {
    const m = path.getScreenCTM();
    const len = path.getTotalLength();
    for (let s = 0; s <= len; s += 1) {
      const p = path.getPointAtLength(s);
      const x = m.a * p.x + m.c * p.y + m.e;
      const y = m.b * p.x + m.d * p.y + m.f;
      if (x > r.left - 2 && x < r.right + 2 && y > r.top - 2 && y < r.bottom + 2) { problems.push(`${path.parentNode.getAttribute('class')} crosses the label`); break; }
    }
  }
  const box = svg.getBoundingClientRect();
  if (r.left < box.left || r.right > box.right) problems.push('label outside the chart');
  return problems;
};

// 2. The section links' fade: classes and mask follow the scroll position.
const NAV = () => {
  const nav = document.querySelector('.topbar nav');
  const mask = getComputedStyle(nav).maskImage || getComputedStyle(nav).webkitMaskImage || 'none';
  return { overflow: nav.scrollWidth - nav.clientWidth > 1, start: nav.classList.contains('more-start'), end: nav.classList.contains('more-end'), mask: mask !== 'none' };
};

// 3. Grouping section geometry.
const GROUPS = () => {
  const box = (s) => document.querySelector(s).getBoundingClientRect();
  const text = box('#clusters .block-text'); const chart = box('#cluster-chart'); const list = box('#cluster-list');
  const items = [...document.querySelectorAll('#cluster-list li')].map((li) => li.getBoundingClientRect());
  return { textBottom: text.bottom, chartBottom: chart.bottom, chartTop: chart.top, listTop: list.top, listLeft: list.left, listRight: list.right,
    textLeft: text.left, chartRight: chart.right, rows: new Set(items.map((r) => Math.round(r.top))).size, n: items.length,
    chartW: chart.width, svgW: document.querySelector('#cluster-chart svg')?.getBoundingClientRect().width };
};

// 4. Recorded-value ticks as drawn: one path per value; tops at least MIN_GAP apart in SVG units.
const TICKS = () => {
  const paths = [...document.querySelectorAll('#sens-chart g.mark-recorded path')];
  const ends = paths.map((p) => { const n = p.getAttribute('d').match(/-?\d+(\.\d+)?/g).map(Number); return { foot: n[0], top: n[2] }; });
  ends.sort((a, b) => a.foot - b.foot);
  const tops = ends.map((e) => e.top).sort((a, b) => a - b);
  let minGap = Infinity;
  for (let i = 1; i < tops.length; i++) minGap = Math.min(minGap, tops[i] - tops[i - 1]);
  return { n: paths.length, minGap };
};

for (const name of ['chromium', 'firefox', 'webkit']) {
  test(`visual refinements hold in ${name}`, { skip: !playwright && 'playwright not installed', timeout: 600000 }, async (t) => {
    const browser = await browserFor(name);
    if (!browser) { t.skip(`${name} not installed`); return; }
    const url = await base();
    for (const path of ['', 'el/']) for (const theme of ['light', 'dark']) {
      const where = `${name} /${path} ${theme}`;
      const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce' });
      await ctx.addInitScript((th) => { try { localStorage.setItem('theme', th); } catch {} }, theme);
      const page = await ctx.newPage();
      const errors = [];
      page.on('pageerror', (e) => errors.push(e.message));
      await page.goto(url + path);
      await page.waitForSelector('#sens-chart svg');
      await page.evaluate(() => { document.getElementById('analysis').open = true; });
      await page.waitForSelector('#pr-chart svg');
      for (const w of [1440, 1024, 860, 768, 390, 320]) {
        await page.setViewportSize({ width: w, height: 900 });
        await page.waitForTimeout(350); // charts redraw 200ms after a resize
        const at = `${where} ${w}px`;
        assert.deepEqual(await page.evaluate(PR_LABEL), [], `${at}: precision-recall label`);

        const nav = await page.evaluate(NAV);
        if (!nav.overflow) {
          assert.ok(!nav.start && !nav.end && !nav.mask, `${at}: no fade without overflow`);
        } else {
          await page.evaluate(() => { document.querySelector('.topbar nav').scrollLeft = 0; });
          await page.waitForFunction(() => { const n = document.querySelector('.topbar nav'); return n.classList.contains('more-end') && !n.classList.contains('more-start'); });
          assert.ok((await page.evaluate(NAV)).mask, `${at}: fade at the end`);
          await page.evaluate(() => { const n = document.querySelector('.topbar nav'); n.scrollLeft = n.scrollWidth; });
          await page.waitForFunction(() => { const n = document.querySelector('.topbar nav'); return n.classList.contains('more-start') && !n.classList.contains('more-end'); });
          // Keyboard focus: a focused link is scrolled into view clear of the fade.
          await page.evaluate(() => { document.querySelector('.topbar nav').scrollLeft = 0; });
          await page.waitForFunction(() => document.querySelector('.topbar nav').scrollLeft === 0);
          await page.focus('.topbar nav a[href="#predict"]');
          await page.waitForTimeout(150);
          const f = await page.evaluate(() => {
            const n = document.querySelector('.topbar nav'); const a = document.activeElement;
            const nr = n.getBoundingClientRect(); const ar = a.getBoundingClientRect();
            const fade = parseFloat(getComputedStyle(document.documentElement).fontSize) * 2.5;
            return { inside: ar.left >= nr.left - 0.5 && ar.right <= nr.right + 0.5, clear: !n.classList.contains('more-end') || ar.right <= nr.right - fade + 1, href: a.getAttribute('href') };
          });
          assert.equal(f.href, '#predict');
          assert.ok(f.inside && f.clear, `${at}: focused link visible and clear of the fade ${JSON.stringify(f)}`);
        }

        const g = await page.evaluate(GROUPS);
        assert.equal(g.n, 3);
        assert.ok(g.listTop >= Math.max(g.textBottom, g.chartBottom) - 0.5, `${at}: group cards below the text and the chart`);
        if (w > 860) {
          assert.equal(g.rows, 1, `${at}: three group cards in one row`);
          assert.ok(Math.abs(g.listLeft - g.textLeft) < 1 && Math.abs(g.listRight - g.chartRight) < 1, `${at}: cards span the section`);
          assert.ok(g.listTop - Math.max(g.textBottom, g.chartBottom) <= 48, `${at}: no tall empty space above the cards`);
        } else {
          assert.equal(g.rows, 3, `${at}: one group card per row`);
        }
        assert.ok(g.svgW <= g.chartW + 0.5, `${at}: chart not stretched beyond its column`);

        for (const feature of ['blood_glucose_level', 'HbA1c_level']) {
          await page.check(`input[name="sens-feature"][value="${feature}"]`, { force: true });
          await page.waitForFunction((fe) => document.querySelector('#sens-chart')?.dataset.feature === fe, feature);
          const k = await page.evaluate(TICKS);
          assert.equal(k.n, coverage.lab[feature].values.length, `${at} ${feature}: one tick per recorded value`);
          assert.ok(k.minGap >= MIN_GAP - 0.05, `${at} ${feature}: tick tops ${k.minGap}px apart`);
        }
        await page.check('input[name="sens-feature"][value="blood_glucose_level"]', { force: true });
      }
      assert.deepEqual(errors, [], where);
      await ctx.close();
    }
  });
}
