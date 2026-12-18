// Width sweeps: every viewport width from 320px to 1440px, and every confusion-matrix width the page
// can draw, in both languages and themes, in Chromium, Firefox and WebKit (Firefox and WebKit are
// required in CI). Kept apart from layout.test.mjs so the two files run side by side.
//
// The viewport sweep is one test per browser, language and theme (twelve tests), each with its own
// timeout. Almost all of its time is the charts redrawing at each width, which is what it checks, so it
// cannot be made much faster without checking less. The tests share one server and one launch of each
// browser.
import { after, test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DEFECTS } from './page-checks.mjs';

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

// One server and one launch of each browser, shared by every test in this file and closed at the end.
let shared;
const launched = new Map();
async function base() {
  shared ??= serve();
  return `http://localhost:${(await shared).address().port}${PREFIX}`;
}
/** The named browser, launched once; null if it is not installed and not required. */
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

// Every width from 320px to 1440px, 1px apart, growing: the page fits and the header's parts stay on
// screen. Charts redraw 200ms after a resize; the page clock is moved on to let them, at every width in
// Chromium and every 8px in Firefox and WebKit, whose redraws are slower (a chart drawn for a narrower
// width is never wider than its column). The labels of the confusion matrices on the page must not
// overlap at any of these widths; the test after this one checks every chart width directly.
const CHART_TEXTS = (selector) => {
  const problems = [];
  for (const svg of document.querySelectorAll(selector)) {
    const box = svg.getBoundingClientRect();
    const texts = [...svg.querySelectorAll('text')].filter((t) => t.textContent.trim())
      .map((t) => ({ name: t.textContent.trim(), r: t.getBoundingClientRect() }));
    for (const { name, r } of texts) {
      if (r.left < box.left - 0.5 || r.right > box.right + 0.5 || r.top < box.top - 0.5 || r.bottom > box.bottom + 0.5) problems.push(`"${name}" outside the chart`);
    }
    for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++) {
      const a = texts[i].r; const b = texts[j].r;
      // Overlapping, or closer than 2px side by side on the same line.
      const across = Math.min(a.right, b.right) - Math.max(a.left, b.left);
      const down = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (down > 0.5 && across > -2) problems.push(`"${texts[i].name}" and "${texts[j].name}" touch`);
    }
  }
  return problems;
};

// The three-model predictor at the current width: each row's text inside its row (names wrap, never cut
// off; the estimate stays on one line), the lane markers whole inside the scale, the scale's tick labels
// and lane names apart from each other, the reference key and disagreement text inside their boxes, and
// the coverage notice's text inside the notice.
const PREDICTOR = () => {
  const problems = [];
  const box = (e) => e.getBoundingClientRect();
  const text = (e) => { const r = document.createRange(); r.selectNodeContents(e); return r.getBoundingClientRect(); };
  for (const row of document.querySelectorAll('.readout')) {
    const r = box(row);
    const inner = { left: r.left + parseFloat(getComputedStyle(row).borderLeftWidth), right: r.right - 1 };
    for (const part of row.querySelectorAll('.readout-abbr, .readout-name, .readout-value, .readout-role, .readout-exact:not([hidden])')) {
      const t = text(part);
      if (t.left < inner.left - 0.5 || t.right > inner.right + 0.5) problems.push(`${row.dataset.key} ${part.className} outside its row`);
      if (part.scrollWidth > part.clientWidth + 1) problems.push(`${row.dataset.key} ${part.className} cut off`);
    }
    const v = row.querySelector('.readout-value');
    if (text(v).height > parseFloat(getComputedStyle(v).fontSize) * 1.6) problems.push(`${row.dataset.key} estimate wraps`);
  }
  const plot = box(document.querySelector('.scale-plot'));
  for (const m of document.querySelectorAll('.marker')) {
    const r = box(m);
    if (r.left < plot.left - 0.5 || r.right > plot.right + 0.5) problems.push(`${m.className} marker outside the scale`);
  }
  const ticks = [...document.querySelectorAll('.scale-ticks span')].map(text);
  if (ticks.length && (ticks[0].left < plot.left - 0.5 || ticks.at(-1).right > plot.right + 0.5)) problems.push('tick labels outside the scale');
  // The coverage notice, the reference key and the disagreement box, when shown: every line of their text
  // inside the box, nothing cut off.
  for (const notice of document.querySelectorAll('.coverage:not([hidden]), .scale-key, .disagreement')) {
    const n = box(notice);
    const walker = document.createTreeWalker(notice, NodeFilter.SHOW_TEXT);
    for (let t = walker.nextNode(); t; t = walker.nextNode()) {
      if (!t.textContent.trim()) continue;
      const range = document.createRange();
      range.selectNodeContents(t);
      for (const r of range.getClientRects()) {
        if (r.left < n.left - 0.5 || r.right > n.right + 0.5 || r.bottom > n.bottom + 0.5) problems.push(`${notice.className} text "${t.textContent.slice(0, 24)}" outside its box`);
      }
    }
    for (const e of notice.querySelectorAll('*')) {
      if (e.scrollWidth > e.clientWidth + 1 && getComputedStyle(e).overflowX !== 'visible') problems.push(`${notice.className} ${e.className || e.tagName} cut off`);
    }
  }
  const labels = [...document.querySelectorAll('.scale-ticks span, .lane-id')].map((e) => ({ name: e.textContent, r: text(e) }));
  for (let i = 0; i < labels.length; i++) {
    for (let j = i + 1; j < labels.length; j++) {
      const a = labels[i].r; const b = labels[j].r;
      const across = Math.min(a.right, b.right) - Math.max(a.left, b.left);
      const down = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (down > 0.5 && across > -2) problems.push(`scale labels "${labels[i].name}" and "${labels[j].name}" touch`);
    }
  }
  return problems;
};

const SWEEP = () => {
  const vw = document.documentElement.clientWidth;
  const header = [...document.querySelectorAll('.topbar > *')]
    .filter((e) => getComputedStyle(e).display !== 'none' && e.getBoundingClientRect().right > vw + 0.5)
    .map((e) => e.className || e.tagName);
  // Tick labels and annotations inside the comparison and sensitivity plots never touch each other.
  const labels = window.chartTexts('#roc-chart svg, #calibration-chart svg, #pr-chart svg, #sens-chart svg');
  return { pageWidth: document.documentElement.scrollWidth, viewport: vw, header, labels, defects: window.defectProblems(), predictor: window.predictorProblems() };
};

const BROWSERS = ['chromium', 'firefox', 'webkit'];
const PAGES = [['', 'light'], ['', 'dark'], ['el/', 'light'], ['el/', 'dark']];

/** Runs fn on a fresh page (its own context: no shared storage) in the given language and theme. */
async function onPage(browser, name, path, theme, fn) {
  const ctx = await browser.newContext({ viewport: { width: 320, height: 900 }, reducedMotion: 'reduce' });
  try {
    await ctx.addInitScript((t) => { try { localStorage.setItem('theme', t); } catch {} }, theme);
    const page = await ctx.newPage();
    await page.clock.install();
    await page.goto((await base()) + path, { waitUntil: 'networkidle' });
    await page.waitForSelector('#sens-chart svg', { timeout: 15000 });
    await page.evaluate(() => document.fonts.ready);
    // The page's CSP forbids eval, so the shared checker is handed to the page by Playwright.
    await page.evaluate(`window.chartTexts = ${CHART_TEXTS}`);
    await page.evaluate(`window.predictorProblems = ${PREDICTOR}`);
    await page.evaluate(`window.defectProblems = ${DEFECTS}`);
    await fn(page, name, `${name} /${path} ${theme}`, path);
  } finally {
    await ctx.close();
  }
}

/** Runs fn on every browser, language and theme in turn (for the shorter test). */
function eachPage(fn) {
  return async () => {
    for (const name of BROWSERS) {
      const browser = await browserFor(name);
      if (!browser) continue;
      for (const [path, theme] of PAGES) await onPage(browser, name, path, theme, fn);
    }
  };
}

async function sweep(page, name, where) {
  const failures = [];
  // The longest coverage notice (two gaps and a combination), open, so its text is swept too.
  for (const [f, v] of [['age', '5'], ['bmi', '40'], ['HbA1c_level', '6.7'], ['blood_glucose_level', '210']]) await page.fill(`#in-${f}`, v);
  await page.check('#in-hypertension');
  await page.check('#in-heart_disease');
  await page.click('.coverage summary');
  assert.equal(await page.locator('.coverage details[open] .coverage-list > li').count(), 3, `${where}: notice open with three items`);
  // The detailed analysis and the sensitivity table open, so their tables and charts are swept too.
  await page.click('#analysis > summary');
  await page.click('#sens-data > summary');
  // The details element's toggle event draws them after the click returns: wait for the third matrix.
  await page.locator('#confusion-charts table.cm').nth(2).waitFor({ state: 'attached', timeout: 10000 });
  assert.equal(await page.locator('#confusion-charts table.cm').count(), 3, `${where}: confusion matrices drawn`);
  for (let width = 320; width <= 1440; width++) {
    await page.setViewportSize({ width, height: 900 });
    if (name === 'chromium' || width % 8 === 0) await page.clock.runFor(250);
    const m = await page.evaluate(SWEEP);
    if (m.pageWidth !== m.viewport) failures.push(`${width}px: page is ${m.pageWidth}px wide`);
    if (m.header.length) failures.push(`${width}px: header past the edge: ${m.header.join(', ')}`);
    if (m.labels.length) failures.push(`${width}px: ${m.labels.join('; ')}`);
    if (m.defects.length) failures.push(`${width}px: ${m.defects.join('; ')}`);
    if (m.predictor.length) failures.push(`${width}px: ${m.predictor.join('; ')}`);
  }
  assert.deepEqual(failures.slice(0, 10), [], `${where} (${failures.length} problems)`);
}


// Each test took 61-136 s in a local run (WebKit in Greek is the slowest), so the 8-minute limit leaves
// more than three times the time needed. Before the split, the whole sweep was one test that took 16
// minutes in CI and 20 minutes locally, against a 20-minute limit.
for (const name of BROWSERS) {
  for (const [path, theme] of PAGES) {
    test(`nothing overflows at any width from 320px to 1440px, and the predictor stays readable (${name}, ${path ? 'Greek' : 'English'}, ${theme})`,
      { skip: !playwright && 'playwright not installed', timeout: 480000 }, async (t) => {
        const browser = await browserFor(name);
        if (!browser) { t.skip(`${name} not installed`); return; }
        await onPage(browser, name, path, theme, sweep);
      });
  }
}

// Confusion matrices in every column width from 200px to 700px, 1px apart, with the page's own table
// code and the real counts: a class name or axis title wraps only when it does not fit on one line.
test('confusion matrix labels wrap only when they must, at any width',
  { skip: !playwright && 'playwright not installed', timeout: 600000 }, eachPage(async (page, name, where, path) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    const failures = await page.evaluate(async (root) => {
      const charts = await import(new URL(`${root}js/compare-charts.js`, document.baseURI));
      const { t } = await import(new URL(`${root}js/i18n.js`, document.baseURI));
      const models = await (await fetch(new URL(`${root}data/models.json`, document.baseURI))).json();
      const host = document.createElement('div');
      host.className = 'confusions';
      document.querySelector('main').append(host);
      const out = [];
      const keys = { 'Logistic Regression': 'lr', 'Random Forest': 'rf', 'Monotone piecewise-linear GAM': 'gam' };
      for (let width = 200; width <= 700; width++) {
        host.style.width = `${width}px`;
        host.style.gridTemplateColumns = '1fr';
        for (const [n, m] of Object.entries(models.metrics)) {
          host.replaceChildren(charts.confusionTable(m.confusion, keys[n], n, { prediction: t('Model prediction'), actual: t('Actual class') }));
          const problems = window.defectProblems().filter((p) => p.startsWith('confusion'));
          if (problems.length) out.push(`${width}px ${n}: ${problems.join('; ')}`);
        }
      }
      host.remove();
      return out;
    }, path ? '../' : '');
    assert.deepEqual(failures.slice(0, 10), [], `${where} (${failures.length} problems)`);
  }));
