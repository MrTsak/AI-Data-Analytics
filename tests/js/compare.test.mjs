// The comparison section and the detailed analysis in the browser: values match the exported data, no
// model is marked as best, the confusion matrices share one colour scale with readable text, the
// disclosure works from the keyboard, and theme and language switching keep everything consistent.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

const data = (f) => JSON.parse(readFileSync(new URL(`../../web/data/${f}`, import.meta.url)));
const models = data('models.json');
const curves = data('curves.json');
const importance = data('importance.json');
const NAMES = models.models;
const KEYS = NAMES.map((n) => models.keys[n]);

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


const READ = () => {
  const n = (s) => Number(s.replace(/\s/g, '').replace('−', '-').replace(',', '.'));
  const rgb = (s) => s.match(/[\d.]+/g).slice(0, 3).map(Number);
  const lum = ([r, g, b]) => [r, g, b].map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; })
    .reduce((a, v, i) => a + v * [0.2126, 0.7152, 0.0722][i], 0);
  const contrast = (a, b) => { const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); };
  const primary = [...document.querySelectorAll('#metrics-table tbody tr')].map((tr) => ({
    metric: tr.dataset.metric, values: [...tr.querySelectorAll('td')].map((td) => n(td.textContent)),
    sr: tr.querySelector('th .sr-only')?.textContent ?? '', arrow: tr.querySelector('th .direction')?.textContent.trim() }));
  const full = [...document.querySelectorAll('#full-metrics tbody')].map((tb) => ({
    metric: tb.dataset.metric,
    rows: [...tb.querySelectorAll('tr[data-key]')].map((tr) => {
      const [v, ci] = [...tr.querySelectorAll('td')].map((td) => td.textContent);
      return { key: tr.dataset.key, value: n(v), ci: ci.split('–').map(n) };
    }) }));
  const cells = [...document.querySelectorAll('table.cm td[data-count]')].map((td) => {
    const cs = getComputedStyle(td);
    return { key: td.closest('table').dataset.key, count: Number(td.dataset.count), share: Number(td.dataset.share),
      text: td.textContent, bg: cs.backgroundColor, contrast: contrast(rgb(cs.color), rgb(cs.backgroundColor)),
      bgLum: lum(rgb(cs.backgroundColor)) };
  });
  return {
    lang: document.documentElement.lang,
    theme: document.documentElement.dataset.theme,
    best: document.querySelectorAll('.best, [data-best], [aria-current]').length,
    header: [...document.querySelectorAll('#metrics-table thead th[data-key]')].map((th) => th.dataset.key),
    key: [...document.querySelectorAll('#model-key li')].map((li) => li.dataset.key),
    primary, full, cells,
    marks: Object.fromEntries(['roc-chart', 'calibration-chart', 'importance-chart', 'pr-chart'].map((id) => [id,
      ['lr', 'rf', 'gam'].map((k) => document.querySelectorAll(`#${id} svg g.curve-${k} path, #${id} svg g.range-${k} line, #${id} svg g.range-${k} path`).length
        + document.querySelectorAll(`#${id} svg g.marker-${k} path, #${id} svg g.marker-${k} circle`).length)])),
    markerShapes: ['lr', 'rf', 'gam'].map((k) => document.querySelector(`#roc-chart svg g.marker-${k} path`)?.getAttribute('d')?.slice(0, 12) ?? ''),
    open: document.getElementById('analysis').open,
    prSvg: !!document.querySelector('#pr-chart svg'),
    defs: document.querySelectorAll('#definitions dt').length,
    // Plain numeric texts in the ROC and PR charts are the tick labels (y axis, then x axis).
    ticks: ['roc-chart', 'pr-chart'].map((id) => [...document.querySelectorAll(`#${id} svg text`)]
      .map((t) => t.textContent.trim()).filter((x) => /^[\d.,]+$/.test(x)).map(n)),
  };
};

test('comparison values, confusion matrices and the detailed disclosure',
  { skip: !playwright && 'playwright not installed', timeout: 600000 }, async () => {
    const server = await serve();
    const base = `http://localhost:${server.address().port}${PREFIX}`;
    const browsers = await launchAll();
    try {
      for (const [name, browser] of browsers) {
        const ctx = await browser.newContext({ viewport: { width: 1280, height: 900 } });
        const page = await ctx.newPage();
        const errors = [];
        page.on('pageerror', (e) => errors.push(e.message));
        page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
        for (const path of ['', 'el/']) {
          await page.goto(base + path, { waitUntil: 'networkidle' });
          await page.waitForSelector('#importance-chart svg');
          for (const theme of ['light', 'dark']) {
            if ((await page.evaluate(() => document.documentElement.dataset.theme || 'light')) !== theme) await page.click('.theme-toggle');
            const where = `${name} /${path} ${theme}`;
            // The detailed analysis opens from the keyboard and draws its charts then.
            if (!(await page.evaluate(() => document.getElementById('analysis').open))) {
              await page.focus('#analysis > summary');
              await page.keyboard.press('Enter');
            }
            await page.waitForSelector('#pr-chart svg');
            const s = await page.evaluate(READ);
            assert.equal(s.lang, path ? 'el' : 'en', where);
            assert.equal(s.theme || 'light', theme, where);
            assert.equal(s.best, 0, `${where}: no model is marked as best`);
            assert.deepEqual(s.header, KEYS, where);
            assert.deepEqual(s.key, KEYS, where);

            // Primary table: ROC-AUC, recall, precision, Brier score, log loss, each with its direction.
            assert.deepEqual(s.primary.map((r) => r.metric), ['auc', 'recall', 'precision', 'brier', 'log_loss'], where);
            for (const r of s.primary) {
              assert.deepEqual(r.values, NAMES.map((nm) => Number(models.metrics[nm][r.metric].toFixed(3))), `${where} ${r.metric}`);
              assert.equal(r.arrow, ['brier', 'log_loss'].includes(r.metric) ? '↓' : '↑', `${where} ${r.metric} direction`);
              assert.ok(r.sr.length > 3, `${where} ${r.metric}: direction stated for screen readers`);
            }
            // Detailed table: every metric with its bootstrap interval; average precision from curves.json.
            assert.deepEqual(s.full.map((g) => g.metric), ['auc', 'average_precision', 'recall', 'precision', 'f1', 'accuracy', 'brier', 'log_loss', 'ece'], where);
            for (const g of s.full) {
              assert.deepEqual(g.rows.map((r) => r.key), KEYS, where);
              g.rows.forEach((r, i) => {
                const nm = NAMES[i];
                const v = g.metric === 'average_precision' ? curves.models[nm].average_precision : models.metrics[nm][g.metric];
                assert.equal(r.value, Number(v.toFixed(3)), `${where} ${g.metric} ${r.key}`);
                const ci = models.bootstrap.ci95[nm][g.metric === 'average_precision' ? 'pr_auc' : g.metric];
                assert.deepEqual(r.ci, ci.map((x) => Number(x.toFixed(3))), `${where} ${g.metric} ${r.key} interval`);
              });
            }
            for (const nm of NAMES) assert.ok(Math.abs(curves.models[nm].average_precision - models.metrics[nm].pr_auc) < 1e-6);

            // Confusion matrices: counts and the share of the actual class, from models.json.
            assert.equal(s.cells.length, 12, where);
            KEYS.forEach((k, i) => {
              const cm = models.metrics[NAMES[i]].confusion;
              const mine = s.cells.filter((c) => c.key === k);
              assert.deepEqual(mine.map((c) => c.count), cm.flat(), `${where} ${k} counts`);
              mine.forEach((c, j) => {
                const row = cm[Math.floor(j / 2)];
                assert.equal(c.share, c.count / (row[0] + row[1]));
              });
            });
            // One shared colour scale: the shade depends only on the share, so luminance moves in one
            // direction as the share grows, across all three tables.
            const byShare = [...s.cells].sort((a, b) => a.share - b.share);
            const dir = Math.sign(byShare.at(-1).bgLum - byShare[0].bgLum);
            assert.notEqual(dir, 0, `${where}: shading varies`);
            for (let i = 1; i < byShare.length; i++) {
              assert.ok(dir * (byShare[i].bgLum - byShare[i - 1].bgLum) >= -1e-9, `${where}: shading follows the share (${byShare[i].share})`);
            }
            for (const c of s.cells) assert.ok(c.contrast >= 4.5, `${where}: text contrast ${c.contrast.toFixed(2)} in ${c.key} ${c.count}`);

            // Identity marks: every chart draws the three models.
            for (const [id, counts] of Object.entries(s.marks)) counts.forEach((v, i) => assert.ok(v > 0, `${where}: ${id} has ${KEYS[i]} marks`));
            assert.equal(new Set(s.markerShapes).size, 3, `${where}: three distinct marker shapes`);
            assert.equal(s.defs, 9, `${where}: definitions`);
            // Axis labels show their exact values (no 0.25 printed as "0.3").
            for (const ticks of s.ticks) assert.deepEqual(ticks, [0, 0.2, 0.4, 0.6, 0.8, 1, 0, 0.2, 0.4, 0.6, 0.8, 1], `${where}: tick labels`);
          }
          // The disclosure closes from the keyboard too.
          await page.focus('#analysis > summary');
          await page.keyboard.press('Enter');
          assert.equal(await page.evaluate(() => document.getElementById('analysis').open), false, `${name}: disclosure closes`);
        }
        assert.deepEqual(errors, [], name);
        await ctx.close();
      }
    } finally {
      for (const [, b] of browsers) await b.close();
      server.close();
    }
  });

test('importance: eight inputs per model with smoking grouped, ranges around the means', () => {
  assert.equal(Object.keys(importance.inputs).length, 8);
  assert.equal(importance.inputs.smoking_history.length, 5);
  for (const nm of NAMES) {
    assert.equal(importance.models[nm].baseline_auc, Number(models.metrics[nm].auc.toFixed(6)));
    for (const k of Object.keys(importance.inputs)) {
      const r = importance.models[nm].inputs[k];
      assert.ok(r.p2_5 <= r.mean && r.mean <= r.p97_5, `${nm} ${k}`);
    }
  }
});
