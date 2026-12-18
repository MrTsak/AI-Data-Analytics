// The sensitivity curves (web/js/sensitivity-data.js) against the production evaluators, and the section
// in the browser: annotations, current value, cache, keyboard, accessibility, no requests or storage.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as S from '../../web/js/sensitivity-data.js';
import { DEFAULT_PROFILE, predictGAM, predictLR, predictRF, vectorize } from '../../web/js/models.js';

const data = (f) => JSON.parse(readFileSync(new URL(`../../web/data/${f}`, import.meta.url)));
const models = { lr: data('model_lr.json'), rf: data('model_rf.json'), gam: data('model_gam.json') };
const coverage = data('coverage.json');
const form = data('form.json');
const RANGE = { blood_glucose_level: [form.numeric.blood_glucose_level.min, form.numeric.blood_glucose_level.max], HbA1c_level: [form.numeric.HbA1c_level.min, form.numeric.HbA1c_level.max] };
const FEATURES = Object.keys(RANGE);

// Profiles: the default, the two reported scenarios, and random ones across the form's ranges.
function profiles() {
  const out = [DEFAULT_PROFILE,
    { ...DEFAULT_PROFILE, age: 42, bmi: 27.3, HbA1c_level: 5.5, blood_glucose_level: 210 },
    { ...DEFAULT_PROFILE, age: 51, bmi: 31.9, HbA1c_level: 6.7, blood_glucose_level: 210 }];
  let seed = 7;
  const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  const smoking = ['No Info', 'never', 'former', 'current', 'not current', 'ever'];
  for (let i = 0; i < 12; i++) {
    out.push({ gender: rnd() < 0.5 ? 'Female' : 'Male', age: Math.round(rnd() * 80), bmi: Math.round((12 + rnd() * 40) * 10) / 10,
      HbA1c_level: Math.round((3.5 + rnd() * 5.5) * 10) / 10, blood_glucose_level: Math.round(80 + rnd() * 220),
      smoking_history: smoking[Math.floor(rnd() * 6)], hypertension: rnd() < 0.3 ? 1 : 0, heart_disease: rnd() < 0.2 ? 1 : 0 });
  }
  return out;
}

const at = (fn, model, p, f, x) => fn(model, vectorize(model.features, { ...p, [f]: x }));

test('the Random Forest curve equals the predictor at every selectable and typed value', () => {
  for (const p of profiles()) {
    for (const f of FEATURES) {
      const [lo, hi] = RANGE[f];
      const c = S.computeCurves(models, p, f, lo, hi);
      const typed = f === 'blood_glucose_level' ? [155.5, 157.9, 158.5, 200.5, 209.99, 210.01, 219.99] : [5.65, 6.65, 6.7, 6.75, 6.8, 6.61];
      for (const x of [...c.grid, ...typed]) {
        assert.equal(S.rfFromSegments(c.segments, c.thresholds, x), at(predictRF, models.rf, p, f, x), `${f} ${x}`);
      }
    }
  }
});

test('Random Forest segments come from the exported thresholds, with the float32 comparison', () => {
  for (const f of FEATURES) {
    const [lo, hi] = RANGE[f];
    const t = S.rfThresholds(models.rf, f, lo, hi);
    const fi = models.rf.features.indexOf(f);
    const all = new Set(models.rf.trees.flatMap((tree) => tree.t.filter((_, n) => tree.f[n] === fi)).filter((v) => v > lo && v < hi));
    assert.deepEqual(t, [...all].sort((a, b) => a - b));
    const seg = S.rfSegments(models.rf, DEFAULT_PROFILE, f, lo, hi);
    assert.equal(seg.length, t.length + 1);
    assert.equal(seg[0].x1, lo);
    assert.equal(seg.at(-1).x2, hi);
    seg.forEach((s, i) => { if (i) assert.equal(s.x1, seg[i - 1].x2, 'segments meet exactly at a threshold'); });
  }
  // HbA1c 6.7 and 6.8 lie on either side of the split at 6.70000005 (sklearn compares float32 x <= t).
  const t = S.rfThresholds(models.rf, 'HbA1c_level', 3.5, 9);
  const split = t.find((v) => v > 6.69 && v < 6.71);
  assert.ok(split > 6.7 && Math.fround(6.7) <= split && Math.fround(6.8) > split);
  assert.equal(S.rfSegmentIndex(t, 6.8), S.rfSegmentIndex(t, 6.7) + 1);
  // Glucose 210 is itself a threshold: 210 belongs to the lower segment, 211 to the next.
  const g = S.rfThresholds(models.rf, 'blood_glucose_level', 80, 300);
  assert.ok(g.includes(210));
  assert.equal(S.rfSegmentIndex(g, 211), S.rfSegmentIndex(g, 210) + 1);
});

test('the largest one-step change uses the form increments and is not the threshold jump itself', () => {
  const c = S.computeCurves(models, DEFAULT_PROFILE, 'blood_glucose_level', 80, 300);
  assert.equal(c.grid.length, 221);
  assert.deepEqual([c.steps.rf.from, c.steps.rf.to], [210, 211]);
  const r = (x) => at(predictRF, models.rf, DEFAULT_PROFILE, 'blood_glucose_level', x);
  assert.equal(c.steps.rf.change, r(211) - r(210));
  const h = S.computeCurves(models, DEFAULT_PROFILE, 'HbA1c_level', 3.5, 9);
  assert.equal(h.grid.length, 56);
  for (const k of ['lr', 'rf', 'gam']) assert.ok(Math.abs(h.steps[k].to - h.steps[k].from - 0.1) < 1e-9);
});

test('Logistic Regression and GAM curves are the production evaluators on a fine grid with every knot and recorded value', () => {
  for (const p of profiles().slice(0, 5)) {
    for (const f of FEATURES) {
      const [lo, hi] = RANGE[f];
      const c = S.computeCurves(models, p, f, lo, hi, coverage.lab[f].values);
      const xs = c.gam.map((d) => d.x);
      for (const k of S.gamKnots(models.gam, f).filter((v) => v >= lo && v <= hi)) assert.ok(xs.includes(k), `knot ${k}`);
      for (const v of coverage.lab[f].values) assert.ok(xs.includes(v), `recorded ${v}`);
      assert.ok(Math.max(...xs.slice(1).map((x, i) => x - xs[i])) <= S.SAMPLE_STEP[f] + 1e-9);
      for (let i = 0; i < xs.length; i += 37) {
        assert.equal(c.gam[i].y, at(predictGAM, models.gam, p, f, xs[i]));
        assert.equal(c.lr[i].y, at(predictLR, models.lr, p, f, xs[i]));
      }
    }
  }
});

test('the GAM curve never decreases as glucose or HbA1c rises', () => {
  for (const p of profiles()) {
    for (const f of FEATURES) {
      const [lo, hi] = RANGE[f];
      const { gam } = S.computeCurves(models, p, f, lo, hi);
      for (let i = 1; i < gam.length; i++) assert.ok(gam[i].y >= gam[i - 1].y, `${f} ${gam[i].x}`);
    }
  }
});

test('the cache key ignores the varied input and follows every held one', () => {
  const p = { ...DEFAULT_PROFILE };
  assert.equal(S.heldKey({ ...p, blood_glucose_level: 200 }, 'blood_glucose_level'), S.heldKey(p, 'blood_glucose_level'));
  for (const [k, v] of Object.entries({ age: 43, bmi: 30, HbA1c_level: 6.1, gender: 'Male', smoking_history: 'never', hypertension: 1, heart_disease: 1 })) {
    assert.notEqual(S.heldKey({ ...p, [k]: v }, 'blood_glucose_level'), S.heldKey(p, 'blood_glucose_level'), k);
  }
  assert.notEqual(S.heldKey(p, 'HbA1c_level'), S.heldKey(p, 'blood_glucose_level'));
});

// ---------- in the browser ----------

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

const STATE = () => {
  const chart = document.querySelector('#sens-chart');
  const svg = chart.querySelector('svg');
  return {
    feature: chart.dataset.feature,
    current: Number(chart.dataset.current),
    computations: Number(document.getElementById('sensitivity').dataset.computations),
    label: svg.getAttribute('aria-label'),
    role: svg.getAttribute('role'),
    recorded: chart.querySelectorAll('g.mark-recorded path').length,
    isolated: chart.querySelectorAll('g.mark-isolated path').length,
    gaps: chart.querySelectorAll('g.mark-gap rect').length,
    current_rules: chart.querySelectorAll('g.mark-current line').length,
    rf_paths: chart.querySelectorAll('g.curve-rf path').length,
    markers: ['lr', 'rf', 'gam'].map((k) => chart.querySelectorAll(`g.marker-${k} path`).length),
    legend: [...document.querySelectorAll('#sens-legend .legend-item')].map((e) => e.dataset.mark || e.dataset.key),
    // I5C-3B-1: the coverage legend under the chart.
    coverage: [...document.querySelectorAll('#sens-coverage-legend .legend-item')].map((e) => e.dataset.mark),
    rows: [...document.querySelectorAll('#sens-table tr[data-x], #sens-table tbody[data-x]')].map((r) => Number(r.dataset.x)),
    held: document.getElementById('sens-held').textContent,
  };
};

test('the sensitivity section follows the predictor, caches curves and is accessible',
  { skip: !playwright && 'playwright not installed', timeout: 600000 }, async () => {
    const server = await serve();
    const base = `http://localhost:${server.address().port}${PREFIX}`;
    const browsers = await launchAll();
    try {
      for (const [name, browser] of browsers) {
        for (const path of ['', 'el/']) {
          for (const theme of ['light', 'dark']) {
            const where = `${name} /${path} ${theme}`;
            if (process.env.DEBUG_SENS) console.log('#', where);
            const ctx = await browser.newContext({ viewport: { width: 1280, height: 900 } });
            await ctx.addInitScript((t) => { try { localStorage.setItem('theme', t); } catch {} }, theme);
            const page = await ctx.newPage();
            const errors = [];
            page.on('pageerror', (e) => errors.push(e.message));
            page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
            await page.goto(base + path, { waitUntil: 'networkidle' });
            await page.waitForSelector('#sens-chart svg');
            const requests = [];
            page.on('request', (r) => requests.push(r.url()));
            const storage = await page.evaluate(() => JSON.stringify(Object.keys(localStorage)));

            let s = await page.evaluate(STATE);
            assert.equal(s.feature, 'blood_glucose_level', where);
            assert.equal(s.current, 140, `${where}: current value is the predictor's`);
            assert.equal(s.role, 'img');
            assert.equal(s.recorded, coverage.lab.blood_glucose_level.values.length, `${where}: one tick per recorded value`);
            assert.equal(s.isolated, 1, `${where}: glucose 158 is marked as isolated`);
            const gGaps = coverage.lab.blood_glucose_level.gaps.filter((g) => g.status === 'transition');
            assert.equal(s.gaps, gGaps.length, `${where}: transition gaps shaded`);
            assert.equal(s.current_rules, 1);
            assert.equal(s.rf_paths, S.rfThresholds(models.rf, 'blood_glucose_level', 80, 300).length + 1, `${where}: one path per forest segment (no connecting lines)`);
            assert.deepEqual(s.markers, [1, 1, 1], `${where}: one shape per model at the current value`);
            assert.deepEqual(s.legend, ['lr', 'rf', 'gam', 'current', 'inspect']);
            assert.deepEqual(s.coverage, ['pair', 'unrecorded', 'gap', 'isolated'], `${where}: coverage legend (18 of 18 recorded together at HbA1c 5.7)`);
            assert.deepEqual(s.rows, [140, ...gGaps.flatMap((g) => [g.lo, g.hi])], `${where}: table rows (current value, gap ends)`);
            assert.match(s.label, /Logistic|Λογιστική/);

            // Moving the varied input only moves the current value: no recomputation.
            const before = s.computations;
            await page.fill('#in-blood_glucose_level', '210');
            s = await page.evaluate(STATE);
            assert.equal(s.current, 210, where);
            assert.equal(s.computations, before, `${where}: curves reused`);
            assert.equal(s.rows[0], 210);
            // A held input changes the curves.
            await page.fill('#in-age', '60');
            s = await page.evaluate(STATE);
            assert.equal(s.computations, before + 1, `${where}: curves recomputed for new held inputs`);
            assert.match(s.held, /60/);
            // Back to a previous held profile: served from the cache.
            await page.fill('#in-age', '42');
            s = await page.evaluate(STATE);
            assert.equal(s.computations, before + 1, `${where}: cached curves reused`);

            // Keyboard: the toggle is a radio group; arrow keys switch to HbA1c.
            await page.focus('input[name="sens-feature"][value="blood_glucose_level"]');
            await page.keyboard.press('ArrowRight');
            s = await page.evaluate(STATE);
            assert.equal(s.feature, 'HbA1c_level', `${where}: arrow key switches the varied input`);
            const hGaps = coverage.lab.HbA1c_level.gaps.filter((g) => g.status === 'transition');
            assert.equal(s.isolated, 0, `${where}: no isolated HbA1c value`);
            assert.equal(s.gaps, hGaps.length, `${where}: HbA1c transition gaps shaded`);
            assert.equal(s.recorded, coverage.lab.HbA1c_level.values.length);
            assert.deepEqual(s.legend, ['lr', 'rf', 'gam', 'current', 'inspect']);
            // Glucose is 210 here (set above): no recorded HbA1c value occurs with it, so only hollow heads.
            assert.deepEqual(s.coverage, ['single', 'unrecorded', 'gap'], `${where}: HbA1c coverage legend (0 of 18 recorded together with glucose 210)`);
            assert.deepEqual(s.rows, [5.7, ...hGaps.flatMap((g) => [g.lo, g.hi])], `${where}: HbA1c table rows`);

            // The disclosure opens with the keyboard and holds a table with header cells.
            await page.focus('#sens-data > summary');
            await page.keyboard.press('Enter');
            assert.equal(await page.evaluate(() => document.getElementById('sens-data').open), true, `${where}: disclosure opens`);
            assert.ok(await page.locator('#sens-table table th[scope]').count() >= 4);

            // The predictor link moves focus to the section heading. The page scrolls smoothly; on a loaded
            // machine WebKit can still be animating a scroll when the test presses the mouse, so the link
            // moves away before the button is released and no click reaches it. Instant scrolling removes
            // that race without changing what the link does.
            await page.evaluate(() => { document.documentElement.style.scrollBehavior = 'auto'; });
            await page.click('.sens-link a');
            await page.waitForFunction(() => document.activeElement?.id === 'sensitivity-h');

            assert.deepEqual(requests.filter((u) => !u.startsWith(base)), [], `${where}: no requests elsewhere`);
            assert.deepEqual(requests, [], `${where}: no requests at all after load`);
            assert.equal(await page.evaluate(() => JSON.stringify(Object.keys(localStorage))), storage, `${where}: nothing stored`);
            assert.equal(await page.evaluate(() => sessionStorage.length), 0);
            assert.deepEqual(errors, [], where);
            await ctx.close();
          }
        }
      }
    } finally {
      for (const [, b] of browsers) await b.close();
      server.close();
    }
  });

test('sensitivity updates stay fast on a phone-sized screen', { skip: !playwright && 'playwright not installed', timeout: 120000 }, async () => {
  const server = await serve();
  const browsers = await launchAll();
  try {
    for (const [name, browser] of browsers) {
      const page = await browser.newPage({ viewport: { width: 375, height: 800 } });
      await page.goto(`http://localhost:${server.address().port}${PREFIX}`, { waitUntil: 'networkidle' });
      await page.waitForSelector('#sens-chart svg');
      // Median time of one input event (predictor and sensitivity redraw), moving the varied input and a held one.
      const times = await page.evaluate(async () => {
        const g = document.getElementById('in-blood_glucose_level');
        const a = document.getElementById('in-age');
        const time = (el, v) => { const t0 = performance.now(); el.value = v; el.dispatchEvent(new Event('input')); return performance.now() - t0; };
        const varied = []; const held = [];
        for (let i = 0; i < 15; i++) varied.push(time(g, String(120 + i)));
        for (let i = 0; i < 6; i++) held.push(time(a, String(30 + i)));
        const median = (x) => x.sort((p, q) => p - q)[Math.floor(x.length / 2)];
        return { varied: median(varied), held: median(held) };
      });
      console.log(`# ${name} 375px: varied input ${times.varied.toFixed(1)}ms, held input ${times.held.toFixed(1)}ms`);
      assert.ok(times.varied < 150, `${name}: varied-input update ${times.varied}ms`);
      assert.ok(times.held < 250, `${name}: held-input update ${times.held}ms`);
      await page.close();
    }
  } finally {
    for (const [, b] of browsers) await b.close();
    server.close();
  }
});
