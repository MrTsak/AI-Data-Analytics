// I5C-3B-1 regression tests (updated in I5C-3B-2 for the approved wording and order) for the sensitivity section: training coverage rail and joint laboratory
// coverage, the constant-model step text, overlapping curves and markers, and the content hierarchy.
//  - Joint coverage comes from coverage.json with the predictor's exact-match pair lookup; the audit
//    reference cases are checked against an independent reading of the metadata.
//  - "No change across selectable values" only when every evaluator output on the grid is equal.
//  - Curves and markers keep their exact positions (no offsets); RF stays horizontal segments.
//  - Coincident curves and markers keep a visible part of each model (pixel check, Chromium).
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
const G = 'blood_glucose_level';
const H = 'HbA1c_level';
const RANGE = { [G]: [form.numeric[G].min, form.numeric[G].max], [H]: [form.numeric[H].min, form.numeric[H].max] };
const PREDICT = { lr: predictLR, rf: predictRF, gam: predictGAM };
const at = (k, p, f, x) => PREDICT[k](models[k], vectorize(models[k].features, { ...p, [f]: x }));

// An independent reading of the pair metadata: the key is "HbA1c|glucose" with JavaScript's shortest
// round-trip decimal strings (coverage.json pairs.key).
const together = (hba1c, glucose) => Object.hasOwn(coverage.pairs.counts, `${String(hba1c)}|${String(glucose)}`);
const independentCount = (feature, held) => coverage.lab[feature].values
  .filter((x) => (feature === G ? together(held, x) : together(x, held))).length;

// The I5C-3A audit reference cases: [varied input, held value of the other lab input, expected count].
const REFERENCE = [[G, 5.7, 18], [G, 7.0, 13], [G, 4.0, 13], [G, 6.7, 0], [H, 140, 18], [H, 158, 12], [H, 220, 13], [H, 210, 0]];

test('joint coverage: the audit reference cases, read from the metadata with the exact-match lookup', () => {
  assert.equal(coverage.pairs.key, 'canonical HbA1c|blood glucose (shortest round-trip decimals, exact match)');
  for (const [f, held, expected] of REFERENCE) {
    const j = S.jointCoverage(coverage, f, held);
    assert.equal(j.total, coverage.lab[f].values.length, `${f} ${held}: total`);
    assert.equal(j.count, independentCount(f, held), `${f} ${held}: equals an independent reading of coverage.json`);
    assert.equal(j.count, expected, `${f} ${held}: audit reference ${expected}/18`);
    assert.deepEqual(j.values.map((v) => v.x), coverage.lab[f].values, `${f} ${held}: every recorded value, in order, unmoved`);
    assert.equal(j.values.filter((v) => v.together).length, j.count);
  }
});

test('joint coverage: zero pairs is a result, not missing metadata; values are never rounded', () => {
  for (const [f, held] of [[G, 6.7], [H, 210]]) {
    const j = S.jointCoverage(coverage, f, held);
    assert.equal(j.count, 0);
    assert.equal(j.total, 18);
    assert.equal(j.values.length, 18);
    assert.ok(j.values.every((v) => v.together === false));
  }
  // A held value next to a recorded one is not moved onto it: 5.7 is recorded, 5.71 and 5.69 are not.
  assert.equal(S.jointCoverage(coverage, G, 5.7).count, 18);
  assert.equal(S.jointCoverage(coverage, G, 5.71).count, 0);
  assert.equal(S.jointCoverage(coverage, G, 5.69).count, 0);
  assert.throws(() => S.jointCoverage(coverage, 'age', 40), RangeError);
});

test('a model is constant only when every evaluator output on the selectable grid is exactly equal', () => {
  assert.equal(S.isConstant([1, 1, 1]), true);
  assert.equal(S.isConstant([0, 0]), true);
  // A nonzero change that rounds to 0.0 pp is not a constant model.
  assert.equal(S.isConstant([0.5, 0.5 + 1e-7, 0.5 + 1e-7]), false);
  assert.equal(S.isConstant([0.3, 0.3, 0.30000000000000004]), false);
  const profiles = [DEFAULT_PROFILE, ...[[7.0, 158], [6.7, 140], [5.7, 210], [4.0, 220], [9.0, 300], [3.5, 80]]
    .map(([h, g]) => ({ ...DEFAULT_PROFILE, [H]: h, [G]: g }))];
  let constants = 0;
  for (const p of profiles) {
    for (const f of [G, H]) {
      const [lo, hi] = RANGE[f];
      const c = S.computeCurves(models, p, f, lo, hi);
      for (const k of ['lr', 'rf', 'gam']) {
        const direct = c.grid.map((x) => at(k, p, f, x));
        assert.equal(c.constant[k], direct.every((v) => v === direct[0]), `${f} ${p[H]}/${p[G]} ${k}: constant flag = direct evaluator outputs`);
        // The largest-step calculation itself is unchanged.
        assert.deepEqual(c.steps[k], S.largestStep(direct, c.grid), `${f} ${p[H]}/${p[G]} ${k}: largest step`);
        if (c.constant[k]) constants += 1;
      }
    }
  }
  assert.ok(constants > 0, 'at least one constant case is exercised');
  // The audited case: with HbA1c 7.0 the forest gives exactly 1 at every selectable glucose value.
  const c = S.computeCurves(models, { ...DEFAULT_PROFILE, [H]: 7.0, [G]: 158 }, G, ...RANGE[G]);
  assert.deepEqual(c.constant, { lr: false, rf: true, gam: false });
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
const skip = !playwright && 'playwright not installed';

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

async function browserFor(name) {
  try { return await playwright[name].launch(); } catch (e) {
    if (name === 'chromium' || process.env.REQUIRE_ALL_BROWSERS) throw e;
    return null;
  }
}

const W = {
  en: {
    joint: (n, l, v) => `${n} of 18 recorded values occur with ${l} ${v} in the training data.`,
    none: (l, v) => `No recorded values occur with ${l} ${v} in the training data.`,
    note: 'A recorded pair does not establish coverage of the entire input profile.',
    a4: 'Training observations exist only at the marked laboratory values. No observations exist between consecutive recorded values.',
    constant: 'No change across selectable values',
    a2: 'Random Forest steps within data gaps reflect algorithmic split positions, not observed transition points.',
    lab: { [G]: ['HbA1c', (v) => `${v.toFixed(1)}%`], [H]: ['blood glucose', (v) => `${v} mg/dL`] },
  },
  el: {
    joint: (n, l, v) => `Στα δεδομένα εκπαίδευσης, ${n} από τις 18 καταγεγραμμένες τιμές συνυπάρχουν με ${l} ${v}.`,
    none: (l, v) => `Καμία καταγεγραμμένη τιμή δεν συνυπάρχει με ${l} ${v} στα δεδομένα εκπαίδευσης.`,
    note: 'Η καταγραφή ενός συνδυασμού τιμών δεν συνεπάγεται κάλυψη όλων των τιμών εισόδου.',
    a4: 'Παρατηρήσεις στα δεδομένα εκπαίδευσης υπάρχουν μόνο στις επισημασμένες εργαστηριακές τιμές. Μεταξύ διαδοχικών καταγεγραμμένων τιμών δεν υπάρχουν παρατηρήσεις.',
    constant: 'Καμία μεταβολή μεταξύ των επιλέξιμων τιμών',
    a2: 'Οι μεταβάσεις του Random Forest στα κενά δεδομένων αντιστοιχούν σε σημεία διαχωρισμού του αλγορίθμου και όχι σε παρατηρημένα σημεία μετάβασης.',
    lab: { [G]: ['HbA1c', (v) => `${v.toFixed(1).replace('.', ',')}%`], [H]: ['γλυκόζη αίματος', (v) => `${v} mg/dL`] },
  },
};

// The approved component order (one logical DOM order for every width). I5C-3B-2: the inspector directly
// under the chart; the isolated-value explanation inside the model-behaviour disclosure.
const ORDER = ['#sensitivity-h', '.sens-head > p', '#sens-controls', '#sens-held-lab', '#sens-fixed', '#sens-guide', '#sens-legend',
  '#sens-chart', '#sens-inspect', '#sens-coverage-legend', '#sens-joint', '#sens-steps-note', '#sens-explain', '#sens-isolated', '#sens-data'];

const READ = () => {
  const chart = document.querySelector('#sens-chart');
  const svg = chart.querySelector('svg');
  const num = (s) => s.match(/-?\d+(\.\d+)?/g).map(Number);
  const translate = (e) => { const m = e.getAttribute('transform')?.match(/translate\(([-\d.]+),\s*([-\d.]+)\)/); return m ? [Number(m[1]), Number(m[2])] : null; };
  const markers = Object.fromEntries(['lr', 'rf', 'gam'].map((k) => {
    const p = svg.querySelector(`g.marker-${k} path`);
    const b = p.getBBox(); const [x, y] = translate(p);
    return [k, { x, y, w: b.width, h: b.height, box: [x + b.x, y + b.y, x + b.x + b.width, y + b.y + b.height] }];
  }));
  const groups = [...svg.querySelectorAll(':scope > g')].map((g) => g.getAttribute('class') || '');
  return {
    feature: chart.dataset.feature,
    label: svg.getAttribute('aria-label'),
    width: Number(svg.getAttribute('width')), height: Number(svg.getAttribute('height')),
    feet: [...svg.querySelectorAll('g.mark-recorded path')].map((p) => { const n = num(p.getAttribute('d')); return { foot: n[0], footY: n[1], top: n[2], topY: n[3] }; }),
    pair: [...svg.querySelectorAll('g.mark-pair circle')].map((c) => Number(c.getAttribute('cx'))),
    single: [...svg.querySelectorAll('g.mark-single circle')].map((c) => Number(c.getAttribute('cx'))),
    rail: svg.querySelectorAll('g.mark-rail line').length,
    rf: [...svg.querySelectorAll('g.curve-rf path')].map((p) => num(p.getAttribute('d'))),
    lr: num(svg.querySelector('g.curve-lr path').getAttribute('d')),
    current: Number(svg.querySelector('g.mark-current line').getAttribute('x1')),
    markers,
    order: { curves: ['rf', 'gam', 'lr'].map((k) => groups.findIndex((c) => c.includes(`curve-${k}`))), markers: ['rf', 'gam', 'lr'].map((k) => groups.findIndex((c) => c.includes(`marker-${k}`))) },
    joint: { text: document.getElementById('sens-joint').textContent, count: Number(document.getElementById('sens-joint').dataset.count), note: document.getElementById('sens-joint-note').textContent },
    iso: { hidden: document.getElementById('sens-isolated').hidden, inExplain: !!document.getElementById('sens-isolated').closest('#sens-explain') },
    lab: document.getElementById('sens-held-lab').textContent,
    steps: [...document.querySelectorAll('#sens-table .steps td')].map((t) => t.textContent),
    live: document.querySelectorAll('#sensitivity [aria-live], #sensitivity [role="status"], #sensitivity [role="alert"]').length,
    names: [...document.querySelectorAll('#sens-legend .model-name')].map((e) => Math.round(e.getBoundingClientRect().width)),
    overflow: { page: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      section: [...document.querySelectorAll('#sensitivity *')].filter((e) => e.getClientRects().length && e.getBoundingClientRect().right > document.documentElement.clientWidth + 0.5)
        .map((e) => `${e.tagName}.${e.getAttribute('class')} ${Math.round(e.getBoundingClientRect().right)}`) },
  };
};

async function setProfile(page, hba1c, glucose, feature) {
  await page.fill('#in-HbA1c_level', String(hba1c));
  await page.fill('#in-blood_glucose_level', String(glucose));
  // An in-page click on the (visually hidden) radio: the same change event as a user's choice, without a
  // pointer click that can miss under heavy load.
  await page.evaluate((f) => { const r = document.querySelector(`input[name="sens-feature"][value="${f}"]`); if (!r.checked) r.click(); }, feature);
  await page.waitForFunction(([f, h, g]) => document.querySelector('#sens-chart')?.dataset.feature === f
    && Number(document.querySelector('#sens-chart').dataset.current) === (f === 'HbA1c_level' ? h : g), [feature, hba1c, glucose]);
}

for (const name of ['chromium', 'firefox', 'webkit']) {
  test(`sensitivity coverage, hierarchy and chart geometry in ${name}`, { skip, timeout: 600000 }, async (t) => {
    const browser = await browserFor(name);
    if (!browser) { t.skip(`${name} not installed`); return; }
    const server = await serve();
    const base = `http://localhost:${server.address().port}${PREFIX}`;
    try {
      for (const lang of ['en', 'el']) {
        const w = W[lang];
        const where = `${name} ${lang}`;
        const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
        const errors = [];
        page.on('pageerror', (e) => errors.push(e.message));
        page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
        await page.goto(base + (lang === 'el' ? 'el/' : ''), { waitUntil: 'networkidle' });
        await page.waitForSelector('#sens-chart svg');

        // 1. One logical order of the components.
        const pos = await page.evaluate((sel) => {
          const nodes = sel.map((s) => document.querySelector(`#sensitivity ${s}`) ?? document.querySelector(s));
          return { missing: sel.filter((_, i) => !nodes[i]), sorted: nodes.every((n, i) => !i || (nodes[i - 1].compareDocumentPosition(n) & Node.DOCUMENT_POSITION_FOLLOWING)) };
        }, ORDER);
        assert.deepEqual(pos.missing, [], `${where}: components`);
        assert.ok(pos.sorted, `${where}: approved component order`);
        // W-A2 is visible directly below the chart's coverage block, outside it (it does not depend on coverage).
        const a2 = await page.evaluate(() => { const e = document.getElementById('sens-steps-note'); return { text: e.textContent, shown: e.getClientRects().length > 0 && !e.closest('[hidden]'), inCoverage: !!e.closest('#sens-coverage'), inFigure: !!e.closest('figure.sens-figure') }; });
        assert.deepEqual(a2, { text: w.a2, shown: true, inCoverage: false, inFigure: true }, `${where}: W-A2 visible near the chart`);

        // 2. The fixed-input disclosure: closed by default, independent, keeps its state on predictor updates.
        const opened = () => page.evaluate(() => ['sens-fixed', 'sens-explain', 'sens-data'].map((i) => document.getElementById(i).open));
        assert.deepEqual(await opened(), [false, false, false], `${where}: disclosures closed by default`);
        await page.focus('#sens-fixed > summary');
        await page.keyboard.press('Enter');
        assert.deepEqual(await opened(), [true, false, false], `${where}: keyboard opens only that disclosure`);
        await page.fill('#in-age', '57');
        await page.waitForFunction(() => /57/.test(document.getElementById('sens-fixed-list').textContent));
        assert.deepEqual(await opened(), [true, false, false], `${where}: state kept across an update`);
        assert.equal(await page.locator('#sens-fixed-list li').count(), 6, `${where}: six other fixed inputs`);
        await page.fill('#in-age', '42');
        await page.click('#sens-fixed > summary');
        assert.deepEqual(await opened(), [false, false, false]);

        // 3. Joint coverage, the count sentence, the qualification and the chart description, per reference case.
        for (const [f, held, expected] of REFERENCE) {
          const [h, g] = f === G ? [held, 140] : [5.7, held];
          await setProfile(page, h, g, f);
          const s = await page.evaluate(READ);
          const at2 = `${where} ${f} held ${held}`;
          const [label, fmt] = w.lab[f];
          const sentence = expected === 0 ? w.none(label, fmt(held)) : w.joint(expected, label, fmt(held));
          assert.equal(s.joint.count, expected, `${at2}: count`);
          assert.equal(s.joint.text, sentence, `${at2}: sentence`);
          assert.equal(s.joint.note, w.note, `${at2}: qualification`);
          assert.ok(s.label.endsWith(` ${w.a4} ${sentence} ${w.note}`), `${at2}: chart description: ${s.label}`);
          assert.equal(s.pair.length, expected, `${at2}: filled heads`);
          assert.equal(s.single.length, 18 - expected, `${at2}: hollow heads`);
          assert.equal(s.feet.length, 18, `${at2}: one tick per recorded value`);
          assert.equal(s.rail, 1, `${at2}: one rail`);
          // Exact tick anchors: feet are a linear function of the recorded values (no value moved).
          const vals = coverage.lab[f].values;
          const feet = s.feet.map((d) => d.foot).sort((a, b) => a - b);
          const k = (feet.at(-1) - feet[0]) / (vals.at(-1) - vals[0]);
          vals.forEach((v, i) => assert.ok(Math.abs(feet[i] - (feet[0] + (v - vals[0]) * k)) < 0.05, `${at2}: foot of ${v}`));
          // Heads at least 7px apart; the current-value guide at the exact current value.
          const heads = [...s.pair, ...s.single].sort((a, b) => a - b);
          for (let i = 1; i < heads.length; i++) assert.ok(heads[i] - heads[i - 1] >= 7 - 0.05, `${at2}: heads ${heads[i - 1]} ${heads[i]}`);
          const cur = f === G ? g : h;
          if (vals.includes(cur)) assert.ok(Math.abs(s.current - (feet[0] + (cur - vals[0]) * k)) < 0.05, `${at2}: current guide on the recorded value`);
          // The isolated-value explanation (I5C-3B-2): always available in the model-behaviour disclosure.
          assert.deepEqual(s.iso, { hidden: false, inExplain: true }, `${at2}: isolated explanation`);
          assert.equal(s.live, 1, `${at2}: one live region (the inspector's)`);
        }

        // 4. Constant model: HbA1c 7.0, glucose varies — the forest is 100% at every selectable value.
        await setProfile(page, 7, 158, G);
        await page.click('#sens-data > summary');
        let s = await page.evaluate(READ);
        assert.equal(s.steps[1], w.constant, `${where}: RF constant`);
        assert.notEqual(s.steps[0], w.constant, `${where}: LR not constant`);
        assert.notEqual(s.steps[2], w.constant, `${where}: GAM not constant`);
        // Default profile: no model is constant.
        await setProfile(page, 5.7, 140, G);
        s = await page.evaluate(READ);
        assert.ok(s.steps.every((x) => x !== w.constant), `${where}: default profile`);

        // 5. Positions are preserved: RF horizontal segments without connectors; markers on their curves;
        //    drawing order and graded marker sizes; markers inside the chart at 0% and 100%.
        for (const [h, g, f] of [[7, 158, G], [4, 220, G], [5.7, 140, H], [9, 300, H]]) {
          await setProfile(page, h, g, f);
          s = await page.evaluate(READ);
          const at2 = `${where} ${h}/${g} ${f}`;
          const [lo, hi] = RANGE[f];
          assert.equal(s.rf.length, S.rfThresholds(models.rf, f, lo, hi).length + 1, `${at2}: one path per segment`);
          for (const n of s.rf) { assert.equal(n.length, 4, `${at2}: two points`); assert.equal(n[1], n[3], `${at2}: horizontal`); }
          const m = s.markers;
          const seg = s.rf.find((n) => n[0] <= m.rf.x + 1e-6 && m.rf.x <= n[2] + 1e-6);
          assert.ok(seg && Math.abs(seg[1] - m.rf.y) < 0.01, `${at2}: RF marker on its segment`);
          const lrPts = []; for (let i = 0; i + 1 < s.lr.length; i += 2) lrPts.push([s.lr[i], s.lr[i + 1]]);
          assert.ok(lrPts.some(([x, y]) => Math.abs(x - m.lr.x) < 0.01 && Math.abs(y - m.lr.y) < 0.01), `${at2}: LR marker on its curve`);
          assert.ok(Math.abs(m.lr.x - m.rf.x) < 1e-6 && Math.abs(m.gam.x - m.rf.x) < 1e-6, `${at2}: no horizontal offset`);
          assert.ok(s.order.curves[0] < s.order.curves[1] && s.order.curves[1] < s.order.curves[2], `${at2}: curves RF, GAM, LR`);
          assert.ok(s.order.markers[0] < s.order.markers[1] && s.order.markers[1] < s.order.markers[2], `${at2}: markers RF, GAM, LR`);
          assert.ok(m.rf.w * m.rf.h > m.gam.w * m.gam.h && m.gam.w * m.gam.h > m.lr.w * m.lr.h, `${at2}: graded marker sizes`);
          for (const k of ['lr', 'rf', 'gam']) {
            const [x0, y0, x1, y1] = m[k].box;
            assert.ok(x0 >= 0 && y0 >= 0 && x1 <= s.width && y1 <= s.height, `${at2}: ${k} marker inside the chart ${m[k].box}`);
          }
        }

        // 6. Full model names: visible on wide screens, screen-reader-only on narrow ones.
        s = await page.evaluate(READ);
        assert.ok(s.names.every((x) => x > 20), `${where}: full names visible at 1280px`);
        await page.setViewportSize({ width: 390, height: 844 });
        await page.waitForTimeout(350);
        s = await page.evaluate(READ);
        assert.ok(s.names.every((x) => x <= 1), `${where}: names screen-reader-only at 390px`);
        await page.setViewportSize({ width: 320, height: 568 });
        await page.waitForTimeout(350);
        for (const id of ['sens-fixed', 'sens-explain', 'sens-data']) await page.evaluate((i) => { document.getElementById(i).open = true; }, id);
        s = await page.evaluate(READ);
        assert.deepEqual(s.overflow, { page: 0, section: [] }, `${where}: no horizontal overflow at 320px`);
        assert.deepEqual(errors, [], where);
        await page.close();
      }
    } finally {
      await browser.close();
      server.close();
    }
  });
}

// Coincident curves and markers keep a visible part of each model: count, column by column, the chart
// pixels in each model's colour (screenshot decoded in a separate blank page, outside the site's CSP).
test('coincident curves and markers keep each model visible (Chromium, both themes)', { skip, timeout: 300000 }, async () => {
  const browser = await playwright.chromium.launch();
  const server = await serve();
  const base = `http://localhost:${server.address().port}${PREFIX}`;
  try {
    for (const theme of ['light', 'dark']) {
      const ctx = await browser.newContext({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 2, reducedMotion: 'reduce' });
      await ctx.addInitScript((th) => { try { localStorage.setItem('theme', th); } catch {} }, theme);
      const page = await ctx.newPage();
      await page.goto(base, { waitUntil: 'networkidle' });
      await page.waitForSelector('#sens-chart svg');
      const blank = await ctx.newPage();
      const shares = async (x0, x1, yPad) => {
        const info = await page.evaluate(([a, b]) => {
          const svg = document.querySelector('#sens-chart svg');
          svg.scrollIntoView({ block: 'center' });
          const r = svg.getBoundingClientRect();
          const css = getComputedStyle(document.documentElement);
          const hex = (v) => css.getPropertyValue(v).trim();
          const sx = (v) => { const g = [...svg.querySelectorAll('g.mark-recorded path')].map((p) => p.getAttribute('d').match(/-?\d+(\.\d+)?/g).map(Number)[0]).sort((p, q) => p - q); return g[0] + (v - 80) * (g.at(-1) - g[0]) / 220; };
          return { left: r.left, top: r.top, w: r.width, h: r.height, x0: sx(a), x1: sx(b), colours: { lr: hex('--m-lr'), rf: hex('--m-rf'), gam: hex('--m-gam') } };
        }, [x0, x1]);
        const png = await page.screenshot({ clip: { x: info.left, y: info.top, width: info.w, height: info.h } });
        return blank.evaluate(async ([b64, i, pad]) => {
          const img = new Image(); img.src = `data:image/png;base64,${b64}`; await img.decode();
          const c = document.createElement('canvas'); c.width = img.width; c.height = img.height;
          const g = c.getContext('2d'); g.drawImage(img, 0, 0);
          const d = g.getImageData(0, 0, c.width, c.height).data;
          const rgb = (h) => [1, 3, 5].map((o) => parseInt(h.slice(o, o + 2), 16));
          const out = {};
          for (const [k, hex] of Object.entries(i.colours)) {
            const [r0, g0, b0] = rgb(hex); let cols = 0; let n = 0; let run = 0; let maxRun = 0;
            for (let x = Math.round(i.x0 * 2); x < Math.round(i.x1 * 2); x += 1) {
              n += 1;
              let hit = false;
              for (let y = Math.max(0, pad[0] * 2); y < Math.min(c.height, pad[1] * 2); y += 1) {
                const o = (y * c.width + x) * 4;
                if (Math.abs(d[o] - r0) + Math.abs(d[o + 1] - g0) + Math.abs(d[o + 2] - b0) < 40) { hit = true; break; }
              }
              if (hit) { cols += 1; run = 0; } else { run += 1; maxRun = Math.max(maxRun, run); }
            }
            // share of columns showing the colour, and the longest stretch without it (CSS px)
            out[k] = { share: cols / n, gap: maxRun / 2 };
          }
          return out;
        }, [png.toString('base64'), info, yPad]);
      };
      const yOf = (v) => page.evaluate((val) => {
        const svg = document.querySelector('#sens-chart svg');
        const y = (k) => { const m = svg.querySelector(`g.marker-${k} path`).getAttribute('transform').match(/translate\(([-\d.]+),\s*([-\d.]+)\)/); return Number(m[2]); };
        return y('rf');
      }, v);
      // All three at about 0% for glucose 80–200 (HbA1c 4.0, glucose 220).
      await setProfile(page, 4, 80, G);
      let y0 = await yOf();
      let s = await shares(82, 198, [y0 - 6, y0 + 6]);
      // RF (widest, drawn first) shows at both edges everywhere; GAM shows in every LR dash gap; LR on top.
      for (const k of ['lr', 'rf', 'gam']) assert.ok(s[k].share >= 0.25 && s[k].gap <= 12, `${theme}: three coincident curves at 0%, ${k} ${JSON.stringify(s)}`);
      assert.ok(s.rf.share > 0.9, `${theme}: RF edges ${JSON.stringify(s)}`);
      // RF and GAM both at 100% for glucose 222–298 (HbA1c 7.0).
      await setProfile(page, 7, 230, G);
      y0 = await yOf();
      s = await shares(222, 298, [y0 - 6, y0 + 6]);
      for (const k of ['rf', 'gam']) assert.ok(s[k].share >= 0.25 && s[k].gap <= 12, `${theme}: RF and GAM coincident at 100%, ${k} ${JSON.stringify(s)}`);
      assert.ok(s.rf.share > 0.9, `${theme}: RF edges ${JSON.stringify(s)}`);
      // Coincident current markers (glucose 230: RF 100%, GAM about 100%): each colour shows around the marker.
      s = await shares(228.5, 231.5, [y0 - 9, y0 + 9]);
      assert.ok(s.rf.share > 0.3 && s.gam.share > 0.3, `${theme}: RF and GAM markers ${JSON.stringify(s)}`);
      await ctx.close();
    }
  } finally {
    await browser.close();
    server.close();
  }
});
