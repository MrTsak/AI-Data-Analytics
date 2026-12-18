// I5C-3B-2 regression tests for the sensitivity inspector.
//  - Every selectable inspection value shows the evaluators' own outputs (never values read from the chart),
//    with the page's number formatting; exact 0 and 1 (strict equality) get their labels.
//  - The contextual coverage comes from coverage.json with the predictor's exact-match lookup: recorded
//    value, recorded pair, marked transition gap, isolated value; missing metadata is reported as unavailable,
//    never as an unrecorded value or pair.
//  - The inspector never changes the predictor's inputs or cards and never recomputes the curves; it keeps
//    an independently chosen value through unrelated predictor updates, follows the current value while it
//    has not been moved, resets to it, and starts again at the current value when the varied input changes.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as S from '../../web/js/sensitivity-data.js';
import { DEFAULT_PROFILE, estimateParts, predictGAM, predictLR, predictRF, vectorize } from '../../web/js/models.js';

const data = (f) => JSON.parse(readFileSync(new URL(`../../web/data/${f}`, import.meta.url)));
const models = { lr: data('model_lr.json'), rf: data('model_rf.json'), gam: data('model_gam.json') };
const coverage = data('coverage.json');
const form = data('form.json');
const G = 'blood_glucose_level';
const H = 'HbA1c_level';
const KEYS = ['lr', 'rf', 'gam'];
const RANGE = { [G]: [form.numeric[G].min, form.numeric[G].max], [H]: [form.numeric[H].min, form.numeric[H].max] };
const GRID = { [G]: S.formGrid(G, ...RANGE[G]), [H]: S.formGrid(H, ...RANGE[H]) };
const PREDICT = { lr: predictLR, rf: predictRF, gam: predictGAM };
const at = (k, p, f, x) => PREDICT[k](models[k], vectorize(models[k].features, { ...p, [f]: x }));
const profile = (h, g) => ({ ...DEFAULT_PROFILE, [H]: h, [G]: g });
const other = (f) => (f === G ? H : G);
// The page's estimate formatting (i18n.estimatePercent), reproduced from estimateParts for both locales.
const percent = (p, lang) => {
  const e = estimateParts(p);
  const n = e.percent.toLocaleString(lang === 'el' ? 'el-GR' : 'en-US', { minimumFractionDigits: e.digits, maximumFractionDigits: e.digits });
  return `${e.prefix}${n}%`;
};
// An independent reading of the pair metadata (key "HbA1c|glucose", shortest round-trip decimals).
const together = (h, g) => Object.hasOwn(coverage.pairs.counts, `${String(h)}|${String(g)}`);
const TOL = 1e-12;
const REFERENCE = [[G, 5.7, 18], [G, 7.0, 13], [G, 4.0, 13], [G, 6.7, 0], [H, 140, 18], [H, 158, 12], [H, 220, 13], [H, 210, 0]];

test('the selectable inspection values: the predictor form grid, 1 mg/dL and 0.1% steps, read back exactly', () => {
  assert.deepEqual(RANGE, { [G]: [80, 300], [H]: [3.5, 9] });
  assert.equal(GRID[G].length, 221);
  assert.equal(GRID[H].length, 56);
  assert.deepEqual(S.FORM_STEP, { [G]: 1, [H]: 0.1 });
  for (const f of [G, H]) {
    const [lo, hi] = RANGE[f];
    for (const x of GRID[f]) {
      assert.equal(S.inspectionValue(f, String(x), lo, hi), x, `${f} ${x}`);
      // A range input may report a binary-rounding artefact of the same step; it reads as the grid value.
      assert.equal(S.inspectionValue(f, String(x + (f === H ? 1e-12 : 0)), lo, hi), x, `${f} ${x} (artefact)`);
    }
    assert.equal(S.inspectionValue(f, String(lo - 5), lo, hi), lo);
    assert.equal(S.inspectionValue(f, String(hi + 5), lo, hi), hi);
  }
  assert.equal(S.inspectionValue(H, '5.700000000000001', 3.5, 9), 5.7);
  assert.equal(S.inspectionValue(G, '140.4', 80, 300), 140);
});

test('every selectable inspection value: the outputs are the evaluators\' own (both inputs, several profiles)', () => {
  for (const [h, g] of [[5.7, 140], [7.0, 158], [4.0, 220], [6.7, 140], [5.7, 210], [9.0, 300], [3.5, 80]]) {
    const p = profile(h, g);
    for (const f of [G, H]) {
      for (const x of GRID[f]) {
        const e = S.estimatesAt(models, p, f, x);
        for (const k of KEYS) assert.equal(e[k], at(k, p, f, x), `${h}/${g} ${f}=${x} ${k}`);
      }
    }
  }
});

test('exact outputs: strict equality with 0 or 1, checked before formatting; near-exact values are not exact', () => {
  assert.equal(S.exactOutput(0), 0);
  assert.equal(S.exactOutput(1), 1);
  for (const v of [1 - 2 ** -53, 0.99995, 0.9999, 5e-324, 1e-5, 0.5, Number.NaN]) assert.equal(S.exactOutput(v), null, String(v));
  // Default profile, glucose varies: the forest is exactly 1 from 211 mg/dL (90 values).
  const p = profile(5.7, 140);
  const rfOne = GRID[G].filter((x) => S.estimatesAt(models, p, G, x).rf === 1);
  assert.equal(rfOne.length, 90);
  assert.equal(rfOne[0], 211);
  assert.equal(percent(1, 'en'), '100%');
  // HbA1c 7.0 / glucose 158, glucose varies: RF exactly 1 everywhere (constant); GAM above 0.9999 at some
  // values without reaching 1 — shown as ">99.99%", never with the exact label.
  const q = profile(7.0, 158);
  let near = 0;
  for (const x of GRID[G]) {
    const e = S.estimatesAt(models, q, G, x);
    assert.equal(S.exactOutput(e.rf), 1, `RF exact at ${x}`);
    if (e.gam > 0.9999 && e.gam < 1) { near += 1; assert.equal(S.exactOutput(e.gam), null); assert.equal(percent(e.gam, 'en'), '>99.99%'); assert.equal(percent(e.gam, 'el'), '>99,99%'); }
  }
  assert.ok(near >= 50, `near-exact GAM values exercised (${near})`);
  // HbA1c 4.0 / glucose 220: the forest is exactly 0 at low glucose values.
  const r = profile(4.0, 220);
  const zeros = GRID[G].filter((x) => S.exactOutput(S.estimatesAt(models, r, G, x).rf) === 0);
  assert.ok(zeros.length > 100, `exact zeros (${zeros.length})`);
  assert.equal(percent(0, 'el'), '0%');
});

test('contextual coverage: recorded values, recorded pairs, transition gaps and the isolated value, exactly', () => {
  for (const f of [G, H]) {
    const lab = coverage.lab[f];
    const held = f === G ? 5.7 : 140;
    for (const x of GRID[f]) {
      const c = S.inspectionCoverage(coverage, f, x, held);
      assert.equal(c.available, true);
      assert.equal(c.recorded, lab.values.includes(x), `${f} ${x}: recorded`);
      assert.equal(c.pair, f === G ? together(held, x) : together(x, held), `${f} ${x}: pair`);
      assert.equal(c.isolated, lab.isolated_values.includes(x), `${f} ${x}: isolated`);
      assert.equal(c.inGap, lab.gaps.some((g) => g.status === 'transition' && x > g.lo && x < g.hi), `${f} ${x}: gap`);
      if (!c.recorded) assert.equal(c.pair, false, `${f} ${x}: an unrecorded value is never in a recorded pair`);
    }
    // Transition boundaries: the recorded ends are outside the gap, the first values inside it are in it.
    const step = S.FORM_STEP[f];
    for (const g of lab.gaps.filter((d) => d.status === 'transition')) {
      const inside = [S.inspectionValue(f, String(g.lo + step), ...RANGE[f]), S.inspectionValue(f, String(g.hi - step), ...RANGE[f])];
      for (const x of [g.lo, g.hi]) assert.deepEqual([S.inspectionCoverage(coverage, f, x, held).inGap, S.inspectionCoverage(coverage, f, x, held).recorded], [false, true], `${f} gap end ${x}`);
      for (const x of inside) assert.deepEqual([S.inspectionCoverage(coverage, f, x, held).inGap, S.inspectionCoverage(coverage, f, x, held).recorded], [true, false], `${f} inside ${x}`);
    }
  }
  // The isolated glucose value 158 only.
  assert.deepEqual(coverage.lab[G].isolated_values, [158]);
  assert.equal(S.inspectionCoverage(coverage, G, 158, 5.7).isolated, true);
  for (const x of [157, 159]) assert.equal(S.inspectionCoverage(coverage, G, x, 5.7).isolated, false);
  assert.ok(GRID[H].every((x) => !S.inspectionCoverage(coverage, H, x, 140).isolated));
  // Values are never rounded onto recorded ones; an unrecorded held value has no pairs.
  assert.equal(S.inspectionCoverage(coverage, H, 5.71, 140).recorded, false);
  assert.equal(S.inspectionCoverage(coverage, G, 140, 5.71).pair, false);
  assert.deepEqual(S.inspectionCoverage(coverage, G, 141, 5.7), { available: true, recorded: false, pair: false, inGap: false, isolated: false });
  assert.deepEqual(S.inspectionCoverage(coverage, G, 140, 6.7), { available: true, recorded: true, pair: false, inGap: false, isolated: false });
});

test('contextual coverage: the eight joint reference cases agree with the recorded-pair statuses', () => {
  for (const [f, held, expected] of REFERENCE) {
    const pairs = coverage.lab[f].values.filter((x) => S.inspectionCoverage(coverage, f, x, held).pair);
    assert.equal(pairs.length, expected, `${f} held ${held}`);
    assert.equal(pairs.length, S.jointCoverage(coverage, f, held).count, `${f} held ${held}: same as the joint coverage`);
  }
});

test('contextual coverage: missing metadata is unavailable, never an unrecorded value or pair', () => {
  for (const f of [G, H]) for (const x of [GRID[f][0], GRID[f][100] ?? GRID[f][10]]) assert.deepEqual(S.inspectionCoverage(null, f, x, 1), { available: false });
  assert.throws(() => S.inspectionCoverage(coverage, 'age', 40, 5.7), RangeError);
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
function serve({ withoutCoverage = false } = {}) {
  const server = createServer(async (req, res) => {
    const url = new URL(req.url, 'http://x');
    if (!url.pathname.startsWith(PREFIX)) { res.writeHead(404).end(); return; }
    let rel = normalize(url.pathname.slice(PREFIX.length)).replace(/^(\.\.[/\\])+/, '');
    if (rel === '' || rel === '.') rel = 'index.html';
    else if (rel.endsWith('/')) rel = join(rel, 'index.html');
    if (withoutCoverage && rel.endsWith('coverage.json')) { res.writeHead(404).end(); return; }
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
    h: 'Inspect model estimates', label: 'Inspection value', reset: 'Reset to current input', est: 'Model estimates',
    intro: 'Explore the models at a different laboratory value without changing the predictor inputs.',
    recorded: 'Recorded training value', unrecorded: 'Value not recorded in training data',
    pair: 'Laboratory pair recorded in training data', nopair: 'Laboratory pair not recorded in training data',
    gap: 'Inside a marked transition gap', isolated: 'Isolated recorded value',
    unavailable: 'Training data coverage information is unavailable.',
    exact: { 0: 'Exact model output: 0%', 1: 'Exact model output: 100%' },
    exactNote: 'Exact 0% or 100% outputs are properties of the models and do not establish medical certainty.',
    iso: 'At 158 mg/dL, the observed positive-label proportion differs markedly from those at neighbouring recorded glucose values.',
    names: ['Logistic Regression', 'Random Forest', 'Generalised Additive Model'], sep: '; ',
    unit: { [G]: (x) => `${x} mg/dL`, [H]: (x) => `${x.toFixed(1)}%` },
  },
  el: {
    h: 'Εξερεύνηση εκτιμήσεων μοντέλων', label: 'Τιμή προς διερεύνηση', reset: 'Επαναφορά στην τρέχουσα τιμή εισόδου', est: 'Εκτιμήσεις μοντέλων',
    intro: 'Εξερεύνησε τις εκτιμήσεις των μοντέλων σε διαφορετική εργαστηριακή τιμή, χωρίς να αλλάξεις τις τιμές εισόδου της διαδραστικής εκτίμησης.',
    recorded: 'Καταγεγραμμένη τιμή στα δεδομένα εκπαίδευσης', unrecorded: 'Τιμή που δεν καταγράφεται στα δεδομένα εκπαίδευσης',
    pair: 'Ο συνδυασμός εργαστηριακών τιμών καταγράφεται στα δεδομένα εκπαίδευσης', nopair: 'Ο συνδυασμός εργαστηριακών τιμών δεν καταγράφεται στα δεδομένα εκπαίδευσης',
    gap: 'Εντός κενού δεδομένων με έντονη μεταβολή των μοντέλων', isolated: 'Απομονωμένη καταγεγραμμένη τιμή',
    unavailable: 'Οι πληροφορίες κάλυψης των δεδομένων εκπαίδευσης δεν είναι διαθέσιμες.',
    exact: { 0: 'Ακριβής έξοδος μοντέλου: 0%', 1: 'Ακριβής έξοδος μοντέλου: 100%' },
    exactNote: 'Οι εκτιμήσεις που ισούνται ακριβώς με 0% ή 100% αποτελούν ιδιότητες των μοντέλων και δεν συνεπάγονται ιατρική βεβαιότητα.',
    iso: 'Στα 158 mg/dL, το παρατηρούμενο ποσοστό εγγραφών με θετική ετικέτα διαφέρει σημαντικά από τα αντίστοιχα ποσοστά στις γειτονικές καταγεγραμμένες τιμές γλυκόζης.',
    names: null, sep: ' · ',
    unit: { [G]: (x) => `${x} mg/dL`, [H]: (x) => `${x.toFixed(1).replace('.', ',')}%` },
  },
};

// The inspector's state as rendered.
const INSPECTOR = () => {
  const r = document.getElementById('sens-inspect-range');
  const g = document.querySelector('#sens-chart svg g.mark-inspect');
  const shown = (id) => { const e = document.getElementById(id); return !e.hidden && e.getClientRects().length > 0; };
  return {
    value: r.value, min: r.min, max: r.max, step: r.step, valuetext: r.getAttribute('aria-valuetext'),
    shownValue: document.getElementById('sens-inspect-value').textContent,
    inspected: Number(document.getElementById('sensitivity').dataset.inspected),
    est: [...document.querySelectorAll('#sens-inspect-est li')].map((li) => ({
      key: li.dataset.key, raw: li.dataset.raw, text: li.querySelector('.sens-inspect-num').textContent,
      exact: li.querySelector('.sens-inspect-endpoint')?.dataset.exact ?? null, exactText: li.querySelector('.sens-inspect-endpoint')?.textContent ?? null,
    })),
    cov: [...document.querySelectorAll('#sens-inspect-cov li')].map((li) => [li.dataset.status, li.textContent]),
    iso: shown('sens-inspect-iso'), exactNote: shown('sens-inspect-exact'),
    live: document.getElementById('sens-inspect-live').textContent,
    guide: { hidden: g.getAttribute('display') === 'none', x: g.dataset.x === undefined ? null : Number(g.dataset.x) },
    current: Number(document.querySelector('#sens-chart').dataset.current),
    feature: document.querySelector('#sens-chart').dataset.feature,
    computations: Number(document.getElementById('sensitivity').dataset.computations),
    sameSvg: window.__sensSvg === document.querySelector('#sens-chart svg'),
    predictor: { g: document.getElementById('in-blood_glucose_level').value, h: document.getElementById('in-HbA1c_level').value },
    cards: document.getElementById('predict-result').textContent,
    open: ['sens-fixed', 'sens-explain', 'sens-data'].map((i) => document.getElementById(i).open),
  };
};

async function setProfile(page, hba1c, glucose, feature) {
  await page.fill('#in-HbA1c_level', String(hba1c));
  await page.fill('#in-blood_glucose_level', String(glucose));
  await page.evaluate((f) => { const r = document.querySelector(`input[name="sens-feature"][value="${f}"]`); if (!r.checked) r.click(); }, feature);
  await page.waitForFunction(([f, h, g]) => document.querySelector('#sens-chart')?.dataset.feature === f
    && Number(document.querySelector('#sens-chart').dataset.current) === (f === 'HbA1c_level' ? h : g), [feature, hba1c, glucose]);
}
// Sets the inspection value as a user's completed choice would ("input" then "change").
const choose = (page, x) => page.$eval('#sens-inspect-range', (r, v) => {
  r.value = String(v); r.dispatchEvent(new Event('input', { bubbles: true })); r.dispatchEvent(new Event('change', { bubbles: true }));
}, x);
// Walks every selectable value with "input" events only (as a drag does) and reads the outputs.
const walk = (page, grid) => page.evaluate((xs) => {
  const r = document.getElementById('sens-inspect-range');
  return xs.map((x) => {
    r.value = String(x); r.dispatchEvent(new Event('input', { bubbles: true }));
    return { x, inspected: Number(document.getElementById('sensitivity').dataset.inspected),
      est: [...document.querySelectorAll('#sens-inspect-est li')].map((li) => [li.dataset.raw, li.querySelector('.sens-inspect-num').textContent, li.querySelector('.sens-inspect-endpoint')?.dataset.exact ?? null]),
      guide: document.querySelector('#sens-chart svg g.mark-inspect').dataset.x };
  });
}, grid);

const expectedCov = (w, f, x, held) => {
  const c = S.inspectionCoverage(coverage, f, x, held);
  return [c.recorded ? ['recorded', w.recorded] : ['unrecorded', w.unrecorded], c.pair ? ['pair', w.pair] : ['nopair', w.nopair],
    ...(c.inGap ? [['gap', w.gap]] : []), ...(c.isolated ? [['isolated', w.isolated]] : [])];
};

for (const name of ['chromium', 'firefox', 'webkit']) {
  test(`sensitivity inspector: outputs, coverage, independence and keyboard in ${name}`, { skip, timeout: 900000 }, async (t) => {
    const browser = await browserFor(name);
    if (!browser) { t.skip(`${name} not installed`); return; }
    const server = await serve();
    const base = `http://localhost:${server.address().port}${PREFIX}`;
    // A browser engine's exp() may differ from Node's in the last bit (observed in Chromium too): outputs
    // must agree to 1e-12 (the parity tolerance) and give the same formatted text and exact labels.
    const tol = TOL;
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
        const names = w.names ?? await page.$$eval('#sens-inspect-est .model-name', (e) => e.map((n) => n.textContent));

        // 1. Wording, native semantics and the initial state (the predictor's current value).
        const sem = await page.evaluate(() => {
          const r = document.getElementById('sens-inspect-range');
          return { h: document.getElementById('sens-inspect-h').textContent, intro: document.querySelector('.sens-inspect-intro').textContent,
            label: r.labels[0]?.textContent, type: r.type, role: r.getAttribute('role'), reset: document.getElementById('sens-inspect-reset').textContent,
            resetType: document.getElementById('sens-inspect-reset').type, est: document.getElementById('sens-inspect-est-h').textContent,
            group: document.getElementById('sens-inspect').getAttribute('role'), live: [...document.querySelectorAll('#sensitivity [aria-live], #sensitivity [role="status"], #sensitivity [role="alert"]')].map((e) => [e.id, e.getAttribute('aria-live')]),
            valueHidden: document.getElementById('sens-inspect-value').getAttribute('aria-hidden'), legend: document.querySelector('#sens-legend [data-mark="inspect"]')?.textContent.trim() };
        });
        assert.deepEqual(sem, { h: w.h, intro: w.intro, label: w.label, type: 'range', role: null, reset: w.reset, resetType: 'button', est: w.est,
          group: 'group', live: [['sens-inspect-live', 'polite']], valueHidden: 'true', legend: w.label }, `${where}: wording and semantics`);
        assert.equal(await page.getByRole('slider', { name: w.label, exact: true }).count(), 1, `${where}: accessible name`);
        await page.evaluate(() => { window.__sensSvg = document.querySelector('#sens-chart svg'); });
        let s = await page.evaluate(INSPECTOR);
        const cards = s.cards;
        assert.deepEqual([s.value, s.min, s.max, s.step, s.valuetext, s.shownValue, s.inspected], ['140', '80', '300', '1', '140 mg/dL', '140 mg/dL', 140], `${where}: starts at the current value`);
        assert.equal(s.guide.hidden, true, `${where}: the inspection guide is not repeated on the current-input guide`);
        // Drawn after the gaps and before every coverage mark, the current-input guide, curve and marker.
        const order = await page.evaluate(() => {
          const gs = [...document.querySelectorAll('#sens-chart svg > g')].map((g) => g.getAttribute('class') || '');
          const i = (c) => gs.findIndex((x) => x.split(' ').includes(c));
          return { inspect: i('mark-inspect'), gap: i('mark-gap-edge'),
            later: ['mark-rail', 'mark-recorded', 'mark-pair', 'mark-isolated', 'mark-current', 'curve-rf', 'curve-gam', 'curve-lr', 'marker-rf', 'marker-gam', 'marker-lr'].map(i) };
        });
        assert.ok(order.inspect > order.gap && order.later.every((x) => x > order.inspect), `${where}: guide drawing order ${JSON.stringify(order)}`);

        // 2. Every selectable value, both inputs, against the evaluators (default profile), plus the exact-1
        //    constant forest with near-exact GAM (7.0/158) and the exact-0 forest (4.0/220).
        const checkWalk = async (h, g, f) => {
          const p = profile(h, g);
          const rows = await walk(page, GRID[f]);
          assert.equal(rows.length, GRID[f].length);
          for (const r of rows) {
            assert.equal(r.inspected, r.x, `${where} ${f}=${r.x}: inspected value`);
            assert.equal(Number(r.guide), r.x, `${where} ${f}=${r.x}: guide`);
            KEYS.forEach((k, i) => {
              const v = at(k, p, f, r.x);
              const [raw, text, exact] = r.est[i];
              assert.ok(Math.abs(Number(raw) - v) <= tol, `${where} ${h}/${g} ${f}=${r.x} ${k}: ${raw} vs ${v}`);
              assert.equal(text, percent(v, lang), `${where} ${h}/${g} ${f}=${r.x} ${k}: formatted`);
              assert.equal(exact, S.exactOutput(v) === null ? null : String(S.exactOutput(v)), `${where} ${h}/${g} ${f}=${r.x} ${k}: exact label`);
            });
          }
        };
        await checkWalk(5.7, 140, G);
        s = await page.evaluate(INSPECTOR);
        assert.equal(s.live, '', `${where}: a drag ("input" events only) is not announced`);
        assert.deepEqual([s.computations, s.sameSvg, s.predictor, s.cards], [s.computations, true, { g: '140', h: '5.7' }, cards], `${where}: no redraw, predictor unchanged`);
        const computations = s.computations;
        await setProfile(page, 5.7, 140, H);
        await checkWalk(5.7, 140, H);
        await setProfile(page, 7, 158, G);
        await page.click('#sens-inspect-reset');
        await checkWalk(7, 158, G);
        await setProfile(page, 4, 220, G);
        await page.click('#sens-inspect-reset');
        await checkWalk(4, 220, G);

        // 3. Context per case: exact labels and qualification, statuses, the isolated explanation.
        const caseAt = async (h, g, f, x) => {
          await setProfile(page, h, g, f);
          await choose(page, x);
          return page.evaluate(INSPECTOR);
        };
        // Exact 100% RF profile at the isolated value.
        s = await caseAt(7, 158, G, 158);
        assert.deepEqual(s.est.map((e) => [e.key, e.exact, e.exactText]), [['lr', null, null], ['rf', '1', w.exact[1]], ['gam', null, null]], `${where}: exact RF 100%`);
        assert.equal(s.exactNote, true, `${where}: exact qualification shown`);
        assert.deepEqual(s.cov, expectedCov(w, G, 158, 7), `${where}: 158 at HbA1c 7.0`);
        assert.ok(s.cov.some(([k]) => k === 'isolated'));
        assert.equal(s.iso, true, `${where}: isolated explanation at 158`);
        assert.equal(await page.$eval('#sens-inspect-iso', (e) => e.textContent), w.iso);
        // Exact 0% in a transition gap, an unrecorded value.
        s = await caseAt(4, 220, G, 105);
        assert.deepEqual(s.est.map((e) => e.exact), [null, '0', null], `${where}: exact RF 0%`);
        assert.equal(s.est[1].exactText, w.exact[0]);
        assert.deepEqual(s.cov, [['unrecorded', w.unrecorded], ['nopair', w.nopair], ['gap', w.gap]], `${where}: 105 in a gap`);
        assert.deepEqual([s.iso, s.exactNote], [false, true]);
        // Default profile, recorded pair; no exact output, so no exact qualification.
        s = await caseAt(5.7, 140, G, 140);
        assert.deepEqual(s.cov, [['recorded', w.recorded], ['pair', w.pair]], `${where}: default`);
        assert.deepEqual([s.iso, s.exactNote, s.est.every((e) => e.exact === null)], [false, false, true]);
        // Zero-pair profiles: recorded values without a recorded pair.
        s = await caseAt(6.7, 140, G, 140);
        assert.deepEqual(s.cov, [['recorded', w.recorded], ['nopair', w.nopair]], `${where}: zero-pair profile (glucose varies)`);
        s = await caseAt(5.7, 210, H, 6.2);
        assert.deepEqual(s.cov, expectedCov(w, H, 6.2, 210), `${where}: zero-pair profile (HbA1c varies)`);
        assert.equal(s.cov[1][0], 'nopair');
        // The eight joint reference cases: every recorded value's pair status.
        for (const [f, held, expected] of REFERENCE) {
          const [h, g] = f === G ? [held, 140] : [5.7, held];
          await setProfile(page, h, g, f);
          const statuses = await page.evaluate((xs) => {
            const r = document.getElementById('sens-inspect-range');
            return xs.map((x) => { r.value = String(x); r.dispatchEvent(new Event('input', { bubbles: true })); return document.querySelector('#sens-inspect-cov li[data-status="pair"]') !== null; });
          }, coverage.lab[f].values);
          assert.equal(statuses.filter(Boolean).length, expected, `${where}: ${f} held ${held}`);
        }

        // 4. Keyboard, announcements, reset and independence from the predictor.
        await setProfile(page, 5.7, 140, G);
        await page.click('#sens-inspect-reset');
        await page.waitForTimeout(700);
        await page.evaluate(() => { document.getElementById('sens-inspect-live').textContent = ''; window.__sensSvg = document.querySelector('#sens-chart svg'); });
        const c0 = (await page.evaluate(INSPECTOR)).computations;
        const cardsNow = (await page.evaluate(INSPECTOR)).cards;
        await page.focus('#sens-inspect-range');
        await page.keyboard.press('ArrowRight');
        await page.keyboard.press('ArrowRight');
        s = await page.evaluate(INSPECTOR);
        assert.deepEqual([s.value, s.inspected, s.valuetext, s.guide], ['142', 142, w.unit[G](142), { hidden: false, x: 142 }], `${where}: arrow keys`);
        await page.waitForTimeout(700);
        s = await page.evaluate(INSPECTOR);
        const announce = (p, f, x) => `${w.est}: ${KEYS.map((k, i) => `${names[i]}: ${percent(at(k, p, f, x), lang)}`).join(w.sep)}`;
        assert.equal(s.live, announce(profile(5.7, 140), G, 142), `${where}: one polite announcement`);
        assert.deepEqual([s.predictor, s.cards, s.computations, s.sameSvg], [{ g: '140', h: '5.7' }, cardsNow, c0, true], `${where}: predictor and chart untouched`);
        await page.keyboard.press('End');
        assert.equal((await page.evaluate(INSPECTOR)).inspected, 300, `${where}: End`);
        await page.keyboard.press('Home');
        assert.equal((await page.evaluate(INSPECTOR)).inspected, 80, `${where}: Home`);
        // Reset (keyboard activation of the native button).
        await page.focus('#sens-inspect-reset');
        await page.keyboard.press('Enter');
        s = await page.evaluate(INSPECTOR);
        assert.deepEqual([s.inspected, s.value, s.guide.hidden], [140, '140', true], `${where}: reset`);
        // An independently chosen value is kept through predictor updates; outputs use the new profile.
        await page.evaluate(() => { const e = document.getElementById('sens-explain'); e.open = true; document.getElementById('sens-fixed').open = true; });
        await choose(page, 180);
        await page.fill('#in-age', '60');
        await page.waitForFunction(() => /60/.test(document.getElementById('sens-fixed-list').textContent));
        s = await page.evaluate(INSPECTOR);
        const p60 = { ...profile(5.7, 140), age: 60 };
        assert.equal(s.inspected, 180, `${where}: kept through a held-input update`);
        KEYS.forEach((k, i) => assert.ok(Math.abs(Number(s.est[i].raw) - at(k, p60, G, 180)) <= tol, `${where}: recomputed with the new profile (${k})`));
        assert.deepEqual(s.open, [true, true, false], `${where}: disclosure states kept`);
        await page.fill('#in-blood_glucose_level', '150');
        await page.waitForFunction(() => document.querySelector('#sens-chart').dataset.current === '150');
        s = await page.evaluate(INSPECTOR);
        assert.deepEqual([s.inspected, s.guide], [180, { hidden: false, x: 180 }], `${where}: kept through a change of the varied input`);
        await page.fill('#in-HbA1c_level', '6');
        await page.waitForFunction(() => /HbA1c 6/.test(document.getElementById('sens-held-lab').textContent));
        s = await page.evaluate(INSPECTOR);
        assert.equal(s.inspected, 180, `${where}: kept through a change of the held laboratory input`);
        assert.deepEqual(s.cov, expectedCov(w, G, 180, 6), `${where}: coverage with the new held value`);
        // Not moved away from the current value: it follows the predictor.
        await page.click('#sens-inspect-reset');
        await page.fill('#in-blood_glucose_level', '160');
        await page.waitForFunction(() => document.querySelector('#sens-chart').dataset.current === '160');
        assert.equal((await page.evaluate(INSPECTOR)).inspected, 160, `${where}: follows the current value`);
        // Switching the varied input starts at that input's current value with its own range.
        await page.evaluate(() => document.querySelector('input[name="sens-feature"][value="HbA1c_level"]').click());
        await page.waitForFunction(() => document.querySelector('#sens-chart').dataset.feature === 'HbA1c_level');
        s = await page.evaluate(INSPECTOR);
        assert.deepEqual([s.min, s.max, s.step, s.inspected, s.valuetext, s.guide.hidden], ['3.5', '9', '0.1', 6, w.unit[H](6), true], `${where}: feature switch`);
        await page.focus('#sens-inspect-range');
        await page.keyboard.press('ArrowRight');
        assert.equal((await page.evaluate(INSPECTOR)).inspected, 6.1, `${where}: 0.1% step`);
        assert.deepEqual((await page.evaluate(INSPECTOR)).open, [true, true, false], `${where}: disclosure states kept`);
        assert.deepEqual(errors, [], where);
        await page.close();
      }
    } finally {
      await browser.close();
      server.close();
    }
  });
}

test('sensitivity inspector: missing coverage metadata is reported as unavailable (Chromium)', { skip, timeout: 120000 }, async () => {
  const browser = await playwright.chromium.launch();
  const server = await serve({ withoutCoverage: true });
  try {
    for (const lang of ['en', 'el']) {
      const w = W[lang];
      const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
      const errors = [];
      page.on('pageerror', (e) => errors.push(e.message));
      await page.goto(`http://localhost:${server.address().port}${PREFIX}${lang === 'el' ? 'el/' : ''}`, { waitUntil: 'networkidle' });
      await page.waitForSelector('#sens-chart svg');
      for (const x of [140, 141, 158, 105]) {
        await choose(page, x);
        const s = await page.evaluate(INSPECTOR);
        assert.deepEqual(s.cov, [['unavailable', w.unavailable]], `${lang} ${x}`);
        assert.equal(s.iso, false);
        assert.equal(s.inspected, x);
        KEYS.forEach((k, i) => assert.ok(Math.abs(Number(s.est[i].raw) - at(k, DEFAULT_PROFILE, G, x)) <= TOL, `${lang} ${x} ${k}`));
      }
      const text = await page.$eval('#sens-inspect', (e) => e.textContent);
      for (const k of ['unrecorded', 'nopair', 'recorded', 'pair', 'gap']) assert.ok(!text.includes(w[k]), `${lang}: no "${k}" status without metadata`);
      assert.deepEqual(errors, [], lang);
      await page.close();
    }
  } finally {
    await browser.close();
    server.close();
  }
});

// The five viewports, both themes and languages: no overflow, 44px targets, thumb over the guide,
// mouse and touch input on the track.
const VIEWPORTS = [[320, 568], [390, 844], [768, 1024], [1280, 800], [1440, 900]];
for (const name of ['chromium', 'firefox', 'webkit']) {
  test(`sensitivity inspector layout and pointer input in ${name}`, { skip, timeout: 900000 }, async (t) => {
    const browser = await browserFor(name);
    if (!browser) { t.skip(`${name} not installed`); return; }
    const server = await serve();
    const base = `http://localhost:${server.address().port}${PREFIX}`;
    try {
      for (const lang of ['en', 'el']) {
        for (const theme of ['light', 'dark']) {
          for (const [vw, vh] of VIEWPORTS) {
            const where = `${name} ${lang} ${theme} ${vw}`;
            // Touch: Chromium and WebKit emulate it; Firefox does not support touch emulation here.
            const touch = name !== 'firefox' && vw <= 768;
            const ctx = await browser.newContext({ viewport: { width: vw, height: vh }, hasTouch: touch });
            await ctx.addInitScript((th) => { try { localStorage.setItem('theme', th); } catch {} }, theme);
            const page = await ctx.newPage();
            const errors = [];
            page.on('pageerror', (e) => errors.push(e.message));
            page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
            await page.goto(base + (lang === 'el' ? 'el/' : ''), { waitUntil: 'networkidle' });
            await page.waitForSelector('#sens-chart svg');
            for (const f of [G, H]) {
              await page.evaluate((v) => { const r = document.querySelector(`input[name="sens-feature"][value="${v}"]`); if (!r.checked) r.click(); }, f);
              await page.waitForFunction((v) => document.querySelector('#sens-chart').dataset.feature === v, f);
              await page.$eval('#sens-inspect-range', (r) => r.scrollIntoView({ block: 'center', behavior: 'instant' }));
              const [lo, hi] = RANGE[f];
              for (const frac of [0, 0.37, 1]) {
                const box = await page.$eval('#sens-inspect-range', (r) => { const b = r.getBoundingClientRect(); return { x: b.left, y: b.top, w: b.width, h: b.height }; });
                const px = box.x + 11 + frac * (box.w - 22);
                if (touch) await page.touchscreen.tap(px, box.y + box.h / 2);
                else await page.mouse.click(px, box.y + box.h / 2);
                const m = await page.evaluate(() => {
                  const r = document.getElementById('sens-inspect-range');
                  const g = document.querySelector('#sens-chart svg g.mark-inspect');
                  const b = r.getBoundingClientRect();
                  const l = g.querySelector('line').getBoundingClientRect();
                  return { v: Number(r.value), min: Number(r.min), max: Number(r.max), left: b.left, w: b.width, hidden: g.getAttribute('display') === 'none', gx: l.left + l.width / 2,
                    cur: Number(document.querySelector('#sens-chart').dataset.current) };
                });
                const expected = S.inspectionValue(f, String(lo + frac * (hi - lo)), lo, hi);
                assert.ok(Math.abs(m.v - expected) <= S.FORM_STEP[f] + 1e-9, `${where} ${f} ${frac}: ${touch ? 'tap' : 'click'} sets ${m.v} (≈${expected})`);
                const thumb = m.left + 11 + ((m.v - m.min) / (m.max - m.min)) * (m.w - 22);
                if (!m.hidden) assert.ok(Math.abs(thumb - m.gx) < 1, `${where} ${f} ${m.v}: thumb ${thumb} over the guide ${m.gx}`);
                else assert.equal(m.v, m.cur);
              }
            }
            const sizes = await page.evaluate(() => {
              const h = (id) => document.getElementById(id).getBoundingClientRect().height;
              return { range: h('sens-inspect-range'), reset: h('sens-inspect-reset'),
                page: document.documentElement.scrollWidth - document.documentElement.clientWidth,
                section: [...document.querySelectorAll('#sensitivity *')].filter((e) => e.getClientRects().length && e.getBoundingClientRect().right > document.documentElement.clientWidth + 0.5)
                  .map((e) => `${e.tagName}.${e.getAttribute('class')}`) };
            });
            assert.ok(sizes.range >= 44 && sizes.reset >= 44, `${where}: targets ${sizes.range} ${sizes.reset}`);
            assert.deepEqual([sizes.page, sizes.section], [0, []], `${where}: no horizontal overflow`);
            assert.deepEqual(errors, [], where);
            await ctx.close();
          }
        }
      }
    } finally {
      await browser.close();
      server.close();
    }
  });
}
