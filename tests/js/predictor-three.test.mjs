// The three-model predictor in the browser: every input updates all three rows at once with the
// browser's own evaluators, the shown values follow the I5A formatting rules (exact 0% and 100% marked as
// exact model outputs, near-saturated values never shown as 0% or 100%), the model disagreement is computed
// from the unrounded estimates, markers sit at their exact positions (0% and 100% included), equal and
// nearly equal estimates stay readable, no estimate categories or ranking badges are shown, long
// names wrap without being cut off, and the controls work from the keyboard with visible focus and
// accessible names, in both languages and themes. Runs in Chromium, Firefox and WebKit.
//
// Some checks need estimates the real models do not give (all three identical, all exactly 0%, values
// just inside the formatting limits). For those, the test serves stand-in models with a constant output through
// Playwright's request routing. The published model files are never changed.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DEFAULT_PROFILE, predictLR, predictRF, predictGAM, vectorize, estimateParts, disagreement, clampInput } from '../../web/js/models.js';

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

const json = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url)));
const MODEL = { lr: json('../../web/data/model_lr.json'), rf: json('../../web/data/model_rf.json'), gam: json('../../web/data/model_gam.json') };
const META = json('../../web/data/models.json');
const FORM = json('../../web/data/form.json');
const PREDICT = { lr: predictLR, rf: predictRF, gam: predictGAM };
const KEYS = ['lr', 'rf', 'gam'];
const NAME = Object.fromEntries(Object.entries(META.keys).map(([n, k]) => [k, n]));
const LANG = {
  en: { path: '', dec: (s) => s, other: 'el/', roles: { lr: 'Linear baseline', rf: 'Tree ensemble', gam: 'Constrained additive model' },
    exact: 'Exact model output', exactNote: "An exact 0% or 100% is a property of the model's output. It does not establish medical certainty.",
    unit: 'percentage points', gapHeading: 'Model disagreement',
    gapNote: 'The difference between the highest and lowest model estimates. This is not a measure of prediction uncertainty.' },
  el: { path: 'el/', dec: (s) => s.replace('.', ','), other: '../', roles: { lr: 'Γραμμικό μοντέλο αναφοράς', rf: 'Σύνολο δέντρων αποφάσεων', gam: 'Προσθετικό μοντέλο με περιορισμούς' },
    exact: 'Ακριβής τιμή εξόδου του μοντέλου', exactNote: 'Η ακριβής τιμή 0% ή 100% αποτελεί χαρακτηριστικό της εξόδου του μοντέλου και δεν συνεπάγεται ιατρική βεβαιότητα.',
    unit: 'ποσοστιαίες μονάδες', gapHeading: 'Απόκλιση μεταξύ μοντέλων',
    gapNote: 'Η διαφορά μεταξύ της υψηλότερης και της χαμηλότερης εκτίμησης των μοντέλων. Δεν αποτελεί μέτρο της αβεβαιότητας των προβλέψεων.' },
};
const shown = (p, lang) => {
  const e = estimateParts(p);
  return LANG[lang].dec(`${e.prefix}${e.percent.toFixed(e.digits)}%`);
};
// Words that must not appear in the comparison: estimate categories and ranking or preference badges.
const FORBIDDEN = {
  en: /\b(low|moderate|high|preferred|recommended|best|most accurate|winner)\b/i,
  el: /(χαμηλή|μέτρια|υψηλή|προτιμώμενο|προτεινόμενο|καλύτερο|ακριβέστερο)/i,
};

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

// Records CSP violations and console errors from the first script on.
const RECORD = () => {
  window.__csp = [];
  document.addEventListener('securitypolicyviolation', (e) => window.__csp.push(`${e.violatedDirective} ${e.blockedURI}`));
};

async function open(browser, base, { lang = 'en', theme = 'light', width = 1280, routes = {} } = {}) {
  const ctx = await browser.newContext({ viewport: { width, height: 900 }, reducedMotion: 'reduce' });
  await ctx.addInitScript(RECORD);
  await ctx.addInitScript((t) => { try { localStorage.setItem('theme', t); } catch {} }, theme);
  const page = await ctx.newPage();
  const problems = [];
  page.on('pageerror', (e) => problems.push(`page error: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error') problems.push(`console: ${m.text()}`); });
  for (const [file, body] of Object.entries(routes)) {
    await page.route(`**/data/${file}`, (route) => (typeof body === 'number'
      ? route.fulfill({ status: body, body: '' })
      : route.fulfill({ status: 200, contentType: 'application/json', body: typeof body === 'string' ? body : JSON.stringify(body) })));
  }
  await page.goto(base + LANG[lang].path, { waitUntil: 'networkidle' });
  return { ctx, page, problems };
}

// What the predictor shows, measured in the page.
const READ = () => {
  const text = (e) => { const r = document.createRange(); r.selectNodeContents(e); return r.getBoundingClientRect(); };
  const track = document.querySelector('.scale-track').getBoundingClientRect();
  const ink = getComputedStyle(document.documentElement).getPropertyValue('--ink').trim();
  const gap = document.querySelector('.disagreement');
  const rows = [...document.querySelectorAll('.readout')].map((row) => {
    const m = document.querySelector(`.marker.${row.dataset.key}`).getBoundingClientRect();
    const rr = row.getBoundingClientRect();
    return {
      key: row.dataset.key,
      model: row.dataset.model,
      name: row.querySelector('.readout-name').textContent,
      abbr: row.querySelector('.readout-abbr').textContent,
      value: row.querySelector('.readout-value').textContent,
      role: row.querySelector('.readout-role').textContent,
      exact: !row.querySelector('.readout-exact').hidden && row.querySelector('.readout-exact').getClientRects().length > 0 ? row.querySelector('.readout-exact').textContent : null,
      accName: row.getAttribute('aria-labelledby').split(' ').map((id) => document.getElementById(id).textContent).join(' '),
      colour: getComputedStyle(row.querySelector('.readout-value')).color,
      ink: `rgb(${[1, 3, 5].map((i) => parseInt(ink.slice(i, i + 2), 16)).join(', ')})`,
      border: getComputedStyle(row).borderLeftColor,
      text: row.textContent,
      glyph: getComputedStyle(row.querySelector('.readout-id .glyph')).fill,
      laneGlyph: getComputedStyle(document.querySelector(`.marker.${row.dataset.key} .glyph`)).fill,
      shape: row.querySelector('.readout-id .glyph').firstElementChild.tagName,
      marker: { x: m.left + m.width / 2, y: m.top + m.height / 2, left: m.left, right: m.right, top: m.top, bottom: m.bottom },
      nameBox: text(row.querySelector('.readout-name')),
      row: { left: rr.left, right: rr.right, top: rr.top, bottom: rr.bottom },
    };
  });
  const plot = document.querySelector('.scale-plot').getBoundingClientRect();
  const note = document.querySelector('#exact-note');
  return { track: { left: track.left, right: track.right, width: track.width }, plot: { left: plot.left, right: plot.right }, rows,
    exactNote: note.hidden || !note.getClientRects().length ? null : note.textContent,
    gap: { heading: gap.querySelector('h4').textContent, value: gap.querySelector('.disagreement-value').textContent, note: gap.querySelector('.disagreement-note').textContent,
      raw: Number(gap.dataset.value), visible: gap.getClientRects().length > 0, colour: getComputedStyle(gap.querySelector('.disagreement-value')).color },
    comparison: document.querySelector('.comparison').textContent,
    categories: document.querySelectorAll('[data-band], .readout-band, .scale-labels').length,
    scaleLabel: document.querySelector('.scale').getAttribute('aria-label'), csp: window.__csp };
};

// The patient the form describes, read back from the page, and the three models' estimates for it.
async function expected(page) {
  const p = await page.evaluate(() => ({
    gender: document.querySelector('input[name="gender"]:checked').value,
    smoking_history: document.querySelector('#in-smoking').value,
    hypertension: document.querySelector('#in-hypertension').checked ? 1 : 0,
    heart_disease: document.querySelector('#in-heart_disease').checked ? 1 : 0,
    age: document.querySelector('#in-age').value,
    bmi: document.querySelector('#in-bmi').value,
    HbA1c_level: document.querySelector('#in-HbA1c_level').value,
    blood_glucose_level: document.querySelector('#in-blood_glucose_level').value,
  }));
  // An emptied or invalid box falls back to the approved default profile, like the page.
  for (const f of ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']) p[f] = clampInput(p[f], { ...FORM.numeric[f], mean: DEFAULT_PROFILE[f] });
  return Object.fromEntries(KEYS.map((k) => [k, PREDICT[k](MODEL[k], vectorize(MODEL[k].features, p))]));
}

function checkShown(s, probs, lang, where) {
  const L = LANG[lang];
  assert.deepEqual(s.rows.map((r) => r.key), KEYS, `${where}: rows in the fixed order`);
  for (const r of s.rows) {
    const prob = probs[r.key];
    const isExact = prob === 0 || prob === 1;
    assert.equal(r.value, shown(prob, lang), `${where}: ${r.key} value`);
    // Exact 0% or 100% only for an exact output; a near-saturated output never shows 0% or 100%.
    if (!isExact) assert.doesNotMatch(r.value, /^(0|100)%$/, `${where}: ${r.key} near-saturated value shown as exact`);
    assert.equal(r.exact, isExact ? L.exact : null, `${where}: ${r.key} exact-output descriptor`);
    if (!isExact) assert.ok(!r.text.includes(L.exact), `${where}: ${r.key} carries a hidden descriptor`);
    assert.equal(r.accName, [r.name, r.value, r.role, ...(isExact ? [L.exact] : [])].join(' '), `${where}: ${r.key} accessible name`);
    assert.equal(r.role, L.roles[r.key], `${where}: ${r.key} role`);
    assert.equal(r.colour, r.ink, `${where}: ${r.key} value in the neutral text colour`);
    assert.equal(r.border, r.glyph, `${where}: ${r.key} card border in the model's colour`);
    assert.ok(Math.abs(r.marker.x - (s.track.left + prob * s.track.width)) <= 1, `${where}: ${r.key} marker at ${r.marker.x}, want ${s.track.left + prob * s.track.width}`);
    assert.ok(r.marker.left >= s.plot.left - 0.5 && r.marker.right <= s.plot.right + 0.5, `${where}: ${r.key} marker clipped`);
  }
  const anyExact = KEYS.some((k) => probs[k] === 0 || probs[k] === 1);
  assert.equal(s.exactNote, anyExact ? L.exactNote : null, `${where}: exact-output explanation`);
  // Disagreement: always shown, from the unrounded estimates, two decimals, in percentage points.
  const gap = disagreement(probs);
  assert.ok(s.gap.visible, `${where}: disagreement shown`);
  assert.equal(s.gap.heading, L.gapHeading);
  assert.equal(s.gap.note, L.gapNote);
  // The fixture's recorded scikit-learn outputs can differ from the browser's by ~1e-9 (models.test.mjs).
  assert.ok(Math.abs(s.gap.raw - gap) < 1e-6, `${where}: disagreement ${s.gap.raw}, want ${gap}`);
  // I5B display rule, from the page's own raw value: exactly 0 -> 0.00, below 0.01 -> <0.01, else two decimals.
  const gapShown = s.gap.raw === 0 ? '0.00' : s.gap.raw < 0.01 ? '<0.01' : s.gap.raw.toFixed(2);
  assert.equal(s.gap.value, `${L.dec(gapShown)} ${L.unit}`, `${where}: disagreement text`);
  assert.equal(s.gap.colour, s.rows[0].ink, `${where}: disagreement in the neutral text colour`);
  // No estimate categories and no ranking or preference badges anywhere in the comparison.
  assert.equal(s.categories, 0, `${where}: category elements`);
  assert.doesNotMatch(s.comparison, FORBIDDEN[lang], `${where}: category or ranking words`);
  for (let i = 1; i < s.rows.length; i++) {
    assert.ok(s.rows[i].marker.top >= s.rows[i - 1].marker.bottom - 0.5, `${where}: ${s.rows[i - 1].key} and ${s.rows[i].key} markers overlap`);
  }
}

// Stand-in models with one constant output each, in the published formats and feature order.
const constant = {
  lr: (p) => ({ ...MODEL.lr, intercept: p === 0 ? -1000 : p === 1 ? 1000 : Math.log(p / (1 - p)), coef: MODEL.lr.coef.map(() => 0) }),
  rf: (p) => ({ features: MODEL.rf.features, trees: [{ f: [-1], t: [-2], l: [-1], r: [-1], v: [p] }] }),
  gam: (p) => ({ ...MODEL.gam, intercept: p === 0 ? -1000 : p === 1 ? 1000 : Math.log(p / (1 - p)), terms: [], linear: {} }),
};
const routesFor = (probs) => Object.fromEntries(KEYS.map((k) => [`model_${k}.json`, constant[k](probs[k])]));
const valueOf = (k, m) => PREDICT[k](m, vectorize(m.features, {}));

const withBrowsers = (fn) => async () => {
  const server = await serve();
  const base = `http://localhost:${server.address().port}${PREFIX}`;
  const browsers = await launchAll();
  try {
    for (const [name, browser] of browsers) await fn(browser, base, name);
  } finally {
    for (const [, b] of browsers) await b.close();
    server.close();
  }
};
const skip = !playwright && 'playwright not installed';

test('every input updates all three estimates at once, with the browser evaluators', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    const { ctx, page, problems } = await open(browser, base, { lang });
    await page.waitForSelector('.readout-value', { timeout: 15000 });
    const where = `${name} ${lang}`;
    const steps = [
      ['start', async () => {}],
      ['gender', () => page.check('input[name="gender"][value="Male"]', { force: true })],
      ['age box', () => page.fill('#in-age', '67')],
      ['bmi box', () => page.fill('#in-bmi', '35.5')],
      ['HbA1c box', () => page.fill('#in-HbA1c_level', '6.6')],
      ['glucose box', () => page.fill('#in-blood_glucose_level', '200')],
      ['glucose slider', async () => { await page.focus('#in-blood_glucose_level-range'); await page.keyboard.press('ArrowRight'); }],
      ['HbA1c slider', async () => { await page.focus('#in-HbA1c_level-range'); await page.keyboard.press('ArrowRight'); }],
      ['age slider', async () => { await page.focus('#in-age-range'); await page.keyboard.press('ArrowLeft'); }],
      ['bmi slider', async () => { await page.focus('#in-bmi-range'); await page.keyboard.press('ArrowRight'); }],
      ['hypertension', () => page.check('#in-hypertension')],
      ['heart disease', () => page.check('#in-heart_disease')],
      ['smoking', () => page.selectOption('#in-smoking', 'current')],
      ['empty box', () => page.fill('#in-bmi', '')],
      ['out of range', () => page.fill('#in-blood_glucose_level', '9999')],
    ];
    let before = null;
    for (const [what, act] of steps) {
      await act();
      // No waiting: the rows must already show the new estimates when the input event has run.
      const s = await page.evaluate(READ);
      const probs = await expected(page);
      checkShown(s, probs, lang, `${where} after ${what}`);
      if (before && what !== 'empty box') {
        assert.ok(KEYS.some((k) => probs[k] !== before[k]), `${where}: ${what} changed no estimate`);
      }
      before = probs;
      // The scale's description lists all three, in the same order and format as the rows.
      const spoken = s.rows.map((r) => `${r.name} ${r.value}`);
      let at = -1;
      for (const part of spoken) {
        const i = s.scaleLabel.indexOf(part);
        assert.ok(i > at, `${where} after ${what}: scale description "${s.scaleLabel}" lacks "${part}"`);
        at = i;
      }
    }
    assert.deepEqual(await page.evaluate(() => window.__csp), [], `${where}: CSP violations`);
    assert.deepEqual(problems, [], `${where}: errors`);
    await ctx.close();
  }
}));

test('the original glucose and HbA1c scenarios, and their transition boundaries', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  const cases = json('../fixtures/model_scenarios.json').cases;
  for (const lang of ['en', 'el']) {
    const { ctx, page, problems } = await open(browser, base, { lang, width: 390 });
    await page.waitForSelector('.readout-value', { timeout: 15000 });
    for (const c of cases) {
      for (const f of ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']) await page.fill(`#in-${f}`, String(c.input[f]));
      await page.check(`input[name="gender"][value="${c.input.gender}"]`, { force: true });
      await page.selectOption('#in-smoking', c.input.smoking_history);
      await page.setChecked('#in-hypertension', Boolean(c.input.hypertension));
      await page.setChecked('#in-heart_disease', Boolean(c.input.heart_disease));
      const s = await page.evaluate(READ);
      const where = `${name} ${lang} ${c.name ?? JSON.stringify(c.input)}`;
      // The page shows exactly the recorded scikit-learn estimates (the fixture), not a smoothed or adjusted value.
      checkShown(s, { lr: c.lr, rf: c.rf, gam: c.gam }, lang, where);
    }
    assert.deepEqual(problems, [], `${name} ${lang}: errors`);
    await ctx.close();
  }
}));

test('the published models: Random Forest exactly 0% and 100%, near-saturated estimates and large disagreement', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  // Synthetic inputs on the default profile (I5A-0 scenarios). The raw outputs come from the published
  // model files through the same evaluators; nothing is rounded before the comparison.
  const CASES = [
    ['RF exactly 0%', { HbA1c_level: 4.0, blood_glucose_level: 90 }, { rf: 0 }, ['<0.01%', '0%', '<0.01%']],
    ['RF exactly 100%', { HbA1c_level: 7.0, blood_glucose_level: 140 }, { rf: 1 }, ['8.23%', '100%', '97.51%']],
    ['near saturation', { HbA1c_level: 9.0, blood_glucose_level: 300 }, { rf: 1 }, null],
    ['never-observed pair', { HbA1c_level: 7.0, blood_glucose_level: 90 }, {}, null],
  ];
  for (const lang of ['en', 'el']) {
    for (const width of [1280, 360]) {
      const { ctx, page, problems } = await open(browser, base, { lang, width });
      await page.waitForSelector('.readout-value', { timeout: 15000 });
      for (const [what, input, exact, values] of CASES) {
        for (const [f, v] of Object.entries(input)) await page.fill(`#in-${f}`, String(v));
        const probs = await expected(page);
        for (const [k, v] of Object.entries(exact)) assert.equal(probs[k], v, `${what}: ${k} raw output`);
        const s = await page.evaluate(READ);
        const where = `${name} ${lang} ${width}px ${what}`;
        checkShown(s, probs, lang, where);
        if (values) assert.deepEqual(s.rows.map((r) => r.value), values.map(LANG[lang].dec), `${where}: values`);
        if (what === 'RF exactly 0%') {
          // I5B: the raw disagreement (about 0.0018 points) is not zero, so it is shown as <0.01 (never 0.00), in
          // the visible text and in the announcement; data-value keeps the raw number.
          assert.ok(s.gap.raw > 0 && s.gap.raw < 0.01, `${where}: raw disagreement ${s.gap.raw}`);
          assert.equal(s.gap.value, `${LANG[lang].dec('<0.01')} ${LANG[lang].unit}`, `${where}: disagreement text`);
          await page.waitForFunction((t) => document.querySelector('#predict-summary').textContent.includes(t), `${LANG[lang].gapHeading}: ${LANG[lang].dec('<0.01')} ${LANG[lang].unit}`, { timeout: 5000 });
        }
        if (what === 'near saturation') {
          // GAM is above 99.99% but below 1: never shown as 100%, never marked exact.
          assert.ok(probs.gam > 0.9999 && probs.gam < 1, `${where}: GAM ${probs.gam}`);
          assert.equal(s.rows[2].value, '>' + LANG[lang].dec('99.99%'));
        }
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width, `${where}: page wider than the screen`);
      }
      assert.deepEqual(problems, [], `${name} ${lang} ${width}: errors`);
      await ctx.close();
    }
  }
}));

test('exact 0% and 100%, near-saturated values, identical and nearly identical estimates, and zero disagreement', { skip, timeout: 400000 }, withBrowsers(async (browser, base, name) => {
  const sets = [
    ['all exactly 0%', { lr: 0, rf: 0, gam: 0 }],
    ['all exactly 100%', { lr: 1, rf: 1, gam: 1 }],
    ['identical 50%', { lr: 0.5, rf: 0.5, gam: 0.5 }],
    ['nearly identical', { lr: 0.3, rf: 0.3001, gam: 0.3002 }],
    ['ends and middle', { lr: 0, rf: 1, gam: 0.5 }],
    ['near both ends', { lr: 0.00004, rf: 0.99999, gam: 0.0001 }],
    ['near 100% and exactly 0%', { lr: 0.9999, rf: 0, gam: 0.99995 }],
    ['at the dataset rate', { lr: 0.0882, rf: 0.0882, gam: 0.0882 }],
    // I5B disagreement display: a tiny positive difference (shown <0.01) and one just above the 0.01 boundary
    // (shown 0.01). The stand-ins reproduce a value only to ~1e-12, so the exact boundary is tested in models.test.mjs.
    ['tiny positive disagreement', { lr: 0.3, rf: 0.3, gam: 0.30000001 }],
    ['disagreement just above the 0.01 boundary', { lr: 0.3, rf: 0.3, gam: 0.30011 }],
  ];
  for (const lang of ['en', 'el']) {
    for (const theme of ['light', 'dark']) {
      for (const [what, target] of sets) {
        const routes = routesFor(target);
        // The stand-ins give exactly these values in the browser evaluators (checked here in Node too).
        const probs = Object.fromEntries(KEYS.map((k) => [k, valueOf(k, routes[`model_${k}.json`])]));
        for (const k of KEYS) {
          if (target[k] === 0 || target[k] === 1 || k === 'rf') assert.equal(probs[k], target[k], `${what} ${k} stand-in`);
          else assert.ok(Math.abs(probs[k] - target[k]) < 1e-12, `${what} ${k} stand-in`);
        }
        const { ctx, page, problems } = await open(browser, base, { lang, theme, routes });
        await page.waitForSelector('.readout-value', { timeout: 15000 });
        for (const width of [1440, 1024, 768, 390, 320]) {
          await page.setViewportSize({ width, height: 900 });
          await page.fill('#in-age', '40'); // any input: the stand-ins ignore them
          const where = `${name} ${lang} ${theme} ${width}px ${what}`;
          const s = await page.evaluate(READ);
          checkShown(s, probs, lang, where);
          if (what.startsWith('all exactly 0')) for (const r of s.rows) assert.ok(Math.abs(r.marker.x - s.track.left) <= 0.5, `${where}: ${r.key} not at 0%`);
          if (what.startsWith('all exactly 100')) for (const r of s.rows) assert.ok(Math.abs(r.marker.x - s.track.right) <= 0.5, `${where}: ${r.key} not at 100%`);
          if (new Set(KEYS.map((k) => probs[k])).size === 1) assert.equal(s.gap.raw, 0, `${where}: zero disagreement`);
          if (what.startsWith('tiny')) assert.ok(s.gap.raw > 0 && s.gap.value.startsWith(LANG[lang].dec('<0.01')), `${where}: ${s.gap.value}`);
          if (what.includes('0.01 boundary')) assert.ok(s.gap.raw > 0.01 && s.gap.value.startsWith(LANG[lang].dec('0.01')), `${where}: ${s.gap.value}`);
          if (new Set(KEYS.map((k) => probs[k])).size === 1) assert.ok(s.gap.value.startsWith(LANG[lang].dec('0.00')), `${where}: ${s.gap.value}`);
          if (what.startsWith('identical') || what.startsWith('all') || what.startsWith('at the')) {
            const xs = s.rows.map((r) => r.marker.x);
            assert.ok(Math.max(...xs) - Math.min(...xs) <= 0.5, `${where}: identical estimates drawn at different positions`);
          }
        }
        assert.deepEqual(problems, [], `${name} ${what}: errors`);
        await ctx.close();
      }
    }
  }
}));

test('long Greek model names wrap inside their rows and are never cut off', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  // A deliberately long name made of the page's existing Greek words (a stress test, not proposed wording).
  const LONG = 'Λογιστική παλινδρόμηση Λογιστική παλινδρόμηση Λογιστική παλινδρόμηση';
  for (const theme of ['light', 'dark']) {
    const { ctx, page, problems } = await open(browser, base, { lang: 'el', theme });
    await page.waitForSelector('.readout-value', { timeout: 15000 });
    await page.evaluate((text) => document.querySelectorAll('.readout-name').forEach((n) => { n.textContent = text; }), LONG);
    for (let width = 320; width <= 1440; width += width < 520 ? 10 : 40) {
      await page.setViewportSize({ width, height: 900 });
      const s = await page.evaluate(READ);
      const where = `${name} ${theme} ${width}px`;
      for (const r of s.rows) {
        assert.equal(r.name, LONG, `${where}: ${r.key} name changed`);
        assert.ok(r.nameBox.left >= r.row.left && r.nameBox.right <= r.row.right + 0.5, `${where}: ${r.key} name outside its row`);
        assert.ok(r.nameBox.bottom <= r.row.bottom, `${where}: ${r.key} name below its row`);
      }
      const cut = await page.evaluate(() => [...document.querySelectorAll('.readout-name, .readout-value, .readout-role, .readout-exact')]
        .filter((e) => e.scrollWidth > e.clientWidth + 1 || getComputedStyle(e).textOverflow === 'ellipsis').map((e) => e.className));
      assert.deepEqual(cut, [], `${where}: cut-off text`);
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width, `${where}: page wider than the screen`);
    }
    assert.deepEqual(problems, [], `${name} ${theme}: errors`);
    await ctx.close();
  }
}));

test('keyboard use, focus, accessible names, identity without colour, and language and theme switching', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    const { ctx, page, problems } = await open(browser, base, { lang });
    await page.waitForSelector('.readout-value', { timeout: 15000 });
    const where = `${name} ${lang}`;

    // Each row is a group named by its own visible text: model, estimate and role.
    for (const k of KEYS) {
      const row = page.locator(`.readout[data-key="${k}"]`);
      const label = await row.evaluate((r) => r.getAttribute('aria-labelledby').split(' ').map((id) => document.getElementById(id).textContent).join(' '));
      const visible = await row.evaluate((r) => ['.readout-name', '.readout-value', '.readout-role'].map((s) => r.querySelector(s).textContent).join(' '));
      assert.equal(label, visible, `${where}: ${k} row name`);
      assert.equal(await page.getByRole('group', { name: label, exact: true }).count(), 1, `${where}: ${k} group by name`);
    }
    // The decorative shapes, lane names, ticks and lines are hidden from assistive technology; the scale has
    // one description, which includes the dataset reference rate.
    assert.equal(await page.locator('.readout .glyph:not([aria-hidden="true"]), .lane-ids:not([aria-hidden="true"]), .lanes:not([aria-hidden="true"]), .scale-ticks:not([aria-hidden="true"]), .scale-track:not([aria-hidden="true"]), .scale-key-line:not([aria-hidden="true"])').count(), 0, `${where}: hidden decorations`);
    assert.equal(await page.getAttribute('.scale', 'role'), 'img');
    assert.match(await page.getAttribute('.scale', 'aria-label'), lang === 'en' ? /Dataset positive-label rate: 8\.82%$/ : /Ποσοστό θετικών καταγραφών στο σύνολο δεδομένων: 8,82%$/);
    assert.equal(await page.getAttribute('.comparison', 'role'), 'group');
    assert.equal(await page.getAttribute('.disagreement', 'role'), 'group');
    // The announcement (after the inputs settle) includes the disagreement.
    await page.waitForFunction(() => document.querySelector('#predict-summary').textContent.length > 0, null, { timeout: 5000 });
    assert.match(await page.textContent('#predict-summary'), lang === 'en' ? /Model disagreement: \d+\.\d\d percentage points/ : /Απόκλιση μεταξύ μοντέλων: \d+,\d\d ποσοστιαίες μονάδες/);
    assert.equal(await page.locator('#predict-summary[role="status"][aria-live="polite"]').count(), 1);

    // Identity never relies on colour alone: a different shape and abbreviation for each model, in the rows and the lanes.
    const s = await page.evaluate(READ);
    assert.deepEqual(s.rows.map((r) => r.abbr), ['LR', 'RF', 'GAM'], `${where}: abbreviations`);
    assert.deepEqual(s.rows.map((r) => r.shape), ['circle', 'rect', 'path'], `${where}: shapes`);
    assert.deepEqual(await page.$$eval('.lane-id', (els) => els.map((e) => [e.textContent, e.querySelector('.glyph').firstElementChild.tagName])),
      [['LR', 'circle'], ['RF', 'rect'], ['GAM', 'path']], `${where}: lane identifiers`);
    for (const r of s.rows) assert.equal(r.glyph, r.laneGlyph, `${where}: ${r.key} row and lane colours`);
    assert.equal(new Set(s.rows.map((r) => r.glyph)).size, 3, `${where}: three model colours`);

    // Keyboard: Tab reaches every control in order and each shows a visible focus ring; the rows are not tab stops.
    const order = ['in-age', 'in-age-range', 'in-bmi', 'in-bmi-range', 'in-HbA1c_level', 'in-HbA1c_level-range',
      'in-blood_glucose_level', 'in-blood_glucose_level-range', 'in-hypertension', 'in-heart_disease', 'in-smoking'];
    await page.focus('input[name="gender"]:checked');
    for (const id of order) {
      await page.keyboard.press('Tab');
      const f = await page.evaluate(() => {
        const e = document.activeElement;
        const ring = (x) => { const c = getComputedStyle(x); return c.outlineStyle !== 'none' && parseFloat(c.outlineWidth) >= 2; };
        return { id: e.id, ring: ring(e) || ring(e.closest('label') ?? e) };
      });
      assert.equal(f.id, id, `${where}: tab order`);
      assert.ok(f.ring, `${where}: ${id} focus ring`);
    }
    await page.focus('#in-HbA1c_level-range');
    const v0 = await page.textContent('.readout[data-key="gam"] .readout-value');
    for (let i = 0; i < 10; i++) await page.keyboard.press('ArrowRight');
    assert.notEqual(await page.textContent('.readout[data-key="gam"] .readout-value'), v0, `${where}: keyboard changes the estimates`);
    assert.equal(await page.locator('.readout[tabindex], .scale[tabindex], .marker[tabindex]').count(), 0, `${where}: no extra tab stops`);

    // Theme switching: model colours follow the theme; rows, scale and disagreement still agree.
    const lightColours = s.rows.map((r) => r.glyph);
    await page.click('.theme-toggle');
    const d = await page.evaluate(READ);
    assert.notDeepEqual(d.rows.map((r) => r.glyph), lightColours, `${where}: model colours follow the theme`);
    checkShown(d, await expected(page), lang, `${where} dark`);

    // Language switching keeps the predictor working in the other language.
    await page.click('.topbar nav a[hreflang]');
    await page.waitForSelector('.readout-value', { timeout: 15000 });
    const other = lang === 'en' ? 'el' : 'en';
    assert.equal(await page.getAttribute('html', 'lang'), other, `${where}: switched language`);
    checkShown(await page.evaluate(READ), await expected(page), other, `${where} → ${other}`);
    assert.deepEqual(problems, [], `${where}: errors`);
    await ctx.close();
  }
}));

test('a model file that fails to load shows the page error message, never partial or invented results', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const [file, body] of [['model_gam.json', 404], ['model_rf.json', 500], ['model_lr.json', '{"truncated": ']]) {
    for (const lang of ['en', 'el']) {
      const { ctx, page, problems } = await open(browser, base, { lang, routes: { [file]: body } });
      const where = `${name} ${lang} ${file} ${body}`;
      await page.waitForSelector('#load-error:not([hidden])', { timeout: 15000 });
      assert.equal(await page.locator('.readout').count(), 0, `${where}: no rows`);
      assert.equal(await page.locator('.marker').count(), 0, `${where}: no markers`);
      // The failure is reported once in the console by the page's own handler; nothing throws.
      assert.ok(problems.every((p) => p.startsWith('console:')), `${where}: ${problems}`);
      assert.deepEqual(await page.evaluate(() => window.__csp), [], `${where}: CSP violations`);
      await ctx.close();
    }
  }
}));

test('the stand-in model check: the real models never give the same value as a stand-in by accident', () => {
  // Guards the routing tests above: every stand-in must differ from the published model it replaces.
  for (const k of KEYS) assert.notDeepEqual(constant[k](0.5), MODEL[k]);
  assert.equal(NAME.gam, 'Monotone piecewise-linear GAM');
});
