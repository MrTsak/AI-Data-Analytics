// The training-data coverage notice and the approved default profile, in the browser. Checks the
// defaults and the fallback when a box is emptied, the classification shown at the glucose and HbA1c
// gap boundaries, sparse and unsupported BMI, poorly represented combinations and multiple
// limitations, with the approved English and Greek wording exactly; the native disclosure (state kept
// across updates, focus kept in the input, keyboard use, accessible names); theme and language
// switching; a coverage file that fails to load; unchanged model estimates; no unexpected requests or
// storage; and text that stays inside the notice from 320px to 1440px. Chromium, Firefox and WebKit.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DEFAULT_PROFILE, predictLR, predictRF, predictGAM, vectorize, estimateParts } from '../../web/js/models.js';
import { limitations, pairStatus } from '../../web/js/coverage.js';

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
const COVERAGE = json('../../web/data/coverage.json');
const PREDICT = { lr: predictLR, rf: predictRF, gam: predictGAM };
const KEYS = ['lr', 'rf', 'gam'];

// The approved wording (docs/content-inventory.md, V1–V8), copied here independently of the page.
const TEXT = {
  en: {
    path: '',
    heading: 'Training data coverage',
    summary: {
      transition: 'An input falls within a gap in the training data.',
      multiple: 'Multiple limitations in training data coverage.',
      unsupported: 'An input has insufficient coverage in the training data.',
      sparse: 'Few training observations are available near an input value.',
      combination: 'The combination of characteristics is poorly represented.',
      between: 'An input lies between recorded training values.',
      isolated: 'An input has an unusual pattern in the training data.',
    },
    recorded: 'This value is present in the training data.',
    between: (lo, hi) => `No training observations between ${lo} and ${hi}.`,
    transition: (lo, hi) => `No observations between ${lo} and ${hi}, where observed diabetes rates differ sharply.`,
    sparse: 'Few training observations near this value.',
    unsupported: 'Insufficient training observations near this value.',
    isolated: 'The observed diabetes rate differs sharply from those at neighbouring recorded values.',
    combination: 'Few or no training observations share these ranges and conditions.',
    // I5B: the coverage disclaimer approved for the panel supersedes the earlier one.
    disclaimer: 'This information describes training data coverage, not prediction confidence or medical reliability. It does not change your inputs or the model estimates.',
    pair: { label: 'Laboratory combination', recorded: 'Recorded', notRecorded: 'Not recorded', together: 'Recorded together', notTogether: 'Not recorded together',
      recordedNote: 'This exact combination of HbA1c and blood glucose appears in the training data.',
      jointNote: 'Both laboratory values appear individually in the training data, but no training record contains this exact combination.',
      valueNote: 'At least one laboratory value is absent from the training data. This exact combination has therefore not been observed during training.',
      records: 'Training records with this combination',
      limitation: 'A recorded laboratory combination does not establish that the complete input profile is represented in the training data.' },
    show: 'Show details',
    hide: 'Hide details',
    name: { age: 'Age', bmi: 'BMI', HbA1c_level: 'HbA1c', blood_glucose_level: 'Blood glucose', hypertension: 'Hypertension', heart_disease: 'Heart disease' },
    unit: { age: 'years', bmi: 'kg/m²', HbA1c_level: '%', blood_glucose_level: 'mg/dL' },
    yes: 'Yes',
    no: 'No',
    dec: (s) => s,
  },
  el: {
    path: 'el/',
    heading: 'Κάλυψη δεδομένων εκπαίδευσης',
    summary: {
      transition: 'Μια τιμή εισόδου βρίσκεται σε κενό των δεδομένων εκπαίδευσης.',
      multiple: 'Πολλαπλοί περιορισμοί στην κάλυψη των δεδομένων εκπαίδευσης.',
      unsupported: 'Μια τιμή εισόδου δεν καλύπτεται επαρκώς από τα δεδομένα εκπαίδευσης.',
      sparse: 'Υπάρχουν λίγες παρατηρήσεις εκπαίδευσης κοντά σε μια τιμή εισόδου.',
      combination: 'Ο συνδυασμός χαρακτηριστικών δεν εκπροσωπείται επαρκώς.',
      between: 'Μια τιμή εισόδου βρίσκεται μεταξύ καταγεγραμμένων τιμών.',
      isolated: 'Μια τιμή εισόδου παρουσιάζει ασυνήθιστο μοτίβο στα δεδομένα εκπαίδευσης.',
    },
    recorded: 'Η τιμή αυτή υπάρχει στα δεδομένα εκπαίδευσης.',
    between: (lo, hi) => `Δεν υπάρχουν παρατηρήσεις εκπαίδευσης μεταξύ ${lo} και ${hi}.`,
    transition: (lo, hi) => `Δεν υπάρχουν παρατηρήσεις μεταξύ ${lo} και ${hi}, όπου τα ποσοστά διαβήτη διαφέρουν σημαντικά.`,
    sparse: 'Λίγες παρατηρήσεις εκπαίδευσης κοντά σε αυτή την τιμή.',
    unsupported: 'Ανεπαρκείς παρατηρήσεις εκπαίδευσης κοντά σε αυτή την τιμή.',
    isolated: 'Το παρατηρούμενο ποσοστό διαβήτη διαφέρει σημαντικά από εκείνα των γειτονικών καταγεγραμμένων τιμών.',
    combination: 'Λίγες ή καθόλου παρατηρήσεις εκπαίδευσης αντιστοιχούν σε αυτά τα εύρη τιμών και τις παθήσεις.',
    disclaimer: 'Οι πληροφορίες αυτές περιγράφουν την κάλυψη των δεδομένων εκπαίδευσης και όχι τη βεβαιότητα των προβλέψεων ή την ιατρική αξιοπιστία τους. Δεν μεταβάλλουν τις τιμές που έχεις εισαγάγει ούτε τις εκτιμήσεις των μοντέλων.',
    pair: { label: 'Συνδυασμός εργαστηριακών τιμών', recorded: 'Καταγεγραμμένη τιμή', notRecorded: 'Μη καταγεγραμμένη τιμή', together: 'Καταγεγραμμένος συνδυασμός', notTogether: 'Μη καταγεγραμμένος συνδυασμός',
      recordedNote: 'Ο συγκεκριμένος συνδυασμός HbA1c και γλυκόζης αίματος υπάρχει στα δεδομένα εκπαίδευσης.',
      jointNote: 'Και οι δύο εργαστηριακές τιμές εμφανίζονται μεμονωμένα στα δεδομένα εκπαίδευσης, αλλά καμία εγγραφή δεν περιέχει τον συγκεκριμένο συνδυασμό.',
      valueNote: 'Τουλάχιστον μία από τις εργαστηριακές τιμές απουσιάζει από τα δεδομένα εκπαίδευσης. Επομένως, ο συγκεκριμένος συνδυασμός δεν έχει παρατηρηθεί κατά την εκπαίδευση των μοντέλων.',
      records: 'Εγγραφές εκπαίδευσης με αυτόν τον συνδυασμό',
      limitation: 'Η παρουσία ενός συνδυασμού εργαστηριακών τιμών δεν συνεπάγεται ότι το σύνολο των χαρακτηριστικών που έχουν εισαχθεί εκπροσωπείται στα δεδομένα εκπαίδευσης.' },
    show: 'Εμφάνιση λεπτομερειών',
    hide: 'Απόκρυψη λεπτομερειών',
    name: { age: 'Ηλικία', bmi: 'BMI', HbA1c_level: 'HbA1c', blood_glucose_level: 'Γλυκόζη αίματος', hypertension: 'Υπέρταση', heart_disease: 'Καρδιοπάθεια' },
    unit: { age: 'έτη', bmi: 'kg/m²', HbA1c_level: '%', blood_glucose_level: 'mg/dL' },
    yes: 'Ναι',
    no: 'Όχι',
    dec: (s) => s.replace('.', ','),
  },
};
// The approved summary when the coverage file cannot be loaded (V9).
const UNAVAILABLE = {
  en: 'Training data coverage is currently unavailable. Model estimates remain available, but coverage limitations cannot be assessed.',
  el: 'Η ένδειξη κάλυψης των δεδομένων εκπαίδευσης δεν είναι προσωρινά διαθέσιμη. Οι εκτιμήσεις των μοντέλων παραμένουν διαθέσιμες, αλλά δεν είναι δυνατή η αξιολόγηση των περιορισμών κάλυψης.',
};
const NBSP = '\u00a0';
// "{feature}: {value} {unit}", with no space before the percent sign (approved typography).
const label = (L, f, v) => `${L.name[f]}: ${L.dec(v)}${L.unit[f] === '%' ? '' : ' '}${L.unit[f]}`;

// The boundary cases: each with the kinds the metadata gives (checked against the evaluator in Node
// too) and the exact list items expected in each language.
const BOUNDARIES = [
  ...[200, 220, 155, 159, 100, 126].map((g) => [{ blood_glucose_level: g }, []]),
  ...[201, 210, 211, 219].map((g) => [{ blood_glucose_level: g }, ['transition'],
    (L) => [`${label(L, 'blood_glucose_level', String(g))} ${L.transition('200', '220')}`]]),
  [{ blood_glucose_level: 156 }, ['between'], (L) => [`${label(L, 'blood_glucose_level', '156')} ${L.between('155', '158')}`]],
  [{ blood_glucose_level: 158 }, ['isolated'], (L) => [`${label(L, 'blood_glucose_level', '158')} ${L.recorded} ${L.isolated}`]],
  ...[6.6, 6.8, 5.0, 5.7].map((h) => [{ HbA1c_level: h }, []]),
  [{ HbA1c_level: 6.7 }, ['transition'], (L) => [`${label(L, 'HbA1c_level', '6.7')} ${L.transition(L.dec('6.6'), L.dec('6.8'))}`]],
  [{ HbA1c_level: 5.5 }, ['transition'], (L) => [`${label(L, 'HbA1c_level', '5.5')} ${L.transition(L.dec('5.0'), L.dec('5.7'))}`]],
  [{ bmi: 48 }, []],
  [{ bmi: 55 }, ['sparse'], (L) => [`${label(L, 'bmi', '55.0')} ${L.sparse}`]],
  [{ bmi: 11 }, ['sparse'], (L) => [`${label(L, 'bmi', '11.0')} ${L.sparse}`]],
  [{ bmi: 59.1 }, ['unsupported'], (L) => [`${label(L, 'bmi', '59.1')} ${L.unsupported}`]],
  [{ bmi: 10.2 }, ['unsupported'], (L) => [`${label(L, 'bmi', '10.2')} ${L.unsupported}`]],
  [{ age: 5, bmi: 40, blood_glucose_level: 280, HbA1c_level: 8.8, hypertension: 1, heart_disease: 1 }, ['combination'],
    (L) => [[L.combination, `${L.name.age}: <${NBSP}10 ${L.unit.age}`, `${L.name.bmi}: ≥${NBSP}${L.dec('40.0')} ${L.unit.bmi}`,
      `${L.name.blood_glucose_level}: ≥${NBSP}220 ${L.unit.blood_glucose_level}`, `${L.name.HbA1c_level}: ≥${NBSP}${L.dec('6.8')}${L.unit.HbA1c_level}`,
      `${L.name.hypertension}: ${L.yes}`, `${L.name.heart_disease}: ${L.yes}`].join(' ')]],
  [{ blood_glucose_level: 210, bmi: 55 }, ['transition', 'sparse'],
    (L) => [`${label(L, 'blood_glucose_level', '210')} ${L.transition('200', '220')}`, `${label(L, 'bmi', '55.0')} ${L.sparse}`]],
  [{ age: 58, bmi: 31.5, HbA1c_level: 6.0, blood_glucose_level: 145, hypertension: 1 }, []],
];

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
  const requests = [];
  page.on('pageerror', (e) => problems.push(`page error: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error') problems.push(`console: ${m.text()}`); });
  page.on('request', (r) => requests.push(r.url()));
  for (const [file, body] of Object.entries(routes)) {
    await page.route(`**/data/${file}`, (route) => (typeof body === 'number'
      ? route.fulfill({ status: body, body: '' })
      : route.fulfill({ status: 200, contentType: 'application/json', body })));
  }
  await page.goto(base + TEXT[lang].path, { waitUntil: 'networkidle' });
  await page.waitForSelector('.readout-value', { timeout: 15000 });
  return { ctx, page, problems, requests };
}

// Sets the form to a profile (the defaults, with the given changes) through its own controls.
async function setProfile(page, changes) {
  const p = { ...DEFAULT_PROFILE, ...changes };
  for (const f of ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']) {
    if (await page.inputValue(`#in-${f}`) !== String(p[f])) await page.fill(`#in-${f}`, String(p[f]));
  }
  await page.check(`input[name="gender"][value="${p.gender}"]`, { force: true });
  await page.selectOption('#in-smoking', p.smoking_history);
  await page.setChecked('#in-hypertension', Boolean(p.hypertension));
  await page.setChecked('#in-heart_disease', Boolean(p.heart_disease));
  return p;
}

// The panel as shown: visibility, state, texts and list items (each item's text with spaces normalised).
const NOTICE = () => {
  const n = document.querySelector('.coverage');
  const d = n.querySelector('details');
  return {
    // I5B: the panel is shown for every valid input; `hidden` is whether the earlier limitation notice
    // (summary sentence and details) is absent.
    panelHidden: n.hidden || getComputedStyle(n).display === 'none',
    hidden: n.querySelector('.coverage-summary').hidden || getComputedStyle(n.querySelector('.coverage-summary')).display === 'none',
    pair: n.dataset.pair ?? null,
    rows: [...n.querySelectorAll('.coverage-row')].filter((r) => !r.hidden && r.getClientRects().length).map((r) => [r.querySelector('dt').textContent, r.querySelector('dd').textContent]),
    pairNote: n.querySelector('.coverage-pair-note').hidden ? null : n.querySelector('.coverage-pair-note').textContent,
    pairLimit: n.querySelector('.coverage-pair-limit').hidden ? null : n.querySelector('.coverage-pair-limit').textContent,
    disclaimerShown: !n.querySelector('.coverage-disclaimer').hidden && n.querySelector('.coverage-disclaimer').getClientRects().length > 0,
    state: n.dataset.state,
    kinds: n.dataset.kinds ?? '',
    heading: n.querySelector('h3').textContent,
    summary: n.querySelector('.coverage-summary').textContent,
    toggle: n.querySelector('summary').textContent,
    open: d.open,
    detailsHidden: d.hidden,
    // Each item's label, detail and band labels, joined by single spaces (exact text otherwise).
    items: [...n.querySelectorAll('.coverage-list > li')].map((li) => [...li.querySelectorAll('.coverage-label, .coverage-detail')].map((e) => e.textContent).join(' ')),
    disclaimer: n.querySelector('.coverage-disclaimer').textContent,
  };
};

// I5B: the always-visible panel for profile p: HbA1c, glucose and joint support (exact lookup), the matching
// explanation, the record count and the limitation for a recorded pair, and the disclaimer. Plain text only.
function checkPanel(n, L, p, where) {
  const s = pairStatus(COVERAGE, p.HbA1c_level, p.blood_glucose_level);
  assert.ok(!n.panelHidden, `${where}: panel hidden`);
  assert.equal(n.heading, L.heading, `${where}: heading`);
  const rows = [[L.name.HbA1c_level, s.hba1c_recorded ? L.pair.recorded : L.pair.notRecorded],
    [L.name.blood_glucose_level, s.glucose_recorded ? L.pair.recorded : L.pair.notRecorded],
    [L.pair.label, s.recorded_together ? L.pair.together : L.pair.notTogether]];
  if (s.recorded_together) rows.push([L.pair.records, String(s.records)]);
  assert.deepEqual(n.rows, rows, `${where}: laboratory summary`);
  const state = s.recorded_together ? 'recorded' : s.hba1c_recorded && s.glucose_recorded ? 'not-recorded' : 'value-not-recorded';
  assert.equal(n.pair, state, `${where}: pair state`);
  assert.equal(n.pairNote, { recorded: L.pair.recordedNote, 'not-recorded': L.pair.jointNote, 'value-not-recorded': L.pair.valueNote }[state], `${where}: pair explanation`);
  assert.equal(n.pairLimit, s.recorded_together ? L.pair.limitation : null, `${where}: recorded-pair limitation`);
  assert.ok(n.disclaimerShown && n.disclaimer === L.disclaimer, `${where}: disclaimer`);
  return s;
}

const estimates = (p) => Object.fromEntries(KEYS.map((k) => [k, PREDICT[k](MODEL[k], vectorize(MODEL[k].features, p))]));
const shown = (prob, lang) => {
  const e = estimateParts(prob);
  return TEXT[lang].dec(`${e.prefix}${e.percent.toFixed(e.digits)}%`);
};
const readValues = (page) => page.$$eval('.readout', (rows) => Object.fromEntries(rows.map((r) => [r.dataset.key, r.querySelector('.readout-value').textContent])));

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

test('the boundary cases give the kinds the coverage evaluator gives (Node)', () => {
  for (const [changes, kinds] of BOUNDARIES) {
    assert.deepEqual(limitations(COVERAGE, { ...DEFAULT_PROFILE, ...changes }).map((l) => l.kind), kinds, JSON.stringify(changes));
  }
  assert.deepEqual(limitations(COVERAGE, DEFAULT_PROFILE), [], 'default profile');
});

test('the approved default profile on first render, and the fallback when a box is emptied or invalid', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    const { ctx, page, problems } = await open(browser, base, { lang });
    const where = `${name} ${lang}`;
    const form = await page.evaluate(() => ({
      age: document.querySelector('#in-age').value,
      bmi: document.querySelector('#in-bmi').value,
      HbA1c_level: document.querySelector('#in-HbA1c_level').value,
      blood_glucose_level: document.querySelector('#in-blood_glucose_level').value,
      ranges: ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level'].map((f) => Number(document.querySelector(`#in-${f}-range`).value)),
      gender: document.querySelector('input[name="gender"]:checked').value,
      smoking: document.querySelector('#in-smoking').value,
      hypertension: document.querySelector('#in-hypertension').checked,
      heart: document.querySelector('#in-heart_disease').checked,
    }));
    assert.deepEqual(form, {
      age: '42', bmi: '26.5', HbA1c_level: '5.7', blood_glucose_level: '140', ranges: [42, 26.5, 5.7, 140],
      gender: 'Female', smoking: 'No Info', hypertension: false, heart: false,
    }, `${where}: defaults`);
    assert.equal(await page.$eval('#in-smoking', (s) => s.selectedOptions[0].textContent), lang === 'en' ? 'No info' : 'Χωρίς στοιχεία', `${where}: smoking label`);
    // The estimates are exactly the models' own for the default profile, and the profile has no coverage limitation.
    const want = estimates(DEFAULT_PROFILE);
    assert.deepEqual(await readValues(page), Object.fromEntries(KEYS.map((k) => [k, shown(want[k], lang)])), `${where}: default estimates`);
    const n = await page.evaluate(NOTICE);
    assert.ok(n.hidden, `${where}: no limitation notice for the default profile`);
    assert.equal(n.state, 'none', `${where}: state`);
    // The panel itself is always shown: the default pair (5.7, 140) is recorded together in 489 training records.
    assert.equal(checkPanel(n, TEXT[lang], DEFAULT_PROFILE, where).records, 489);
    // The live summary describes the estimates only: no reassuring coverage message.
    await page.waitForFunction(() => document.getElementById('predict-summary').textContent.length > 0);
    const live = await page.textContent('#predict-summary');
    for (const s of Object.values(TEXT[lang].summary)) assert.ok(!live.includes(s), `${where}: live summary "${live}"`);
    assert.ok(!live.includes(TEXT[lang].heading), `${where}: live summary`);

    // Emptying a box (a number box holds no other invalid text) falls back to the default for that input, as at first render.
    for (const [f, typed] of [['bmi', ''], ['age', ''], ['HbA1c_level', ''], ['blood_glucose_level', '']]) {
      await page.fill(`#in-${f}`, '60');
      await page.fill(`#in-${f}`, typed);
      assert.deepEqual(await readValues(page), Object.fromEntries(KEYS.map((k) => [k, shown(want[k], lang)])), `${where}: ${f} "${typed}" uses the default`);
      await page.dispatchEvent(`#in-${f}`, 'change');
      assert.equal(await page.inputValue(`#in-${f}`), String(DEFAULT_PROFILE[f]), `${where}: ${f} box reset`);
      assert.equal(Number(await page.inputValue(`#in-${f}-range`)), DEFAULT_PROFILE[f], `${where}: ${f} slider reset`);
      assert.ok((await page.evaluate(NOTICE)).hidden, `${where}: ${f} reset notice`);
    }
    assert.deepEqual(await page.evaluate(() => window.__csp), [], `${where}: CSP violations`);
    assert.deepEqual(problems, [], `${where}: errors`);
    await ctx.close();
  }
}));

test('gap boundaries, recorded endpoints, isolated, sparse, unsupported, combinations and multiple limitations', { skip, timeout: 600000 }, withBrowsers(async (browser, base, name) => {
  const scenarios = json('../fixtures/model_scenarios.json').cases.filter((c) => c.reported);
  for (const lang of ['en', 'el']) {
    const L = TEXT[lang];
    const { ctx, page, problems } = await open(browser, base, { lang, width: 390 });
    const cases = [
      ...BOUNDARIES,
      // The original scenarios (glucose 210 and 211 with HbA1c 6.0, and the HbA1c 6.7 and 6.8 pair).
      ...scenarios.map((c) => [c.input, limitations(COVERAGE, c.input).map((l) => l.kind)]),
    ];
    for (const [changes, kinds, items] of cases) {
      await setProfile(page, {});
      const p = await setProfile(page, changes);
      const where = `${name} ${lang} ${JSON.stringify(changes)}`;
      // Immediately after the input event: no waiting.
      const n = await page.evaluate(NOTICE);
      // Estimates are the models' own, whatever the coverage.
      const want = estimates(p);
      assert.deepEqual(await readValues(page), Object.fromEntries(KEYS.map((k) => [k, shown(want[k], lang)])), `${where}: estimates`);
      checkPanel(n, L, p, where);
      if (!kinds.length) {
        assert.ok(n.hidden, `${where}: notice shown without a limitation`);
        assert.equal(n.state, 'none', `${where}: state`);
        continue;
      }
      assert.ok(!n.hidden, `${where}: notice hidden`);
      assert.equal(n.state, 'limited', `${where}: state`);
      assert.equal(n.kinds, kinds.join(' '), `${where}: kinds`);
      assert.equal(n.heading, L.heading, `${where}: heading`);
      assert.equal(n.summary, kinds.length > 1 ? L.summary.multiple : L.summary[kinds[0]], `${where}: summary`);
      assert.equal(n.disclaimer, L.disclaimer, `${where}: disclaimer`);
      if (items) assert.deepEqual(n.items, items(L), `${where}: details`);
      else assert.equal(n.items.length, kinds.length, `${where}: one item per limitation`);
      // Combination details never claim to cover gender or smoking, and never show a count.
      for (const item of n.items) {
        assert.ok(!/\b\d+ (records|observations)\b/.test(item), `${where}: count in "${item}"`);
        for (const word of ['Female', 'Male', 'Γυναίκα', 'Άνδρας', 'smok', 'Κάπνισ']) assert.ok(!item.includes(word), `${where}: "${word}" in "${item}"`);
      }
    }
    // Gender and smoking history alone never change the notice.
    await setProfile(page, { blood_glucose_level: 210 });
    const before = await page.evaluate(NOTICE);
    await setProfile(page, { blood_glucose_level: 210, gender: 'Male', smoking_history: 'current' });
    const after = await page.evaluate(NOTICE);
    assert.deepEqual({ ...after, open: before.open }, before, `${name} ${lang}: gender and smoking`);
    assert.deepEqual(await page.evaluate(() => window.__csp), [], `${name} ${lang}: CSP violations`);
    assert.deepEqual(problems, [], `${name} ${lang}: errors`);
    await ctx.close();
  }
}));

// I5B scenarios. The expected states and record counts were derived from the training partition
// (phase I5B coverage-generation report), not from model outputs.
const I5B_SCENARIOS = [
  ['default profile', {}, 'recorded', 489, ''],
  ['motivating profile', { gender: 'Male', age: 36, bmi: 29.7, hypertension: 1, heart_disease: 1, HbA1c_level: 6.7, blood_glucose_level: 168 }, 'value-not-recorded', null, 'between transition combination'],
  ['RF exactly 0%', { HbA1c_level: 4.0, blood_glucose_level: 90 }, 'recorded', 446, ''],
  ['RF exactly 100%', { HbA1c_level: 7.0, blood_glucose_level: 140 }, 'recorded', 42, ''],
  ['unrecorded glucose 180', { blood_glucose_level: 180 }, 'value-not-recorded', null, 'between'],
  ['jointly unrecorded 7.0/90', { HbA1c_level: 7.0, blood_glucose_level: 90 }, 'not-recorded', null, 'combination'],
  ['jointly unrecorded 7.0/158', { HbA1c_level: 7.0, blood_glucose_level: 158 }, 'not-recorded', null, 'isolated'],
  ['near saturation 9.0/280', { HbA1c_level: 9.0, blood_glucose_level: 280 }, 'recorded', 47, ''],
  ['recorded pair 6.6/140', { HbA1c_level: 6.6, blood_glucose_level: 140 }, 'recorded', 501, ''],
  ['recorded pair, poorly represented demographics', { age: 6, bmi: 17, hypertension: 1, heart_disease: 1, HbA1c_level: 5.8, blood_glucose_level: 145 }, 'recorded', 556, 'combination'],
  // I5B correction U3: typed values within the former 1e-9 tolerance of a recorded value are not recorded.
  // The rows, the pair explanation and the limitation details all treat them as values in the gap beside
  // the recorded value (never "isolated" or recorded), and the input is never rounded.
  ['typed just above recorded glucose 158', { blood_glucose_level: 158.0000000001 }, 'value-not-recorded', null, 'between'],
  ['typed just below recorded HbA1c 6.6', { HbA1c_level: 6.5999999999, blood_glucose_level: 140 }, 'value-not-recorded', null, 'between'],
  ['typed just above recorded glucose 140 with HbA1c 6.6', { HbA1c_level: 6.6, blood_glucose_level: 140.0000000005 }, 'value-not-recorded', null, 'between'],
];

test('I5B scenarios: laboratory support, record counts and the earlier limitations (Node)', () => {
  for (const [what, changes, state, records, kinds] of I5B_SCENARIOS) {
    const p = { ...DEFAULT_PROFILE, ...changes };
    const s = pairStatus(COVERAGE, p.HbA1c_level, p.blood_glucose_level);
    assert.equal(s.recorded_together ? 'recorded' : s.hba1c_recorded && s.glucose_recorded ? 'not-recorded' : 'value-not-recorded', state, what);
    assert.equal(s.records, records, what);
    assert.equal(limitations(COVERAGE, p).map((l) => l.kind).join(' '), kinds, what);
  }
  // The details for the typed near-recorded values name the gap beside the recorded value.
  const gaps = (changes) => limitations(COVERAGE, { ...DEFAULT_PROFILE, ...changes }).map((l) => [l.feature, l.lo, l.hi]);
  assert.deepEqual(gaps({ blood_glucose_level: 158.0000000001 }), [['blood_glucose_level', 158, 159]]);
  assert.deepEqual(gaps({ HbA1c_level: 6.5999999999 }), [['HbA1c_level', 6.5, 6.6]]);
  assert.deepEqual(gaps({ HbA1c_level: 6.6, blood_glucose_level: 140.0000000005 }), [['blood_glucose_level', 140, 145]]);
});

test('I5B scenarios in the browser: the panel for every profile, both languages, light and dark, 320 to 1440 px', { skip, timeout: 600000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) for (const theme of ['light', 'dark']) {
    const L = TEXT[lang];
    const { ctx, page, problems } = await open(browser, base, { lang, theme });
    for (const width of theme === 'light' ? [1440, 360, 320] : [320]) {
      await page.setViewportSize({ width, height: 900 });
      for (const [what, changes, state, records, kinds] of I5B_SCENARIOS) {
        await setProfile(page, {});
        const p = await setProfile(page, changes);
        const where = `${name} ${lang} ${theme} ${width}px ${what}`;
        const n = await page.evaluate(NOTICE);
        checkPanel(n, L, p, where);
        assert.equal(n.pair, state, `${where}: state`);
        assert.equal(n.kinds, kinds, `${where}: limitations`);
        assert.equal(n.hidden, !kinds, `${where}: limitation notice`);
        // A recorded pair never reads as support for the complete profile: the limitation sentence is shown.
        if (records !== null) assert.ok(n.rows.some(([, v]) => v === String(records)) && n.pairLimit === L.pair.limitation, `${where}: count and limitation`);
        // No badge, icon or colour signals a status: statuses are the text colour of the panel, never a status colour.
        const look = await page.evaluate(() => {
          const c = document.querySelector('.coverage');
          const dd = [...c.querySelectorAll('.coverage-row dd')].map((e) => getComputedStyle(e).color);
          return { dd: new Set(dd).size, icons: c.querySelectorAll('svg').length, wide: document.documentElement.scrollWidth };
        });
        assert.equal(look.dd, 1, `${where}: one neutral colour for every status`);
        assert.equal(look.icons, 1, `${where}: only the decorative information icon`);
        assert.equal(look.wide, width, `${where}: horizontal scroll`);
      }
    }
    assert.deepEqual(await page.evaluate(() => window.__csp), [], `${name} ${lang} ${theme}: CSP violations`);
    assert.deepEqual(problems, [], `${name} ${lang} ${theme}: errors`);
    await ctx.close();
  }
}));

test('the disclosure: keyboard, accessible names, state kept across updates, focus kept in the input, theme and language switching', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    const L = TEXT[lang];
    const { ctx, page, problems } = await open(browser, base, { lang });
    const where = `${name} ${lang}`;
    await page.fill('#in-blood_glucose_level', '210');
    let n = await page.evaluate(NOTICE);
    assert.ok(!n.hidden && !n.open, `${where}: shown collapsed`);
    assert.equal(n.toggle, L.show, `${where}: show label`);
    assert.ok(!(await page.isVisible('.coverage-list')), `${where}: details hidden while collapsed`);

    // Named by its heading; the icon adds no speech; the disclosure is the native one.
    assert.equal(await page.getByRole('group', { name: L.heading, exact: true }).count(), 1, `${where}: group named by heading`);
    assert.equal(await page.locator('.coverage-icon[aria-hidden="true"]').count(), 1, `${where}: icon hidden`);
    assert.equal(await page.locator('.coverage svg:not([aria-hidden="true"])').count(), 0, `${where}: decorative graphics`);
    assert.equal(await page.locator('.coverage details > summary').count(), 1, `${where}: native disclosure`);
    assert.equal(await page.locator('.coverage [tabindex], .coverage button, .coverage [role="button"]').count(), 0, `${where}: no extra controls`);
    assert.equal(await page.locator('[role="dialog"], dialog[open]').count(), 0, `${where}: no modal`);

    // Keyboard: Tab reaches the summary after the form controls; Enter and Space toggle it.
    await page.focus('#in-smoking');
    let reached = false;
    for (let i = 0; i < 5 && !reached; i++) {
      await page.keyboard.press('Tab');
      reached = await page.evaluate(() => document.activeElement?.matches('.coverage summary'));
    }
    assert.ok(reached, `${where}: Tab reaches the summary`);
    const ring = await page.evaluate(() => { const c = getComputedStyle(document.activeElement); return c.outlineStyle !== 'none' && parseFloat(c.outlineWidth) >= 2; });
    assert.ok(ring, `${where}: summary focus ring`);
    await page.keyboard.press('Enter');
    n = await page.evaluate(NOTICE);
    assert.ok(n.open, `${where}: Enter opens`);
    await page.waitForFunction((t) => document.querySelector('.coverage summary').textContent === t, L.hide);
    assert.ok(await page.isVisible('.coverage-list'), `${where}: details visible`);
    await page.keyboard.press('Space');
    await page.waitForFunction((t) => document.querySelector('.coverage summary').textContent === t, L.show);
    assert.ok(!(await page.evaluate(NOTICE)).open, `${where}: Space closes`);
    await page.keyboard.press('Space');
    await page.waitForFunction((t) => document.querySelector('.coverage summary').textContent === t, L.hide);

    // Typing into a box keeps the focus there and keeps the details open while the notice updates.
    await page.focus('#in-HbA1c_level');
    await page.keyboard.press('Control+a');
    await page.keyboard.type('6.7');
    n = await page.evaluate(NOTICE);
    assert.equal(await page.evaluate(() => document.activeElement.id), 'in-HbA1c_level', `${where}: focus stays in the input`);
    assert.equal(await page.inputValue('#in-HbA1c_level'), '6.7', `${where}: input never corrected`);
    assert.ok(n.open, `${where}: still open`);
    assert.equal(n.toggle, L.hide, `${where}: hide label kept`);
    assert.equal(n.summary, L.summary.multiple, `${where}: multiple`);
    assert.equal(n.items.length, 2, `${where}: two items`);
    // The live summary includes the coverage summary once the inputs settle.
    await page.waitForFunction((s) => document.getElementById('predict-summary').textContent.endsWith(s), L.summary.multiple, { timeout: 5000 });
    // Sliders too: the details stay open and the notice follows.
    await page.focus('#in-blood_glucose_level-range');
    for (let i = 0; i < 10; i++) await page.keyboard.press('ArrowRight');
    n = await page.evaluate(NOTICE);
    assert.ok(n.open && n.items.length === 1, `${where}: after the slider ${JSON.stringify(n.items)}`);
    assert.equal(await page.evaluate(() => document.activeElement.id), 'in-blood_glucose_level-range', `${where}: slider keeps focus`);
    // Back to a covered profile: the notice hides; with a new limitation it returns in the state it had.
    await page.fill('#in-blood_glucose_level', '140');
    await page.fill('#in-HbA1c_level', '5.7');
    assert.ok((await page.evaluate(NOTICE)).hidden, `${where}: hidden again`);
    await page.fill('#in-bmi', '59.1');
    n = await page.evaluate(NOTICE);
    assert.ok(!n.hidden && n.open && n.toggle === L.hide, `${where}: returns open`);

    // Theme switching keeps the notice and its state; its colours follow the theme.
    const colour = () => page.$eval('.coverage', (e) => [getComputedStyle(e).borderTopColor, getComputedStyle(e.querySelector('.coverage-summary')).color]);
    const light = await colour();
    await page.click('.theme-toggle');
    n = await page.evaluate(NOTICE);
    assert.ok(n.open && n.summary === L.summary.unsupported, `${where}: theme switch keeps the notice`);
    assert.notDeepEqual(await colour(), light, `${where}: notice colours follow the theme`);

    // Language switching opens the other page at the default profile, without a notice.
    await page.click('.topbar nav a[hreflang]');
    await page.waitForSelector('.readout-value', { timeout: 15000 });
    assert.ok((await page.evaluate(NOTICE)).hidden, `${where}: other language starts at the defaults`);
    const other = lang === 'en' ? 'el' : 'en';
    await page.fill('#in-bmi', '59.1');
    assert.equal((await page.evaluate(NOTICE)).summary, TEXT[other].summary.unsupported, `${where}: ${other} wording`);
    assert.deepEqual(problems, [], `${where}: errors`);
    await ctx.close();
  }
}));

test('a coverage file that fails to load: estimates still shown, inputs never presented as covered', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const [what, body] of [['404', 404], ['500', 500], ['malformed', '{"version": "coverage-v1", '], ['not JSON', 'not json']]) {
    for (const lang of ['en', 'el']) {
      const { ctx, page, problems } = await open(browser, base, { lang, routes: { 'coverage.json': body } });
      const where = `${name} ${lang} ${what}`;
      assert.ok(await page.isHidden('#load-error'), `${where}: page error shown`);
      for (const changes of [{}, { blood_glucose_level: 210 }, { bmi: 59.1 }]) {
        const p = await setProfile(page, changes);
        const want = estimates(p);
        assert.deepEqual(await readValues(page), Object.fromEntries(KEYS.map((k) => [k, shown(want[k], lang)])), `${where} ${JSON.stringify(changes)}: estimates`);
        const n = await page.evaluate(NOTICE);
        assert.ok(!n.hidden, `${where} ${JSON.stringify(changes)}: notice hidden`);
        assert.equal(n.state, 'unavailable', `${where}: state`);
        assert.equal(n.heading, TEXT[lang].heading, `${where}: heading`);
        assert.equal(n.summary, UNAVAILABLE[lang], `${where}: summary`);
        assert.ok(n.detailsHidden, `${where}: no details`);
        // Without the metadata nothing is presented as recorded: no laboratory summary, explanation or count.
        assert.deepEqual([n.rows, n.pairNote, n.pairLimit, n.pair], [[], null, null, null], `${where}: no laboratory summary`);
      }
      // The failure is only logged (by the page's handler, and by the browser for an HTTP error); nothing throws.
      assert.ok(problems.length >= 1 && problems.every((p) => p.startsWith('console:')), `${where}: ${problems}`);
      assert.deepEqual(await page.evaluate(() => window.__csp), [], `${where}: CSP violations`);
      await ctx.close();
    }
  }
}));

test('no unexpected requests, no stored inputs, no console errors or CSP violations', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    const { ctx, page, problems, requests } = await open(browser, base, { lang });
    const where = `${name} ${lang}`;
    const loaded = requests.length;
    for (const [changes] of BOUNDARIES) await setProfile(page, changes);
    await setProfile(page, { blood_glucose_level: 210 });
    await page.click('.coverage summary');
    await page.click('.coverage summary');
    await page.waitForTimeout(800);
    // Inputs cause no requests other than the page's own font subsets for newly shown text; every request is same-origin.
    assert.deepEqual(requests.slice(loaded).filter((u) => !/\/vendor\/fonts\/[\w.-]+\.woff2$/.test(new URL(u).pathname)), [], `${where}: requests after load`);
    const origin = new URL(base).origin;
    for (const u of requests) assert.equal(new URL(u).origin, origin, `${where}: ${u}`);
    assert.equal(requests.filter((u) => u.endsWith('/data/coverage.json')).length, 1, `${where}: coverage loaded once`);
    // Only the theme preference is stored; no inputs, cookies or session data.
    const store = await page.evaluate(() => ({ local: Object.keys(localStorage), session: Object.keys(sessionStorage), cookie: document.cookie }));
    assert.deepEqual(store, { local: ['theme'], session: [], cookie: '' }, `${where}: storage`);
    assert.deepEqual(await page.evaluate(() => window.__csp), [], `${where}: CSP violations`);
    assert.deepEqual(problems, [], `${where}: errors`);
    await ctx.close();
  }
}));

test('notice text stays inside the notice from 320px to 1440px, both languages and themes', { skip, timeout: 900000 }, withBrowsers(async (browser, base, name) => {
  // The longest content: two transitions and a combination, with the details open.
  const LONGEST = { age: 5, bmi: 40, blood_glucose_level: 210, HbA1c_level: 6.7, hypertension: 1, heart_disease: 1 };
  for (const lang of ['en', 'el']) {
    for (const theme of ['light', 'dark']) {
      for (const [what, changes] of [['multiple', LONGEST], ['isolated', { blood_glucose_level: 158 }]]) {
        const { ctx, page, problems } = await open(browser, base, { lang, theme });
        await setProfile(page, changes);
        await page.click('.coverage summary');
        for (const width of [320, 340, 360, 375, 390, 414, 440, 480, 520, 600, 700, 768, 820, 861, 900, 1024, 1100, 1280, 1366, 1440]) {
          await page.setViewportSize({ width, height: 900 });
          const where = `${name} ${lang} ${theme} ${what} ${width}px`;
          const r = await page.evaluate(() => {
            const box = document.querySelector('.coverage').getBoundingClientRect();
            const panel = document.querySelector('#predict-result').getBoundingClientRect();
            const out = [];
            const walker = document.createTreeWalker(document.querySelector('.coverage'), NodeFilter.SHOW_TEXT);
            for (let t = walker.nextNode(); t; t = walker.nextNode()) {
              if (!t.textContent.trim()) continue;
              const range = document.createRange();
              range.selectNodeContents(t);
              for (const b of range.getClientRects()) {
                if (b.left < box.left - 0.5 || b.right > box.right + 0.5 || b.top < box.top - 0.5 || b.bottom > box.bottom + 0.5) out.push(t.textContent.slice(0, 30));
              }
            }
            const cut = [...document.querySelectorAll('.coverage *')].filter((e) => e.scrollWidth > e.clientWidth + 1 && getComputedStyle(e).overflowX !== 'visible').map((e) => e.className || e.tagName);
            return { out, cut, inside: box.left >= panel.left - 0.5 && box.right <= panel.right + 0.5, page: document.documentElement.scrollWidth };
          });
          assert.deepEqual(r.out, [], `${where}: text outside the notice`);
          assert.deepEqual(r.cut, [], `${where}: clipped`);
          assert.ok(r.inside, `${where}: notice outside the results panel`);
          assert.equal(r.page, width, `${where}: horizontal scroll`);
        }
        assert.deepEqual(problems, [], `${name} ${lang} ${theme} ${what}: errors`);
        await ctx.close();
      }
    }
  }
}));
