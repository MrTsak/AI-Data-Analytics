// I5C-2B: the predictor's reading order and the "Understanding the model estimates" disclosure.
// - Reading order of the results column, in the DOM itself: the comparison group (heading, cards, exact-output
//   note, the educational disclaimer, scale, reference key, disagreement, the model-differences qualification),
//   then the training data coverage, the closed-by-default disclosure, and the sensitivity link last.
// - The approved English and Greek wording, verbatim, and the disclaimer and qualification always visible.
// - The disclosure is a native details/summary: closed on load, opened and closed by pointer and keyboard, never
//   opened or closed by an input change, not remembered, independent of the coverage details. The Logistic
//   Regression driver sentence inside it follows every input whether it is open or closed, and nothing new is
//   announced.
// - The coverage summary keeps every state, warning and the fallback; at 480px and below a label and its value
//   share a line where they fit, and nothing is clipped, truncated, shrunk or wider than the screen.
// - The sensitivity link keeps its text, target and focus behaviour.
// Runs in Chromium, Firefox and WebKit (those installed). The published data and model files are never changed;
// the coverage fallback is produced by answering the coverage file's request with a 404.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DEFAULT_PROFILE } from '../../web/js/models.js';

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

// Approved wording, verbatim (I5A, I5C-2B).
const LANG = {
  en: {
    path: '',
    section: 'Educational model comparison',
    summary: 'Understanding the model estimates',
    explanation: 'Logistic Regression provides an interpretable linear baseline, but its estimates performed worse than those of the other two models in the mixed-label region of this dataset. Random Forest can change abruptly at learned decision thresholds. The Generalised Additive Model assumes continuous, non-decreasing relationships for HbA1c and blood glucose, including between recorded values.',
    removed: 'These differences reflect model structure and dataset limitations, not established changes in medical risk.',
    differences: 'Differences between model estimates reflect model structure and dataset limitations, not established differences in medical risk.',
    disclaimer: "These estimates describe patterns learned from the dataset. They are provided for educational comparison and are not clinically validated estimates of an individual's diabetes risk.",
    link: /sensitivity/i,
    drivers: /^Logistic Regression:/,
  },
  el: {
    path: 'el/',
    section: 'Εκπαιδευτική σύγκριση μοντέλων',
    summary: 'Ερμηνεία των εκτιμήσεων των μοντέλων',
    explanation: 'Το Logistic Regression αποτελεί ένα ερμηνεύσιμο γραμμικό μοντέλο αναφοράς, αλλά οι εκτιμήσεις του παρουσίασαν χαμηλότερη επίδοση από εκείνες των άλλων δύο μοντέλων στην περιοχή του συγκεκριμένου συνόλου δεδομένων όπου συνυπάρχουν θετικές και αρνητικές καταγραφές. Οι εκτιμήσεις του Random Forest μπορούν να μεταβάλλονται απότομα στα όρια διαχωρισμού που έμαθε το μοντέλο. Το Generalised Additive Model υιοθετεί συνεχείς, μη φθίνουσες σχέσεις για την HbA1c και τη γλυκόζη αίματος, ακόμη και μεταξύ καταγεγραμμένων τιμών.',
    removed: 'Οι διαφορές αυτές αντανακλούν τη δομή των μοντέλων και τους περιορισμούς του συνόλου δεδομένων, όχι τεκμηριωμένες μεταβολές του ιατρικού κινδύνου.',
    differences: 'Οι διαφορές μεταξύ των εκτιμήσεων οφείλονται στη δομή των μοντέλων και στους περιορισμούς του συνόλου δεδομένων και δεν τεκμηριώνουν διαφορές στον ιατρικό κίνδυνο.',
    disclaimer: 'Οι εκτιμήσεις αυτές αποτυπώνουν μοτίβα που έμαθαν τα μοντέλα από το σύνολο δεδομένων. Παρουσιάζονται για εκπαιδευτική σύγκριση και δεν αποτελούν κλινικά επικυρωμένες εκτιμήσεις του ατομικού κινδύνου εμφάνισης διαβήτη.',
    link: /./,
    drivers: /^Logistic Regression:/,
  },
};
// The page's two live regions before I5C-2B, plus the sensitivity inspector's polite region (I5C-3B-2); there must be no others.
const LIVE = ['explore-chart', 'predict-summary', 'sens-inspect-live'];

// Coverage states (inputs as in coverage-notice.test.mjs and the I5C-2A audit).
const STATES = [
  ['recorded pair (default)', {}, { pair: 'recorded' }],
  ['unrecorded combination of recorded values', { HbA1c_level: 4.0, blood_glucose_level: 220 }, { pair: 'not-recorded' }],
  ['individually unrecorded value', { blood_glucose_level: 156 }, { pair: 'value-not-recorded', limited: true }],
  ['limited: transition', { blood_glucose_level: 210 }, { limited: true }],
  ['limited: sparse BMI', { bmi: 55 }, { limited: true }],
  ['limited: unsupported BMI', { bmi: 59.1 }, { limited: true }],
  ['limited: multiple', { blood_glucose_level: 210, bmi: 55 }, { limited: true }],
  ['limited: combination', { age: 5, bmi: 40, blood_glucose_level: 280, HbA1c_level: 8.8, hypertension: 1, heart_disease: 1 }, { limited: true }],
  ['exact output with isolated value', { HbA1c_level: 7.0, blood_glucose_level: 158 }, { limited: true }],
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

async function open(browser, base, { lang = 'en', theme = 'light', width = 1280, height = 900, routes = {} } = {}) {
  const ctx = await browser.newContext({ viewport: { width, height }, reducedMotion: 'reduce' });
  await ctx.addInitScript((t) => { try { localStorage.setItem('theme', t); } catch {} }, theme);
  const page = await ctx.newPage();
  const problems = [];
  page.on('pageerror', (e) => problems.push(`page error: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error') problems.push(`console: ${m.text()}`); });
  for (const [file, status] of Object.entries(routes)) {
    await page.route(`**/data/${file}`, (route) => route.fulfill({ status, body: '' }));
  }
  await page.goto(base + LANG[lang].path, { waitUntil: 'networkidle' });
  await page.waitForSelector('.readout-value', { timeout: 15000 });
  await page.evaluate(() => { document.documentElement.style.scrollBehavior = 'auto'; });
  return { ctx, page, problems };
}

// Sets the form to a profile (the defaults, with the given changes) through its own controls.
async function setProfile(page, changes = {}) {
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

// The results column as read in the page.
const STRUCTURE = () => {
  const result = document.getElementById('predict-result');
  const comparison = result.querySelector('.comparison');
  const tag = (e) => (e === comparison ? 'comparison' : e.matches('.readouts') ? 'cards' : e.matches('#comparison-h') ? 'heading'
    : e.matches('#exact-note') ? 'exact' : e.matches('.disclaimer') ? 'disclaimer' : e.matches('.scale') ? 'scale'
      : e.matches('.scale-key') ? 'reference' : e.matches('.disagreement') ? 'disagreement'
        : e.matches('.differences-note') ? 'differences' : e.matches('.coverage') ? 'coverage'
          : e.matches('details.estimate-note') ? 'interpretation' : e.matches('.sens-link') ? 'link' : `?${e.tagName}.${e.className}`);
  const visible = (e) => !e.hidden && getComputedStyle(e).display !== 'none' && getComputedStyle(e).visibility !== 'hidden' && e.getClientRects().length > 0;
  const details = result.querySelector('details.estimate-note');
  const summary = details.querySelector(':scope > summary');
  // Every block in reading order, by document position.
  const blocks = [...comparison.children, ...[...result.children].filter((c) => c !== comparison)];
  const sorted = [...blocks].sort((a, b) => (a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1));
  return {
    resultChildren: [...result.children].map(tag),
    comparisonChildren: [...comparison.children].map(tag),
    documentOrder: sorted.map(tag),
    comparisonRole: comparison.getAttribute('role'),
    comparisonLabel: document.getElementById(comparison.getAttribute('aria-labelledby'))?.textContent,
    section: document.getElementById('comparison-h').textContent,
    disclaimer: comparison.querySelector('.disclaimer')?.textContent.trim(),
    disclaimerCount: document.querySelectorAll('#predict .disclaimer').length,
    disclaimerVisible: visible(comparison.querySelector('.disclaimer')),
    differences: comparison.querySelector('.differences-note').textContent,
    differencesVisible: visible(comparison.querySelector('.differences-note')),
    summary: summary.textContent.trim(),
    summaryFirst: details.firstElementChild === summary,
    summaryHeadings: summary.querySelectorAll('h1,h2,h3,h4,h5,h6,[role="heading"]').length,
    nestedDetails: details.querySelectorAll('details').length,
    open: details.open,
    detailsChildren: [...details.children].map((c) => (c === summary ? 'summary' : c.matches('.drivers') ? 'drivers' : c.matches('p') ? 'p' : c.tagName)),
    explanation: details.querySelector(':scope > p:not(.drivers)').textContent.trim(),
    drivers: details.querySelector('.drivers').textContent,
    driversVisible: visible(details.querySelector('.drivers')),
    explanationVisible: visible(details.querySelector(':scope > p:not(.drivers)')),
    pageText: document.body.innerText + document.body.textContent,
    headingsInResult: [...result.querySelectorAll('h1,h2,h3,h4,h5,h6')].map((h) => h.id || h.className || h.textContent.slice(0, 30)),
    live: [...document.querySelectorAll('[aria-live],[role="status"],[role="alert"],[role="log"],output')].map((e) => e.id),
    liveAround: [details, comparison.querySelector('.differences-note'), comparison.querySelector('.disclaimer')]
      .map((e) => Boolean(e.closest('[aria-live],[role="status"],[role="alert"],[role="log"]'))),
    link: (() => { const a = result.querySelector('.sens-link a'); return { text: a.textContent, href: a.getAttribute('href') }; })(),
    coverageOpen: result.querySelector('.coverage details').open,
  };
};

test('reading order, approved wording, disclaimer position and a closed disclosure, in English and Greek', { skip, timeout: 400000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    const L = LANG[lang];
    for (const [width, height] of [[1280, 800], [768, 1024], [390, 844], [320, 568]]) {
      const { ctx, page, problems } = await open(browser, base, { lang, width, height });
      const where = `${name} ${lang} ${width}`;
      for (const [what, changes] of [['default', {}], ['exact', { HbA1c_level: 7.0, blood_glucose_level: 158 }]]) {
        await setProfile(page, changes);
        const s = await page.evaluate(STRUCTURE);
        const at = `${where} ${what}`;
        // 1-11: the approved order, in the DOM.
        assert.deepEqual(s.comparisonChildren, ['heading', 'cards', 'exact', 'disclaimer', 'scale', 'reference', 'disagreement', 'differences'], `${at}: comparison group`);
        assert.deepEqual(s.resultChildren, ['comparison', 'coverage', 'interpretation', 'link'], `${at}: results column`);
        assert.deepEqual(s.documentOrder, ['heading', 'cards', 'exact', 'disclaimer', 'scale', 'reference', 'disagreement', 'differences', 'coverage', 'interpretation', 'link'], `${at}: document order`);
        // The comparison stays one labelled group.
        assert.equal(s.comparisonRole, 'group', at);
        assert.equal(s.comparisonLabel, L.section, at);
        assert.equal(s.section, L.section, at);
        // The disclaimer: one copy, the approved wording, visible right after the cards (and the exact note).
        assert.equal(s.disclaimerCount, 1, `${at}: one disclaimer`);
        assert.equal(s.disclaimer, L.disclaimer, `${at}: disclaimer wording`);
        assert.ok(s.disclaimerVisible, `${at}: disclaimer visible`);
        // The standalone qualification, always visible; the replaced sentence is gone.
        assert.equal(s.differences, L.differences, `${at}: qualification wording`);
        assert.ok(s.differencesVisible, `${at}: qualification visible`);
        assert.ok(!s.pageText.includes(L.removed), `${at}: replaced sentence removed`);
        // The disclosure: summary first, the approved label, no heading in it, nothing nested, closed.
        assert.equal(s.summary, L.summary, `${at}: summary label`);
        assert.ok(s.summaryFirst, at);
        assert.equal(s.summaryHeadings, 0, `${at}: no heading inside the summary`);
        assert.equal(s.nestedDetails, 0, `${at}: no nested disclosure`);
        assert.equal(s.open, false, `${at}: closed by default`);
        assert.deepEqual(s.detailsChildren, ['summary', 'drivers', 'p'], `${at}: disclosure content`);
        assert.equal(s.explanation, L.explanation, `${at}: explanation wording`);
        assert.match(s.drivers, L.drivers, `${at}: driver sentence`);
        assert.ok(!s.driversVisible && !s.explanationVisible, `${at}: content hidden while closed`);
        // Heading navigation: the results column holds the comparison and coverage headings only.
        // I5C-2B: the former "Understanding the model estimates" h3 is now the disclosure's summary, so heading
        // navigation in the results reaches the comparison, disagreement and coverage headings only.
        assert.deepEqual(s.headingsInResult, ['comparison-h', 'disagreement-h', 'coverage-heading'], `${at}: headings in the results`);
        // No new live region, and none of the moved or new content inside one.
        assert.deepEqual(s.live.sort(), [...LIVE].sort(), `${at}: live regions`);
        assert.deepEqual(s.liveAround, [false, false, false], `${at}: content outside live regions`);
        // The link stays last, unchanged.
        assert.equal(s.link.href, '#sensitivity', at);
        assert.match(s.link.text, L.link, at);
      }
      // The exact note shows for the exact scenario and sits between the cards and the disclaimer.
      const pos = await page.evaluate(() => {
        const r = (s) => document.querySelector(s).getBoundingClientRect();
        return { cards: r('.readouts').bottom, exact: r('#exact-note').top, exactBottom: r('#exact-note').bottom, disclaimer: r('.comparison > .disclaimer').top, scale: r('.comparison > .scale').top, exactShown: !document.getElementById('exact-note').hidden };
      });
      assert.ok(pos.exactShown, `${where}: exact note shown`);
      assert.ok(pos.cards <= pos.exact && pos.exactBottom <= pos.disclaimer && pos.disclaimer < pos.scale, `${where}: visual order ${JSON.stringify(pos)}`);
      assert.deepEqual(problems, [], where);
      await ctx.close();
    }
  }
}));

test('the disclosure opens and closes by pointer and keyboard, survives input changes and is not remembered', { skip, timeout: 400000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    for (const width of [1280, 390]) {
      const { ctx, page, problems } = await open(browser, base, { lang, width, height: 844 });
      const where = `${name} ${lang} ${width}`;
      const state = () => page.evaluate(() => ({
        open: document.querySelector('details.estimate-note').open,
        coverage: document.querySelector('.coverage details').open,
        drivers: document.querySelector('details.estimate-note .drivers').textContent,
        visible: document.querySelector('details.estimate-note .drivers').getClientRects().length > 0,
      }));
      const A = {};
      const B = { age: 70, bmi: 38, HbA1c_level: 8.8, blood_glucose_level: 280, hypertension: 1, heart_disease: 1 };

      // Closed: the sentence still follows the inputs.
      await setProfile(page, A);
      const tA = (await state()).drivers;
      await setProfile(page, B);
      let s = await state();
      const tB = s.drivers;
      assert.notEqual(tA, tB, `${where}: driver sentence follows the inputs while closed`);
      assert.equal(s.open, false, `${where}: inputs do not open it`);

      // Pointer: open.
      await page.click('details.estimate-note > summary');
      s = await state();
      assert.ok(s.open && s.visible, `${where}: opened by pointer`);
      assert.equal(s.coverage, false, `${where}: coverage details independent`);
      assert.equal(s.drivers, tB, `${where}: same sentence when opened`);
      // Open: edits keep it open and the sentence follows.
      await setProfile(page, A);
      s = await state();
      assert.ok(s.open, `${where}: stays open during edits`);
      assert.equal(s.drivers, tA, `${where}: sentence follows the inputs while open`);
      await page.fill('#in-age', '61');
      assert.ok((await state()).open, `${where}: stays open after typing`);
      // Focus stays in the field being edited.
      assert.equal(await page.evaluate(() => document.activeElement.id), 'in-age', `${where}: focus kept in the form`);
      await setProfile(page, A);

      // Keyboard: Enter and Space on the focused summary toggle it.
      await page.focus('details.estimate-note > summary');
      assert.equal(await page.evaluate(() => document.activeElement.matches('details.estimate-note > summary')), true, `${where}: summary focusable`);
      await page.keyboard.press('Enter');
      assert.equal((await state()).open, false, `${where}: Enter closes`);
      await page.keyboard.press(' ');
      assert.equal((await state()).open, true, `${where}: Space opens`);
      await page.keyboard.press(' ');
      assert.equal((await state()).open, false, `${where}: Space closes`);
      // Closed: edits leave it closed.
      await setProfile(page, B);
      assert.equal((await state()).open, false, `${where}: stays closed during edits`);

      // Coverage details and the disclosure are independent both ways.
      await page.click('.coverage summary');
      s = await state();
      assert.ok(s.coverage && !s.open, `${where}: opening coverage leaves the disclosure closed`);
      await page.click('details.estimate-note > summary');
      s = await state();
      assert.ok(s.coverage && s.open, `${where}: both open`);
      await page.click('.coverage summary');
      s = await state();
      assert.ok(!s.coverage && s.open, `${where}: closing coverage leaves the disclosure open`);

      // The accessible structure: the summary is the disclosure's button-like control with the approved name.
      if (name === 'chromium') {
        const snapshot = await page.locator('details.estimate-note').ariaSnapshot();
        assert.match(snapshot, new RegExp(LANG[lang].summary), `${where}: accessible name ${snapshot}`);
      }

      // Not remembered: nothing stored, closed again after a reload.
      assert.equal(await page.evaluate(() => JSON.stringify(Object.keys(localStorage).filter((k) => k !== 'theme'))), '[]', `${where}: nothing stored`);
      assert.equal(await page.evaluate(() => sessionStorage.length), 0, `${where}: nothing in session storage`);
      await page.reload({ waitUntil: 'networkidle' });
      await page.waitForSelector('.readout-value');
      assert.equal((await state()).open, false, `${where}: closed after reload`);
      assert.deepEqual(problems, [], where);
      await ctx.close();
    }
  }
}));

test('one announcement per change: the disclosure, qualification and disclaimer add none', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    const { ctx, page, problems } = await open(browser, base, { lang });
    const where = `${name} ${lang}`;
    // The summary is written 700ms after the inputs settle; let the load's own announcement land first.
    await page.waitForTimeout(1200);
    // Record every text change inside any live region.
    await page.evaluate(() => {
      window.__announced = [];
      const regions = document.querySelectorAll('[aria-live],[role="status"],[role="alert"],[role="log"]');
      for (const r of regions) new MutationObserver(() => window.__announced.push(r.id)).observe(r, { childList: true, subtree: true, characterData: true });
    });
    await page.click('details.estimate-note > summary');
    await page.click('details.estimate-note > summary');
    await page.waitForTimeout(1200);
    assert.deepEqual(await page.evaluate(() => window.__announced), [], `${where}: toggling announces nothing`);
    await page.fill('#in-HbA1c_level', '6.6');
    await page.waitForFunction(() => window.__announced.length > 0);
    await page.waitForTimeout(1200);
    const announced = await page.evaluate(() => [...new Set(window.__announced)]);
    assert.deepEqual(announced, ['predict-summary'], `${where}: only the existing summary changes`);
    assert.deepEqual(problems, [], where);
    await ctx.close();
  }
}));

test('coverage: every state, warning and the fallback stay visible and independent of the disclosure', { skip, timeout: 400000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    const { ctx, page, problems } = await open(browser, base, { lang, width: 390, height: 844 });
    const where = `${name} ${lang}`;
    const seen = new Set();
    for (const [what, changes, want] of STATES) {
      await setProfile(page, changes);
      const n = await page.evaluate(() => {
        const c = document.querySelector('.coverage');
        const shown = (e) => Boolean(e) && !e.hidden && getComputedStyle(e).display !== 'none' && e.getClientRects().length > 0;
        const d = c.querySelector('details');
        return {
          state: c.dataset.state, pair: c.dataset.pair, kinds: c.dataset.kinds ?? '',
          summary: shown(c.querySelector('.coverage-summary')) ? c.querySelector('.coverage-summary').textContent : null,
          disclaimer: shown(c.querySelector('.coverage-disclaimer')),
          pairNote: shown(c.querySelector('.coverage-pair-note')),
          rows: [...c.querySelectorAll('.coverage-row')].filter(shown).length,
          detailsShown: shown(d) && !d.hidden,
          items: c.querySelectorAll('.coverage-list > li').length,
          interpretationOpen: document.querySelector('details.estimate-note').open,
        };
      });
      const at = `${where} ${what}`;
      if (want.pair) assert.equal(n.pair, want.pair, `${at}: pair state`);
      assert.ok(n.disclaimer && n.pairNote && n.rows >= 3, `${at}: summary, explanation and disclaimer shown ${JSON.stringify(n)}`);
      if (want.limited) {
        assert.ok(n.summary && n.detailsShown && n.items >= 1, `${at}: limitation summary and details ${JSON.stringify(n)}`);
        for (const k of n.kinds.split(' ').filter(Boolean)) seen.add(k);
        // The warnings are listed and readable once the coverage details are opened.
        await page.click('.coverage summary');
        const items = await page.evaluate(() => [...document.querySelectorAll('.coverage-list > li')].map((li) => li.getClientRects().length > 0 && li.textContent.trim().length > 0));
        assert.ok(items.length && items.every(Boolean), `${at}: every warning visible`);
        assert.equal(await page.evaluate(() => document.querySelector('details.estimate-note').open), false, `${at}: disclosure untouched`);
        await page.click('.coverage summary');
      }
      assert.equal(n.interpretationOpen, false, `${at}: disclosure stays closed`);
    }
    // Every warning kind the coverage notice gives appears among these states.
    for (const k of ['transition', 'between', 'sparse', 'unsupported', 'combination', 'isolated']) assert.ok([...seen].some((s) => s.includes(k)), `${where}: ${k} warning shown (${[...seen]})`);
    assert.deepEqual(problems, [], where);
    await ctx.close();

    // Fallback: the coverage file cannot be loaded.
    const f = await open(browser, base, { lang, routes: { 'coverage.json': 404 } });
    for (const changes of [{}, { blood_glucose_level: 210 }]) {
      await setProfile(f.page, changes);
      const s = await f.page.evaluate(STRUCTURE);
      assert.equal(await f.page.evaluate(() => document.querySelector('.coverage').dataset.state), 'unavailable', `${where}: fallback`);
      assert.deepEqual(s.resultChildren, ['comparison', 'coverage', 'interpretation', 'link'], `${where}: fallback order`);
      assert.ok(s.differencesVisible && s.disclaimerVisible, `${where}: fallback qualifications`);
    }
    await f.page.click('details.estimate-note > summary');
    assert.equal(await f.page.evaluate(() => document.querySelector('details.estimate-note').open), true, `${where}: disclosure works in the fallback`);
    assert.ok(f.problems.every((p) => p.startsWith('console:')), `${where}: ${f.problems}`);
    await f.ctx.close();
  }
}));

test('the sensitivity link: last in the results, moves to the section and focuses its heading', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    for (const how of ['pointer', 'keyboard']) {
      const { ctx, page, problems } = await open(browser, base, { lang, width: 390, height: 844 });
      const where = `${name} ${lang} ${how}`;
      assert.equal(await page.evaluate(() => document.getElementById('predict-result').lastElementChild.matches('p.sens-link')), true, `${where}: last`);
      if (how === 'pointer') await page.click('.sens-link a');
      else {
        await page.focus('.sens-link a');
        await page.keyboard.press('Enter');
      }
      await page.waitForFunction(() => document.activeElement?.id === 'sensitivity-h');
      assert.equal(await page.evaluate(() => location.hash), '#sensitivity', where);
      const top = await page.evaluate(() => document.getElementById('sensitivity-h').getBoundingClientRect().top);
      assert.ok(top >= 0 && top < 844, `${where}: heading in view (${top})`);
      assert.deepEqual(problems, [], where);
      await ctx.close();
    }
  }
}));

test('narrow screens: coverage pairs share a line where they fit; nothing clipped, truncated, shrunk or overflowing', { skip, timeout: 600000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    for (const theme of ['light', 'dark']) {
      // The base size of a coverage value above 480px, for comparison.
      const wide = await open(browser, base, { lang, theme, width: 768, height: 1024 });
      const baseSize = await wide.page.evaluate(() => parseFloat(getComputedStyle(document.querySelector('.coverage-row dd')).fontSize));
      await wide.ctx.close();
      for (const width of [320, 360, 390, 480]) {
        const { ctx, page, problems } = await open(browser, base, { lang, theme, width, height: 844 });
        const where = `${name} ${lang} ${theme} ${width}`;
        let sameLine = 0;
        for (const [what, changes] of STATES) {
          await setProfile(page, changes);
          for (const openAll of [false, true]) {
            await page.evaluate((o) => { for (const d of document.querySelectorAll('#predict-result details')) d.open = o; }, openAll);
            const r = await page.evaluate(() => {
              const docW = document.documentElement.clientWidth;
              const res = document.getElementById('predict-result');
              const box = res.getBoundingClientRect();
              const out = [];
              for (const e of res.querySelectorAll('*')) {
                if (!e.getClientRects().length || e.closest('svg')) continue;
                const b = e.getBoundingClientRect();
                const cs = getComputedStyle(e);
                if (b.right > docW + 0.5 || b.left < -0.5) out.push(`outside ${e.className || e.tagName} ${b.left}-${b.right}`);
                if (cs.textOverflow === 'ellipsis') out.push(`ellipsis ${e.className}`);
                if (e.matches('.coverage *, .comparison > p, .estimate-note *') && (e.scrollWidth > e.clientWidth + 1 && cs.overflowX !== 'visible')) out.push(`clipped ${e.className || e.tagName}`);
              }
              const rows = [...res.querySelectorAll('.coverage-row')].filter((row) => !row.hidden && row.getClientRects().length).map((row) => {
                const dt = row.querySelector('dt').getBoundingClientRect();
                const dd = row.querySelector('dd');
                const ddb = dd.getBoundingClientRect();
                return { same: Math.abs(dt.top - ddb.top) < 4, inside: ddb.right <= box.right + 0.5 && dt.right <= box.right + 0.5,
                  nowrap: getComputedStyle(dd).whiteSpace === 'nowrap' || getComputedStyle(row).whiteSpace === 'nowrap',
                  size: parseFloat(getComputedStyle(dd).fontSize), display: getComputedStyle(row).display };
              });
              return { overflow: document.documentElement.scrollWidth > docW, out, rows };
            });
            const at = `${where} ${what} ${openAll ? 'open' : 'closed'}`;
            assert.equal(r.overflow, false, `${at}: page wider than the screen`);
            assert.deepEqual(r.out, [], at);
            for (const row of r.rows) {
              assert.ok(row.inside, `${at}: row inside the column`);
              assert.ok(!row.nowrap, `${at}: no forced nowrap`);
              assert.equal(row.display, 'flex', `${at}: wrapping row`);
              assert.ok(row.size >= baseSize - 0.01, `${at}: value not shrunk (${row.size} < ${baseSize})`);
              if (row.same) sameLine += 1;
            }
          }
        }
        // Where space allows, at least some label and value pairs share a line.
        if (width >= 390) assert.ok(sameLine > 0, `${where}: no pair shares a line`);
        assert.deepEqual(problems, [], where);
        await ctx.close();
      }
    }
  }
}));

test('note styles: the supporting notes share one treatment and the disclaimer stays distinct', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const theme of ['light', 'dark']) {
    const { ctx, page, problems } = await open(browser, base, { theme, width: 1280, height: 900 });
    const where = `${name} ${theme}`;
    const s = await page.evaluate(() => {
      const st = (sel) => { const c = getComputedStyle(document.querySelector(sel)); return { size: c.fontSize, color: c.color, line: c.lineHeight, bg: c.backgroundColor, border: c.borderLeftWidth }; };
      return { key: st('.scale-key-note'), dis: st('.disagreement-note'), cov: st('.coverage-disclaimer'), diff: st('.differences-note'), disclaimer: st('.comparison > .disclaimer'), page: getComputedStyle(document.body).backgroundColor };
    });
    for (const k of ['dis', 'cov', 'diff']) {
      assert.equal(s[k].size, s.key.size, `${where}: ${k} size`);
      assert.equal(s[k].color, s.key.color, `${where}: ${k} colour`);
    }
    assert.ok(parseFloat(s.diff.size) >= 14, `${where}: readable size`);
    assert.ok(parseFloat(s.diff.line) / parseFloat(s.diff.size) >= 1.4, `${where}: comfortable line height`);
    assert.ok(s.disclaimer.bg !== s.page || parseFloat(s.disclaimer.border) > 0, `${where}: disclaimer distinct`);
    assert.notEqual(s.disclaimer.bg, s.diff.bg, `${where}: disclaimer panel differs from the notes`);
    assert.deepEqual(problems, [], where);
    await ctx.close();
  }
}));
