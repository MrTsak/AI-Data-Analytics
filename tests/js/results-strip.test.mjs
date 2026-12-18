// I5C-1: the compact results strip beneath the laboratory inputs and the predictor layout.
// - The strip repeats the cards' estimates and the model disagreement exactly (same text, same formatting,
//   EN and EL), and follows every input at once.
// - Its exact-output note appears only while a model's raw output is exactly 0 or 1 (never for values that
//   are merely shown rounded), and disappears as soon as no model is exact.
// - It is shown at 860px and below and hidden above, is hidden from assistive technology, has nothing
//   focusable and adds no announcement; nothing in it is clipped or wider than the screen.
// - Above 860px the form keeps its own height and stays beneath the sticky header, except on screens too
//   short to show the whole form, where it scrolls with the page.
// Runs in Chromium, Firefox and WebKit (those installed). Exact and near-saturated values the published models
// do not give are produced with stand-in models served through Playwright's request routing; the published
// model files are never changed.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DEFAULT_PROFILE, predictLR, predictRF, predictGAM, vectorize, estimateParts, disagreement, disagreementParts, clampInput } from '../../web/js/models.js';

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

const json = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url)));
const MODEL = { lr: json('../../web/data/model_lr.json'), rf: json('../../web/data/model_rf.json'), gam: json('../../web/data/model_gam.json') };
const FORM = json('../../web/data/form.json');
const PREDICT = { lr: predictLR, rf: predictRF, gam: predictGAM };
const KEYS = ['lr', 'rf', 'gam'];

// Approved wording (I5C-1 closure), verbatim.
const LANG = {
  en: { path: '', dec: (s) => s, unit: 'percentage points', gap: 'Model disagreement',
    stripNote: 'An exact 0% or 100% model output does not imply medical certainty.',
    mainNote: "An exact 0% or 100% is a property of the model's output. It does not establish medical certainty." },
  el: { path: 'el/', dec: (s) => s.replace('.', ','), unit: 'ποσοστιαίες μονάδες', gap: 'Απόκλιση μεταξύ μοντέλων',
    stripNote: 'Η ακριβής τιμή 0% ή 100% ενός μοντέλου δεν συνεπάγεται ιατρική βεβαιότητα.',
    mainNote: 'Η ακριβής τιμή 0% ή 100% αποτελεί χαρακτηριστικό της εξόδου του μοντέλου και δεν συνεπάγεται ιατρική βεβαιότητα.' },
};
// The page's formatting, computed independently here from the raw outputs (models.js rules).
const shown = (p, lang) => { const e = estimateParts(p); return LANG[lang].dec(`${e.prefix}${e.percent.toFixed(e.digits)}%`); };
const shownGap = (probs, lang) => { const d = disagreementParts(disagreement(probs)); return LANG[lang].dec(`${d.prefix}${d.value.toFixed(2)}`); };

// Stand-in models with a constant output (as in predictor-three.test.mjs).
const constant = {
  lr: (p) => ({ ...MODEL.lr, intercept: p === 0 ? -1000 : p === 1 ? 1000 : Math.log(p / (1 - p)), coef: MODEL.lr.coef.map(() => 0) }),
  rf: (p) => ({ features: MODEL.rf.features, trees: [{ f: [-1], t: [-2], l: [-1], r: [-1], v: [p] }] }),
  gam: (p) => ({ ...MODEL.gam, intercept: p === 0 ? -1000 : p === 1 ? 1000 : Math.log(p / (1 - p)), terms: [], linear: {} }),
};
const routesFor = (probs) => Object.fromEntries(KEYS.map((k) => [`model_${k}.json`, constant[k](probs[k])]));
const valueOf = (k, m) => PREDICT[k](m, vectorize(m.features, {}));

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

async function open(browser, base, { lang = 'en', theme = 'light', width = 390, height = 844, routes = {} } = {}) {
  const ctx = await browser.newContext({ viewport: { width, height }, reducedMotion: 'reduce' });
  await ctx.addInitScript((t) => { try { localStorage.setItem('theme', t); } catch {} }, theme);
  const page = await ctx.newPage();
  const problems = [];
  page.on('pageerror', (e) => problems.push(`page error: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error') problems.push(`console: ${m.text()}`); });
  for (const [file, body] of Object.entries(routes)) {
    await page.route(`**/data/${file}`, (route) => route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) }));
  }
  await page.goto(base + LANG[lang].path, { waitUntil: 'networkidle' });
  await page.waitForSelector('.readout-value', { timeout: 15000 });
  await page.evaluate(() => { document.documentElement.style.scrollBehavior = 'auto'; });
  return { ctx, page, problems };
}

// What the strip and the main results show, read in the page.
const READ = () => {
  const strip = document.querySelector('.result-strip');
  const note = strip.querySelector('.strip-exact');
  const visible = (e) => !e.hidden && getComputedStyle(e).display !== 'none' && e.getClientRects().length > 0;
  const mainNote = document.getElementById('exact-note');
  return {
    cards: Object.fromEntries([...document.querySelectorAll('.readout')].map((r) => [r.dataset.key, r.querySelector('.readout-value').textContent])),
    strip: Object.fromEntries([...strip.querySelectorAll('.strip-model')].map((m) => [m.dataset.key, m.querySelector('.strip-value').textContent])),
    order: [...strip.querySelectorAll('.strip-model')].map((m) => m.dataset.key),
    abbr: [...strip.querySelectorAll('.strip-abbr')].map((a) => a.textContent),
    gapCard: document.querySelector('.disagreement-number').textContent,
    gapStrip: strip.querySelector('.strip-gap .strip-value').textContent,
    gapLine: strip.querySelector('.strip-gap').textContent,
    stripShown: getComputedStyle(strip).display !== 'none',
    note: visible(note) ? note.textContent : null,
    noteText: note.textContent,
    noteStyle: { size: parseFloat(getComputedStyle(note).fontSize), colour: getComputedStyle(note).color },
    valueSize: parseFloat(getComputedStyle(strip.querySelector('.strip-model .strip-value')).fontSize),
    inkSoft: getComputedStyle(document.querySelector('.readout-role')).color,
    mainNote: !mainNote.hidden && mainNote.getClientRects().length ? mainNote.textContent : null,
    describedBy: [...document.querySelectorAll('.readout')].filter((r) => r.getAttribute('aria-describedby') === 'exact-note').map((r) => r.dataset.key),
  };
};

// The patient the form describes, read back from the page, and the three published models' raw outputs.
async function expected(page) {
  const p = await page.evaluate(() => ({
    gender: document.querySelector('input[name="gender"]:checked').value,
    smoking_history: document.querySelector('#in-smoking').value,
    hypertension: document.querySelector('#in-hypertension').checked ? 1 : 0,
    heart_disease: document.querySelector('#in-heart_disease').checked ? 1 : 0,
    age: document.querySelector('#in-age').value, bmi: document.querySelector('#in-bmi').value,
    HbA1c_level: document.querySelector('#in-HbA1c_level').value, blood_glucose_level: document.querySelector('#in-blood_glucose_level').value,
  }));
  for (const f of ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']) p[f] = clampInput(p[f], { ...FORM.numeric[f], mean: DEFAULT_PROFILE[f] });
  return Object.fromEntries(KEYS.map((k) => [k, PREDICT[k](MODEL[k], vectorize(MODEL[k].features, p))]));
}

function checkStrip(s, probs, lang, where) {
  assert.deepEqual(s.order, KEYS, `${where}: strip order`);
  assert.deepEqual(s.abbr, ['LR', 'RF', 'GAM'], `${where}: strip badges`);
  assert.deepEqual(s.strip, s.cards, `${where}: strip values differ from the cards`);
  for (const k of KEYS) assert.equal(s.strip[k], shown(probs[k], lang), `${where}: ${k} formatting`);
  assert.equal(s.gapStrip, s.gapCard, `${where}: strip disagreement differs from the main figure`);
  assert.equal(s.gapStrip, shownGap(probs, lang), `${where}: disagreement value`);
  assert.equal(s.gapLine, `${LANG[lang].gap}: ${s.gapCard} ${LANG[lang].unit}`, `${where}: disagreement line`);
  const exact = KEYS.some((k) => estimateParts(probs[k]).exact);
  assert.equal(s.note, exact ? LANG[lang].stripNote : null, `${where}: strip note`);
  if (!exact) assert.equal(s.noteText, '', `${where}: hidden note keeps no text`);
  assert.equal(s.mainNote, exact ? LANG[lang].mainNote : null, `${where}: main exact note`);
}

test('the strip repeats the cards and the disagreement after every input, in English and Greek', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    const { ctx, page, problems } = await open(browser, base, { lang });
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
      // No waiting: the strip must already show the new values when the input event has run.
      const s = await page.evaluate(READ);
      const probs = await expected(page);
      checkStrip(s, probs, lang, `${where} after ${what}`);
      assert.ok(s.stripShown, `${where}: strip hidden at 390px`);
      if (before && what !== 'empty box') assert.ok(KEYS.some((k) => probs[k] !== before.probs[k]), `${where}: ${what} changed no estimate`);
      if (before && KEYS.some((k) => s.cards[k] !== before.s.cards[k])) assert.notDeepEqual(s.strip, before.s.strip, `${where}: strip did not follow ${what}`);
      before = { probs, s };
    }
    assert.deepEqual(problems, [], `${where}: errors`);
    await ctx.close();
  }
}));

test('the strip note: shown only for an exact 0% or 100%, never for rounded values, and removed at once', { skip, timeout: 400000 }, withBrowsers(async (browser, base, name) => {
  // Published models on the default profile (I5C-0 scenarios s1, s5, s6): RF exactly 0% and 100%.
  for (const lang of ['en', 'el']) {
    for (const theme of ['light', 'dark']) {
      const { ctx, page, problems } = await open(browser, base, { lang, theme });
      const where = `${name} ${lang} ${theme}`;
      const set = async (a, g) => { await page.fill('#in-HbA1c_level', a); await page.fill('#in-blood_glucose_level', g); };
      for (const [what, a, g, exact] of [['s1', '5.7', '140', false], ['s5 RF 0%', '4.0', '90', true], ['back to s1', '5.7', '140', false],
        ['s6 RF 100%', '7.0', '140', true], ['s3', '5.7', '180', false], ['s4 RF 100%', '7.0', '158', true], ['s2', '6.7', '140', false]]) {
        await set(a, g);
        const s = await page.evaluate(READ);
        const probs = await expected(page);
        assert.equal(KEYS.some((k) => probs[k] === 0 || probs[k] === 1), exact, `${where} ${what}: scenario exactness`);
        checkStrip(s, probs, lang, `${where} ${what}`);
        if (exact) {
          assert.deepEqual(s.describedBy, ['rf'], `${where} ${what}: main explanation still linked to the exact card`);
          assert.ok(s.noteStyle.size < s.valueSize, `${where} ${what}: note not smaller than the estimates`);
          assert.equal(s.noteStyle.colour, s.inkSoft, `${where} ${what}: note not in the secondary ink`);
        }
      }
      assert.deepEqual(problems, [], `${where}: errors`);
      await ctx.close();
    }
  }
  // Stand-ins: values shown rounded to 0%/100% bounds without being exact, and exact values from other models.
  const sets = [
    ['near both ends, none exact', { lr: 0.00004, rf: 0.99999, gam: 0.0001 }, false],
    ['just inside 0 and 1, none exact', { lr: 1e-9, rf: 0.999999, gam: 1 - 1e-9 }, false],
    ['LR exactly 0%', { lr: 0, rf: 0.5, gam: 0.4 }, true],
    ['GAM exactly 100%', { lr: 0.2, rf: 0.5, gam: 1 }, true],
    ['all exactly 0%', { lr: 0, rf: 0, gam: 0 }, true],
  ];
  for (const lang of ['en', 'el']) {
    for (const [what, target, exact] of sets) {
      const routes = routesFor(target);
      const probs = Object.fromEntries(KEYS.map((k) => [k, valueOf(k, routes[`model_${k}.json`])]));
      assert.equal(KEYS.some((k) => probs[k] === 0 || probs[k] === 1), exact, `${what}: stand-in exactness`);
      const { ctx, page, problems } = await open(browser, base, { lang, routes });
      await page.fill('#in-age', '40'); // any input: the stand-ins ignore them
      const s = await page.evaluate(READ);
      const where = `${name} ${lang} ${what}`;
      assert.deepEqual(s.strip, s.cards, `${where}: strip values`);
      for (const k of KEYS) assert.equal(s.strip[k], shown(probs[k], lang), `${where}: ${k}`);
      assert.equal(s.note, exact ? LANG[lang].stripNote : null, `${where}: strip note`);
      assert.equal(s.mainNote, exact ? LANG[lang].mainNote : null, `${where}: main note`);
      assert.deepEqual(problems, [], `${where}: errors`);
      await ctx.close();
    }
  }
}));

test('the strip is shown at 860px and below only, is hidden from assistive technology, and nothing in it overflows', { skip, timeout: 400000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    const { ctx, page, problems } = await open(browser, base, { lang });
    // Exactly one live region in the predictor, outside the strip; recorded announcements after one edit.
    await page.evaluate(() => {
      window.__ann = [];
      const s = document.getElementById('predict-summary');
      new MutationObserver(() => window.__ann.push(s.textContent)).observe(s, { childList: true, characterData: true, subtree: true });
    });
    for (const width of [320, 360, 390, 414, 768, 860, 861, 1024, 1280, 1440]) {
      await page.setViewportSize({ width, height: 900 });
      for (const [what, a, g] of [['non-exact', '5.7', '140'], ['exact', '7.0', '158']]) {
        await page.fill('#in-HbA1c_level', a);
        await page.fill('#in-blood_glucose_level', g);
        const where = `${name} ${lang} ${width}px ${what}`;
        const r = await page.evaluate(() => {
          const strip = document.querySelector('.result-strip');
          const box = strip.getBoundingClientRect();
          const parts = [...strip.querySelectorAll('*')].filter((e) => e.getClientRects().length);
          const out = parts.filter((e) => { const b = e.getBoundingClientRect(); return b.right > box.right + 0.5 || b.left < box.left - 0.5 || b.bottom > box.bottom + 0.5; })
            .map((e) => e.className.baseVal ?? e.className);
          // Text whose box is narrower than its content (clipped or squeezed).
          const squeezed = parts.filter((e) => e.scrollWidth > e.clientWidth + 1 && getComputedStyle(e).display !== 'inline').map((e) => e.className);
          const form = document.getElementById('predict-form').getBoundingClientRect();
          return {
            shown: getComputedStyle(strip).display !== 'none',
            ariaHidden: strip.getAttribute('aria-hidden'),
            focusable: strip.querySelectorAll('a[href], button, input, select, textarea, [tabindex], [contenteditable]').length,
            live: [...document.querySelectorAll('[aria-live], [role="status"], [role="alert"], [role="log"]')].map((e) => e.id),
            liveInStrip: strip.querySelectorAll('[aria-live], [role="status"], [role="alert"], [role="log"]').length,
            inForm: strip.parentElement.id, afterGlucose: strip.previousElementSibling.querySelector('#in-blood_glucose_level') !== null,
            within: box.left >= form.left - 0.5 && box.right <= form.right + 0.5,
            out, squeezed, pageWidth: document.documentElement.scrollWidth,
          };
        });
        assert.equal(r.shown, width <= 860, `${where}: strip shown`);
        assert.equal(r.ariaHidden, 'true', `${where}: aria-hidden`);
        assert.equal(r.focusable, 0, `${where}: focusable content in the strip`);
        assert.equal(r.liveInStrip, 0, `${where}: live region in the strip`);
        // The sensitivity inspector's polite region (I5C-3B-2) is the only other one, outside the predictor.
        assert.deepEqual(r.live.filter((id) => id !== 'explore-chart'), ['predict-summary', 'sens-inspect-live'], `${where}: live regions`);
        assert.equal(r.inForm, 'predict-form', `${where}: strip not in the form`);
        assert.ok(r.afterGlucose, `${where}: strip not directly beneath the glucose input`);
        assert.equal(r.pageWidth, width, `${where}: page wider than the screen`);
        if (r.shown) {
          assert.ok(r.within, `${where}: strip wider than the form`);
          assert.deepEqual(r.out, [], `${where}: strip content outside the strip`);
          assert.deepEqual(r.squeezed, [], `${where}: clipped strip content`);
        }
      }
    }
    // One settled edit gives one announcement, with the same text as before the strip existed (estimates,
    // disagreement, combination status); the strip's text is not announced separately.
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(1000);
    await page.evaluate(() => { window.__ann = []; });
    await page.fill('#in-HbA1c_level', '6.6');
    await page.waitForTimeout(1500);
    const ann = await page.evaluate(() => window.__ann);
    assert.equal(ann.length, 1, `${name} ${lang}: announcements ${JSON.stringify(ann)}`);
    assert.ok(ann[0].includes(`${LANG[lang].gap}: `), `${name} ${lang}: announcement`);
    assert.ok(!ann[0].includes(LANG[lang].stripNote), `${name} ${lang}: strip note announced`);
    assert.deepEqual(problems, [], `${name} ${lang}: errors`);
    await ctx.close();
  }
}));

test('the form stays beneath the sticky header above 860px, and scrolls with the page on short screens', { skip, timeout: 400000 }, withBrowsers(async (browser, base, name) => {
  // [lang, width, height, sticky top (px) or null for a form that scrolls with the page]
  const CASES = [
    // I5D: the two-row header (and so the 128px offset) now reaches 1060px in English and every width in Greek.
    ['en', 860, 900, null], ['en', 861, 900, 128], ['en', 920, 900, 128], ['en', 921, 900, 128], ['en', 1060, 900, 128], ['en', 1061, 900, 88],
    ['en', 1280, 800, 88], ['en', 1440, 900, 88],
    ['en', 1280, 720, 88], ['en', 1280, 719, null], ['en', 900, 769, 128], ['en', 900, 768, null], ['en', 1366, 768, 88],
    ['el', 861, 900, 128], ['el', 1120, 900, 128], ['el', 1121, 900, 128], ['el', 1000, 769, 128], ['el', 1000, 768, null],
    ['el', 1121, 769, 128], ['el', 1121, 768, null], ['el', 1440, 900, 128],
  ];
  for (const lang of ['en', 'el']) {
    const { ctx, page, problems } = await open(browser, base, { lang, width: 1440, height: 900 });
    for (const [l, width, height, top] of CASES.filter((c) => c[0] === lang)) {
      await page.setViewportSize({ width, height });
      const where = `${name} ${lang} ${width}x${height}`;
      const r = await page.evaluate(() => {
        const form = document.getElementById('predict-form');
        const header = document.querySelector('.topbar').getBoundingClientRect().height;
        const cs = getComputedStyle(form);
        const result = document.getElementById('predict-result').getBoundingClientRect();
        const f0 = form.getBoundingClientRect();
        // Scroll to the end of the results column and see where the form is.
        scrollTo({ top: scrollY + result.bottom - innerHeight, behavior: 'instant' });
        const f = form.getBoundingClientRect();
        const controls = [...form.querySelectorAll('input:not([type="radio"]), select, .segmented')].map((c) => c.getBoundingClientRect());
        return { position: cs.position, top: parseFloat(cs.top), header, formHeight: f0.height, resultHeight: result.height,
          sideBySide: Math.abs(f0.top - result.top) < 1 && f0.right <= result.left,
          atEnd: { top: f.top, bottom: f.bottom }, controlsInView: controls.every((b) => b.top >= header - 0.5 && b.bottom <= innerHeight + 0.5) };
      });
      if (width > 860) {
        assert.ok(r.sideBySide, `${where}: form and results not side by side`);
        assert.ok(r.formHeight < r.resultHeight - 100, `${where}: form stretched to the results (${r.formHeight} vs ${r.resultHeight})`);
      }
      if (top === null) {
        assert.equal(r.position, 'static', `${where}: form should scroll with the page`);
      } else {
        assert.equal(r.position, 'sticky', `${where}: form not sticky`);
        assert.equal(r.top, top, `${where}: sticky offset`);
        assert.ok(r.top >= r.header, `${where}: sticky form under the header (${r.top} < ${r.header})`);
        // At the end of the results the whole form is still on screen, beneath the header.
        assert.ok(Math.abs(r.atEnd.top - top) < 1, `${where}: form not held at its offset (${r.atEnd.top})`);
        assert.ok(r.controlsInView, `${where}: a form control is out of view while the form is held`);
      }
      await page.evaluate(() => scrollTo({ top: 0, behavior: 'instant' }));
    }
    assert.deepEqual(problems, [], `${name} ${lang}: errors`);
    await ctx.close();
  }
}));
