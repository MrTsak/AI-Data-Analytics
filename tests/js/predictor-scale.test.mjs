// The three model rows, the neutral scale, its ticks, the dataset reference line and the three lane
// markers must all tell the same story. Runs the four reported scenarios in English and Greek, light and
// dark themes, at seven widths, in Chromium, Firefox and WebKit (Firefox and WebKit are required in CI).
// Phase I5A: no estimate categories; each card is identified by its model, never by the size of its estimate.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { estimateParts } from '../../web/js/models.js';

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

const prior = JSON.parse(readFileSync(`${web}data/summary.json`, 'utf8')).positive_rate;
const scenarios = JSON.parse(readFileSync(new URL('../fixtures/model_scenarios.json', import.meta.url))).cases
  .filter((c) => c.reported);
const WIDTHS = [1440, 1280, 1024, 768, 390, 360, 320];
const MODELS = [['Logistic Regression', 'lr'], ['Random Forest', 'rf'], ['Monotone piecewise-linear GAM', 'gam']];
// Approved I5A wording, verbatim.
const LANG = {
  en: {
    path: '',
    noInfo: 'No info',
    names: ['Logistic Regression', 'Random Forest', 'Generalised Additive Model'],
    roles: ['Linear baseline', 'Tree ensemble', 'Constrained additive model'],
    section: 'Educational model comparison',
    heading: 'Understanding the model estimates',
    note: 'Logistic Regression provides an interpretable linear baseline, but its estimates performed worse than those of the other two models in the mixed-label region of this dataset. Random Forest can change abruptly at learned decision thresholds. The Generalised Additive Model assumes continuous, non-decreasing relationships for HbA1c and blood glucose, including between recorded values.',
    // I5C-2B: the note's last sentence was replaced by the standalone model-differences qualification.
    differences: 'Differences between model estimates reflect model structure and dataset limitations, not established differences in medical risk.',
    disclaimer: "These estimates describe patterns learned from the dataset. They are provided for educational comparison and are not clinically validated estimates of an individual's diabetes risk.",
    reference: 'Dataset positive-label rate',
    referenceNote: 'The proportion of records labelled positive in the cleaned dataset. This is a descriptive reference, not a medical threshold or an estimate of population prevalence.',
    shown: (s) => s,
  },
  el: {
    path: 'el/',
    noInfo: 'Χωρίς στοιχεία',
    // I5B: the predictor keeps the English model names on the Greek page.
    names: ['Logistic Regression', 'Random Forest', 'Generalised Additive Model'],
    roles: ['Γραμμικό μοντέλο αναφοράς', 'Σύνολο δέντρων αποφάσεων', 'Προσθετικό μοντέλο με περιορισμούς'],
    section: 'Εκπαιδευτική σύγκριση μοντέλων',
    heading: 'Ερμηνεία των εκτιμήσεων των μοντέλων',
    note: 'Το Logistic Regression αποτελεί ένα ερμηνεύσιμο γραμμικό μοντέλο αναφοράς, αλλά οι εκτιμήσεις του παρουσίασαν χαμηλότερη επίδοση από εκείνες των άλλων δύο μοντέλων στην περιοχή του συγκεκριμένου συνόλου δεδομένων όπου συνυπάρχουν θετικές και αρνητικές καταγραφές. Οι εκτιμήσεις του Random Forest μπορούν να μεταβάλλονται απότομα στα όρια διαχωρισμού που έμαθε το μοντέλο. Το Generalised Additive Model υιοθετεί συνεχείς, μη φθίνουσες σχέσεις για την HbA1c και τη γλυκόζη αίματος, ακόμη και μεταξύ καταγεγραμμένων τιμών.',
    differences: 'Οι διαφορές μεταξύ των εκτιμήσεων οφείλονται στη δομή των μοντέλων και στους περιορισμούς του συνόλου δεδομένων και δεν τεκμηριώνουν διαφορές στον ιατρικό κίνδυνο.',
    disclaimer: 'Οι εκτιμήσεις αυτές αποτυπώνουν μοτίβα που έμαθαν τα μοντέλα από το σύνολο δεδομένων. Παρουσιάζονται για εκπαιδευτική σύγκριση και δεν αποτελούν κλινικά επικυρωμένες εκτιμήσεις του ατομικού κινδύνου εμφάνισης διαβήτη.',
    reference: 'Ποσοστό θετικών καταγραφών στο σύνολο δεδομένων',
    referenceNote: 'Το ποσοστό των εγγραφών που έχουν χαρακτηριστεί ως θετικές στο σύνολο δεδομένων μετά τον καθαρισμό του. Αποτελεί περιγραφικό σημείο αναφοράς και όχι ιατρικό όριο ή εκτίμηση του επιπολασμού στον γενικό πληθυσμό.',
    shown: (s) => s.replace('.', ','),
  },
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

// Everything the visitor sees in the result column, measured in the page.
const READ = () => {
  const rect = (e) => { const r = e.getBoundingClientRect(); return { left: r.left, right: r.right, width: r.width, top: r.top, bottom: r.bottom }; };
  const textRect = (e) => { const r = document.createRange(); r.selectNodeContents(e); return rect(r); };
  const track = document.querySelector('.scale-track');
  const ref = track.querySelector('.scale-ref').getBoundingClientRect();
  return {
    theme: document.documentElement.dataset.theme,
    track: { ...rect(track), colour: getComputedStyle(track).backgroundColor },
    ref: { x: ref.left + ref.width / 2, top: ref.top, bottom: ref.bottom },
    ticks: [...document.querySelectorAll('.scale-ticks span')].map((s) => ({ tick: Number(s.dataset.tick), text: s.textContent, box: textRect(s),
      // The tick mark (a 1px line drawn by ::before): the centre of the line.
      mark: (() => { const b = getComputedStyle(s, '::before'); return s.getBoundingClientRect().left + parseFloat(b.left) + 0.5; })() })),
    cards: Object.fromEntries([...document.querySelectorAll('.readout')].map((c) => [c.dataset.model, {
      key: c.dataset.key,
      value: c.querySelector('.readout-value').textContent,
      valueFits: textRect(c.querySelector('.readout-value')).right <= c.getBoundingClientRect().right - parseFloat(getComputedStyle(c).paddingRight) + 0.5,
      role: c.querySelector('.readout-role').textContent,
      colour: getComputedStyle(c.querySelector('.readout-value')).color,
      ink: getComputedStyle(document.documentElement).getPropertyValue('--ink').trim(),
      border: getComputedStyle(c).borderLeftColor,
      glyph: getComputedStyle(c.querySelector('.readout-id .glyph')).fill,
      exactShown: !c.querySelector('.readout-exact').hidden,
    }])),
    markers: Object.fromEntries([...document.querySelectorAll('.readout')].map((c) => {
      const m = document.querySelector(`.marker.${c.dataset.key}`);
      const r = m.getBoundingClientRect();
      return [c.dataset.model, { x: r.left + r.width / 2, y: r.top + r.height / 2, left: r.left, right: r.right }];
    })),
    plot: rect(document.querySelector('.scale-plot')),
    section: document.querySelector('#comparison-h').textContent,
    key: document.querySelector('.scale-key-label').textContent,
    keyNote: document.querySelector('.scale-key-note').textContent,
    predict: { ...rect(document.querySelector('#predict')), overflowing: [...document.querySelectorAll('#predict *')]
      .filter((e) => e.getBoundingClientRect().right > document.querySelector('#predict').getBoundingClientRect().right + 0.5)
      .map((e) => e.className || e.tagName) },
    viewport: document.documentElement.clientWidth,
  };
};
// An rgb() colour from a #rrggbb custom property, as computed styles report it.
const rgb = (hex) => `rgb(${[1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)).join(', ')})`;

test('cards, model colours, the neutral scale, ticks, reference line and markers agree in every language, theme, width and browser',
  { skip: !playwright && 'playwright not installed', timeout: 900000 }, async () => {
    const server = await serve();
    const base = `http://localhost:${server.address().port}${PREFIX}`;
    const browsers = await launchAll();
    try {
      for (const [name, browser] of browsers) {
        for (const [lang, L] of Object.entries(LANG)) {
          for (const theme of ['light', 'dark']) {
            const ctx = await browser.newContext({ viewport: { width: WIDTHS[0], height: 900 }, reducedMotion: 'reduce' });
            await ctx.addInitScript((t) => { try { localStorage.setItem('theme', t); } catch {} }, theme);
            const page = await ctx.newPage();
            const errors = [];
            page.on('pageerror', (e) => errors.push(e.message));
            page.on('console', (m) => { if (m.type() === 'error') errors.push(`console: ${m.text()}`); });
            await page.goto(base + L.path, { waitUntil: 'networkidle' });
            await page.waitForSelector('.readout-value', { timeout: 15000 });
            const where0 = `${name} ${lang} ${theme}`;

            // Page defaults: the smoking value the reported scenarios used.
            assert.equal(await page.inputValue('#in-smoking'), 'No Info', `${where0}: default smoking value`);
            assert.equal((await page.locator('#in-smoking option:checked').textContent()).trim(), L.noInfo);

            // The approved I5A wording, verbatim: the section heading, the note after the results and the disclaimer.
            // I5C-2B: the note is a closed-by-default disclosure whose summary carries the former heading text; the
            // driver sentence is its first paragraph; the disclaimer sits in the comparison group after the cards
            // (full order, behaviour and wording: predictor-disclosure.test.mjs).
            assert.equal((await page.textContent('#comparison-h')).trim(), L.section);
            assert.equal((await page.textContent('.estimate-note > summary')).trim(), L.heading);
            assert.equal((await page.textContent('.estimate-note p:not(.drivers)')).trim(), L.note);
            assert.equal((await page.textContent('.differences-note')).trim(), L.differences);
            assert.ok(await page.evaluate(() => {
              const note = document.querySelector('.estimate-note');
              return note.parentElement.id === 'predict-result'
                && document.querySelector('.drivers').parentElement === note
                && Boolean(document.querySelector('.coverage').compareDocumentPosition(note) & Node.DOCUMENT_POSITION_FOLLOWING);
            }), `${where0}: note follows the results`);
            assert.equal((await page.textContent('#predict .disclaimer')).trim(), L.disclaimer);
            // The approved display names (content inventory P1); the metadata keeps the full technical name.
            assert.deepEqual(await page.$$eval('.readout-name', (els) => els.map((e) => e.textContent)), L.names, `${where0}: model names`);

            for (const width of WIDTHS) {
              await page.setViewportSize({ width, height: 900 });
              for (const c of scenarios) {
                await page.fill('#in-age', '52');
                await page.fill('#in-bmi', '33.3');
                await page.fill('#in-HbA1c_level', String(c.input.HbA1c_level));
                await page.fill('#in-blood_glucose_level', String(c.input.blood_glucose_level));
                const s = await page.evaluate(READ);
                const where = `${where0} ${width}px HbA1c ${c.input.HbA1c_level} glucose ${c.input.blood_glucose_level}`;
                assert.equal(s.theme, theme, `${where}: theme`);
                assert.equal(s.section, L.section);

                // A neutral track, with no category segments or category labels.
                assert.equal(await page.locator('.scale-track [data-band], .scale-labels, .readout-band, [data-band]').count(), 0, `${where}: category elements`);
                // Ticks at 0, 25, 50, 75 and 100%, each mark at its exact position, labels apart and inside the scale.
                assert.deepEqual(s.ticks.map((t) => t.tick), [0, 25, 50, 75, 100], `${where}: ticks`);
                assert.deepEqual(s.ticks.map((t) => t.text), ['0%', '25%', '50%', '75%', '100%'], `${where}: tick labels`);
                s.ticks.forEach((t, i) => {
                  assert.ok(Math.abs(t.mark - (s.track.left + (t.tick / 100) * s.track.width)) <= 1, `${where}: ${t.tick}% tick mark at ${t.mark}`);
                  if (i) assert.ok(s.ticks[i - 1].box.right + 2 <= t.box.left, `${where}: tick labels ${s.ticks[i - 1].text} and ${t.text} touch`);
                });
                assert.ok(s.ticks[0].box.left >= s.plot.left - 0.5 && s.ticks.at(-1).box.right <= s.plot.right + 0.5, `${where}: tick labels inside the scale`);
                // The reference line: at the dataset's positive-label rate (summary.json), through all three lanes.
                assert.ok(Math.abs(s.ref.x - (s.track.left + prior * s.track.width)) <= 1, `${where}: reference line at ${s.ref.x}, want ${s.track.left + prior * s.track.width}`);
                assert.ok(s.ref.top <= s.track.top + 0.5 && s.ref.bottom >= s.track.bottom - 0.5, `${where}: reference line spans the lanes`);
                assert.equal(s.key, `${L.reference}: ${L.shown('8.82%')}`, `${where}: reference key`);
                assert.equal(s.keyNote, L.referenceNote, `${where}: reference explanation`);

                // Cards: identified by the model (colour, role), the estimate in the neutral text colour.
                assert.deepEqual(Object.keys(s.cards), MODELS.map(([m]) => m), `${where}: one row per model, in the fixed order`);
                MODELS.forEach(([model, key], i) => {
                  const prob = c[key];
                  const card = s.cards[model];
                  const marker = s.markers[model];
                  const e = estimateParts(prob);
                  assert.equal(card.value, L.shown(`${e.prefix}${e.percent.toFixed(e.digits)}%`), `${where}: ${model} value`);
                  assert.equal(card.exactShown, prob === 0 || prob === 1, `${where}: ${model} exact descriptor`);
                  assert.ok(card.valueFits, `${where}: ${model} value fits its card`);
                  assert.equal(card.role, L.roles[i], `${where}: ${model} role`);
                  assert.equal(card.colour, rgb(card.ink), `${where}: ${model} value in the neutral text colour`);
                  assert.equal(card.border, card.glyph, `${where}: ${model} card border is the model's colour`);
                  assert.ok(Math.abs(marker.x - (s.track.left + prob * s.track.width)) <= 1, `${where}: ${model} marker position`);
                  // Markers are drawn whole inside the scale, even at exactly 0% or 100%.
                  assert.ok(marker.left >= s.plot.left - 0.5 && marker.right <= s.plot.right + 0.5, `${where}: ${model} marker clipped`);
                });
                assert.equal(new Set(Object.values(s.cards).map((c2) => c2.border)).size, 3, `${where}: three model colours`);
                // One lane per model, in the row order, so equal estimates never hide each other.
                const ys = MODELS.map(([m]) => s.markers[m].y);
                ys.forEach((y, i) => { if (i) assert.ok(y - ys[i - 1] >= 16, `${where}: lanes ${i - 1} and ${i} overlap`); });

                // The prediction section fits the screen at every width.
                assert.ok(s.predict.right <= s.viewport + 0.5, `${where}: prediction section wider than the screen`);
                assert.deepEqual(s.predict.overflowing, [], `${where}: content overflowing the prediction section`);
              }
            }
            assert.deepEqual(errors, [], `${where0}: page errors`);
            await ctx.close();
          }
        }
      }
    } finally {
      for (const [, b] of browsers) await b.close();
      server.close();
    }
  });
