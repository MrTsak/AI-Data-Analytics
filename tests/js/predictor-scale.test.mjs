// The three model rows, their colours, the scale segments, the scale labels and the three lane
// markers must all tell the same story. Runs the four reported scenarios in English and Greek, light and dark
// themes, at six widths, in Chromium, Firefox and WebKit (Firefox and WebKit are required in CI).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { riskBand, bandSegments } from '../../web/js/models.js';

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
const WIDTHS = [1440, 1280, 1024, 768, 390, 320];
const MODELS = [['Logistic Regression', 'lr'], ['Random Forest', 'rf'], ['Monotone piecewise-linear GAM', 'gam']];
const LANG = {
  en: {
    path: '',
    bands: { Low: 'Low', Moderate: 'Moderate', High: 'High' },
    noInfo: 'No info',
    names: ['Logistic Regression', 'Random Forest', 'Generalised Additive Model'],
    heading: 'Understanding the model estimates',
    note: 'Random Forest estimates may change abruptly when an input crosses a learned decision threshold. The Generalised Additive Model assumes gradual transitions between recorded values, even where no training observations exist. These differences reflect the models\' structure and the limitations of the training dataset, rather than sudden changes in medical risk. The displayed percentages and categories are educational model outputs, not clinically validated risk estimates.',
    disclaimer: /have not been clinically validated/,
    shown: (s) => s,
  },
  el: {
    path: 'el/',
    bands: { Low: 'Χαμηλή', Moderate: 'Μέτρια', High: 'Υψηλή' },
    noInfo: 'Χωρίς στοιχεία',
    names: ['Λογιστική Παλινδρόμηση', 'Random Forest', 'Γενικευμένο Προσθετικό Μοντέλο'],
    heading: 'Κατανόηση των εκτιμήσεων των μοντέλων',
    note: 'Οι εκτιμήσεις του Random Forest ενδέχεται να μεταβάλλονται απότομα όταν μια τιμή εισόδου υπερβαίνει ένα όριο που έχει μάθει το μοντέλο κατά την εκπαίδευσή του. Το Γενικευμένο Προσθετικό Μοντέλο υποθέτει ομαλές μεταβάσεις μεταξύ καταγεγραμμένων τιμών, ακόμη και όταν δεν υπάρχουν ενδιάμεσες παρατηρήσεις στα δεδομένα εκπαίδευσης. Οι διαφορές αυτές αντανακλούν τη δομή των μοντέλων και τους περιορισμούς των δεδομένων εκπαίδευσης και όχι απότομες μεταβολές του πραγματικού κινδύνου εμφάνισης διαβήτη. Τα ποσοστά και οι κατηγορίες παρουσιάζονται για εκπαιδευτικούς σκοπούς και δεν αποτελούν κλινικά επικυρωμένες εκτιμήσεις κινδύνου.',
    disclaimer: /Δεν έχουν επικυρωθεί κλινικά/,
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
  return {
    theme: document.documentElement.dataset.theme,
    track: rect(track),
    segments: [...track.children].map((s) => ({ band: s.dataset.band, ...rect(s), colour: getComputedStyle(s).backgroundColor })),
    labels: [...document.querySelectorAll('.scale-labels span')].map((s) => ({ band: s.dataset.band, text: s.textContent, ...rect(s), text_: textRect(s) })),
    cards: Object.fromEntries([...document.querySelectorAll('.readout')].map((c) => [c.dataset.model, {
      band: c.dataset.band,
      value: c.querySelector('.readout-value').textContent,
      valueFits: textRect(c.querySelector('.readout-value')).right <= c.getBoundingClientRect().right - parseFloat(getComputedStyle(c).paddingRight) + 0.5,
      label: c.querySelector('.readout-band').textContent,
      colour: getComputedStyle(c.querySelector('.readout-value')).color,
      labelColour: getComputedStyle(c.querySelector('.readout-band')).color,
      border: getComputedStyle(c).borderLeftColor,
    }])),
    markers: Object.fromEntries([...document.querySelectorAll('.readout')].map((c) => {
      const m = document.querySelector(`.marker.${c.dataset.key}`);
      const r = m.getBoundingClientRect();
      return [c.dataset.model, { band: m.dataset.band, x: r.left + r.width / 2, y: r.top + r.height / 2, left: r.left, right: r.right }];
    })),
    plot: rect(document.querySelector('.scale-plot')),
    predict: { ...rect(document.querySelector('#predict')), overflowing: [...document.querySelectorAll('#predict *')]
      .filter((e) => e.getBoundingClientRect().right > document.querySelector('#predict').getBoundingClientRect().right + 0.5)
      .map((e) => e.className || e.tagName) },
    viewport: document.documentElement.clientWidth,
  };
};

test('cards, colours, scale segments, labels and markers agree in every language, theme, width and browser',
  { skip: !playwright && 'playwright not installed', timeout: 600000 }, async () => {
    const server = await serve();
    const base = `http://localhost:${server.address().port}${PREFIX}`;
    const browsers = await launchAll();
    const segments = bandSegments(prior);
    try {
      for (const [name, browser] of browsers) {
        for (const [lang, L] of Object.entries(LANG)) {
          for (const theme of ['light', 'dark']) {
            const ctx = await browser.newContext({ viewport: { width: WIDTHS[0], height: 900 }, reducedMotion: 'reduce' });
            await ctx.addInitScript((t) => { try { localStorage.setItem('theme', t); } catch {} }, theme);
            const page = await ctx.newPage();
            const errors = [];
            page.on('pageerror', (e) => errors.push(e.message));
            await page.goto(base + L.path, { waitUntil: 'networkidle' });
            await page.waitForSelector('.readout-value', { timeout: 15000 });
            const where0 = `${name} ${lang} ${theme}`;

            // Page defaults: the smoking value the reported scenarios used.
            assert.equal(await page.inputValue('#in-smoking'), 'No Info', `${where0}: default smoking value`);
            assert.equal((await page.locator('#in-smoking option:checked').textContent()).trim(), L.noInfo);

            // The approved note, verbatim, after the model results; the disclaimer is kept.
            assert.equal((await page.textContent('.estimate-note h3')).trim(), L.heading);
            assert.equal((await page.textContent('.estimate-note p')).trim(), L.note);
            assert.ok(await page.evaluate(() => {
              const note = document.querySelector('.estimate-note');
              return note.parentElement.id === 'predict-result'
                && Boolean(document.querySelector('.drivers').compareDocumentPosition(note) & Node.DOCUMENT_POSITION_FOLLOWING);
            }), `${where0}: note follows the results`);
            assert.match(await page.textContent('#predict .disclaimer'), L.disclaimer);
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

                // Segments: in category order, sized from the same edges riskBand uses.
                assert.deepEqual(s.segments.map((g) => g.band), ['Low', 'Moderate', 'High'], `${where}: segment order`);
                s.segments.forEach((g, i) => {
                  const want = (segments[i].to - segments[i].from) * s.track.width;
                  assert.ok(Math.abs(g.width - want) <= 1, `${where}: ${g.band} segment ${g.width}px, want ${want}px`);
                  assert.ok(Math.abs(g.left - (s.track.left + segments[i].from * s.track.width)) <= 1, `${where}: ${g.band} segment start`);
                });

                // Labels: one per segment, same span, readable and not overlapping.
                assert.deepEqual(s.labels.map((l) => [l.band, l.text]), Object.entries(L.bands), `${where}: labels`);
                s.labels.forEach((l, i) => {
                  assert.ok(Math.abs(l.left - s.segments[i].left) <= 1 && Math.abs(l.width - s.segments[i].width) <= 1, `${where}: ${l.band} label spans its segment`);
                  // Labels never overlap: side by side, or the middle one on a second row below the others.
                  if (i) {
                    const a = s.labels[i - 1].text_, b = l.text_;
                    assert.ok(a.right <= b.left || a.bottom <= b.top || b.bottom <= a.top, `${where}: ${s.labels[i - 1].band} and ${l.band} labels overlap`);
                  }
                });
                assert.ok(s.labels[0].text_.left >= s.track.left - 0.5 && s.labels.at(-1).text_.right <= s.track.right + 0.5, `${where}: labels inside the scale`);

                // Cards, colours and markers: one category per model, shown the same way everywhere.
                assert.deepEqual(Object.keys(s.cards), MODELS.map(([m]) => m), `${where}: one row per model, in the fixed order`);
                for (const [model, key] of MODELS) {
                  const prob = c[key];
                  const want = riskBand(prob, prior);
                  const card = s.cards[model];
                  const marker = s.markers[model];
                  const seg = s.segments.find((g) => g.band === want);
                  assert.equal(card.band, want, `${where}: ${model} card category`);
                  // Two decimals; none of these scenarios is near a category edge, so this is plain rounding,
                  // except at the ends of the scale, where the page shows ">99.99%" and "<0.01%" (models.test.mjs).
                  const plain = `${(Math.round(prob * 10000) / 100).toFixed(2)}%`;
                  const shownWant = prob >= 0.99995 ? '>99.99%' : prob < 0.00005 ? '<0.01%' : plain;
                  assert.equal(card.value, L.shown(shownWant), `${where}: ${model} value`);
                  assert.ok(card.valueFits, `${where}: ${model} value fits its card`);
                  assert.ok(card.label.startsWith(L.bands[want]), `${where}: ${model} card label "${card.label}"`);
                  assert.equal(marker.band, want, `${where}: ${model} marker category`);
                  assert.ok(marker.x >= seg.left - 0.5 && marker.x <= seg.right + 0.5, `${where}: ${model} marker at ${marker.x}px outside ${want} segment ${seg.left}–${seg.right}`);
                  assert.ok(Math.abs(marker.x - (s.track.left + prob * s.track.width)) <= 1, `${where}: ${model} marker position`);
                  assert.equal(card.colour, seg.colour, `${where}: ${model} value colour matches its segment`);
                  assert.equal(card.labelColour, seg.colour, `${where}: ${model} label colour matches its segment`);
                  assert.equal(card.border, seg.colour, `${where}: ${model} card border matches its segment`);
                  // Markers are drawn whole inside the scale, even at exactly 0% or 100%.
                  assert.ok(marker.left >= s.plot.left - 0.5 && marker.right <= s.plot.right + 0.5, `${where}: ${model} marker clipped`);
                }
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
