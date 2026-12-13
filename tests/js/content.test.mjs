// Approved Phase D wording: every number in it comes from the generated data, the frozen configuration
// or the tests' own constants, in both languages. Static numbers in the HTML are checked against their
// sources here; generated sentences are checked in the browser.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { PARITY_CHECKS } from '../../web/js/checks.js';

const root = new URL('../../', import.meta.url);
const read = (p) => readFileSync(new URL(p, root), 'utf8');
const json = (p) => JSON.parse(read(p));
const config = json('config/pipeline.json');
const models = json('web/data/models.json');
const summary = json('web/data/summary.json');
const importance = json('web/data/importance.json');
const rf = json('web/data/model_rf.json');
const pages = { en: read('web/index.html'), el: read('web/el/index.html') };
const SUP = (n) => `10${String(n).replace('-', '⁻').replace(/\d/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[d])}`;

test('numbers in the static model and methods text match the frozen configuration', () => {
  const p = config.models.rf.params;
  const cv = config.cross_validation;
  const ev = config.evaluation;
  assert.equal(p.max_features, 1.0); // every encoded feature at each split
  assert.equal(rf.features.length, 12);
  assert.equal(rf.trees.length, p.n_estimators);
  const lam = SUP(Math.log10(config.models.gam.params.lam));
  const facts = {
    en: [`${p.n_estimators} decision trees`, `maximum depth of ${p.max_depth}`, `at least ${p.min_samples_leaf} training records per leaf`,
      `All ${rf.features.length} encoded features`, `(λ = ${lam})`, `${p.n_estimators} trees with a maximum depth of ${p.max_depth}`,
      `minimum of ${p.min_samples_leaf} training records`, `${cv.n_splits * cv.n_repeats} fixed cross-validation folds`,
      `${ev.bootstrap.resamples.toLocaleString('en-US')} bootstrap resamples`, `threshold of ${ev.threshold}`, '30 repetitions'],
    el: [`${p.n_estimators} δένδρα απόφασης`, `μέγιστο βάθος ${p.max_depth}`, `τουλάχιστον ${p.min_samples_leaf} εγγραφές εκπαίδευσης ανά φύλλο`,
      `και οι ${rf.features.length} κωδικοποιημένες μεταβλητές`, `(λ = ${lam})`, `${p.n_estimators} δένδρα με μέγιστο βάθος ${p.max_depth}`,
      `${cv.n_splits * cv.n_repeats} προκαθορισμένες πτυχές`, `${ev.bootstrap.resamples.toLocaleString('el-GR')} επαναδειγματοληψίες bootstrap`,
      `όριο ταξινόμησης ${String(ev.threshold).replace('.', ',')}`, '30 επαναλήψεις'],
  };
  for (const [lang, list] of Object.entries(facts)) for (const f of list) assert.ok(pages[lang].includes(f), `${lang}: "${f}"`);
  assert.equal(importance.repeats, 30);
  assert.equal(ev.log_loss_clip, 1e-7);
  assert.ok(read('web/js/content.js').includes('[10⁻⁷, 1 − 10⁻⁷]'));
});

test('the implementation checks state the counts and tolerances the parity tests use', () => {
  const fixture = json('tests/fixtures/parity_extended.json');
  assert.equal(PARITY_CHECKS.published_cases, json('web/data/parity.json').length);
  assert.equal(PARITY_CHECKS.extended_cases, fixture.x.length);
  // parity-extended.test.mjs takes its tolerances from PARITY_CHECKS.
  assert.match(read('tests/js/parity-extended.test.mjs'), /const TOLERANCE = PARITY_CHECKS\.tolerance;/);
});

test('K13a holds: HbA1c and blood glucose are the two most important inputs of every model', () => {
  for (const [name, m] of Object.entries(importance.models)) {
    const top = Object.keys(m.inputs).sort((a, b) => m.inputs[b].mean - m.inputs[a].mean).slice(0, 2);
    assert.deepEqual(top.sort(), ['HbA1c_level', 'blood_glucose_level'], name);
  }
});

test('the legacy best-model field is not read by the page', () => {
  for (const f of ['app.js', 'compare.js', 'content.js', 'predictor.js', 'sensitivity.js']) {
    assert.doesNotMatch(read(`web/js/${f}`), /\.best\b|\['best'\]|best_auc/, f);
  }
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

const web = fileURLToPath(new URL('web/', root));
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

test('generated sentences use the data and the page language', { skip: !playwright && 'playwright not installed', timeout: 120000 }, async () => {
  const server = await serve();
  const browser = await playwright.chromium.launch();
  const NAMES = models.models;
  const nums = (lang, x, d) => x.toLocaleString(lang === 'el' ? 'el-GR' : 'en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  try {
    for (const lang of ['en', 'el']) {
      const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
      const errors = [];
      page.on('pageerror', (e) => errors.push(e.message));
      await page.goto(`http://localhost:${server.address().port}${PREFIX}${lang === 'el' ? 'el/' : ''}`, { waitUntil: 'networkidle' });
      await page.waitForSelector('#importance-chart svg');
      await page.evaluate(() => { document.getElementById('analysis').open = true; });
      await page.waitForSelector('#pr-chart svg');
      const s = await page.evaluate(() => {
        return {
          lede: document.querySelector('[data-bind="hero-lede"]').textContent,
          findings: [...document.querySelectorAll('#findings li')].map((l) => l.textContent),
          checks: document.getElementById('method-checks').textContent,
          cal: document.getElementById('calibration-caption').textContent,
          k1: document.querySelector('#models-h + p').textContent,
          baseline: [...document.querySelectorAll('#pr-chart svg text')].map((t) => t.textContent).find((t) => t.includes('%')),
          prDesc: document.querySelector('#pr-chart svg').getAttribute('aria-label'),
          impDesc: document.querySelector('#importance-chart svg').getAttribute('aria-label'),
          cm: [...document.querySelectorAll('table.cm')].map((tb) => document.getElementById(tb.getAttribute('aria-describedby'))?.textContent),
          fullHead: [...document.querySelectorAll('#full-metrics thead th')].map((th) => th.textContent),
          fullCaption: document.getElementById('full-metrics-h').textContent,
          methods: document.querySelector('#method-h').closest('section').textContent,
          notesHeading: [...document.querySelectorAll('.analysis-notes h3')].map((h) => h.textContent),
        };
      });
      const n = (x, d = 0) => nums(lang, x, d);
      assert.ok(s.lede.includes(n(summary.n_duplicates)) && s.lede.includes(n(summary.n_rows)), `${lang} hero numbers`);
      assert.doesNotMatch(s.lede, /0[.,]963|68%/, `${lang}: no legacy best-model figures`);
      assert.match(s.findings[0], lang === 'en' ? /^Across all three models, HbA1c and blood glucose / : /οι μεταβλητές HbA1c και Γλυκόζη αίματος /);
      const aucs = NAMES.map((nm) => n(models.metrics[nm].auc, 3));
      assert.ok(s.findings[1].includes(`${aucs[0]}, ${aucs[1]}`) && s.findings[1].includes(aucs[2]), `${lang} K13b values`);
      // K13b says GAM has the highest ROC-AUC and AP: check the data supports it.
      const gam = NAMES[2];
      for (const other of NAMES.slice(0, 2)) {
        assert.ok(models.metrics[gam].auc > models.metrics[other].auc);
        assert.ok(models.metrics[gam].pr_auc > models.metrics[other].pr_auc);
      }
      assert.ok(s.checks.includes(n(PARITY_CHECKS.published_cases)) && s.checks.includes(n(PARITY_CHECKS.extended_cases)), `${lang} K16 counts`);
      for (const k of ['lr', 'rf', 'gam']) assert.ok(s.checks.includes(SUP(Math.round(Math.log10(PARITY_CHECKS.tolerance[k])))), `${lang} K16 ${k}`);
      const bins = NAMES.map((nm) => models.metrics[nm].calibration.length);
      assert.deepEqual(bins, [10, 6, 10]);
      assert.match(s.cal, lang === 'en' ? /resulting in 10 bins for LR, 6 for RF and 10 for GAM/ : /με αποτέλεσμα 10 ομάδες για το LR, 6 για το RF και 10 για το GAM/);
      const prevalence = `${n(summary.positive_rate * 100, 1)}%`;
      assert.ok(s.k1.includes(lang === 'en' ? `in which ${prevalence} of records` : `το ${prevalence} των εγγραφών`), `${lang} K1 prevalence`);
      assert.equal(s.baseline, lang === 'en' ? `Positive share: ${prevalence}` : `Θετικές: ${prevalence}`);
      // K20 precision-recall and confusion descriptions
      const ap = NAMES.map((nm) => n(json('web/data/curves.json').models[nm].average_precision, 3));
      assert.ok(s.prDesc.startsWith(lang === 'en' ? `Precision–recall curves with a positive-class reference of ${prevalence}. ` : `Καμπύλες ακρίβειας–ανάκλησης με ποσοστό αναφοράς θετικής κλάσης ${prevalence}. `), s.prDesc);
      ap.forEach((v) => assert.ok(s.prDesc.includes(`: AP ${v}`), `${lang} PR AP ${v}`));
      assert.ok(s.prDesc.endsWith('.'));
      NAMES.forEach((nm, i) => {
        const [[tn, fp], [fn, tp]] = models.metrics[nm].confusion;
        const want = lang === 'en'
          ? `${n(tn)} true negatives, ${n(fp)} false positives, ${n(fn)} false negatives and ${n(tp)} true positives.`
          : `${n(tn)} αληθώς αρνητικές, ${n(fp)} ψευδώς θετικές, ${n(fn)} ψευδώς αρνητικές και ${n(tp)} αληθώς θετικές περιπτώσεις.`;
        assert.ok(s.cm[i]?.endsWith(want), `${lang} confusion description ${i}: ${s.cm[i]}`);
      });
      // K22, K21, K11 heading, K23
      assert.deepEqual(s.fullHead, lang === 'en' ? ['Model', 'Value', '95% interval'] : ['Μοντέλο', 'Τιμή', 'Διάστημα 95%']);
      assert.equal(s.fullCaption, lang === 'en' ? 'Evaluation metrics and bootstrap intervals' : 'Μετρικές αξιολόγησης και διαστήματα bootstrap');
      assert.ok(s.notesHeading.includes(lang === 'en' ? 'Understanding the models' : 'Κατανόηση των μοντέλων'));
      assert.match(s.methods, lang === 'en' ? /None of the three models is intended for medical diagnosis/ : /Κανένα από τα τρία μοντέλα δεν προορίζεται/);
      assert.doesNotMatch(s.methods + s.findings.join(' '), /Neither model|δύο μοντέλα|κάλυψη του μοντέλου/);
      // Input names inside English sentences are lower case unless they are abbreviations.
      if (lang === 'en') assert.doesNotMatch(s.findings[0] + s.impDesc, /\b(Blood glucose|Age|Gender|Heart disease|Hypertension|Smoking history)\b/);
      assert.deepEqual(errors, [], lang);
      await page.close();
    }
  } finally {
    await browser.close();
    server.close();
  }
});
