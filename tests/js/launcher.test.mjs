// The application served by the offline launcher (desktop.py), in real browsers. The launcher is started
// as a separate process from another working directory, exactly as a user would run it, and the test
// checks that the pages load completely from it, with every request going to the launcher and none
// anywhere else, and that the predictor shows the same estimates as the production evaluators
// (web/js/models.js with the published model files) for a set of synthetic profiles, in both languages.
// The Python tests (tests/test_launcher.py) cover the launcher itself: binding, security and shutdown.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import { readFileSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DEFAULT_PROFILE, predictLR, predictRF, predictGAM, vectorize, displayPercent } from '../../web/js/models.js';

const require = createRequire(import.meta.url);
let playwright;
try {
  playwright = require(process.env.PLAYWRIGHT_PATH || 'playwright');
} catch {
  try { playwright = require('/opt/node-tools/node_modules/playwright'); } catch { playwright = null; }
}
if (!playwright && process.env.REQUIRE_BROWSER) throw new Error('REQUIRE_BROWSER is set but Playwright is not installed');

const LAUNCHER = fileURLToPath(new URL('../../desktop.py', import.meta.url));
const WEB = new URL('../../web/', import.meta.url);
const PYTHON = process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3');
const json = (p) => JSON.parse(readFileSync(new URL(p, WEB)));
const MODEL = { lr: json('data/model_lr.json'), rf: json('data/model_rf.json'), gam: json('data/model_gam.json') };
const PREDICT = { lr: predictLR, rf: predictRF, gam: predictGAM };
const prior = json('data/summary.json').positive_rate;
const shown = (p, lang) => {
  const { prefix, hundredths } = displayPercent(p, prior);
  const s = `${prefix}${(hundredths / 100).toFixed(2)}%`;
  return lang === 'el' ? s.replace('.', ',') : s;
};

// Synthetic profiles: the default and a spread across the form's ranges and categories.
const PROFILES = [
  DEFAULT_PROFILE,
  { gender: 'Male', age: 67, bmi: 35.5, HbA1c_level: 6.6, blood_glucose_level: 200, smoking_history: 'former', hypertension: 1, heart_disease: 1 },
  { gender: 'Female', age: 23, bmi: 19.4, HbA1c_level: 4.8, blood_glucose_level: 90, smoking_history: 'never', hypertension: 0, heart_disease: 0 },
  { gender: 'Male', age: 51, bmi: 31.9, HbA1c_level: 6.7, blood_glucose_level: 210, smoking_history: 'current', hypertension: 0, heart_disease: 1 },
  { gender: 'Female', age: 79, bmi: 27.3, HbA1c_level: 8.2, blood_glucose_level: 280, smoking_history: 'not current', hypertension: 1, heart_disease: 0 },
];

/** Start desktop.py from a temporary working directory; resolves with the address it prints. */
function startLauncher() {
  const cwd = mkdtempSync(join(tmpdir(), 'launcher cwd '));
  // -I -S: the standard library only, as on a machine without the analysis dependencies.
  const proc = spawn(PYTHON, ['-I', '-S', LAUNCHER, '--no-browser'], { cwd, stdio: ['ignore', 'pipe', 'pipe'] });
  let out = '';
  let err = '';
  proc.stderr.on('data', (d) => { err += d; });
  const exited = new Promise((resolve) => proc.on('exit', (code, signal) => resolve({ code, signal })));
  const url = new Promise((resolve, reject) => {
    proc.stdout.on('data', (d) => {
      out += d;
      const m = /running locally at (http:\/\/127\.0\.0\.1:\d+\/)/.exec(out);
      if (m) resolve(m[1]);
    });
    exited.then(({ code }) => reject(new Error(`launcher exited (${code}): ${err}`)));
    setTimeout(() => reject(new Error('launcher did not print its address')), 30000);
  });
  const stop = async () => {
    proc.kill('SIGINT');
    const result = await exited;
    rmSync(cwd, { recursive: true, force: true });
    return { ...result, out, err };
  };
  return { url, stop, proc };
}

/** A page where every request is recorded; any request not to the launcher is blocked and reported. */
async function open(browser, origin, path, theme) {
  const context = await browser.newContext({ colorScheme: theme, viewport: { width: 1280, height: 900 } });
  const page = await context.newPage();
  const record = { local: [], external: [], errors: [], violations: [] };
  await context.route('**/*', (route) => {
    const url = route.request().url();
    if (url.startsWith(origin)) { record.local.push(url); return route.continue(); }
    if (url.startsWith('data:') || url.startsWith('blob:')) return route.continue();
    record.external.push(url);
    return route.abort();
  });
  page.on('pageerror', (e) => record.errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') record.errors.push(m.text()); });
  await page.addInitScript(() => document.addEventListener('securitypolicyviolation', (e) => { window.__violations = [...(window.__violations || []), `${e.violatedDirective} ${e.blockedURI}`]; }));
  const response = await page.goto(origin + path);
  assert.equal(response.status(), 200);
  await page.waitForSelector('.readout-value', { timeout: 20000 });
  return { context, page, record };
}

async function setProfile(page, p) {
  await page.check(`input[name="gender"][value="${p.gender}"]`);
  await page.selectOption('#in-smoking', p.smoking_history);
  await page.setChecked('#in-hypertension', p.hypertension === 1);
  await page.setChecked('#in-heart_disease', p.heart_disease === 1);
  for (const f of ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']) await page.fill(`#in-${f}`, String(p[f]));
}

const readouts = (page) => page.evaluate(() => Object.fromEntries([...document.querySelectorAll('.readout[data-key]')]
  .map((r) => [r.dataset.key, r.querySelector('.readout-value').textContent])));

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

test('the application works completely when served by the offline launcher', { skip: !playwright && 'playwright not installed', timeout: 600000 }, async () => {
  const launcher = startLauncher();
  const origin = (await launcher.url).replace(/\/$/, '');
  const browsers = await launchAll();
  try {
    // Every byte the launcher serves is the repository's own file.
    for (const name of ['index.html', 'el/index.html', 'js/models.js', 'data/model_rf.json', 'data/model_gam.json', 'vendor/d3.min.js']) {
      const body = Buffer.from(await (await fetch(`${origin}/${name}`)).arrayBuffer());
      assert.ok(body.equals(readFileSync(new URL(name, WEB))), `${name} served unchanged`);
    }
    for (const [name, browser] of browsers) {
      const full = name === 'chromium'; // all checks in Chromium; page load and estimates in the others
      for (const lang of ['en', 'el']) {
        for (const theme of full ? ['light', 'dark'] : ['light']) {
          const where = `${name} ${lang} ${theme}`;
          const { context, page, record } = await open(browser, origin, lang === 'en' ? '/' : '/el/', theme);
          assert.equal(await page.evaluate(() => document.documentElement.lang), lang, `${where}: language`);
          // Charts, the comparison section and the sensitivity section render from the launcher's files.
          await page.click('#analysis > summary'); // the PR curves and full metrics render when opened
          for (const sel of ['#explore-chart svg', '#corr-chart svg', '#cluster-chart svg', '#roc-chart svg', '#pr-chart svg',
            '#calibration-chart svg', '#importance-chart svg', '#sens-chart svg']) {
            await page.waitForSelector(sel, { state: 'attached', timeout: 20000 }); // some sit in closed <details>
          }
          assert.ok(await page.locator('#metrics-table tr').count() > 1, `${where}: metrics table`);
          assert.ok(await page.locator('#sens-table tr').count() > 1, `${where}: sensitivity table`);
          assert.equal(await page.locator('#load-error:visible').count(), 0, `${where}: no load error`);
          // The estimates equal the production evaluators for each synthetic profile.
          for (const p of PROFILES) {
            await setProfile(page, p);
            const want = Object.fromEntries(Object.keys(PREDICT).map((k) => [k, shown(PREDICT[k](MODEL[k], vectorize(MODEL[k].features, p)), lang)]));
            await page.waitForFunction((w) => Object.entries(w).every(([k, v]) => document.querySelector(`.readout[data-key="${k}"] .readout-value`)?.textContent === v), want, { timeout: 5000 })
              .catch(() => {});
            assert.deepEqual(await readouts(page), want, `${where}: estimates for ${JSON.stringify(p)}`);
          }
          if (full) {
            // The theme toggle and the language link work on the launcher's address.
            const before = await page.evaluate(() => getComputedStyle(document.body).backgroundColor);
            await page.click('.theme-toggle');
            assert.notEqual(await page.evaluate(() => getComputedStyle(document.body).backgroundColor), before, `${where}: theme toggle`);
            await page.click(`a[hreflang="${lang === 'en' ? 'el' : 'en'}"]`);
            await page.waitForFunction((l) => document.documentElement.lang === l, lang === 'en' ? 'el' : 'en');
            assert.equal(new URL(page.url()).pathname, lang === 'en' ? '/el/' : '/', `${where}: language link`);
            await page.waitForSelector('.readout-value', { timeout: 20000 });
          }
          assert.deepEqual(record.external, [], `${where}: no request leaves the computer`);
          assert.ok(record.local.some((u) => u.endsWith('/data/model_gam.json')), `${where}: model files loaded from the launcher`);
          assert.deepEqual(record.errors, [], `${where}: no errors`);
          assert.deepEqual(await page.evaluate(() => window.__violations || []), [], `${where}: no Content Security Policy violations`);
          await context.close();
        }
      }
    }
  } finally {
    for (const [, b] of browsers) await b.close();
    const { code, signal, out, err } = await launcher.stop();
    if (process.platform !== 'win32') {
      assert.equal(signal, null, `launcher stopped by itself, not killed: ${err}`);
      assert.equal(code, 0, err);
      assert.match(out, /\nLocal server stopped\.\r?\n$/);
      assert.doesNotMatch(err, /Traceback/);
    }
  }
});
