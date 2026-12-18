// I5D: the page's loading, failure and JavaScript-disabled states, the Sensitivity navigation entry, the page
// footer, the disclosure-summary typography and the approved bilingual wording.
// - Successful initialisation is unchanged: no notice, no failure class, no loading status once ready, the same
//   live regions as before, no console errors and no CSP violations.
// - The loading status is a polite status region at the start of the main content, written once with the
//   approved text and removed when initialisation ends; removing it moves nothing on the page.
// - A required data file, a vendored library, a rendering exception or an application module that cannot load
//   all end in the same notice: approved heading, description and reload button, an alert region near the start
//   of the main content and within the first screen at every established viewport, no technical detail, the
//   interactive containers hidden, no estimates shown, the technical detail kept in the console, and a working
//   theme toggle. The reload button reloads the page.
// - The optional coverage file failing is not fatal.
// - Without JavaScript, the approved notice is shown and the interactive containers and theme button are hidden.
// - The Sensitivity entry follows Model predictions, lands clear of the sticky header and stays reachable on
//   narrow screens without page overflow.
// - The credits and data licence sit in a page footer outside main, with their links; the findings section no
//   longer ends the page with its own rule.
// Runs in Chromium, Firefox and WebKit (those installed). The published files are never changed: failures are
// produced by answering requests in the browser.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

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

// Approved wording, verbatim (I5D).
const LANG = {
  en: {
    path: '',
    loading: 'Loading data and interactive visualisations…',
    heading: 'Interactive content unavailable',
    description: 'The data or interactive components could not be loaded. Please refresh the page to try again.',
    reload: 'Reload page',
    noscript: 'JavaScript is required to display the interactive charts and model estimates. The explanatory content remains available below.',
    nav: ['Data', 'Record groups', 'Models', 'Model predictions', 'Sensitivity', 'Ελληνικά'],
    cta: 'Explore model predictions',
    home: 'Portfolio',
    homeName: 'Back to Portfolio',
    dark: 'Dark', light: 'Light',
    footerLinks: ['https://tsakioan.com/', 'https://github.com/MrTsak/AI-Data-Analytics', 'https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset'],
  },
  el: {
    path: 'el/',
    loading: 'Φόρτωση δεδομένων και διαδραστικών οπτικοποιήσεων…',
    heading: 'Το διαδραστικό περιεχόμενο δεν είναι διαθέσιμο',
    description: 'Δεν ήταν δυνατή η φόρτωση των δεδομένων ή των διαδραστικών στοιχείων. Ανανέωσε τη σελίδα για να δοκιμάσεις ξανά.',
    reload: 'Ανανέωση σελίδας',
    noscript: 'Για την εμφάνιση των διαδραστικών διαγραμμάτων και των εκτιμήσεων των μοντέλων απαιτείται JavaScript. Το επεξηγηματικό περιεχόμενο παραμένει διαθέσιμο παρακάτω.',
    nav: ['Δεδομένα', 'Ομάδες δεδομένων', 'Μοντέλα', 'Προβλέψεις μοντέλων', 'Ευαισθησία μοντέλων', 'English'],
    cta: 'Εξερεύνησε τις προβλέψεις των μοντέλων',
    home: 'Χαρτοφυλάκιο',
    homeName: 'Επιστροφή στο Χαρτοφυλάκιο',
    dark: 'Σκούρο θέμα', light: 'Φωτεινό θέμα',
    footerLinks: ['https://tsakioan.com/el/', 'https://github.com/MrTsak/AI-Data-Analytics', 'https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset'],
  },
};
const VIEWPORTS = [[320, 568], [390, 844], [768, 1024], [1280, 800], [1440, 900]];
// The page's live regions once it is ready (I5C-2B, I5C-3B-2); the failure notice and loading status add none.
const LIVE = ['explore-chart', 'predict-summary', 'sens-inspect-live'];

// Each fatal failure, produced in the browser. `module` makes one of the application's own modules unavailable.
const FATAL = {
  'required data file (500)': { url: '**/data/summary.json', status: 500 },
  'model file (404)': { url: '**/data/model_rf.json', status: 404 },
  'malformed data file': { url: '**/data/curves.json', body: '{"truncated": ' },
  'vendored library: Observable Plot (404)': { url: '**/vendor/plot.umd.min.js', status: 404 },
  // Without d3, the vendored Plot library itself throws while it loads; that error is the library's own.
  'vendored library: d3 (404)': { url: '**/vendor/d3.min.js', status: 404, vendorThrows: /plot\.umd\.min\.js/ },
  'rendering exception': { url: '**/data/importance.json', body: '{}' },
  'application module (404)': { url: '**/js/charts.js', status: 404 },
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
const withBrowsers = (fn, only) => async () => {
  const server = await serve();
  const base = `http://localhost:${server.address().port}${PREFIX}`;
  const browsers = await launchAll();
  try {
    for (const [name, browser] of browsers) if (!only || only.includes(name)) await fn(browser, base, name);
  } finally {
    for (const [, b] of browsers) await b.close();
    server.close();
  }
};

const RECORD = () => {
  window.__csp = [];
  document.addEventListener('securitypolicyviolation', (e) => window.__csp.push(`${e.violatedDirective} ${e.blockedURI}`));
};

async function open(browser, base, { lang = 'en', theme = 'light', width = 1280, height = 900, fail, js = true, waitReady = true } = {}) {
  const ctx = await browser.newContext({ viewport: { width, height }, reducedMotion: 'reduce', javaScriptEnabled: js });
  if (js) {
    await ctx.addInitScript(RECORD);
    await ctx.addInitScript((t) => { try { localStorage.setItem('theme', t); } catch {} }, theme);
  }
  const page = await ctx.newPage();
  const problems = [];
  const consoleErrors = [];
  page.on('pageerror', (e) => problems.push(`page error: ${e.message} @ ${(e.stack || '').split('\n').find((l) => /https?:/.test(l)) ?? ''}`));
  page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
  if (fail) {
    await page.route(fail.url, (route) => (fail.body !== undefined
      ? route.fulfill({ status: 200, contentType: fail.url.endsWith('.js') ? 'text/javascript' : 'application/json', body: fail.body })
      : route.fulfill({ status: fail.status, body: '' })));
  }
  await page.goto(base + LANG[lang].path, { waitUntil: 'load' });
  if (js && waitReady) await page.waitForFunction(() => !document.getElementById('load-status'), null, { timeout: 20000 });
  return { ctx, page, problems, consoleErrors };
}

// The page's state, measured in the page.
const STATE = () => {
  const visible = (e) => Boolean(e) && e.getClientRects().length > 0 && getComputedStyle(e).visibility !== 'hidden';
  const box = document.getElementById('load-error');
  const r = box.getBoundingClientRect();
  return {
    failed: document.documentElement.classList.contains('app-failed'),
    notice: { hidden: box.hidden, visible: visible(box), role: box.getAttribute('role'), top: r.top, bottom: r.bottom, children: box.children.length,
      heading: box.querySelector('h2')?.textContent ?? null, description: box.querySelector('p')?.textContent ?? null,
      button: box.querySelector('button')?.textContent ?? null, buttonType: box.querySelector('button')?.type ?? null, text: box.textContent },
    noticeBeforeHero: Boolean(box.compareDocumentPosition(document.querySelector('.hero')) & Node.DOCUMENT_POSITION_FOLLOWING),
    noticeInMain: box.parentElement === document.querySelector('main'),
    status: Boolean(document.getElementById('load-status')),
    viewport: innerHeight,
    headerBottom: document.querySelector('.topbar').getBoundingClientRect().bottom,
    visibleInteractive: [...document.querySelectorAll('[data-requires-js]')].filter(visible).map((e) => e.id || e.className),
    readouts: [...document.querySelectorAll('.readout, .marker')].filter(visible).length,
    formFields: [...document.querySelectorAll('#predict-form input, #predict-form select')].filter(visible).length,
    visibleSvgs: [...document.querySelectorAll('main svg')].filter(visible).length,
    staticText: ['#method-h', '#method-checks', '#findings-h', '.hero h1', '#predict-h', '#sensitivity-h', '#sens-explain'].map((s) => visible(document.querySelector(s))),
    footer: visible(document.querySelector('body > footer')),
    live: [...document.querySelectorAll('[aria-live],[role="status"],[role="alert"],[role="log"]')].map((e) => e.id),
    overflow: document.documentElement.scrollWidth > innerWidth + 0.5,
    theme: document.documentElement.dataset.theme || null,
    toggle: document.querySelector('.theme-toggle').textContent,
    background: getComputedStyle(document.body).backgroundColor,
  };
};

test('successful initialisation: no notice, no failure class, the loading status removed, nothing else changed', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    for (const [width, height] of [[390, 844], [1280, 800]]) {
      const { ctx, page, problems, consoleErrors } = await open(browser, base, { lang, width, height });
      const where = `${name} ${lang} ${width}`;
      await page.waitForSelector('.readout');
      const s = await page.evaluate(STATE);
      assert.equal(s.failed, false, `${where}: failure class`);
      assert.equal(s.notice.hidden, true, `${where}: notice hidden`);
      assert.equal(s.notice.role, null, `${where}: no alert region on the successful path`);
      assert.equal(s.notice.children, 0, `${where}: notice empty`);
      assert.equal(s.status, false, `${where}: loading status removed`);
      assert.equal(s.readouts, 6, `${where}: three estimates and three markers`);
      assert.equal(s.formFields > 0, true, `${where}: predictor form`);
      assert.deepEqual(s.visibleInteractive.length > 0, true, `${where}: interactive containers shown`);
      assert.deepEqual(s.live.sort(), [...LIVE].sort(), `${where}: live regions`);
      assert.equal(s.overflow, false, `${where}: page overflow`);
      assert.deepEqual(problems, [], `${where}: page errors`);
      assert.deepEqual(consoleErrors, [], `${where}: console errors`);
      assert.deepEqual(await page.evaluate(() => window.__csp), [], `${where}: CSP violations`);
      // The theme toggle (now set up by shell.js) still relabels itself and redraws the charts once they exist.
      await page.evaluate(() => { window.__redraws = 0; document.addEventListener('dashboard:redraw', () => { window.__redraws += 1; }); });
      await page.click('.theme-toggle');
      const after = await page.evaluate(STATE);
      assert.equal(after.theme, 'dark', `${where}: theme switched`);
      assert.equal(after.toggle, LANG[lang].light, `${where}: toggle label`);
      assert.equal(await page.evaluate(() => window.__redraws), 1, `${where}: charts redrawn once`);
      assert.deepEqual(consoleErrors, [], `${where}: console errors after the theme change`);
      await ctx.close();
    }
  }
}));

test('the loading status: approved text, a polite status region at the start of main, written once, removed without moving the page', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    for (const [width, height] of [[320, 568], [1280, 800]]) {
      const ctx = await browser.newContext({ viewport: { width, height }, reducedMotion: 'reduce' });
      await ctx.addInitScript(() => {
        window.__writes = 0;
        new MutationObserver((list) => {
          for (const m of list) if (m.target.id === 'load-status' || m.target.parentElement?.id === 'load-status') window.__writes += 1;
        }).observe(document, { subtree: true, childList: true, characterData: true });
      });
      const page = await ctx.newPage();
      let release;
      const gate = new Promise((r) => { release = r; });
      await page.route('**/data/summary.json', async (route) => { await gate; await route.continue(); });
      const where = `${name} ${lang} ${width}`;
      await page.goto(base + LANG[lang].path, { waitUntil: 'domcontentloaded' });
      await page.waitForFunction(() => document.getElementById('load-status')?.textContent.length > 0);
      const during = await page.evaluate(() => {
        const s = document.getElementById('load-status');
        const r = s.getBoundingClientRect();
        const h1 = document.querySelector('.hero h1').getBoundingClientRect();
        return { text: s.textContent, role: s.getAttribute('role'), first: document.querySelector('main').firstElementChild === s,
          visible: r.height > 0, inView: r.bottom <= innerHeight, clearOfH1: r.bottom <= h1.top + 0.5, h1: h1.top + scrollY,
          animated: getComputedStyle(s).animationName !== 'none' };
      });
      assert.equal(during.text, LANG[lang].loading, `${where}: text`);
      assert.equal(during.role, 'status', `${where}: status region`);
      assert.ok(during.first && during.visible && during.inView, `${where}: shown at the start of main, in the first screen`);
      assert.ok(during.clearOfH1, `${where}: clear of the page heading`);
      assert.equal(during.animated, false, `${where}: no animation`);
      release();
      await page.waitForFunction(() => !document.getElementById('load-status'), null, { timeout: 20000 });
      await page.waitForSelector('.readout');
      const h1After = await page.evaluate(() => document.querySelector('.hero h1').getBoundingClientRect().top + scrollY);
      assert.ok(Math.abs(h1After - during.h1) < 0.5, `${where}: removing the status moved the page by ${h1After - during.h1}px`);
      // Written once, then removed: one announcement.
      assert.ok(await page.evaluate(() => window.__writes) <= 2, `${where}: status rewritten`);
      await ctx.close();
    }
  }
}));

test('fatal failures (data, vendored library, rendering, application module) show the approved notice and hide the interactive content', { skip, timeout: 900000 }, withBrowsers(async (browser, base, name) => {
  for (const [what, fail] of Object.entries(FATAL)) {
    for (const lang of ['en', 'el']) {
      const sizes = name === 'chromium' ? VIEWPORTS : [[320, 568], [1280, 800]];
      for (const [width, height] of sizes) {
        const { ctx, page, problems, consoleErrors } = await open(browser, base, { lang, width, height, fail });
        const where = `${name} ${lang} ${width}x${height} ${what}`;
        await page.waitForSelector('#load-error:not([hidden])', { timeout: 20000 });
        const s = await page.evaluate(STATE);
        const L = LANG[lang];
        assert.equal(s.failed, true, `${where}: failure class`);
        assert.equal(s.notice.role, 'alert', `${where}: alert region`);
        assert.equal(s.notice.heading, L.heading, `${where}: heading`);
        assert.equal(s.notice.description, L.description, `${where}: description`);
        assert.equal(s.notice.button, L.reload, `${where}: reload button`);
        assert.equal(s.notice.buttonType, 'button', `${where}: native button`);
        assert.ok(s.noticeInMain && s.noticeBeforeHero, `${where}: at the start of the main content`);
        assert.ok(s.notice.top >= s.headerBottom - 0.5 && s.notice.bottom <= s.viewport, `${where}: within the first screen (${s.notice.top}–${s.notice.bottom} of ${s.viewport})`);
        assert.doesNotMatch(s.notice.text, /json|HTTP|data\/|js\/|Error|undefined|module|d3|Plot/i, `${where}: no technical detail in the notice`);
        assert.equal(s.status, false, `${where}: loading status removed`);
        assert.deepEqual(s.visibleInteractive, [], `${where}: interactive containers hidden`);
        assert.equal(s.readouts, 0, `${where}: no estimates or markers`);
        assert.equal(s.formFields, 0, `${where}: no predictor inputs`);
        assert.equal(s.visibleSvgs, 0, `${where}: no charts`);
        assert.deepEqual(s.staticText, [true, true, false, true, true, true, true], `${where}: static content kept (the findings section is generated and hidden)`);
        assert.equal(s.footer, true, `${where}: footer kept`);
        assert.equal(s.overflow, false, `${where}: page overflow`);
        // The technical detail stays available to developers, in the console.
        assert.ok(consoleErrors.length > 0, `${where}: console diagnostics`);
        assert.deepEqual(problems.filter((p) => !(fail.vendorThrows && fail.vendorThrows.test(p))), [], `${where}: uncaught errors`);
        assert.deepEqual(await page.evaluate(() => window.__csp), [], `${where}: CSP violations`);
        await ctx.close();
      }
    }
  }
}));

test('the theme toggle works in the failure state, and the reload button reloads the page', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    for (const what of ['required data file (500)', 'vendored library: Observable Plot (404)', 'application module (404)']) {
      const { ctx, page } = await open(browser, base, { lang, width: 390, height: 844, fail: FATAL[what] });
      const where = `${name} ${lang} ${what}`;
      await page.waitForSelector('#load-error:not([hidden])', { timeout: 20000 });
      const before = await page.evaluate(STATE);
      await page.click('.theme-toggle');
      const dark = await page.evaluate(STATE);
      assert.equal(dark.theme, 'dark', `${where}: theme set`);
      assert.notEqual(dark.background, before.background, `${where}: colours changed`);
      assert.equal(dark.toggle, LANG[lang].light, `${where}: toggle relabelled`);
      assert.equal(await page.evaluate(() => localStorage.getItem('theme')), 'dark', `${where}: theme remembered`);
      await page.click('.theme-toggle');
      assert.equal((await page.evaluate(STATE)).theme, 'light', `${where}: switched back`);
      // Reload: the document is requested again and the page comes back in the same (failed) state.
      await page.evaluate(() => { window.__beforeReload = true; });
      await Promise.all([page.waitForEvent('load'), page.click('#load-error .app-reload')]);
      assert.equal(await page.evaluate(() => window.__beforeReload), undefined, `${where}: page reloaded`);
      await page.waitForSelector('#load-error:not([hidden])', { timeout: 20000 });
      assert.equal(await page.textContent('#load-error h2'), LANG[lang].heading, `${where}: notice after reload`);
      await ctx.close();
    }
  }
}));

test('the reload button is keyboard operable and recovers the page once the data loads', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    const ctx = await browser.newContext({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' });
    const page = await ctx.newPage();
    let failing = true;
    await page.route('**/data/summary.json', (route) => (failing ? route.fulfill({ status: 503, body: '' }) : route.continue()));
    await page.goto(base + LANG[lang].path, { waitUntil: 'load' });
    const where = `${name} ${lang}`;
    await page.waitForSelector('#load-error:not([hidden])', { timeout: 20000 });
    failing = false;
    await page.focus('#load-error .app-reload');
    await Promise.all([page.waitForEvent('load'), page.keyboard.press('Enter')]);
    await page.waitForSelector('.readout', { timeout: 20000 });
    const s = await page.evaluate(STATE);
    assert.equal(s.failed, false, `${where}: recovered`);
    assert.equal(s.notice.hidden, true, `${where}: notice hidden after recovery`);
    assert.equal(s.readouts, 6, `${where}: estimates shown after recovery`);
    await ctx.close();
  }
}));

test('a coverage file that fails to load is not fatal', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    for (const fail of [{ url: '**/data/coverage.json', status: 404 }, { url: '**/data/coverage.json', body: 'not json' }]) {
      const { ctx, page, problems } = await open(browser, base, { lang, width: 390, height: 844, fail });
      const where = `${name} ${lang} coverage ${fail.status ?? 'malformed'}`;
      await page.waitForSelector('.readout');
      const s = await page.evaluate(STATE);
      assert.equal(s.failed, false, `${where}: failure class`);
      assert.equal(s.notice.hidden, true, `${where}: notice hidden`);
      assert.equal(s.status, false, `${where}: loading status removed`);
      assert.equal(s.readouts, 6, `${where}: estimates shown`);
      assert.deepEqual(problems, [], `${where}: page errors`);
      await ctx.close();
    }
  }
}));

test('without JavaScript: the approved notice, no interactive containers, no inert theme button, static content and footer kept', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    for (const [width, height] of [[320, 568], [390, 844], [1280, 800]]) {
      const { ctx, page } = await open(browser, base, { lang, width, height, js: false });
      const where = `${name} ${lang} ${width}`;
      const s = await page.evaluate(() => {
        const visible = (e) => Boolean(e) && e.getClientRects().length > 0;
        const n = [...document.querySelectorAll('.noscript-note')].find(visible);
        const r = n?.getBoundingClientRect();
        return {
          text: n?.textContent ?? null, top: r?.top, bottom: r?.bottom, viewport: innerHeight, inMain: Boolean(n?.closest('main')),
          beforeHero: n ? Boolean(n.compareDocumentPosition(document.querySelector('.hero')) & Node.DOCUMENT_POSITION_FOLLOWING) : false,
          headerBottom: document.querySelector('.topbar').getBoundingClientRect().bottom,
          interactive: [...document.querySelectorAll('[data-requires-js]')].filter(visible).length,
          toggle: visible(document.querySelector('.theme-toggle')),
          status: visible(document.getElementById('load-status')), notice: visible(document.getElementById('load-error')),
          figures: [...document.querySelectorAll('main figure')].filter(visible).length,
          staticText: ['.hero h1', '.hero .lede', '#method-checks', '#sens-explain', '.analysis'].map((sel) => visible(document.querySelector(sel))),
          footer: visible(document.querySelector('body > footer')),
          overflow: document.documentElement.scrollWidth > innerWidth + 0.5,
        };
      });
      assert.equal(s.text, LANG[lang].noscript, `${where}: notice text`);
      assert.ok(s.inMain && s.beforeHero, `${where}: at the start of the main content`);
      assert.ok(s.top >= s.headerBottom - 0.5 && s.bottom <= s.viewport, `${where}: within the first screen`);
      assert.equal(s.interactive, 0, `${where}: interactive containers hidden`);
      assert.equal(s.figures, 0, `${where}: no empty figures`);
      assert.equal(s.toggle, false, `${where}: theme button hidden`);
      assert.equal(s.status, false, `${where}: no loading status`);
      assert.equal(s.notice, false, `${where}: no failure notice`);
      assert.deepEqual(s.staticText, [true, true, true, true, true], `${where}: static content readable`);
      assert.equal(s.footer, true, `${where}: footer`);
      assert.equal(s.overflow, false, `${where}: page overflow`);
      await ctx.close();
    }
  }
}));

test('navigation: the Sensitivity entry follows Model predictions, lands clear of the header and stays reachable on narrow screens', { skip, timeout: 400000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    for (const [width, height] of VIEWPORTS) {
      const { ctx, page } = await open(browser, base, { lang, width, height });
      const where = `${name} ${lang} ${width}`;
      await page.waitForSelector('.readout');
      const links = await page.$$eval('.topbar nav a', (as) => as.map((a) => [a.textContent.trim(), a.getAttribute('href')]));
      assert.deepEqual(links.map(([t]) => t), LANG[lang].nav, `${where}: labels and order`);
      assert.deepEqual(links.slice(3, 5).map(([, h]) => h), ['#predict', '#sensitivity'], `${where}: targets`);
      assert.equal(await page.textContent('.hero .button'), LANG[lang].cta, `${where}: hero call to action`);
      assert.equal(await page.getAttribute('.hero .button', 'href'), '#predict', `${where}: call to action target`);
      assert.equal((await page.textContent('.home-link')).replace(/\s+/g, ' ').trim(), `← ${LANG[lang].homeName}`, `${where}: portfolio link`);
      assert.equal(await page.evaluate(() => document.querySelector('.home-link').lastChild.textContent), LANG[lang].home, `${where}: portfolio label`);
      // Keyboard: tabbing to the entry keeps it inside the (possibly scrolling) section bar, without page overflow.
      await page.focus('.topbar nav a[href="#predict"]');
      await page.keyboard.press('Tab');
      const focus = await page.evaluate(() => {
        const a = document.activeElement; const nav = a.closest('nav');
        const r = a.getBoundingClientRect(); const n = nav.getBoundingClientRect();
        return { href: a.getAttribute('href'), inside: r.left >= n.left - 0.5 && r.right <= n.right + 0.5,
          overflow: document.documentElement.scrollWidth > innerWidth + 0.5, navScrolls: nav.scrollWidth > nav.clientWidth };
      });
      assert.equal(focus.href, '#sensitivity', `${where}: tab order`);
      assert.ok(focus.inside, `${where}: focused entry visible in the section bar`);
      assert.equal(focus.overflow, false, `${where}: page overflow`);
      if (width <= 390) assert.equal(focus.navScrolls, true, `${where}: the section bar scrolls sideways`);
      await page.keyboard.press('Enter');
      await page.waitForFunction(() => location.hash === '#sensitivity');
      await page.waitForFunction(() => { const y = scrollY; return new Promise((r) => setTimeout(() => r(scrollY === y), 150)); });
      const landing = await page.evaluate(() => ({
        heading: document.getElementById('sensitivity-h').getBoundingClientRect().top,
        header: document.querySelector('.topbar').getBoundingClientRect().bottom,
      }));
      assert.ok(landing.heading >= landing.header - 0.5, `${where}: section heading under the sticky header (${landing.heading} < ${landing.header})`);
      assert.ok(landing.heading < height / 2, `${where}: section heading near the top`);
      await ctx.close();
    }
  }
}));

test('the page footer holds the credits and data licence, with their links, outside main', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    for (const [width, height] of [[320, 568], [1280, 800]]) {
      const { ctx, page } = await open(browser, base, { lang, width, height });
      const where = `${name} ${lang} ${width}`;
      await page.waitForSelector('.readout');
      const f = await page.evaluate(() => {
        const footer = document.querySelector('body > footer');
        const visible = (e) => e.getClientRects().length > 0;
        const last = [...document.querySelectorAll('main > section')].filter(visible).pop();
        return {
          count: document.querySelectorAll('footer').length, afterMain: footer?.previousElementSibling === document.querySelector('main'),
          paragraphs: [...footer.querySelectorAll('p.about')].length, inMain: document.querySelectorAll('main .about').length,
          links: [...footer.querySelectorAll('a')].map((a) => a.href),
          lastSectionRule: parseFloat(getComputedStyle(last).borderBottomWidth),
          inside: footer.getBoundingClientRect().right <= innerWidth + 0.5,
          pageEnd: document.documentElement.scrollHeight - (footer.getBoundingClientRect().bottom + scrollY),
        };
      });
      assert.equal(f.count, 1, `${where}: one footer`);
      assert.ok(f.afterMain, `${where}: directly after main`);
      assert.equal(f.paragraphs, 2, `${where}: credits and licence`);
      assert.equal(f.inMain, 0, `${where}: nothing left in main`);
      assert.deepEqual(f.links, LANG[lang].footerLinks, `${where}: links`);
      assert.equal(f.lastSectionRule, 0, `${where}: no trailing rule on the last section`);
      assert.ok(f.inside, `${where}: inside the page width`);
      assert.ok(f.pageEnd < 1, `${where}: the footer ends the page`);
      // The footer is the page's contentinfo landmark.
      const snapshot = await page.locator('body > footer').ariaSnapshot();
      assert.match(snapshot, /^- contentinfo/, `${where}: contentinfo landmark`);
      await ctx.close();
    }
  }
}));

test('every disclosure summary uses Manrope 600 at 16px', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  for (const lang of ['en', 'el']) {
    for (const width of [390, 1280]) {
      const { ctx, page } = await open(browser, base, { lang, width });
      const where = `${name} ${lang} ${width}`;
      await page.waitForSelector('.readout');
      const fonts = await page.$$eval('summary', (ss) => ss.filter((s) => s.getClientRects().length > 0 && !s.closest('details:not([open]) details')).map((s) => {
        const c = getComputedStyle(s);
        return `${s.parentElement.className.split(' ')[0]}: ${c.fontFamily.split(',')[0].replace(/"/g, '')} ${c.fontWeight} ${c.fontSize}`;
      }));
      assert.ok(fonts.length >= 5, `${where}: summaries found (${fonts.length})`);
      for (const f of fonts) assert.match(f, /: Manrope 600 16px$/, `${where}: ${f}`);
      await ctx.close();
    }
  }
}));

test('approved Greek metric and partition terms in the rendered page', { skip, timeout: 300000 }, withBrowsers(async (browser, base, name) => {
  const { ctx, page } = await open(browser, base, { lang: 'el', width: 1280 });
  await page.waitForSelector('.readout');
  await page.click('#analysis > summary');
  await page.waitForSelector('#pr-chart svg');
  const text = await page.evaluate(() => document.body.innerText);
  for (const term of ['Ορθότητα θετικών προβλέψεων (precision)', 'Ποσοστό σωστών προβλέψεων (accuracy)', 'Μέση ορθότητα θετικών προβλέψεων (AP)',
    'Καμπύλες ορθότητας θετικών προβλέψεων–ανάκλησης', 'σύνολο ελέγχου (20%)',
    'ROC-AUC, μέση ορθότητα θετικών προβλέψεων (AP), ανάκληση, ορθότητα θετικών προβλέψεων (precision), F1, ποσοστό σωστών προβλέψεων (accuracy), δείκτη Brier, λογαριθμική απώλεια και αναμενόμενο σφάλμα βαθμονόμησης']) {
    assert.ok(text.includes(term), `${name}: "${term}" shown`);
  }
  // «ακρίβεια» remains only where it means the accuracy of probability estimates.
  const uses = text.match(/[^.]*ακρίβει[^.]*/gi) ?? [];
  assert.deepEqual(uses.map((u) => /ακρίβεια των εκτιμώμενων πιθανοτήτων/.test(u)), uses.map(() => true), `${name}: other uses of «ακρίβεια»: ${uses}`);
  assert.doesNotMatch(text, /σύνολο δοκιμής|Δοκιμή μοντέλων|Δοκίμασε τα μοντέλα|σύνολο δεδομένων ελέγχου/, `${name}: retired terms`);
  await ctx.close();
}, ['chromium']));
