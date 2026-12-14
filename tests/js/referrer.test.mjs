// Referrer behaviour of the application in real browsers (Chromium, Firefox and WebKit; Firefox and WebKit
// are required in CI). Both pages set <meta name="referrer" content="no-referrer">, and the offline launcher
// (desktop.py) also sends `Referrer-Policy: no-referrer` with every response.
//
// The pages are served two ways:
//  - by the real offline launcher, started as a separate process (header + meta);
//  - by a static server that sends no Referrer-Policy header, like the GitHub Pages host (meta only).
//
// The Referer header of every request is read as the browser sends it. Requests to other sites are
// answered by a local stub and never leave the machine. No input values appear in any URL.
//
// Checked:
//  - requests the document makes (stylesheet, scripts, data fetches) and same-origin document navigation
//    (the language switch) carry no referrer;
//  - requests a stylesheet makes (fonts) and modules imported by other modules: none from the launcher.
//    On a host that sends no header, Chromium and Firefox apply the default policy to these, because they
//    follow the sub-resource's own response header rather than the page's meta tag. They may then carry
//    the URL of the stylesheet or importing module, on the same origin, but never the page address;
//  - following any external link (portfolio, GitHub, dataset, NIDDK sources opened in a new tab) sends no
//    referrer, and the new tab has no opener.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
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

const LAUNCHER = fileURLToPath(new URL('../../desktop.py', import.meta.url));
const WEB = fileURLToPath(new URL('../../web/', import.meta.url));
const PYTHON = process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3');

/** Start desktop.py from a temporary working directory; resolves with the address it prints. */
function startLauncher() {
  const cwd = mkdtempSync(join(tmpdir(), 'referrer launcher '));
  const proc = spawn(PYTHON, ['-I', '-S', LAUNCHER, '--no-browser'], { cwd, stdio: ['ignore', 'pipe', 'pipe'] });
  let out = '';
  let err = '';
  proc.stderr.on('data', (d) => { err += d; });
  const exited = new Promise((resolve) => proc.on('exit', (code) => resolve(code)));
  const url = new Promise((resolve, reject) => {
    proc.stdout.on('data', (d) => {
      out += d;
      const m = /running locally at (http:\/\/127\.0\.0\.1:\d+\/)/.exec(out);
      if (m) resolve(m[1]);
    });
    exited.then((code) => reject(new Error(`launcher exited (${code}): ${err}`)));
    setTimeout(() => reject(new Error('launcher did not print its address')), 30000);
  });
  const stop = async () => { proc.kill('SIGINT'); await exited; rmSync(cwd, { recursive: true, force: true }); };
  return { url, stop };
}

/** A static host that, like GitHub Pages, sends no Referrer-Policy header. */
const PREFIX = '/projects/diabetes/';
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.svg': 'image/svg+xml', '.woff2': 'font/woff2' };
function startHost() {
  const server = createServer(async (req, res) => {
    const path = new URL(req.url, 'http://x').pathname;
    if (!path.startsWith(PREFIX)) { res.writeHead(404).end(); return; }
    let rel = normalize(path.slice(PREFIX.length)).replace(/^(\.\.[/\\])+/, '');
    if (rel === '' || rel === '.') rel = 'index.html';
    else if (rel.endsWith('/')) rel = join(rel, 'index.html');
    try {
      res.writeHead(200, { 'content-type': TYPES[extname(rel)] || 'application/octet-stream' }).end(await readFile(join(WEB, rel)));
    } catch {
      res.writeHead(404).end();
    }
  });
  const ready = new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server)));
  return {
    url: ready.then((s) => `http://127.0.0.1:${s.address().port}${PREFIX}`),
    stop: () => ready.then((s) => new Promise((r) => s.close(r))),
  };
}

/** Opens a page and records the Referer of every request to the application's origin. */
async function open(browser, base, path) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
  const origin = new URL(base).origin;
  const seen = [];
  const external = [];
  await context.route('**/*', async (route) => {
    const req = route.request();
    const url = req.url();
    if (url.startsWith(origin + '/')) {
      seen.push({ url, type: req.resourceType(), referer: (await req.allHeaders()).referer ?? null });
      return route.continue();
    }
    if (url.startsWith('data:') || url.startsWith('blob:')) return route.continue();
    // Anything else is another site: answer locally so nothing leaves the machine.
    external.push({ url, referer: (await req.allHeaders()).referer ?? null, navigation: req.isNavigationRequest() });
    return route.fulfill({ status: 200, contentType: 'text/html', body: '<!doctype html><title>stub</title>stub' });
  });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(base + path);
  await page.waitForSelector('#importance-chart svg', { timeout: 30000 });
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(300);
  return { context, page, seen, external, errors, origin };
}

const PAGE_PATHS = { en: '', el: 'el/' };
const fromStyleOrModule = (r) => /\.(css|js)$/.test(new URL(r.referer).pathname);

async function checkPage(browser, name, base, mode, lang) {
  const where = `${name} ${mode} ${lang}`;
  const pageUrl = base + PAGE_PATHS[lang];
  const { context, page, seen, external, errors, origin } = await open(browser, base, PAGE_PATHS[lang]);
  try {
    assert.deepEqual(errors, [], `${where}: page errors`);
    assert.equal(await page.evaluate(() => document.querySelector('meta[name="referrer"]').content), 'no-referrer', `${where}: meta policy`);
    const types = new Set(seen.map((r) => r.type));
    for (const t of ['document', 'stylesheet', 'script', 'fetch', 'font']) assert.ok(types.has(t), `${where}: saw a ${t} request`);
    for (const r of seen) {
      if (r.referer === null) continue;
      // Never the page address, never another origin.
      assert.notEqual(r.referer.split('#')[0], pageUrl, `${where}: ${r.type} ${r.url} carried the page address`);
      assert.ok(r.referer.startsWith(origin + '/'), `${where}: ${r.type} ${r.url} carried ${r.referer}`);
      // From the launcher (header + meta) nothing carries a referrer at all.
      assert.notEqual(mode, 'launcher', `${where}: ${r.type} ${r.url} carried ${r.referer}`);
      // On a host without the header, only requests made by a stylesheet or by an importing module may
      // carry one: the URL of that same-origin stylesheet or module.
      assert.ok(['font', 'script', 'image'].includes(r.type) && fromStyleOrModule(r), `${where}: ${r.type} ${r.url} carried ${r.referer}`);
    }
    // Requests the document makes itself carry none, in every mode.
    for (const r of seen.filter((s) => ['document', 'stylesheet', 'fetch', 'xhr'].includes(s.type))) {
      assert.equal(r.referer, null, `${where}: ${r.type} ${r.url}`);
    }

    // Same-origin document navigation: the language switch.
    const before = seen.length;
    await Promise.all([page.waitForURL((u) => u.href !== pageUrl), page.click('.topbar nav a[hreflang]')]);
    const nav = seen.slice(before).find((r) => r.type === 'document');
    assert.ok(nav, `${where}: language switch requested a document`);
    assert.equal(nav.referer, null, `${where}: language switch`);
    assert.equal(await page.evaluate(() => document.referrer), '', `${where}: document.referrer after the language switch`);

    // External links: each one, followed, sends no referrer; new tabs have no opener.
    await page.goto(pageUrl);
    await page.waitForSelector('a[href*="niddk.nih.gov"]', { timeout: 30000 });
    const hrefs = await page.$$eval('a[href^="https://"]', (as) => [...new Set(as.map((a) => a.href))]);
    assert.ok(hrefs.length >= 4, `${where}: external links found`);
    for (const href of hrefs) {
      await page.goto(pageUrl);
      const link = page.locator(`a[href="${href}"]`).first();
      await link.waitFor({ state: 'attached', timeout: 30000 });
      await link.scrollIntoViewIfNeeded();
      const count = external.length;
      const popup = (await link.getAttribute('target')) === '_blank' ? context.waitForEvent('page') : null;
      // The destination is awaited explicitly below; Playwright's own wait for
      // scheduled navigations can stall in Firefox when the link opens a new tab.
      await link.click({ noWaitAfter: true });
      const opened = popup ? await popup : null;
      await (opened ?? page).waitForURL((u) => u.href.startsWith(new URL(href).origin), { timeout: 15000 });
      const req = external.slice(count).find((r) => r.navigation && r.url.startsWith(new URL(href).origin));
      assert.ok(req, `${where}: navigation to ${href} seen`);
      assert.equal(req.referer, null, `${where}: ${href} received a referrer`);
      if (opened) {
        assert.equal(await opened.evaluate(() => window.opener), null, `${where}: ${href} opener`);
        await opened.close();
      }
    }
  } finally {
    await context.close();
  }
}

for (const name of ['chromium', 'firefox', 'webkit']) {
  test(`${name}: no referrer from the offline launcher or a host without the header`, { skip: !playwright, timeout: 600000 }, async (t) => {
    let browser;
    try {
      browser = await playwright[name].launch();
    } catch (e) {
      if (name === 'chromium' || process.env.REQUIRE_ALL_BROWSERS) throw e;
      t.skip(`${name} not installed here (CI runs it)`);
      return;
    }
    const launcher = startLauncher();
    const host = startHost();
    try {
      for (const [mode, server] of [['launcher', launcher], ['host', host]]) {
        const base = await server.url;
        for (const lang of ['en', 'el']) await checkPage(browser, name, base, mode, lang);
      }
    } finally {
      await browser.close();
      await launcher.stop();
      await host.stop();
    }
  });
}
