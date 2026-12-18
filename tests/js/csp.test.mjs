// Content Security Policy and Trusted Types checks for the web pages (web/index.html, web/el/index.html).
//
// Static checks: each page's CSP <meta> comes before anything that runs or loads, lists exactly the
// hashes of the page's inline scripts (no missing, unused or outdated hashes), allows no
// 'unsafe-inline', 'unsafe-eval' or other origins, and the pages and scripts contain no inline event
// handlers, style attributes or HTML-string DOM writes.
//
// Browser checks (Chromium, plus Firefox and WebKit when installed): every section, both themes and
// the predictor work with zero CSP violations; the runtime <style> written by Observable Plot matches
// the style-src hash exactly; and injected inline scripts, event handlers, style attributes, external
// resources and HTML-string writes are blocked.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFileSync, readdirSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

const web = fileURLToPath(new URL('../../web/', import.meta.url));
const PAGES = ['index.html', 'el/index.html'];
const html = Object.fromEntries(PAGES.map((p) => [p, readFileSync(join(web, p), 'utf8')]));
const sha256 = (text) => `'sha256-${createHash('sha256').update(text, 'utf8').digest('base64')}'`;

const DATA_SCRIPT_TYPES = new Set(['application/ld+json', 'application/json']);
function inlineScripts(page) {
  return [...page.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/g)]
    .filter(([, attrs]) => !/\ssrc=/.test(attrs))
    .map(([, attrs, body]) => ({ type: (attrs.match(/\stype="([^"]*)"/) || [])[1], body }));
}
const executable = (s) => !DATA_SCRIPT_TYPES.has(s.type);

function policyOf(page) {
  const metas = [...page.matchAll(/<meta http-equiv="Content-Security-Policy" content="([^"]*)">/g)];
  assert.equal(metas.length, 1, 'exactly one CSP meta tag');
  return Object.fromEntries(metas[0][1].split(';').map((d) => d.trim().split(/\s+/)).map(([name, ...v]) => [name, v]));
}
const hashesIn = (sources) => sources.filter((s) => s.startsWith("'sha256-")).sort();

// The one <style> element Observable Plot 0.6.16 adds at runtime (class plot-d6a7b5). If Plot is
// upgraded, the browser test below fails and prints the new hash.
export const PLOT_STYLE_HASHES = ["'sha256-jSYQUrW7J0b3jPqhZP9C2Xh1PyJKHKXd4s0fpGGKrww='"];

const EXPECTED_DIRECTIVES = {
  'default-src': ["'none'"],
  'img-src': ["'self'"],
  'font-src': ["'self'"],
  'connect-src': ["'self'"],
  'base-uri': ["'none'"],
  'form-action': ["'none'"],
  'object-src': ["'none'"],
  'require-trusted-types-for': ["'script'"],
  'trusted-types': ["'none'"],
};

for (const name of PAGES) {
  const page = html[name];

  test(`${name}: CSP and referrer meta tags come before anything that runs or loads`, () => {
    const head = page.slice(0, page.indexOf('</head>'));
    const csp = head.indexOf('<meta http-equiv="Content-Security-Policy"');
    const referrer = head.indexOf('<meta name="referrer" content="no-referrer">');
    assert.ok(csp > 0, 'CSP meta in <head>');
    assert.ok(referrer > 0, 'referrer meta in <head>');
    assert.ok(head.indexOf('<meta charset="utf-8">') < csp, 'charset declared first');
    for (const tag of ['<script', '<style', '<link', '<img', '<svg', '<base', '<iframe', '<object']) {
      const at = page.indexOf(tag);
      if (at !== -1) assert.ok(csp < at, `CSP before the first ${tag}`);
    }
  });

  test(`${name}: policy is strict and its script hashes match the inline scripts exactly`, () => {
    const policy = policyOf(page);
    for (const [directive, value] of Object.entries(EXPECTED_DIRECTIVES)) assert.deepEqual(policy[directive], value, directive);
    assert.deepEqual(Object.keys(policy).sort(), [...Object.keys(EXPECTED_DIRECTIVES), 'script-src', 'style-src'].sort(),
      'no unexpected directives');
    const scriptHashes = inlineScripts(page).filter(executable).map((s) => sha256(s.body)).sort();
    assert.deepEqual(policy['script-src'], ["'self'", ...hashesIn(policy['script-src'])], "script-src is 'self' plus hashes");
    assert.deepEqual(hashesIn(policy['script-src']), scriptHashes,
      `script-src hashes must equal the inline scripts' hashes; expected ${scriptHashes.join(' ')}`);
    assert.deepEqual(policy['style-src'], ["'self'", ...PLOT_STYLE_HASHES], "style-src is 'self' plus the Plot runtime style hash");
    const all = Object.values(policy).flat().join(' ');
    assert.doesNotMatch(all, /'unsafe-|'strict-dynamic'|\*|https?:|data:|blob:/, 'no unsafe keywords, wildcards or other origins');
  });

  test(`${name}: no inline event handlers, style attributes, <style> blocks or javascript: URLs`, () => {
    assert.doesNotMatch(page, /<[^>]*\son[a-z]+\s*=/i, 'inline event handler');
    assert.doesNotMatch(page, /<[^>]*\sstyle\s*=/i, 'style attribute');
    assert.doesNotMatch(page, /<style\b/i, '<style> block');
    assert.doesNotMatch(page, /javascript:/i, 'javascript: URL');
    for (const s of inlineScripts(page)) assert.ok(s.type === undefined || DATA_SCRIPT_TYPES.has(s.type), `inline script type ${s.type}`);
  });
}

test('both pages use the same policy', () => {
  assert.deepEqual(policyOf(html['index.html']), policyOf(html['el/index.html']));
});

test('application scripts do not write HTML strings or style attributes', () => {
  const dir = join(web, 'js');
  for (const file of readdirSync(dir).filter((f) => f.endsWith('.js'))) {
    const src = readFileSync(join(dir, file), 'utf8');
    for (const [re, what] of [
      [/\.(innerHTML|outerHTML)\s*=/, 'innerHTML/outerHTML assignment'],
      [/insertAdjacentHTML|document\.write|createContextualFragment/, 'HTML-string insertion'],
      [/\beval\s*\(|new Function\s*\(|setTimeout\s*\(\s*['"`]/, 'string evaluation'],
      [/setAttribute\(\s*['"]style['"]/, "setAttribute('style')"],
      [/\.html\s*\(/, 'd3 selection.html()'],
    ]) assert.doesNotMatch(src, re, `${file}: ${what}`);
  }
});

// ---------- browser checks ----------
const require = createRequire(import.meta.url);
let playwright;
try {
  playwright = require(process.env.PLAYWRIGHT_PATH || 'playwright');
} catch {
  try { playwright = require('/opt/node-tools/node_modules/playwright'); } catch { playwright = null; }
}
if (!playwright && process.env.REQUIRE_BROWSER) throw new Error('REQUIRE_BROWSER is set but Playwright is not installed');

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

// Records every CSP violation in the page, from the first script on.
const RECORD = () => {
  window.__csp = [];
  document.addEventListener('securitypolicyviolation', (e) => {
    window.__csp.push({ directive: e.effectiveDirective || e.violatedDirective, blocked: e.blockedURI, sample: e.sample });
  });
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

async function exercise(page) {
  await page.waitForSelector('.readout-value', { timeout: 15000 });
  for (const svg of await page.$$('svg[class^="plot-"]')) {
    await svg.scrollIntoViewIfNeeded();
    const box = await svg.boundingBox();
    if (box) for (const fx of [0.3, 0.5, 0.7]) await page.mouse.move(box.x + box.width * fx, box.y + box.height / 2);
  }
  await page.fill('#in-HbA1c_level', '9');
  await page.fill('#in-blood_glucose_level', '250');
  await page.selectOption('#in-smoking', 'never');
  await page.focus('#in-age-range');
  await page.keyboard.press('ArrowRight');
  await page.press('#in-bmi', 'Enter'); // submitting the form must not navigate (form-action 'none')
  await page.click('.theme-toggle');
  await page.waitForTimeout(300);
}

test('pages work in every browser with zero CSP violations and only the hashed Plot style',
  { skip: !playwright && 'playwright not installed', timeout: 240000 }, async () => {
    const server = await serve();
    const base = `http://localhost:${server.address().port}${PREFIX}`;
    const browsers = await launchAll();
    try {
      for (const [name, browser] of browsers) {
        for (const path of ['', 'el/']) {
          for (const theme of ['light', 'dark']) {
            const ctx = await browser.newContext({ viewport: { width: 1280, height: 900 } });
            await ctx.addInitScript(RECORD);
            await ctx.addInitScript((t) => { try { localStorage.setItem('theme', t); } catch {} }, theme);
            const page = await ctx.newPage();
            const errors = [];
            page.on('pageerror', (e) => errors.push(e.message));
            await page.goto(base + path, { waitUntil: 'networkidle' });
            await exercise(page);
            const where = `${name} /${path} ${theme}`;
            assert.equal(page.url(), base + path, `${where}: form submit did not navigate`);
            assert.deepEqual(await page.evaluate(() => window.__csp), [], `${where}: CSP violations`);
            assert.deepEqual(errors, [], `${where}: page errors`);
            const styles = await page.$$eval('style', (els) => els.map((e) => e.textContent));
            assert.deepEqual([...new Set(styles.map(sha256))], PLOT_STYLE_HASHES,
              `${where}: runtime <style> hashes must equal PLOT_STYLE_HASHES`);
            // The legend colours and the prediction scale are styled through element.style.
            assert.ok(await page.$$eval('.legend .swatch', (els) => els.length > 0 &&
              els.every((e) => getComputedStyle(e).backgroundColor !== 'rgba(0, 0, 0, 0)')), `${where}: legend swatches coloured`);
            assert.ok(await page.$$eval('.legend svg.key', (els) => els.length > 0), `${where}: legend line and dot keys drawn`);
            assert.equal(await page.locator('#metrics-table tr').count(), 6, `${where}: metrics table rows`);
            assert.equal(await page.locator('#metrics-table thead th[scope="col"]').count(), 4, `${where}: metrics header (metric + three models)`);
            // No model is marked as the winner (Phase D: no universal superiority).
            assert.equal(await page.locator('#metrics-table .best, #full-metrics .best').count(), 0, `${where}: no best-value highlighting`);
            // The scale's quarter lines, reference line and tick labels are placed through element.style.
            assert.ok(await page.$$eval('.scale [style*="left"]:not(.marker)', (els) => els.length === 9 &&
              els.every((e) => e.getClientRects().length > 0)), `${where}: prediction scale lines and ticks placed`);
            await ctx.close();
          }
        }
      }
    } finally {
      for (const [, b] of browsers) await b.close();
      server.close();
    }
  });

test('injected inline code, styles and external resources are blocked',
  { skip: !playwright && 'playwright not installed', timeout: 120000 }, async () => {
    const server = await serve();
    const base = `http://localhost:${server.address().port}${PREFIX}`;
    const browsers = await launchAll();
    // Simulates an HTML injection: markup added to the served page after the CSP meta tag.
    const INJECTED = '<script>window.__inline = 1</script>'
      + '<img id="inj-img" src="https://example.com/pixel.png" alt="">'
      + '<link rel="stylesheet" href="https://example.com/x.css">'
      + '<script src="https://example.com/x.js"></script>'
      + '<p id="inj-style" style="color: rgb(255, 0, 0)">x</p>'
      + '<button id="inj-handler" onclick="window.__handler = 1">x</button>';
    try {
      for (const [name, browser] of browsers) {
        const ctx = await browser.newContext();
        await ctx.addInitScript(RECORD);
        const page = await ctx.newPage();
        await page.route(base, async (route) => {
          const res = await route.fetch();
          route.fulfill({ response: res, body: (await res.text()).replace('<body>', `<body>${INJECTED}`) });
        });
        await page.route('https://example.com/**', (route) => route.fulfill({ status: 200, body: '' }));
        await page.goto(base, { waitUntil: 'networkidle' });
        await page.click('#inj-handler');
        const result = await page.evaluate(async () => {
          let fetchBlocked = false;
          try { await fetch('https://example.com/data.json'); } catch { fetchBlocked = true; }
          let innerHTMLThrows = null;
          if (window.trustedTypes) {
            try { document.body.innerHTML += '<b>x</b>'; innerHTMLThrows = false; } catch { innerHTMLThrows = true; }
          }
          const p = document.getElementById('inj-style');
          p.setAttribute('style', 'color: rgb(0, 0, 255)');
          await new Promise((r) => setTimeout(r, 200));
          return {
            inline: window.__inline, handler: window.__handler, fetchBlocked, innerHTMLThrows,
            styleColor: getComputedStyle(p).color, directives: [...new Set(window.__csp.map((v) => v.directive))].sort(),
          };
        });
        assert.equal(result.inline, undefined, `${name}: injected inline script ran`);
        assert.equal(result.handler, undefined, `${name}: injected onclick ran`);
        assert.ok(result.fetchBlocked, `${name}: fetch to another origin was not blocked`);
        assert.notEqual(result.styleColor, 'rgb(255, 0, 0)', `${name}: injected style attribute applied`);
        assert.notEqual(result.styleColor, 'rgb(0, 0, 255)', `${name}: setAttribute('style') applied`);
        if (result.innerHTMLThrows !== null) assert.equal(result.innerHTMLThrows, true, `${name}: Trusted Types allowed innerHTML`);
        for (const d of ['connect-src', 'img-src', 'script-src-elem', 'style-src-elem']) {
          assert.ok(result.directives.some((x) => x === d || x === d.replace(/-elem$/, '')), `${name}: no ${d} violation reported (${result.directives})`);
        }
        await ctx.close();
      }
    } finally {
      for (const [, b] of browsers) await b.close();
      server.close();
    }
  });
