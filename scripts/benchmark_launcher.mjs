// Benchmark for the offline launcher (desktop.py). Linux only: it reads /proc.
//
// Setup (the Playwright version the tests and CI use; nothing is added to the repository):
//   npm install --no-save --no-package-lock playwright@1.63.0
//   npx playwright install chromium
// Run from the repository root:
//   node scripts/benchmark_launcher.mjs [--python python3] [--startup 20] [--render 10] [--idle 3] [--out results.json]
// PLAYWRIGHT_PATH may point at another Playwright installation, as for the browser tests.
//
// Measurements (wall-clock times use process.hrtime; page times use the page's performance clock):
//   warm-up  One launcher start and stop before anything is recorded (reported separately).
//   A        `startup` times: start `python desktop.py --no-browser`, time until stdout shows the address,
//            launcher RSS one second later, then SIGINT and the time until the process exits.
//   B        `render` times, with headless Chromium already running and a new browser context (empty cache,
//            1280x800) per run and a new launcher per run:
//              - navigation start -> DOMContentLoaded, and -> initial dashboard render: the page's
//                'dashboard:ready' event (web/js/app.js, after the initial render) plus two animation frames;
//              - launcher start -> initial dashboard render (wall clock, browser start excluded);
//              - lazily rendered charts: the collapsed detailed analysis is opened (click on its summary) and
//                timed until its third confusion-matrix table exists plus two animation frames;
//              - the same-origin paths the page requested and their status codes;
//              - launcher RSS and peak RSS (VmHWM) after the lazy charts; PSS of every Chromium process
//                (the browser process started by Playwright and all of its descendants); page JS heap (CDP).
//            Then SIGINT and the time until the launcher exits.
//   C        `idle` times: after the initial render, launcher CPU time (user + system) over 20 s with the
//            page open and untouched.
// Summaries: n, min, max, mean, median (mean of the two middle values when n is even) and p90 (nearest-rank:
// the value at rank ceil(0.9 n) in ascending order). Memory in MiB (KiB / 1024). Raw values are kept.
import { spawn, execFileSync } from 'node:child_process';
import { readFileSync, readdirSync, existsSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';
import os from 'node:os';

const DECLARED_PLAYWRIGHT = '1.63.0';
const STARTUP_TIMEOUT_MS = 15000;
const SHUTDOWN_TIMEOUT_MS = 10000;
const RENDER_TIMEOUT_MS = 30000;
const IDLE_SECONDS = 20;

function parseArgs(argv) {
  const o = { python: 'python3', startup: 20, render: 10, idle: 3, out: null };
  for (let i = 0; i < argv.length; i += 2) {
    const [k, v] = [argv[i], argv[i + 1]];
    if (!['--python', '--startup', '--render', '--idle', '--out'].includes(k) || v === undefined) throw new Error(`unknown or incomplete option: ${k}`);
    o[k.slice(2)] = v;
  }
  for (const k of ['startup', 'render', 'idle']) {
    if (!/^\d+$/.test(String(o[k])) || Number(o[k]) < 1 || Number(o[k]) > 1000) throw new Error(`--${k} must be an integer from 1 to 1000`);
    o[k] = Number(o[k]);
  }
  return o;
}

if (process.platform !== 'linux') throw new Error('Linux only: the measurements read /proc');
const opt = parseArgs(process.argv.slice(2));
const repo = resolve('.');
if (!existsSync(join(repo, 'desktop.py'))) throw new Error('run from the repository root (desktop.py not found)');
const require = createRequire(import.meta.url);
const playwright = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const playwrightVersion = require(join(process.env.PLAYWRIGHT_PATH || 'playwright', 'package.json')).version;

const CLK_TCK = Number(execFileSync('getconf', ['CLK_TCK'], { encoding: 'utf8' }).trim());
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const now = () => Number(process.hrtime.bigint()) / 1e6;
const statusKiB = (pid, key) => Number(readFileSync(`/proc/${pid}/status`, 'utf8').match(new RegExp(`^${key}:\\s+(\\d+) kB`, 'm'))[1]);
const mib = (kib) => kib / 1024;
const memTotalKiB = () => Number(readFileSync('/proc/meminfo', 'utf8').match(/^MemTotal:\s+(\d+) kB/m)[1]);
const cpuSeconds = (pid) => {
  const f = readFileSync(`/proc/${pid}/stat`, 'utf8').split(') ')[1].split(' ');
  return (Number(f[11]) + Number(f[12])) / CLK_TCK; // utime, stime (fields 14 and 15)
};
const parentOf = (pid) => { try { return Number(readFileSync(`/proc/${pid}/stat`, 'utf8').split(') ')[1].split(' ')[1]); } catch { return -1; } };
function treeOf(root) {
  const pids = readdirSync('/proc').filter((d) => /^\d+$/.test(d)).map(Number);
  const tree = new Set([root]);
  for (let grew = true; grew;) { grew = false; for (const p of pids) if (!tree.has(p) && tree.has(parentOf(p))) { tree.add(p); grew = true; } }
  return [...tree];
}
function pssMiB(pids) {
  let total = 0; const unavailable = [];
  for (const p of pids) {
    try { total += Number(readFileSync(`/proc/${p}/smaps_rollup`, 'utf8').match(/^Pss:\s+(\d+) kB/m)[1]); }
    catch { if (existsSync(`/proc/${p}`)) unavailable.push(p); } // a process that has exited is not counted
  }
  return { mib: unavailable.length ? null : mib(total), processes: pids.length, unavailable };
}
function summary(xs) {
  const s = xs.filter((x) => x !== null).sort((a, b) => a - b);
  const n = s.length;
  if (!n) return { n: 0, unavailable: xs.length };
  const median = n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
  return { n, min: s[0], max: s[n - 1], mean: s.reduce((a, b) => a + b, 0) / n, median, p90: s[Math.ceil(0.9 * n) - 1], unavailable: xs.length - n };
}

const live = new Set();
async function startLauncher() {
  const t0 = now();
  const proc = spawn(opt.python, ['desktop.py', '--no-browser'], { cwd: repo, stdio: ['ignore', 'pipe', 'pipe'] });
  live.add(proc);
  proc.on('exit', () => live.delete(proc));
  const url = await new Promise((res, rej) => {
    let out = '', err = '';
    const timer = setTimeout(() => rej(new Error(`no address within ${STARTUP_TIMEOUT_MS} ms`)), STARTUP_TIMEOUT_MS);
    proc.stdout.on('data', (d) => { out += d; const m = out.match(/http:\/\/127\.0\.0\.1:\d+\//); if (m) { clearTimeout(timer); res(m[0]); } });
    proc.stderr.on('data', (d) => { err += d; });
    proc.on('exit', (code) => { clearTimeout(timer); rej(new Error(`launcher exited (${code}) before printing its address: ${err}`)); });
  });
  return { proc, url, msToUrl: now() - t0, t0 };
}
async function stopLauncher(proc) {
  const t = now();
  const exited = new Promise((res) => proc.once('exit', (code, sig) => res({ code, sig })));
  proc.kill('SIGINT');
  const r = await Promise.race([exited, sleep(SHUTDOWN_TIMEOUT_MS).then(() => null)]);
  if (!r) { proc.kill('SIGKILL'); throw new Error(`launcher did not stop within ${SHUTDOWN_TIMEOUT_MS} ms`); }
  if (r.code !== 0) throw new Error(`launcher exit code ${r.code} (signal ${r.sig})`);
  return now() - t;
}

const raw = { warmUp: {}, A: { msToUrl: [], rssMiB: [], msToExit: [] },
  B: { msToUrl: [], msNavToDomContentLoaded: [], msNavToInitialRender: [], msStartToInitialRender: [], msLazyChartsRender: [],
       requestedPaths: [], launcherRssMiB: [], launcherPeakRssMiB: [], chromiumPssMiB: [], chromiumProcesses: [], pageJsHeapMiB: [], msToExit: [] },
  C: { cpuSecondsOver20s: [] } };
let server, browser, context;
try {
  const w = await startLauncher();
  raw.warmUp = { msToUrl: w.msToUrl, msToExit: await stopLauncher(w.proc) };

  for (let i = 0; i < opt.startup; i++) {
    const { proc, msToUrl } = await startLauncher();
    await sleep(1000);
    raw.A.msToUrl.push(msToUrl); raw.A.rssMiB.push(mib(statusKiB(proc.pid, 'VmRSS')));
    raw.A.msToExit.push(await stopLauncher(proc));
  }

  server = await playwright.chromium.launchServer();
  const browserPid = server.process().pid;
  browser = await playwright.chromium.connect(server.wsEndpoint());
  for (let i = 0; i < Math.max(opt.render, opt.idle); i++) {
    context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
    const page = await context.newPage();
    await page.addInitScript(() => {
      document.addEventListener('dashboard:ready', () => requestAnimationFrame(() => requestAnimationFrame(() => { window.__initialRender = performance.now(); })));
    });
    const { proc, url, msToUrl, t0 } = await startLauncher();
    const requested = new Map();
    page.on('response', (r) => { if (r.url().startsWith(url)) requested.set(new URL(r.url()).pathname, r.status()); });
    await page.goto(url, { timeout: RENDER_TIMEOUT_MS });
    await page.waitForFunction(() => window.__initialRender !== undefined, null, { timeout: RENDER_TIMEOUT_MS });
    const tRendered = now();
    const nav = await page.evaluate(() => ({ dcl: performance.getEntriesByType('navigation')[0].domContentLoadedEventEnd, ready: window.__initialRender }));
    if (i < opt.idle) {
      await sleep(1000);
      const c0 = cpuSeconds(proc.pid); await sleep(IDLE_SECONDS * 1000); raw.C.cpuSecondsOver20s.push(cpuSeconds(proc.pid) - c0);
    }
    if (i < opt.render) {
      const lazy = await page.evaluate(() => new Promise((res, rej) => {
        const start = performance.now();
        document.querySelector('#analysis > summary').click();
        (function poll() {
          if (document.querySelectorAll('#confusion-charts table.cm').length >= 3) {
            return requestAnimationFrame(() => requestAnimationFrame(() => res(performance.now() - start)));
          }
          if (performance.now() - start > 30000) return rej(new Error('the lazily rendered charts did not appear'));
          requestAnimationFrame(poll);
        })();
      }));
      await sleep(1000);
      const cdp = await context.newCDPSession(page); await cdp.send('Performance.enable');
      const heap = (await cdp.send('Performance.getMetrics')).metrics.find((m) => m.name === 'JSHeapUsedSize').value;
      const pss = pssMiB(treeOf(browserPid));
      raw.B.msToUrl.push(msToUrl); raw.B.msNavToDomContentLoaded.push(nav.dcl); raw.B.msNavToInitialRender.push(nav.ready);
      raw.B.msStartToInitialRender.push(tRendered - t0); raw.B.msLazyChartsRender.push(lazy);
      raw.B.requestedPaths.push(Object.fromEntries([...requested].sort()));
      raw.B.launcherRssMiB.push(mib(statusKiB(proc.pid, 'VmRSS'))); raw.B.launcherPeakRssMiB.push(mib(statusKiB(proc.pid, 'VmHWM')));
      raw.B.chromiumPssMiB.push(pss.mib); raw.B.chromiumProcesses.push(pss.processes); raw.B.pageJsHeapMiB.push(heap / 1048576);
    }
    await context.close(); context = null;
    const msToExit = await stopLauncher(proc);
    if (i < opt.render) raw.B.msToExit.push(msToExit);
  }
} finally {
  for (const p of live) p.kill('SIGKILL');
  if (context) await context.close().catch(() => {});
  if (browser) await browser.close().catch(() => {});
  if (server) await server.close().catch(() => {});
}

const sh = (cmd, args) => { try { return execFileSync(cmd, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim(); } catch { return null; } };
const cpuinfo = readFileSync('/proc/cpuinfo', 'utf8');
const environment = {
  commit: sh('git', ['rev-parse', 'HEAD']), worktreeClean: sh('git', ['status', '--porcelain']) === '',
  os: (readFileSync('/etc/os-release', 'utf8').match(/^PRETTY_NAME="?([^"\n]*)/m) || [])[1] || null, kernel: os.release(), arch: os.arch(),
  cpuModel: (cpuinfo.match(/^model name\s*:\s*(.*)$/m) || [])[1] || null, logicalCpus: os.cpus().length, memTotalMiB: mib(memTotalKiB()),
  hypervisorFlag: /\bhypervisor\b/.test(cpuinfo), systemdDetectVirt: sh('systemd-detect-virt', []), dockerenv: existsSync('/.dockerenv'),
  python: sh(opt.python, ['-c', 'import sys; print(sys.version.split()[0])']), node: process.version,
  playwright: playwrightVersion, playwrightMatchesDeclared: playwrightVersion === DECLARED_PLAYWRIGHT, chromium: null, clockTicksPerSecond: CLK_TCK,
  repetitions: { startup: opt.startup, render: opt.render, idle: opt.idle, idleSeconds: IDLE_SECONDS },
};
{ const b = await playwright.chromium.launch(); environment.chromium = b.version(); await b.close(); }

const summarise = (group) => Object.fromEntries(Object.entries(group).filter(([, v]) => Array.isArray(v) && typeof (v.find((x) => x !== null)) === 'number').map(([k, v]) => [k, summary(v)]));
const paths = raw.B.requestedPaths;
const result = { environment, summary: { A: summarise(raw.A), B: summarise(raw.B), C: summarise(raw.C),
  B_requestedPathsPerRun: { distinct: [...new Set(paths.map((p) => Object.keys(p).length))], allStatus200: paths.every((p) => Object.values(p).every((s) => s === 200)) } }, raw };
const text = JSON.stringify(result, null, 1);
if (opt.out) writeFileSync(opt.out, text + '\n');
console.log(text);
