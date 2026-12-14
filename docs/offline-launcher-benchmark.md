# Offline launcher benchmark

Measurements of the offline launcher (`desktop.py`): start-up, page rendering, memory, idle CPU use and
shutdown, recorded on one Linux virtual machine. They describe that machine only. They are not
measurements of Windows, macOS, other browsers or other hardware.

- **Script:** [`scripts/benchmark_launcher.mjs`](../scripts/benchmark_launcher.mjs)
- **Raw results (machine-readable):** [`docs/benchmark-results/offline-launcher-5d331d3.json`](benchmark-results/offline-launcher-5d331d3.json)

## Contents

- [Measured version](#measured-version)
- [Environment](#environment)
- [Reproducing the measurements](#reproducing-the-measurements)
- [Measurement definitions](#measurement-definitions)
- [Statistics](#statistics)
- [Results](#results)
- [Raw measurements](#raw-measurements)
- [Differences from the earlier measurement](#differences-from-the-earlier-measurement)
- [Limitations](#limitations)

## Measured version

| Item | Value |
|---|---|
| Commit | `5d331d37f63ca6345d1a7c7bd59f40c42c8bd5c6` |
| Working tree | clean (recorded by the script) |
| Launcher | `desktop.py` with the signal-handling change of commit `ae055c5` |

## Environment

| Item | Value |
|---|---|
| Operating system | Ubuntu 24.04.5 LTS |
| Kernel | Linux 6.18.44, x86-64 |
| Virtualisation | Container in a Firecracker/KVM virtual machine. The CPU's hypervisor flag is set; `systemd-detect-virt` reports `docker`. |
| CPU | 4 logical CPUs, Intel Xeon Processor @ 2.30 GHz |
| Memory | 16,087 MiB |
| Python | 3.13.18 |
| Node.js | 22.23.5 |
| Playwright | 1.63.0, the version used by the tests and continuous integration |
| Browser | Headless Chromium 158.0.8127.36, installed by Playwright |
| Clock ticks per second (`CLK_TCK`) | 100, read from `getconf CLK_TCK` |

No other workload was deliberately run on the machine during the measurements.

## Reproducing the measurements

The script runs on Linux only, because it reads process information from `/proc`. It installs nothing into
the repository.

```bash
# Playwright, as in continuous integration (no package.json is created)
npm install --no-save --no-package-lock playwright@1.63.0
npx playwright install chromium

# From the repository root
node scripts/benchmark_launcher.mjs --python python3 --startup 20 --render 10 --idle 3 --out results.json
```

| Option | Meaning | Default |
|---|---|---|
| `--python` | Python interpreter used to run `desktop.py` | `python3` |
| `--startup` | Number of launcher-only runs (A) | 20 |
| `--render` | Number of full-render runs (B) | 10 |
| `--idle` | Number of idle-CPU runs (C) | 3 |
| `--out` | Also write the JSON results to this file | none: the JSON results are printed to standard output only |

Repetition counts must be whole numbers from 1 to 1,000. `PLAYWRIGHT_PATH` can point to another Playwright
installation, as for the browser tests. The script stops each launcher it starts, and the browser, even when
a measurement fails. It uses these time limits: 15 s for start-up, 10 s for shutdown and 30 s for rendering.

The published results were produced with:

```bash
node scripts/benchmark_launcher.mjs --python /usr/bin/python3 --startup 20 --render 10 --idle 3 --out <file>
```

## Measurement definitions

Wall-clock times use Node.js `process.hrtime`. Page times use the page's own performance clock, measured from
navigation start.

### Warm-up

One launcher start and stop before anything is recorded. Its values are kept in the results file but are
not part of any summary.

### A. Launcher only (20 runs)

| Measure | Definition |
|---|---|
| Start → address printed | From starting `python desktop.py --no-browser` until its standard output contains the local address. This is the launcher's own start-up, not the start-up of the complete application: no browser is involved. |
| Idle RSS | The launcher's resident set size (`VmRSS`) one second after the address is printed, before any page is loaded |
| SIGINT → exit, idle | From sending SIGINT (the signal that Ctrl+C sends) until the launcher process exits |

### B. Full render (10 runs)

Headless Chromium is started once, with Playwright `launchServer()`, before the runs. Each run uses a new
launcher process and a new browser context with an empty cache and a 1280 × 800 viewport. The English page is
loaded.

| Measure | Definition |
|---|---|
| Start → address printed | As in A |
| Navigation → DOMContentLoaded | Page clock |
| Navigation → initial dashboard render | Page clock, until the page's `dashboard:ready` event (dispatched by `web/js/app.js` after the initial render) plus two animation frames |
| Launcher start → initial dashboard render | Wall clock, from starting the launcher to the same end point. Browser start-up is excluded, because the browser was already running. |
| Detailed-analysis charts | The collapsed "Detailed performance analysis" section is drawn only when opened. After the initial render, the script opens it and measures, on the page clock, until its three confusion-matrix tables exist plus two animation frames. This is additional to the initial render. |
| Requested paths | Every same-origin path the page requested, with its HTTP status |
| Launcher RSS and peak RSS | `VmRSS` and `VmHWM` of the launcher, read after the detailed-analysis charts were drawn |
| Chromium PSS | Proportional set size summed over the Chromium browser process started by the script and all of its descendant processes, from `/proc/<pid>/smaps_rollup`. Other processes on the machine are not counted. A process whose value cannot be read is recorded as unavailable (`null`), never as zero. |
| Page JavaScript heap | Used JavaScript heap of the page (Chrome DevTools Protocol), read after the detailed-analysis charts were drawn |
| SIGINT → exit, after serving | As in A, after the page has been served |

The launcher's RSS is the memory of the Python process that serves the files. It is not the memory of the
whole application, which also includes the browser.

### C. Idle CPU (3 runs)

After the initial dashboard render, the launcher's CPU time (user plus system, from `/proc/<pid>/stat`,
divided by `CLK_TCK`) over 20 seconds with the page open and untouched.

## Statistics

- **Median:** the conventional median. With an even number of values it is the mean of the two middle
  values.
- **p90:** nearest-rank: the value at rank ⌈0.9 × n⌉ in ascending order (rank 18 of 20, rank 9 of 10, rank 3
  of 3).
- **Units:** times in milliseconds (ms) or seconds (s). Memory in mebibytes (1 MiB = 1,048,576 bytes),
  converted from the kibibytes reported by `/proc`.
- Values in the tables are rounded to two decimals for wall-clock times and memory. The results file holds
  the unrounded values.

## Results

| Measure | n | min | median | mean | p90 | max |
|---|---:|---:|---:|---:|---:|---:|
| A. Start → address printed (ms) | 20 | 45.20 | 50.04 | 52.44 | 62.41 | 67.10 |
| A. Idle RSS (MiB) | 20 | 20.77 | 20.83 | 20.84 | 20.89 | 20.90 |
| A. SIGINT → exit, idle (ms) | 20 | 11.08 | 212.86 | 193.02 | 215.36 | 217.14 |
| B. Start → address printed (ms) | 10 | 47.31 | 57.05 | 57.35 | 66.81 | 73.38 |
| B. Navigation → DOMContentLoaded (ms) | 10 | 95.9 | 102.3 | 106.96 | 118.0 | 127.2 |
| B. Navigation → initial dashboard render (ms) | 10 | 223.2 | 246.7 | 245.95 | 258.7 | 268.6 |
| B. Launcher start → initial dashboard render (ms) | 10 | 285.35 | 311.64 | 309.09 | 331.17 | 332.64 |
| B. Detailed-analysis charts, additional (ms) | 10 | 30.4 | 38.7 | 38.62 | 44.0 | 47.5 |
| B. Launcher RSS after the detailed charts (MiB) | 10 | 21.18 | 21.23 | 21.24 | 21.30 | 21.30 |
| B. Launcher peak RSS (MiB) | 10 | 21.18 | 21.23 | 21.24 | 21.30 | 21.30 |
| B. Chromium process-tree PSS (MiB) | 10 | 238.00 | 243.09 | 242.09 | 244.08 | 244.21 |
| B. Chromium processes counted | 10 | 6 | 6 | 6 | 6 | 6 |
| B. Page JavaScript heap used (MiB) | 10 | 7.25 | 7.56 | 7.63 | 8.00 | 8.00 |
| B. SIGINT → exit, after serving (ms) | 10 | 208.40 | 224.89 | 226.76 | 240.19 | 259.91 |
| C. Launcher CPU time over 20 s idle (s) | 3 | 0.00 | 0.01 | 0.01 | 0.01 | 0.01 |

Page-clock values are reported to the 0.1 ms resolution the browser provides.

**Warm-up run:** address printed after 64.27 ms; exit 209.82 ms after SIGINT.

**Chromium PSS:** no value was unavailable in any run.

**Requested files:** in every B run, the English page requested the same 31 distinct paths, all answered with
status 200. The launcher's allowlist has 35 files. The four not requested were the Greek page
(`el/index.html`), `favicon.svg`, and the `dmsans-latin-ext.woff2` and `manrope-latin-ext.woff2` fonts. The
benchmark therefore does not show that every allowlisted file is requested or served.

**Shutdown times:** 18 of the 20 idle shutdowns took 207.71–217.14 ms, and two took about 11 ms. The
launcher's main thread checks for a stop request every 0.2 s, so the delay depends on where in that interval
the signal arrives. Stopping the server (`server.shutdown()`) then waits for the serving thread, which
checks for shutdown every 0.2 s.

## Raw measurements

The complete raw values, including memory, heap and exit times per run and each run's requested paths and
status codes, are in [`benchmark-results/offline-launcher-5d331d3.json`](benchmark-results/offline-launcher-5d331d3.json),
under `raw`. The file also holds the environment record and the summary statistics. It contains no file
system paths, user names or dataset content.

Times below are in milliseconds, rounded to two decimals, in the order recorded.

**A. Start → address printed (n = 20):**
45.20, 66.01, 45.22, 46.12, 48.06, 45.67, 60.83, 53.38, 47.83, 54.85, 55.15, 67.10, 62.41, 49.02, 53.06,
46.45, 55.76, 48.47, 47.22, 51.05

**A. Idle RSS, MiB (n = 20):**
20.85, 20.82, 20.82, 20.77, 20.79, 20.89, 20.83, 20.84, 20.90, 20.79, 20.83, 20.83, 20.79, 20.84, 20.87,
20.86, 20.90, 20.82, 20.84, 20.83

**A. SIGINT → exit, idle (n = 20):**
212.36, 211.56, 213.82, 213.37, 211.04, 211.75, 213.23, 215.36, 11.67, 210.74, 11.08, 214.87, 212.07,
207.71, 215.34, 212.48, 214.68, 213.60, 217.14, 216.52

**B. Start → address printed (n = 10):**
47.31, 73.38, 56.32, 59.15, 57.78, 49.18, 48.73, 54.06, 60.80, 66.81

**B. Navigation → DOMContentLoaded (n = 10):**
127.2, 100.2, 117.7, 95.9, 118.0, 99.4, 97.5, 102.3, 102.3, 109.1

**B. Navigation → initial dashboard render (n = 10):**
254.2, 251.0, 249.9, 223.2, 268.6, 231.1, 238.7, 258.7, 240.6, 243.5

**B. Launcher start → initial dashboard render (n = 10):**
311.78, 332.64, 311.49, 285.72, 331.17, 285.35, 293.43, 317.05, 306.44, 315.82

**B. Detailed-analysis charts (n = 10):**
44.0, 47.5, 39.0, 30.4, 33.3, 37.1, 42.8, 38.5, 38.9, 34.7

**B. Launcher RSS after the detailed charts, MiB (n = 10):**
21.24, 21.22, 21.23, 21.22, 21.30, 21.18, 21.30, 21.21, 21.25, 21.22

**B. Chromium process-tree PSS, MiB (n = 10):**
238.00, 240.00, 238.99, 243.64, 243.04, 242.11, 244.08, 244.21, 243.13, 243.69

**B. Page JavaScript heap used, MiB (n = 10):**
7.29, 7.25, 7.29, 8.00, 7.57, 7.96, 7.87, 8.00, 7.51, 7.55

**B. SIGINT → exit, after serving (n = 10):**
238.80, 225.42, 259.91, 240.19, 212.02, 224.36, 208.40, 210.66, 218.69, 229.11

**C. Launcher CPU time over 20 s idle, s (n = 3):**
0.00, 0.01, 0.01

## Differences from the earlier measurement

An earlier measurement was made during development, before this benchmark script was committed. Its figures
are not reproduced here and should not be compared directly with these, for the following reasons:

1. **Different launcher.** The earlier measurement used the launcher before commit `ae055c5`, which stopped
   through Python's `KeyboardInterrupt`. The measured launcher handles stop requests with a flag that its
   main thread checks every 0.2 s, so its shutdown time comes from a different mechanism.
2. **Median.** The earlier summary did not use the conventional median for an even number of values. This
   one does.
3. **Units.** The earlier memory figures were labelled "MB". These are reported in MiB.
4. **Browser memory.** The earlier figure summed the PSS of every process whose name matched Chromium. This
   one sums only the process tree of the browser the script started, and records unreadable values as
   unavailable instead of zero.
5. **Detailed-analysis charts.** The earlier measurement did not draw them. This one measures them
   separately and reads the launcher memory and the JavaScript heap after they are drawn, which explains a
   higher JavaScript heap figure.
6. **Requested files.** The earlier description assumed that the page loaded every file. This measurement
   records the requests: 31 of the 35 allowlisted paths.
7. **Clock ticks.** The earlier measurement assumed 100 clock ticks per second. This one reads the value
   from the system (also 100).

## Limitations

- One Linux virtual machine, measured once. No measurements were made on Windows or macOS, on physical
  hardware, or with other browsers, and these results should not be generalised to them.
- The browser was started before the measurements, so its start-up time is excluded. Opening the
  application normally also includes starting or switching to the user's own browser.
- Headless Chromium only. Browser memory differs between browsers and between headless and normal
  windows.
- Only the English page was loaded. The Greek page uses a different page file and fonts.
- The samples are small (20, 10 and 3 runs). The minimum and maximum show the spread observed; no
  confidence intervals are given.
- Timings on a shared virtual machine can be affected by other activity on the host.
