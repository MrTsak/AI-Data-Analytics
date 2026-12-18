# Maintenance

Instructions for maintaining Diabetes Prediction & Data Analytics. For the analysis pipeline itself, see
[three-model-pipeline.md](three-model-pipeline.md).

## Contents

- [Content Security Policy](#content-security-policy)
- [Trusted Types](#trusted-types)
- [Python dependencies](#python-dependencies)
- [English and Greek content](#english-and-greek-content)
- [Application start-up and failure states](#application-start-up-and-failure-states)
- [Frozen artifacts](#frozen-artifacts)
- [Offline launcher file list](#offline-launcher-file-list)
- [Publishing to the portfolio site](#publishing-to-the-portfolio-site)

## Content Security Policy

Both pages, `web/index.html` and `web/el/index.html`, carry the same Content Security Policy and referrer
policy as `<meta>` tags. They come directly after `<meta charset>` and before anything that runs or loads.
Meta tags are used because GitHub Pages, which hosts the live application, cannot send custom HTTP headers.

```text
default-src 'none'; script-src 'self' <inline script hash>; style-src 'self' <Plot style hash>;
img-src 'self'; font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none';
object-src 'none'; require-trusted-types-for 'script'; trusted-types 'none'
```

- **Origins.** Scripts, styles, fonts, images and data load only from the application's own origin.
- **Inline code.** The only inline code is the small theme script in each page's `<head>`, allowed by its
  SHA-256 hash. `'unsafe-inline'` and `'unsafe-eval'` are not used.
- **Styles.** `style-src` allows the stylesheet and the one `<style>` element that Observable Plot adds when
  it draws a chart, by its hash. Inline `style="…"` attributes are blocked, so scripts set styles through
  `element.style`, which the policy allows.
- **Referrer.** `<meta name="referrer" content="no-referrer">`: the browser sends no `Referer` header and
  leaves `document.referrer` empty. This covers the application's own requests and every link the user
  follows to another site: the portfolio, GitHub, the dataset page and the NIDDK sources, which open in a
  new tab with `rel="noopener"`. No part of the application or the launcher reads referrer information.
  - **Offline launcher.** It also sends `Referrer-Policy: no-referrer` with every response
    (`SECURITY_HEADERS` in `desktop.py`), so both policies agree. The header matters on its own for
    requests that a stylesheet makes, such as fonts loaded through `url()`. In Chromium and Firefox those
    requests follow the stylesheet's own response header rather than the page's `<meta>` tag.
  - **Host without the header** (GitHub Pages, the live site). Requests that the stylesheet makes fall
    back to the browser default, `strict-origin-when-cross-origin`. In Chromium and Firefox, the one such
    request (the Greek font subset loaded on the English page) carries the stylesheet's own address
    (`…/styles.css`) to the same host. WebKit sends nothing. No request carries the page address, and
    nothing is sent to another site. A host that can send `Referrer-Policy: no-referrer` would remove this
    remaining case.
  - **Why the policy changed.** Until Phase F the `<meta>` tag was `strict-origin-when-cross-origin`. In
    Chromium, Firefox and WebKit alike, it replaced the launcher's header for the page's own requests, so
    links followed from the launcher sent `http://127.0.0.1:<port>/` to other sites. A `<meta>` policy
    applies to requests the document makes after the tag is parsed, which is why the tag sits directly
    after `<meta charset>` and the CSP.
  - **Tests.** `tests/js/referrer.test.mjs` checks, against the real launcher and a static host without the
    header, the `Referer` actually sent by Chromium, Firefox and WebKit for:
    - document, script, stylesheet, data, font and module requests;
    - the language switch;
    - every external link, answered by a local stub so that nothing leaves the machine.

    `tests/js/csp.test.mjs` checks that the tag is present and placed before anything that loads.
- **Meta-tag limits.** A policy in a `<meta>` tag cannot set `frame-ancestors`, violation reporting or
  `sandbox`, and it cannot replace headers such as HSTS. The offline launcher sends
  `frame-ancestors 'none'` and its other security headers itself (`SECURITY_HEADERS` in `desktop.py`).

### When you change an inline script or a vendored library

- **Inline scripts.** Avoid adding inline scripts or styles: put code in `web/js/` and styles in
  `web/styles.css`. Any change to the theme script, even whitespace, changes its hash. Update the hash in
  the policy of **both** pages. `node --test tests/js/csp.test.mjs` fails and prints the expected hash.
- **Forbidden APIs.** The static checks in `tests/js/csp.test.mjs` reject:
  - `innerHTML` and `outerHTML` assignment;
  - `insertAdjacentHTML`, `document.write` and `createContextualFragment`;
  - `eval`, `new Function` and string arguments to `setTimeout`;
  - `setAttribute('style', …)`;
  - D3's `selection.html()`.

  The browser would block most of them in any case.
- **Observable Plot.** The `style-src` hash belongs to the runtime stylesheet of the vendored Observable Plot
  (`web/vendor/plot.umd.min.js`, currently 0.6.16). After upgrading Plot, run the CSP tests. If Plot's
  stylesheet changed, the browser test fails and shows the new hash. Replace `PLOT_STYLE_HASHES` in
  `tests/js/csp.test.mjs` and the hash in both pages' policies.
- **Browsers.** The browser checks run in Chromium, and also in Firefox and WebKit when they are
  installed (`npx playwright install firefox webkit`). Set `REQUIRE_ALL_BROWSERS=1` to make a missing
  browser fail the run, as continuous integration does.

## Trusted Types

The policy contains `require-trusted-types-for 'script'` and `trusted-types 'none'`: Trusted Types are
required, and no policy may be created. In browsers that enforce Trusted Types, the directives apply at the
injection sinks that the Trusted Types specification covers: for example, assigning a string to `innerHTML`
or `outerHTML`, calling `insertAdjacentHTML` or `document.write`, or setting a script element's `src` or
text. A plain string passed to a covered sink is rejected with an error, and because no policy may be
created, no trusted value can be made either. Writes that are not covered sinks, such as `textContent` on
ordinary (non-script) elements, are not affected. Trusted Types are one layer of protection: the static
checks in `tests/js/csp.test.mjs` and the rest of the policy still matter.

- **Building the page.** The scripts use DOM methods (`createElement`, `replaceChildren`, `append`) and
  `textContent`. They never use HTML strings.
- **No Trusted Types API.** The application does not call the Trusted Types API. Browsers that do not
  enforce Trusted Types ignore the two directives, apply the rest of the policy, and behave the same.
- **Never add a policy.** Do not add a Trusted Types policy to make an HTML-string write work. Build the
  content with DOM methods instead.

## Python dependencies

| File | Purpose |
|---|---|
| `requirements.txt` | Analysis pipeline. Lower bounds are the versions tested by the "lowest direct dependencies" CI job. Upper bounds exclude releases with known breaking changes. |
| `requirements-desktop.txt` | The above, plus the historical CustomTkinter application's dependencies |
| `requirements-dev.txt` | The above, plus pytest |
| `constraints.in` | Input for `constraints.txt` |
| `constraints.txt` | Exact versions verified on Python 3.12 under Linux (x86-64). Used by the Python 3.12 CI job. |

**Known upper bounds:**
- scikit-learn 1.14 removes `LogisticRegression`'s `C` parameter, which `analysis/models.py` uses.
- Matplotlib 3.13 removes a box-plot option that seaborn 0.13 uses in the historical application.

`.github/dependabot.yml` ignores both.

### Regenerating `constraints.txt`

Use Python 3.12 on Linux (x86-64):

```bash
python -m pip install pip==26.1.1 pip-tools==7.5.3 click==8.2.1
pip-compile --strip-extras --output-file=constraints.txt constraints.in
```

- **pip-tools 7.5.3** is the version Dependabot uses.
- **click 8.2.1:** with click 8.3 or later, pip-tools 7.5.3 records an incorrect `--no-index` option in the file header.
- **Platforms:** the file has not been independently verified on Windows or macOS.

### Dependabot

Dependabot proposes grouped Python and GitHub Actions updates once a month.
- **What updates change:** only the test environment.
- **What they never change:** they never retrain a model or regenerate `web/data/`. The published exports are frozen (see below).

## English and Greek content

- **Page files.** The English page `web/index.html` and the Greek page `web/el/index.html` are written and
  maintained separately. Both use the same scripts in `web/js/`.
- **Script text.** Greek text produced by the scripts (charts, generated sentences, the predictor) is in
  `web/js/i18n.js`. Approved wording for the comparison, sensitivity and methods sections is in
  `web/js/content.js`, in both languages.
- **Changing wording.** Change wording only with approved text, and change both languages together.
  Neither page may show an unapproved `‹ID›` placeholder: `tests/js/content.test.mjs` fails if one appears.
- **Tests that catch drift.**
  - `tests/js/pages.test.mjs` fails when the two pages drift apart in structure.
  - `tests/js/content.test.mjs` checks that every number in the approved wording matches its source, in both languages.
- **CSP hashes.** If a change touches the inline theme script, the CSP hash must be updated in both pages
  (see above).

## Application start-up and failure states

- **Two module entry points.** Each page loads `web/js/shell.js` and then `web/js/app.js` as separate
  `<script type="module">` entries. `shell.js` is the page shell: the theme toggle, the section-link
  overflow cue, the loading status and the failure notice. It imports only `i18n.js` and needs no data, no
  vendored library and no other application module, so the theme toggle works and a failure can be shown
  even when the rest of the application cannot load. `app.js` loads the data, draws the charts and sets up
  the predictor and sensitivity sections; it imports the same `shell.js` instance to report how
  initialisation ended.
- **Start-up sequence.** `app.js` calls `markStarted()` as soon as it runs. Inside one `try`, it then checks
  that D3 and Observable Plot are present, loads the required data and initialises every section. On
  success it calls `markReady()`, which removes the loading status. Any exception calls
  `showFailure(error)`. If `app.js` or one of its imports cannot load at all, it never calls
  `markStarted()`, and `shell.js` shows the failure notice at the window's `load` event.
- **Loading status.** `#load-status` is a `role="status"` paragraph at the start of `<main>`. Its text is
  in its `data-text` attribute in each page. `shell.js` writes it once and removes the element when
  initialisation ends, whether it succeeds or fails. It is positioned so that removing it does not move
  the page.
- **Failure notice.** `showFailure()` logs the error to the console, adds the `app-failed` class to
  `<html>`, and fills `#load-error` from the page's `<template id="load-error-content">` (heading,
  description and a native reload button), giving it `role="alert"` only at that point. Visitors see no
  technical detail. `coverage.json` is optional: if it fails to load, the predictor shows coverage as
  unavailable and the page is not treated as failed.
- **The `data-requires-js` convention.** Mark every element that is empty or meaningless without the
  application (charts, controls, generated tables, generated text) with `data-requires-js`. In the failure
  state, `.app-failed [data-requires-js]` hides them, so no empty chart, inert control or partly
  initialised estimate is shown. Static explanatory text, Methods, limitations and the footer are not
  marked and stay visible. When you add an interactive element, add the attribute in both pages.
- **No JavaScript.** Each page links `web/noscript.css` inside a `<noscript>` element in `<head>`. It hides
  `[data-requires-js]` and the theme toggle. A `<noscript>` notice at the start of `<main>` explains that
  the charts and estimates need JavaScript. Using a stylesheet file instead of an inline `<style>` keeps the
  Content Security Policy unchanged.
- **Files and tests.** `shell.js` and `noscript.css` are in the offline launcher's `REQUIRED` list (see
  below). `tests/js/app-states.test.mjs` covers the loading status, the failure cases (required data,
  vendored libraries, a rendering error, an application module that cannot load), the reload button, the
  non-fatal coverage failure and the no-JavaScript state.

## Frozen artifacts

The model exports and evaluation files in `web/data/` and the records in `reproducibility/` are frozen. They
are regenerated only by the documented scripts, with the original dataset, and must stay byte-identical
unless a new, documented experiment changes a model.

| Safeguard | What it does |
|---|---|
| `analysis/config.py` | Refuses to train unless `config/pipeline.json` matches the frozen experimental record in `experiments/2026-12-optimisation/results/` |
| `scripts/export_web.py` | Copies the published Logistic Regression export byte for byte, and stops if the refitted Random Forest or GAM differs from its frozen export |
| `scripts/verify_frozen.py` | Refits from the raw dataset and checks every frozen hash; writes `reproducibility/verification.json` |
| `tests/test_reproducibility.py` | Checks in CI, without the dataset, that the published files match `reproducibility/manifest.json` and `config/pipeline.json` |
| `tests/fixtures/` | Frozen reference predictions and coverage cases. Regenerate them (`python -m scripts.build_fixtures`) only when a model changes, never just to update descriptive text. |

**Routine checks.** With the dataset at `data/sample.csv`:

```bash
python -m scripts.verify_frozen
git status --short   # must print nothing: every regenerated file is byte-identical
```

`docs/three-model-pipeline.md` lists every reproducibility command. It also explains why another platform
or numerical library could change the GAM's last digits.

## Offline launcher file list

`desktop.py` serves only the files listed in `REQUIRED`.
- **Adding a file.** When you add a file that the application loads (a script, data file, font or stylesheet), add it to `REQUIRED`.
- **Tests that catch omissions.** `tests/test_launcher.py` checks the list against the pages, the stylesheet, the JavaScript imports and the data files. It fails if one is missing.
- **Test-only files.** `web/data/parity.json` is a test fixture. It is intentionally not served.

## Publishing to the portfolio site

The live application is a copy of `web/` in the
[portfolio repository](https://github.com/MrTsak/tsakioan-portfolio), under `projects/diabetes/`.
- **Source of truth.** This repository is the source of truth, including the Content Security Policy in the pages. Make changes here first, then copy `web/` unchanged.
- **Procedure.** Follow the portfolio README's synchronisation procedure. It keeps the portfolio's own `LICENSE` copy and leaves out `web/data/parity.json`.
- **When to publish.** Publish only a version that has been merged and has passed this repository's tests.
