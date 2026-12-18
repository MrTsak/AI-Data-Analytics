// The page shell (I5D): the theme toggle, the section-link overflow cue, the loading status and the failure
// notice. It is loaded as its own module entry before app.js, so the theme toggle works and a failure can be
// reported even when the data, a vendored library or the rest of the application cannot load or run.
// app.js imports the same module instance and reports how initialisation ended.
import { t, pick } from './i18n.js';

const $ = (sel) => document.querySelector(sel);
let started = false;
let settled = false;

// ---------- theme ----------
function currentTheme() {
  const set = document.documentElement.dataset.theme;
  if (set) return set;
  return matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

// The toggle needs no data. A theme change is announced to the application as 'dashboard:theme'; the charts
// are redrawn only once they exist.
function setupTheme() {
  const btn = $('.theme-toggle');
  if (!btn) return;
  const label = () => {
    const text = currentTheme() === 'dark' ? t('Light') : t('Dark');
    btn.textContent = text;
    btn.setAttribute('aria-label', pick(`${text} theme`, text));
  };
  label();
  btn.addEventListener('click', () => {
    const next = currentTheme() === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem('theme', next); } catch (e) { /* storage unavailable */ }
    label();
    document.dispatchEvent(new CustomEvent('dashboard:theme'));
  });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
    label();
    document.dispatchEvent(new CustomEvent('dashboard:theme'));
  });
}

// Narrow screens: the section links scroll sideways. A fade at an edge shows that more links lie that
// way and disappears once that end is reached. Scrolling stays native, and keyboard focus is unaffected
// (scroll-padding in styles.css keeps a focused link clear of the fade).
function setupNavCue() {
  const nav = $('.topbar nav');
  if (!nav) return;
  const update = () => {
    const max = nav.scrollWidth - nav.clientWidth;
    nav.classList.toggle('more-start', max > 1 && nav.scrollLeft > 1);
    nav.classList.toggle('more-end', max > 1 && nav.scrollLeft < max - 1);
  };
  nav.addEventListener('scroll', update, { passive: true });
  // Keyboard focus reveals the whole focused link, clear of the fade (I5D). Browsers' own focus scrolling can
  // leave the last link partly outside the bar; the bar's scroll-padding sets the margin kept from each edge.
  nav.addEventListener('focusin', (e) => {
    if (nav.scrollWidth > nav.clientWidth) e.target.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  });
  addEventListener('resize', update);
  document.fonts?.ready.then(update);
  update();
}

// ---------- loading status ----------
// A polite status region near the start of the main content. It is written once (one announcement) and
// removed when initialisation succeeds or fails. The text is the page's own, held in data-text.
function showLoading() {
  const status = $('#load-status');
  if (status && !settled) status.textContent = status.dataset.text;
}

function removeLoading() {
  $('#load-status')?.remove();
}

/** app.js calls this first, synchronously: the application module graph loaded and started running. */
export function markStarted() {
  started = true;
}

/** Initialisation finished: remove the loading status. */
export function markReady() {
  if (settled) return;
  settled = true;
  removeLoading();
}

/**
 * Fatal failure: required data, a vendored library, or an initialisation or rendering error.
 * The visitor sees the page's own notice (heading, description, reload button); the technical detail goes
 * to the console only. Interactive controls and chart containers are hidden by the `app-failed` class, so no
 * stale or partly initialised result stays on screen. Static explanatory content is kept.
 */
export function showFailure(err) {
  if (err) console.error(err);
  if (settled && document.documentElement.classList.contains('app-failed')) return;
  settled = true;
  removeLoading();
  document.documentElement.classList.add('app-failed');
  const box = $('#load-error');
  const tpl = $('#load-error-content');
  if (!box || !tpl) return;
  // Shown first, then given the alert role and filled, so the inserted message is announced once.
  box.hidden = false;
  box.setAttribute('role', 'alert');
  box.replaceChildren(tpl.content.cloneNode(true));
  box.querySelector('.app-reload')?.addEventListener('click', () => location.reload());
}

setupTheme();
setupNavCue();
showLoading();

// If the application module (or one of its imports) could not load or evaluate, app.js never reports that
// it started. Module scripts have run by the window's load event, so the failure is reported then.
addEventListener('load', () => {
  if (!started) showFailure(new Error('The application module did not start.'));
});
