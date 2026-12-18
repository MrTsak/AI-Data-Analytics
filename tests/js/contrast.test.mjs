import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const css = readFileSync(new URL('../../web/styles.css', import.meta.url), 'utf8');
const lum = (hex) => {
  const c = hex.match(/\w\w/g).map((h) => parseInt(h, 16) / 255)
    .map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
};
const ratio = (a, b) => { const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); };

test('data colours (--neg, --mid, --pos) meet 4.5:1 on the panel surface in both themes', () => {
  const blocks = [...css.matchAll(/--surface:\s*(#\w{6})[\s\S]*?(?=\}|$)/g)].map((m) => m[0]);
  assert.ok(blocks.length >= 2);
  for (const block of blocks) {
    const surface = block.match(/--surface:\s*(#\w{6})/)[1];
    for (const v of ['--neg', '--mid', '--pos']) {
      const m = block.match(new RegExp(`${v}:\\s*(#\\w{6})`));
      if (m) assert.ok(ratio(m[1], surface) >= 4.5, `${v} ${m[1]} on ${surface}: ${ratio(m[1], surface).toFixed(2)}`);
    }
  }
});

// Model shapes and card borders are graphics, so they need 3:1 against everything they sit on: the
// cards and the neutral scale track (--surface-2) and the panel (--surface). Phase I5A: the scale has no
// category tints any more.
test('model identity colours meet 3:1 on the rows, the panel and the neutral scale in both themes', () => {
  const varIn = (block, name) => block.match(new RegExp(`${name}:\\s*(#\\w{6})`))?.[1];
  const light = css.slice(0, css.indexOf('@media (prefers-color-scheme: dark)'));
  const darkBlock = css.match(/:root\[data-theme="dark"\] \{[^}]*--surface:[^}]*\}/)[0];
  const modelLight = css.match(/:root \{ --m-lr[^}]*\}/)[0];
  const modelDark = css.match(/:root\[data-theme="dark"\] \{ --m-lr[^}]*\}/)[0];
  assert.match(css, /\.scale-track \{[^}]*background: var\(--surface-2\)/, 'the scale track is the neutral --surface-2');
  for (const [theme, tokens, models] of [['light', light, modelLight], ['dark', darkBlock, modelDark]]) {
    const grounds = { surface: varIn(tokens, '--surface'), 'surface-2 (cards and scale)': varIn(tokens, '--surface-2') };
    for (const m of ['--m-lr', '--m-rf', '--m-gam']) {
      const c = varIn(models, m);
      assert.ok(c, `${theme} ${m} defined`);
      for (const [where, bg] of Object.entries(grounds)) assert.ok(ratio(c, bg) >= 3, `${theme} ${m} ${c} on ${where} ${bg}: ${ratio(c, bg).toFixed(2)}`);
    }
    // The estimate figures, roles and the reference line use the neutral text colours (4.5:1 for text).
    for (const ink of ['--ink', '--ink-soft']) {
      for (const [where, bg] of Object.entries(grounds)) assert.ok(ratio(varIn(tokens, ink), bg) >= 4.5, `${theme} ${ink} on ${where}`);
    }
  }
});
