import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { predictLR, predictRF, vectorize, clampInput } from '../../web/js/models.js';

const load = (n) => JSON.parse(readFileSync(new URL(`../../web/data/${n}`, import.meta.url)));
const lr = load('model_lr.json');
const rf = load('model_rf.json');
const parity = load('parity.json');

test('LR matches Python on all parity cases', () => {
  for (const c of parity) {
    const p = predictLR(lr, vectorize(lr.features, c.input));
    assert.ok(Math.abs(p - c.lr) < 1e-6, `lr ${p} vs ${c.lr}`);
  }
});

test('RF matches Python on all parity cases', () => {
  for (const c of parity) {
    const p = predictRF(rf, vectorize(rf.features, c.input));
    assert.ok(Math.abs(p - c.rf) < 1e-6, `rf ${p} vs ${c.rf}`);
  }
});

test('clampInput handles empty, NaN and out-of-range', () => {
  const r = { min: 10, max: 95, mean: 27.3 };
  assert.equal(clampInput('', r), 27.3);
  assert.equal(clampInput('abc', r), 27.3);
  assert.equal(clampInput(999, r), 95);
  assert.equal(clampInput('-5', r), 10);
  assert.equal(clampInput('30.5', r), 30.5);
});

test('vectorize encodes raw gender and smoking values', () => {
  const x = vectorize(lr.features, {
    gender: 'Male', smoking_history: 'former', age: 50, hypertension: 1, heart_disease: 0,
    bmi: 30, HbA1c_level: 6.5, blood_glucose_level: 150,
  });
  const at = (f) => x[lr.features.indexOf(f)];
  assert.equal(at('gender_male'), 1);
  assert.equal(at('smoking_former'), 1);
  for (const f of lr.features.filter((f) => f.startsWith('smoking_') && f !== 'smoking_former')) {
    assert.equal(at(f), 0);
  }
  assert.equal(at('bmi'), 30);
});

import { explainLR, stepAlign } from '../../web/js/models.js';

test('explainLR never names a smoking category', () => {
  for (const s of ['never', 'former', 'current', 'not current', 'ever', 'No Info']) {
    const x = vectorize(lr.features, { gender: 'Female', smoking_history: s, age: 42, hypertension: 0,
      heart_disease: 0, bmi: 27.3, HbA1c_level: 5.5, blood_glucose_level: 138 });
    const names = explainLR(lr, x);
    assert.ok(names.every((f) => !f.startsWith('smoking_')), `${s}: ${names}`);
  }
});

test('explainLR names HbA1c for a high reading', () => {
  const x = vectorize(lr.features, { gender: 'Female', smoking_history: 'never', age: 42, hypertension: 0,
    heart_disease: 0, bmi: 27.3, HbA1c_level: 8.5, blood_glucose_level: 138 });
  assert.equal(explainLR(lr, x)[0], 'HbA1c_level');
});

test('stepAlign gives step-aligned slider bounds and start', () => {
  const r = stepAlign({ min: 0.08, max: 80, p01: 1.08, p99: 80, mean: 41.8, step: 1 });
  assert.deepEqual([r.lo, r.hi, r.start], [1, 80, 42]);
  const b = stepAlign({ min: 10.01, max: 95.69, p01: 14.55, p99: 48.79, mean: 27.3, step: 0.1 });
  assert.equal(b.lo, 14.5);
  assert.equal(b.start, 27.3);
  assert.ok(Math.abs(((b.start - b.lo) / 0.1) - Math.round((b.start - b.lo) / 0.1)) < 1e-9);
});

test('clampInput treats overflowing numbers as out of range', () => {
  const r = { min: 10, max: 95, mean: 27.3 };
  assert.equal(clampInput('1e400', r), 95);
  assert.equal(clampInput('-1e400', r), 10);
});

// ---------- audit scenarios and category boundaries ----------

const scenarios = JSON.parse(readFileSync(new URL('../fixtures/model_scenarios.json', import.meta.url))).cases;
const prior = load('summary.json').positive_rate;
// Leaf values are exported with 8 decimals, so the forest can differ from scikit-learn by ~1e-10.
const RF_TOLERANCE = 1e-9;
const LR_TOLERANCE = 1e-12;
const label = (c) => `HbA1c ${c.input.HbA1c_level}, glucose ${c.input.blood_glucose_level}`;

test('the four reported scenarios use the page defaults, including smoking "No info"', () => {
  const reported = scenarios.filter((c) => c.reported);
  assert.deepEqual(reported.map((c) => [c.input.HbA1c_level, c.input.blood_glucose_level]),
    [[6, 210], [6, 211], [6.7, 210], [6.8, 210]]);
  for (const c of reported) {
    assert.equal(c.input.smoking_history, 'No Info');
    const x = vectorize(rf.features, c.input);
    assert.ok(rf.features.filter((f) => f.startsWith('smoking_')).every((f) => x[rf.features.indexOf(f)] === 0));
  }
});

test('JS reproduces scikit-learn exactly on the reported and threshold-adjacent scenarios', () => {
  for (const c of scenarios) {
    const x = vectorize(rf.features, c.input);
    assert.deepEqual(x, c.features, `${label(c)}: feature vector`);
    const pRF = predictRF(rf, x);
    const pLR = predictLR(lr, vectorize(lr.features, c.input));
    assert.ok(Math.abs(pRF - c.rf) < RF_TOLERANCE, `${label(c)}: RF ${pRF} vs ${c.rf}`);
    assert.ok(Math.abs(pLR - c.lr) < LR_TOLERANCE, `${label(c)}: LR ${pLR} vs ${c.lr}`);
  }
});

test('changing glucose or HbA1c changes only that feature', () => {
  const base = scenarios.find((c) => c.input.HbA1c_level === 6 && c.input.blood_glucose_level === 210);
  for (const c of scenarios) {
    const diff = c.features.map((v, i) => (v !== base.features[i] ? rf.features[i] : null)).filter(Boolean);
    assert.ok(diff.every((f) => f === 'HbA1c_level' || f === 'blood_glucose_level'), `${label(c)}: ${diff}`);
  }
});

// The estimate categories the page showed before Phase I5A (Moderate from 2x and High from 5x the
// dataset's positive-label rate). The page no longer shows categories; this historical definition is kept
// here only so the recorded scenario outputs below stay checked exactly as before.
const historicalBand = (p, base) => (p >= 5 * base ? 'High' : p >= 2 * base ? 'Moderate' : 'Low');

test('the reported scenarios fall in the expected (historical) categories', () => {
  const riskBand = historicalBand;
  const at = (h, g) => scenarios.find((c) => c.input.HbA1c_level === h && c.input.blood_glucose_level === g);
  const bands = (key) => [[6, 210], [6, 211], [6.7, 210], [6.8, 210]].map(([h, g]) => riskBand(at(h, g)[key], prior));
  // As originally reported, on the historical depth-7 forest.
  assert.deepEqual(bands('rf_depth7'), ['Low', 'High', 'Low', 'High']);
  // The published models.
  assert.deepEqual(bands('rf'), ['Low', 'High', 'Low', 'High']);
  assert.deepEqual(bands('lr'), ['Moderate', 'Moderate', 'High', 'High']);
  assert.deepEqual(bands('gam'), ['High', 'High', 'High', 'High']);
});

test('no scale or category percentages are hard-coded in the page code', () => {
  const src = ['js/predictor.js', 'styles.css']
    .map((f) => readFileSync(new URL(`../../web/${f}`, import.meta.url), 'utf8')).join('\n');
  assert.doesNotMatch(src, /width:\s*(40|30|17\.6\d*|26\.4\d*|55\.9\d*|44\.1\d*)%/);
  assert.doesNotMatch(src, /\b0?\.(176|441)\b|\b(17\.6|44\.1)\b/);
});

// ---------- displayed percentages (Phase I5A) ----------
import { estimateParts, disagreement } from '../../web/js/models.js';

// The page's text for an estimate, with a decimal point (the Greek page swaps it for a comma).
const shown = (p) => { const e = estimateParts(p); return `${e.prefix}${e.percent.toFixed(e.digits)}%`; };

test('exact 0 and exact 1 are shown as 0% and 100% and marked as exact outputs', () => {
  assert.equal(shown(0), '0%');
  assert.equal(shown(1), '100%');
  assert.equal(estimateParts(0).exact, true);
  assert.equal(estimateParts(1).exact, true);
  assert.equal(shown(-0), '0%'); // -0 === 0
});

test('outputs near 0 or 1 are never shown as 0% or 100%', () => {
  for (const p of [Number.MIN_VALUE, 1e-300, 1e-12, 8.004876026722123e-8, 0.000017863505873568226, 0.00005, 0.0000999999]) {
    assert.equal(shown(p), '<0.01%', `p = ${p}`);
    assert.equal(estimateParts(p).exact, false);
  }
  const below1 = 1 - Number.EPSILON / 2; // the largest double below 1
  for (const p of [below1, 1 - 1e-12, 0.99999964, 0.99995, 0.9999000001]) {
    assert.equal(shown(p), '>99.99%', `p = ${p}`);
    assert.equal(estimateParts(p).exact, false);
  }
});

test('formatting boundaries: 0.0001 and 0.9999 are shown with two decimals, everything else rounds normally', () => {
  assert.equal(shown(0.0001), '0.01%');
  assert.equal(shown(0.9999), '99.99%');
  assert.equal(shown(0.00014), '0.01%');
  assert.equal(shown(0.000151), '0.02%');
  assert.equal(shown(0.99985), '99.99%');
  assert.equal(shown(0.0652155526), '6.52%');
  assert.equal(shown(0.2129652500), '21.30%');
  assert.equal(shown(0.8645560847), '86.46%');
  assert.equal(shown(0.5), '50.00%');
  assert.equal(shown(0.0882), '8.82%');
  // The former category edges are ordinary values now: plain rounding, no category-preserving rule
  // (before I5A these were shown as 17.63% and 44.09% to stay below the edge).
  assert.equal(shown(2 * prior - 0.00001), '17.64%');
  assert.equal(shown(5 * prior - 0.00001), '44.10%');
});

test('every shown value is within half a hundredth of a percent of the output and stays inside (0%, 100%)', () => {
  for (let k = 1; k < 200000; k++) {
    const p = k / 200000;
    const e = estimateParts(p);
    if (e.prefix) continue;
    assert.ok(Math.abs(e.percent - p * 100) <= 0.005 + 1e-9, `p = ${p}`);
    assert.ok(e.percent >= 0.01 && e.percent <= 99.99, `p = ${p}`);
  }
});

test('the formatter has no tolerance: only exactly 0 and exactly 1 are exact', () => {
  const src = readFileSync(new URL('../../web/js/models.js', import.meta.url), 'utf8');
  const body = src.slice(src.indexOf('export function estimateParts'), src.indexOf('export function disagreement'));
  assert.match(body, /p === 0/);
  assert.match(body, /p === 1/);
  assert.doesNotMatch(body, /EPSILON|toFixed|Math\.(min|max)\(/);
});

test('model disagreement is computed from the unrounded outputs, in percentage points', () => {
  assert.equal(disagreement({ a: 0.3, b: 0.3, c: 0.3 }), 0);
  assert.equal(disagreement({ a: 0, b: 1, c: 0.5 }), 100);
  // The default profile's recorded outputs (I5A-0): 1.79 percentage points.
  const d = disagreement({ lr: 0.004560753441327677, rf: 0.02243394006666668, gam: 0.015878171731557367 });
  assert.ok(Math.abs(d - 1.7873186625339001) < 1e-12);
  // Not from the rounded text: 0.00004 and 0.00006 are both shown as "<0.01%" / "0.01%", but differ by 0.002 points.
  assert.ok(Math.abs(disagreement({ a: 0.00004, b: 0.00006 }) - 0.002) < 1e-12);
  // HbA1c 7.0, glucose 140: LR 8.23%, RF exactly 100%, GAM 97.51% → 91.77 points.
  assert.ok(Math.abs(disagreement({ lr: 0.0823426330963379, rf: 1, gam: 0.9750670106043116 }) - 91.7657366903662) < 1e-9);
});

// I5B: how a disagreement is displayed. Exactly zero -> 0.00; positive but below 0.01 -> <0.01; otherwise
// two decimals. No tolerance or epsilon: only an exact zero is shown as 0.00.
import { disagreementParts } from '../../web/js/models.js';

test('disagreement display: exact zero, tiny positive differences, the 0.01 boundary and ordinary values', () => {
  const show = (g) => { const d = disagreementParts(g); return `${d.prefix}${d.value.toFixed(2)}`; };
  assert.equal(show(0), '0.00');
  assert.equal(show(disagreement({ a: 0.25, b: 0.25, c: 0.25 })), '0.00');
  assert.equal(show(Number.MIN_VALUE), '<0.01');
  assert.equal(show(1e-12), '<0.01');
  assert.equal(show(0.0018), '<0.01');
  assert.equal(show(0.004999), '<0.01');
  assert.equal(show(0.005), '<0.01'); // would round to 0.01, but is below it
  assert.equal(show(0.0099999), '<0.01');
  assert.equal(show(0.01), '0.01');
  assert.equal(show(0.0100001), '0.01');
  assert.equal(show(0.011), '0.01');
  assert.equal(show(1.79), '1.79');
  assert.equal(show(91.7657366903662), '91.77');
  assert.equal(show(100), '100.00');
  // The I5A scenario 4.0/90: raw outputs differ by about 0.0018 points, which is not zero.
  const g = disagreement({ lr: 0.0000171, rf: 0, gam: 0.0000143 });
  assert.ok(g > 0 && g < 0.01); assert.equal(show(g), '<0.01');
  // Only the shown number changes; ordinary values pass through unchanged (the page keeps the raw value in
  // data-value, checked in predictor-three.test.mjs).
  assert.equal(disagreementParts(0.0018).value, 0.01);
  assert.equal(disagreementParts(0.37).value, 0.37);
});
