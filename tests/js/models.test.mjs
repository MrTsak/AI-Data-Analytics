import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { predictLR, predictRF, vectorize, riskBand, clampInput } from '../../web/js/models.js';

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

test('riskBand boundaries are relative to the base rate', () => {
  const base = 0.088;
  assert.equal(riskBand(0.17, base), 'Low');
  assert.equal(riskBand(2 * base, base), 'Moderate');
  assert.equal(riskBand(0.43, base), 'Moderate');
  assert.equal(riskBand(5 * base, base), 'High');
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
import { BAND_MULTIPLES, BANDS, bandEdges, bandSegments } from '../../web/js/models.js';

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

test('the reported scenarios fall in the expected categories', () => {
  const at = (h, g) => scenarios.find((c) => c.input.HbA1c_level === h && c.input.blood_glucose_level === g);
  const bands = [[6, 210], [6, 211], [6.7, 210], [6.8, 210]].map(([h, g]) => {
    const c = at(h, g);
    return [riskBand(c.rf, prior), riskBand(c.lr, prior)];
  });
  assert.deepEqual(bands, [['Low', 'Moderate'], ['High', 'Moderate'], ['Low', 'High'], ['High', 'High']]);
});

test('category edges come from one definition and the dataset base rate', () => {
  assert.deepEqual(BANDS, ['Low', 'Moderate', 'High']);
  const edges = bandEdges(prior);
  assert.equal(edges.Low, 0);
  assert.equal(edges.Moderate, BAND_MULTIPLES.Moderate * prior);
  assert.equal(edges.High, BAND_MULTIPLES.High * prior);
  assert.ok(Object.isFrozen(BAND_MULTIPLES) && Object.isFrozen(BANDS));
});

test('values just below, at and just above each edge are categorised consistently', () => {
  const edges = bandEdges(prior);
  const below = (v) => v - Math.max(Number.EPSILON * v, Number.MIN_VALUE);
  for (const [band, lower] of [['Moderate', 'Low'], ['High', 'Moderate']]) {
    const e = edges[band];
    assert.equal(riskBand(below(e), prior), lower, `${band} edge - ε`);
    assert.equal(riskBand(e, prior), band, `${band} edge`);
    assert.equal(riskBand(e + Number.EPSILON, prior), band, `${band} edge + ε`);
  }
  assert.equal(riskBand(0, prior), 'Low');
  assert.equal(riskBand(1, prior), 'High');
});

test('scale segments tile 0–1 and agree with riskBand everywhere', () => {
  const segs = bandSegments(prior);
  assert.deepEqual(segs.map((s) => s.band), BANDS);
  assert.equal(segs[0].from, 0);
  assert.equal(segs.at(-1).to, 1);
  for (let i = 1; i < segs.length; i++) assert.equal(segs[i].from, segs[i - 1].to);
  for (let k = 0; k <= 10000; k++) {
    const p = k / 10000;
    const seg = segs.find((s) => p >= s.from && (p < s.to || s.to === 1));
    assert.equal(seg.band, riskBand(p, prior), `p = ${p}`);
  }
});

test('no scale or category percentages are hard-coded in the page code', () => {
  const src = ['js/predictor.js', 'styles.css']
    .map((f) => readFileSync(new URL(`../../web/${f}`, import.meta.url), 'utf8')).join('\n');
  assert.doesNotMatch(src, /width:\s*(40|30|17\.6\d*|26\.4\d*|55\.9\d*|44\.1\d*)%/);
  assert.doesNotMatch(src, /\b0?\.(176|441)\b|\b(17\.6|44\.1)\b/);
});
