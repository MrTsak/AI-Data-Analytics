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
  const bands = (key) => [[6, 210], [6, 211], [6.7, 210], [6.8, 210]].map(([h, g]) => riskBand(at(h, g)[key], prior));
  // As originally reported, on the historical depth-7 forest.
  assert.deepEqual(bands('rf_depth7'), ['Low', 'High', 'Low', 'High']);
  // The published models.
  assert.deepEqual(bands('rf'), ['Low', 'High', 'Low', 'High']);
  assert.deepEqual(bands('lr'), ['Moderate', 'Moderate', 'High', 'High']);
  assert.deepEqual(bands('gam'), ['High', 'High', 'High', 'High']);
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

// ---------- displayed percentages ----------
import { displayPercent } from '../../web/js/models.js';

const shown = (p) => {
  const { prefix, hundredths } = displayPercent(p, prior);
  return `${prefix}${(hundredths / 100).toFixed(2)}%`;
};
const shownBand = (p) => {
  const { hundredths } = displayPercent(p, prior);
  return riskBand(hundredths / 10000, prior);
};

test('estimates are shown with two decimals', () => {
  assert.equal(shown(0.0652155526), '6.52%');
  assert.equal(shown(0.2129652500), '21.30%');
  assert.equal(shown(0.8645560847), '86.46%');
  assert.equal(shown(0.5), '50.00%');
  assert.equal(shown(0.000049), '<0.01%');
  assert.equal(shown(0.00005), '0.01%');
  assert.equal(shown(0.99994), '99.99%');
  assert.equal(shown(0.99995), '>99.99%');
  assert.equal(shown(1), '>99.99%');
  assert.equal(shown(0), '<0.01%');
});

test('values just below, at and just above each category edge are shown in their own category', () => {
  const edges = bandEdges(prior);
  const cases = [];
  for (const band of ['Moderate', 'High']) {
    const e = edges[band];
    const ulp = Math.max(Number.EPSILON * e, Number.MIN_VALUE);
    cases.push(
      [e - 0.00004, 'below, would round up to the edge'],
      [e - 0.000005, 'below, would round up to the edge'],
      [e - ulp, 'immediately below'],
      [e, 'at'],
      [e + ulp, 'immediately above'],
      [e + 0.000004, 'above'],
      [e + 0.00006, 'above, rounds up'],
    );
  }
  for (const [p, what] of cases) {
    assert.equal(shownBand(p), riskBand(p, prior), `${p} (${what}) shown as ${shown(p)}`);
    const { hundredths } = displayPercent(p, prior);
    assert.ok(Math.abs(hundredths / 100 - p * 100) <= 0.01 + 1e-9, `${p} shown as ${shown(p)}`);
  }
  // With this dataset's rate (8.82%) the edges are 17.64% and 44.10%.
  assert.equal(shown(edges.Moderate - 0.00001), '17.63%');
  assert.equal(shown(edges.Moderate), '17.64%');
  assert.equal(shown(edges.Moderate + 0.00001), '17.64%');
  assert.equal(shown(edges.High - 0.00001), '44.09%');
  assert.equal(shown(edges.High), '44.10%');
  assert.equal(shown(edges.High + 0.00001), '44.10%');
});

test('the shown value never leaves its category and stays within 0.01 percentage points', () => {
  for (let k = 0; k <= 200000; k++) {
    const p = k / 200000;
    const { prefix, hundredths } = displayPercent(p, prior);
    if (prefix) continue;
    assert.equal(shownBand(p), riskBand(p, prior), `p = ${p}`);
    assert.ok(Math.abs(hundredths / 100 - p * 100) < 0.01 + 1e-9, `p = ${p}`);
  }
});
