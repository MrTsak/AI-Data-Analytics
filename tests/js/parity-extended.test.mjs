// JavaScript against the reference predictions on 3,277 synthetic inputs and the 198 published parity cases,
// for all three models (scikit-learn for Logistic Regression and Random Forest; the Python reference
// implementation, MonoRampGAM in analysis/gam.py, for the GAM), using the dashboard's own evaluators
// (web/js/models.js). The isolated GAM evaluator in
// gam-reference.mjs is kept as an independent check: the production evaluator must agree with it exactly.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { predictLR, predictRF, predictGAM, gamLogit, vectorize } from '../../web/js/models.js';
import * as reference from './gam-reference.mjs';
import { PARITY_CHECKS } from '../../web/js/checks.js';

const json = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url)));
const model = { lr: json('../../web/data/model_lr.json'), rf: json('../../web/data/model_rf.json'), gam: json('../../web/data/model_gam.json') };
const fixture = json('../fixtures/parity_extended.json');
const parity = json('../../web/data/parity.json');
const predict = { lr: predictLR, rf: predictRF, gam: predictGAM };
// The 198 published parity cases use an absolute predicted-probability difference bound of 1e-6.
// The extended parity cases use model-specific absolute predicted-probability tolerances of 1e-12 for
// Logistic Regression and GAM, and 1e-8 for Random Forest (the forest's leaves carry 8 decimals).
// The page states these tolerances and counts (K16), so they are defined once, in web/js/checks.js.
const TOLERANCE = PARITY_CHECKS.tolerance;

for (const key of ['lr', 'rf', 'gam']) {
  test(`${key}: JavaScript matches the reference predictions on 3,277 synthetic inputs`, () => {
    assert.equal(fixture.x.length, PARITY_CHECKS.extended_cases);
    assert.deepEqual(model[key].features, fixture.features);
    let worst = 0;
    fixture.x.forEach((x, i) => { worst = Math.max(worst, Math.abs(predict[key](model[key], x) - fixture[key][i])); });
    assert.ok(worst < TOLERANCE[key], `largest difference ${worst}`);
  });

  test(`${key}: JavaScript matches the 198 published parity cases`, () => {
    assert.equal(parity.length, PARITY_CHECKS.published_cases);
    for (const c of parity) {
      const p = predict[key](model[key], vectorize(model[key].features, c.input));
      assert.ok(Math.abs(p - c[key]) < 1e-6, `${key} ${p} vs ${c[key]}`);
    }
  });
}

test('GAM: the logit never decreases as glucose or HbA1c rises', () => {
  const m = model.gam;
  const g = m.features.indexOf('blood_glucose_level');
  const h = m.features.indexOf('HbA1c_level');
  for (const x of fixture.x.slice(0, 200)) {
    for (const [i, lo, hi, step] of [[g, 60, 320, 0.5], [h, 3, 9.5, 0.01]]) {
      let prev = -Infinity;
      for (let v = lo; v <= hi; v += step) {
        const z = gamLogit(m, x.map((u, j) => (j === i ? v : u)));
        assert.ok(z >= prev - 1e-12, `feature ${i} at ${v}`);
        prev = z;
      }
    }
  }
});

test('GAM: the production evaluator equals the isolated reference exactly', () => {
  let n = 0;
  for (const x of fixture.x) {
    assert.equal(gamLogit(model.gam, x), reference.gamLogit(model.gam, x));
    assert.equal(predictGAM(model.gam, x), reference.predictGAM(model.gam, x));
    n++;
  }
  for (const c of parity) {
    const x = vectorize(model.gam.features, c.input);
    assert.equal(predictGAM(model.gam, x), reference.predictGAM(model.gam, x));
  }
  assert.equal(n, 3277);
});

test('GAM evaluator source is pure arithmetic', () => {
  for (const file of ['./gam-reference.mjs', '../../web/js/models.js']) {
    const src = readFileSync(new URL(file, import.meta.url), 'utf8');
    for (const banned of ['eval(', 'Function(', 'import(', 'fetch(', 'XMLHttpRequest', 'localStorage', 'innerHTML', 'import ']) {
      assert.ok(!src.includes(banned), `${file}: ${banned}`);
    }
  }
});
