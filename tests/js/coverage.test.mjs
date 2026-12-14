// The browser's coverage evaluator (web/js/coverage.js) against the Python reference evaluator
// (analysis.coverage.assess) on 2,242 synthetic profiles, and the classification of the boundary cases.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { assess, limitations, labStatus, GLUCOSE, HBA1C } from '../../web/js/coverage.js';
import { DEFAULT_PROFILE } from '../../web/js/models.js';

const json = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url)));
const cov = json('../../web/data/coverage.json');
const fixture = json('../fixtures/coverage_cases.json');
const at = (o) => ({ ...DEFAULT_PROFILE, ...o });

test('JavaScript coverage equals the Python reference on every fixture profile', () => {
  assert.equal(fixture.cases.length, 2242);
  for (const c of fixture.cases) {
    const a = assess(cov, c.input);
    for (const f of [GLUCOSE, HBA1C]) {
      const { value, ...rest } = a[f];
      if (rest.isolated === undefined && c.expected[f].isolated === undefined) delete rest.isolated;
      assert.deepEqual(rest, c.expected[f], `${JSON.stringify(c.input)} ${f}`);
    }
    for (const f of ['age', 'bmi', 'combination']) assert.equal(a[f], c.expected[f], `${JSON.stringify(c.input)} ${f}`);
  }
});

test('the approved default profile has no coverage limitation', () => {
  assert.deepEqual(DEFAULT_PROFILE, { gender: 'Female', age: 42, bmi: 26.5, HbA1c_level: 5.7, blood_glucose_level: 140,
    smoking_history: 'No Info', hypertension: 0, heart_disease: 0 });
  const a = assess(cov, DEFAULT_PROFILE);
  assert.deepEqual(a, { [GLUCOSE]: { status: 'observed', isolated: false, value: 140 }, [HBA1C]: { status: 'observed', isolated: false, value: 5.7 },
    age: 'supported', bmi: 'supported', combination: 'well represented' });
  assert.deepEqual(limitations(cov, DEFAULT_PROFILE), []);
});

test('glucose boundaries: recorded endpoints are observed, values inside a gap are not', () => {
  const kind = (g) => limitations(cov, at({ [GLUCOSE]: g })).map((l) => [l.kind, l.lo, l.hi]);
  assert.deepEqual(kind(200), []);
  assert.deepEqual(kind(201), [['transition', 200, 220]]);
  assert.deepEqual(kind(210), [['transition', 200, 220]]);
  assert.deepEqual(kind(211), [['transition', 200, 220]]);
  assert.deepEqual(kind(219), [['transition', 200, 220]]);
  assert.deepEqual(kind(220), []);
  assert.deepEqual(labStatus(cov, GLUCOSE, 200).status, 'observed');
  assert.deepEqual(labStatus(cov, GLUCOSE, 220).status, 'observed');
  // 155 and 159 are ordinary recorded values; 158 is recorded and isolated (none of its 5,398 training
  // records is positive, against 8.0% at 155 and 8.9% at 159): unusual, not missing or sparse.
  assert.deepEqual(kind(155), []);
  assert.deepEqual(kind(159), []);
  assert.deepEqual(kind(158), [['isolated', undefined, undefined]]);
  assert.deepEqual(labStatus(cov, GLUCOSE, 158), { status: 'observed', isolated: true, value: 158 });
  // Between 155 and 158 there are no records; the gap is beside the isolated value, shown as "between".
  assert.deepEqual(kind(156), [['between', 155, 158]]);
  assert.equal(labStatus(cov, GLUCOSE, 156).status, 'beside isolated value');
  assert.deepEqual(kind(110), [['transition', 100, 126]]);
  assert.deepEqual(kind(135), [['between', 130, 140]]);
});

test('HbA1c boundaries', () => {
  const kind = (h) => limitations(cov, at({ [HBA1C]: h })).map((l) => [l.kind, l.lo, l.hi]);
  assert.deepEqual(kind(6.6), []);
  assert.deepEqual(kind(6.7), [['transition', 6.6, 6.8]]);
  assert.deepEqual(kind(6.8), []);
  assert.deepEqual(kind(5.0), []);
  assert.deepEqual(kind(5.5), [['transition', 5.0, 5.7]]);
  assert.deepEqual(kind(5.7), []);
  assert.deepEqual(kind(6.3), [['between', 6.2, 6.5]]);
});

test('sparse and unsupported BMI, including unsupported values inside the recorded range', () => {
  const kind = (b) => limitations(cov, at({ bmi: b })).filter((l) => l.feature === 'bmi').map((l) => l.kind);
  assert.deepEqual(kind(26.5), []);
  assert.deepEqual(kind(10.2), ['unsupported']);
  assert.deepEqual(kind(11.0), ['sparse']);
  assert.deepEqual(kind(55.0), ['sparse']);
  assert.deepEqual(kind(59.1), ['unsupported']); // inside the recorded range (the maximum is 95.69)
  assert.deepEqual(kind(59.2), ['sparse']);
  assert.deepEqual(kind(70.0), ['unsupported']);
  assert.deepEqual(kind(48.0), []);
});

test('poorly represented combinations and several limitations at once', () => {
  const child = limitations(cov, at({ age: 5, bmi: 40, [GLUCOSE]: 280, [HBA1C]: 8.8, hypertension: 1, heart_disease: 1 }));
  assert.deepEqual(child.map((l) => l.kind), ['combination']);
  assert.deepEqual(child[0].bands, { age: 0, bmi: 5, glucose: 2, hba1c: 2, hypertension: 1, heart_disease: 1 });
  const many = limitations(cov, at({ age: 5, bmi: 59.1, [GLUCOSE]: 210, [HBA1C]: 6.7 }));
  assert.deepEqual(many.map((l) => [l.kind, l.feature]), [['transition', GLUCOSE], ['transition', HBA1C], ['unsupported', 'bmi'], ['combination', undefined]]);
  // Individual inputs and the combination are reported separately: a supported input in a poorly
  // represented combination is not itself flagged.
  assert.ok(child.every((l) => !l.feature));
});

test('coverage never depends on gender or smoking history', () => {
  for (const c of fixture.cases.slice(0, 300)) {
    const base = limitations(cov, c.input);
    for (const extra of [{ gender: 'Male' }, { smoking_history: 'current' }]) assert.deepEqual(limitations(cov, { ...c.input, ...extra }), base);
  }
});

test('coverage evaluator source is pure', () => {
  const src = readFileSync(new URL('../../web/js/coverage.js', import.meta.url), 'utf8');
  for (const banned of ['eval(', 'Function(', 'import(', 'fetch(', 'XMLHttpRequest', 'localStorage', 'innerHTML', 'document.']) assert.ok(!src.includes(banned), banned);
});
