// The browser's coverage evaluator (web/js/coverage.js) against the Python reference evaluator
// (analysis.coverage.assess) on 2,310 synthetic profiles, and the classification of the boundary cases.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { assess, limitations, labStatus, pairStatus, canonicalValue, pairKey, GLUCOSE, HBA1C } from '../../web/js/coverage.js';
import { DEFAULT_PROFILE } from '../../web/js/models.js';

const json = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url)));
const cov = json('../../web/data/coverage.json');
const fixture = json('../fixtures/coverage_cases.json');
const at = (o) => ({ ...DEFAULT_PROFILE, ...o });

test('JavaScript coverage equals the Python reference on every fixture profile', () => {
  assert.equal(fixture.cases.length, 2310);
  for (const c of fixture.cases) {
    const a = assess(cov, c.input);
    for (const f of [GLUCOSE, HBA1C]) {
      const { value, ...rest } = a[f];
      if (rest.isolated === undefined && c.expected[f].isolated === undefined) delete rest.isolated;
      assert.deepEqual(rest, c.expected[f], `${JSON.stringify(c.input)} ${f}`);
    }
    for (const f of ['age', 'bmi', 'combination']) assert.equal(a[f], c.expected[f], `${JSON.stringify(c.input)} ${f}`);
    assert.deepEqual(a.pair, c.expected.pair, `${JSON.stringify(c.input)} pair`);
  }
});

test('the approved default profile has no coverage limitation', () => {
  assert.deepEqual(DEFAULT_PROFILE, { gender: 'Female', age: 42, bmi: 26.5, HbA1c_level: 5.7, blood_glucose_level: 140,
    smoking_history: 'No Info', hypertension: 0, heart_disease: 0 });
  const a = assess(cov, DEFAULT_PROFILE);
  assert.deepEqual(a, { [GLUCOSE]: { status: 'observed', isolated: false, value: 140 }, [HBA1C]: { status: 'observed', isolated: false, value: 5.7 },
    age: 'supported', bmi: 'supported', combination: 'well represented',
    pair: { hba1c_recorded: true, glucose_recorded: true, recorded_together: true, records: 489 } });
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

// ---------- I5B: exact HbA1c x blood-glucose pairs ----------

const HV = cov.lab[HBA1C].values;
const GV = cov.lab[GLUCOSE].values;

test('canonical laboratory values are exact, lossless strings shared with Python', () => {
  assert.equal(canonicalValue(140), '140');
  assert.equal(canonicalValue(6.6), '6.6');
  assert.equal(canonicalValue(7.0), '7');
  assert.equal(canonicalValue(158.0000000001), '158.0000000001');
  assert.equal(canonicalValue(6.65), '6.65');
  assert.equal(pairKey(6.6, 140), '6.6|140');
  assert.throws(() => canonicalValue(NaN));
  assert.throws(() => canonicalValue(1e-7));
  // Every exported key is the canonical form of two recorded values, and the keys are unique and sorted.
  const keys = Object.keys(cov.pairs.counts);
  const all = HV.flatMap((h) => GV.map((g) => pairKey(h, g)));
  assert.ok(keys.every((k) => all.includes(k)));
  assert.deepEqual(keys, all.filter((k) => keys.includes(k)));
});

test('the pair export: 269 recorded pairs over 76,902 training records, no outcomes', () => {
  assert.deepEqual(Object.keys(cov.pairs).sort(), ['counts', 'key', 'small_count']);
  const counts = Object.values(cov.pairs.counts);
  assert.equal(counts.length, 269);
  assert.equal(HV.length * GV.length - counts.length, 55);
  assert.ok(counts.every((n) => (Number.isInteger(n) && n >= 10) || n === '<10'));
  assert.equal(counts.reduce((a, n) => a + n, 0), 76902);
  assert.equal(Math.min(...counts), 27);
});

test('every selectable HbA1c x glucose combination gets the exact joint-support lookup', () => {
  // The form: HbA1c 3.5–9.0 in steps of 0.1 (slider to 8.8, number box to 9.0); glucose 80–300 in steps of 1.
  const hs = Array.from({ length: 56 }, (_, i) => Math.round((3.5 + i / 10) * 10) / 10);
  const gs = Array.from({ length: 221 }, (_, i) => 80 + i);
  let together = 0; let joint = 0; let single = 0;
  for (const h of hs) for (const g of gs) {
    const s = pairStatus(cov, h, g);
    const hr = HV.includes(h); const gr = GV.includes(g);
    assert.equal(s.hba1c_recorded, hr, `${h}`); assert.equal(s.glucose_recorded, gr, `${g}`);
    const n = cov.pairs.counts[`${h}|${g}`];
    assert.equal(s.recorded_together, n !== undefined, `${h}|${g}`);
    assert.equal(s.records, n ?? null);
    if (s.recorded_together) { together++; assert.ok(hr && gr); } else if (hr && gr) joint++; else single++;
    // The existing individual statuses agree with the exact lookup on every form value.
    assert.equal(['observed', 'sparse value'].includes(labStatus(cov, HBA1C, h).status), hr);
    assert.equal(['observed', 'sparse value'].includes(labStatus(cov, GLUCOSE, g).status), gr);
  }
  assert.deepEqual([hs.length * gs.length, together, joint, single], [12376, 269, 55, 12052]);
});

// The 55 never-observed recorded-value pairs, exactly as listed in I3 table T13f (re-derived from the
// training partition in I5B and identical): each joins an all-positive value of one measurement with an
// all-negative value of the other.
const I3_NEVER = [
  '3.5|220', '3.5|240', '3.5|260', '3.5|280', '3.5|300', '4|220', '4|240', '4|260',
  '4|280', '4|300', '4.5|220', '4.5|240', '4.5|260', '4.5|280', '4.5|300', '4.8|220',
  '4.8|240', '4.8|260', '4.8|280', '4.8|300', '5|220', '5|240', '5|260', '5|280',
  '5|300', '6.8|80', '6.8|85', '6.8|90', '6.8|100', '6.8|158', '7|80', '7|85',
  '7|90', '7|100', '7|158', '7.5|80', '7.5|85', '7.5|90', '7.5|100', '7.5|158',
  '8.2|80', '8.2|85', '8.2|90', '8.2|100', '8.2|158', '8.8|80', '8.8|85', '8.8|90',
  '8.8|100', '8.8|158', '9|80', '9|85', '9|90', '9|100', '9|158',
];

test('the 55 never-observed pairs are exactly the boundary conflicts found in I3', () => {
  const never = HV.flatMap((h) => GV.map((g) => [h, g])).filter(([h, g]) => !pairStatus(cov, h, g).recorded_together).map(([h, g]) => pairKey(h, g));
  assert.deepEqual(never.sort(), [...I3_NEVER].sort());
  for (const k of ['6.6|140', '7|140', '9|280', '4|90', '5.7|140']) assert.ok(!never.includes(k), k);
});

test('pair lookup never rounds or snaps an input to a recorded value', () => {
  assert.deepEqual(pairStatus(cov, 6.65, 140), { hba1c_recorded: false, glucose_recorded: true, recorded_together: false, records: null });
  assert.deepEqual(pairStatus(cov, 6.6, 140.4), { hba1c_recorded: true, glucose_recorded: false, recorded_together: false, records: null });
  assert.equal(pairStatus(cov, 6.6, 158.0000000001).glucose_recorded, false);
  assert.equal(pairStatus(cov, 6.6, 140).records, 501);
});

// I5B correction U3: the individual laboratory lookup uses exact-value membership, like the pair lookup.
// The adjacent doubles of a recorded value, and values within the former 1e-9 tolerance, are not recorded.
function adjacent(x, dir) {
  const v = new DataView(new ArrayBuffer(8));
  v.setFloat64(0, x);
  v.setBigUint64(0, v.getBigUint64(0) + (x > 0 ? 1n : -1n) * BigInt(dir));
  return v.getFloat64(0);
}
const recordedNow = (f, x) => ['observed', 'sparse value'].includes(labStatus(cov, f, x).status);
const FORMER_TOLERANCE = [1e-12, 1e-10, 5e-10, 9e-10, 9.9e-10];

test('exactly recorded laboratory values are recorded in every view', () => {
  for (const [f, values] of [[HBA1C, HV], [GLUCOSE, GV]]) for (const v of values) {
    const s = labStatus(cov, f, v);
    assert.ok(recordedNow(f, v), `${f} ${v}`);
    assert.equal(s.value, v, `${f} ${v}: the input itself, never another value`);
    const ps = f === HBA1C ? pairStatus(cov, v, 140) : pairStatus(cov, 5.7, v);
    assert.equal(f === HBA1C ? ps.hba1c_recorded : ps.glucose_recorded, true, `${f} ${v}: pair view`);
  }
});

test('ordinary unrecorded values lie in the gap between their neighbouring recorded values', () => {
  for (const [f, x, lo, hi] of [[GLUCOSE, 156, 155, 158], [GLUCOSE, 180, 160, 200], [GLUCOSE, 140.4, 140, 145], [HBA1C, 6.65, 6.6, 6.8], [HBA1C, 5.75, 5.7, 5.8]]) {
    const s = labStatus(cov, f, x);
    assert.deepEqual([s.lo, s.hi], [lo, hi], `${f} ${x}`);
    assert.ok(!recordedNow(f, x), `${f} ${x}`);
  }
});

test('values immediately above and below a recorded value, and within the former 1e-9 tolerance, are not recorded', () => {
  for (const [f, values] of [[HBA1C, HV], [GLUCOSE, GV]]) values.forEach((v, i) => {
    const near = [adjacent(v, -1), adjacent(v, 1), ...FORMER_TOLERANCE.flatMap((d) => [v - d, v + d])];
    for (const x of near) {
      assert.notEqual(x, v);
      const s = labStatus(cov, f, x);
      const where = `${f} ${v}: ${x}`;
      assert.ok(!recordedNow(f, x), where);
      assert.equal(s.value, undefined, `${where}: never moved to the recorded value`);
      // Neighbouring-value and gap detection: the gap beside v, or outside the recorded range at the ends.
      if (x < v) assert.deepEqual(i === 0 ? s : [s.lo, s.hi], i === 0 ? { status: 'outside' } : [values[i - 1], v], where);
      else assert.deepEqual(i === values.length - 1 ? s : [s.lo, s.hi], i === values.length - 1 ? { status: 'outside' } : [v, values[i + 1]], where);
      // Individual, joint and detailed views agree.
      const p = f === HBA1C ? at({ [HBA1C]: x, [GLUCOSE]: 140 }) : at({ [GLUCOSE]: x });
      const ps = pairStatus(cov, p[HBA1C], p[GLUCOSE]);
      assert.equal(f === HBA1C ? ps.hba1c_recorded : ps.glucose_recorded, false, `${where}: pair view`);
      assert.equal(ps.recorded_together, false, `${where}: pair view`);
      const lim = limitations(cov, p).filter((l) => l.feature === f);
      assert.equal(lim.length, 1, `${where}: one limitation for the input`);
      assert.ok(['between', 'transition', 'unsupported'].includes(lim[0].kind), `${where}: ${lim[0].kind}`);
      if (lim[0].kind !== 'unsupported') assert.deepEqual([lim[0].lo, lim[0].hi], [s.lo, s.hi], `${where}: details name the gap`);
    }
  });
  // The case that motivated the correction: 158 is recorded and isolated; 158.0000000001 is not 158.
  assert.deepEqual(labStatus(cov, GLUCOSE, 158.0000000001), { status: 'beside isolated value', lo: 158, hi: 159 });
  assert.deepEqual(limitations(cov, at({ [GLUCOSE]: 158.0000000001 })).map((l) => [l.kind, l.lo, l.hi]), [['between', 158, 159]]);
  assert.deepEqual(limitations(cov, at({ [GLUCOSE]: 158 })).map((l) => l.kind), ['isolated']);
});

test('individual, joint and detailed coverage agree on every fixture profile and every form value', () => {
  const check = (p, where) => {
    const a = assess(cov, p);
    const lim = limitations(cov, p);
    for (const [f, flag] of [[HBA1C, a.pair.hba1c_recorded], [GLUCOSE, a.pair.glucose_recorded]]) {
      assert.equal(recordedNow(f, p[f]), flag, `${where} ${f}`);
      const kinds = lim.filter((l) => l.feature === f).map((l) => l.kind);
      if (flag) assert.ok(kinds.every((k) => ['isolated', 'sparse'].includes(k)), `${where} ${f}: ${kinds}`);
      else assert.ok(kinds.length === 1 && ['between', 'transition', 'unsupported'].includes(kinds[0]), `${where} ${f}: ${kinds}`);
    }
    if (a.pair.recorded_together) assert.ok(a.pair.hba1c_recorded && a.pair.glucose_recorded, where);
  };
  for (const c of fixture.cases) check(at(c.input), JSON.stringify(c.input));
  for (const h of Array.from({ length: 56 }, (_, i) => Math.round((3.5 + i / 10) * 10) / 10)) check(at({ [HBA1C]: h }), `HbA1c ${h}`);
  for (let g = 80; g <= 300; g++) check(at({ [GLUCOSE]: g }), `glucose ${g}`);
});

test('existing selectable form values keep their recorded status under exact matching', () => {
  // Every recorded value is a form value (HbA1c in steps of 0.1, glucose in steps of 1), and every form
  // value computed the way the form computes it is recorded exactly when it equals a recorded value.
  const hs = Array.from({ length: 56 }, (_, i) => Math.round((3.5 + i / 10) * 10) / 10);
  const gs = Array.from({ length: 221 }, (_, i) => 80 + i);
  for (const v of HV) assert.ok(hs.includes(v), `${v}`);
  for (const v of GV) assert.ok(gs.includes(v), `${v}`);
  assert.deepEqual(hs.filter((h) => recordedNow(HBA1C, h)), HV);
  assert.deepEqual(gs.filter((g) => recordedNow(GLUCOSE, g)), GV);
  // The form's typed values pass through parseFloat unchanged, so "6.6" and "158" are the recorded doubles.
  assert.ok(recordedNow(HBA1C, parseFloat('6.6')) && recordedNow(GLUCOSE, parseFloat('158')));
});
