// Training-data coverage of one input profile, from web/data/coverage.json (schema coverage-v1, plus the
// exact laboratory pairs added in I5B).
// Pure functions, no DOM: a direct port of the reference evaluator in analysis/coverage.py, checked
// against it in tests/js/coverage.test.mjs. Coverage never changes an input or a model estimate.

export const GLUCOSE = 'blood_glucose_level';
export const HBA1C = 'HbA1c_level';

/** One lab value (glucose or HbA1c): a recorded value, or the gap between two recorded values.
 *  Recorded values are the gap endpoints and are never inside a gap (lo < x < hi). */
export function labStatus(cov, feature, x) {
  const lab = cov.lab[feature];
  const v = lab.values;
  // Exact-value membership (I5B correction U3): a value counts as recorded only when it equals a recorded
  // training value, the same rule as pairStatus. No tolerance, no rounding: any other value inside the
  // recorded range falls in the gap between its two neighbouring recorded values.
  for (const value of v) {
    if (x === value) {
      return { status: lab.sparse_values.includes(value) ? 'sparse value' : 'observed', isolated: lab.isolated_values.includes(value), value };
    }
  }
  if (x < v[0] || x > v.at(-1)) return { status: 'outside' };
  const gap = lab.gaps.find((g) => g.lo < x && x < g.hi);
  return { status: gap.status, lo: gap.lo, hi: gap.hi };
}

/** Canonical decimal string of a laboratory value: JavaScript's shortest round-trip String(x), the same
 *  string as analysis.coverage.canonical_value. Never rounded; values with an exponent form are refused. */
export function canonicalValue(x) {
  if (typeof x !== 'number' || !Number.isFinite(x)) throw new RangeError(`not a finite laboratory value: ${x}`);
  const s = String(Object.is(x, -0) ? 0 : x);
  if (/e/i.test(s)) throw new RangeError(`laboratory value outside the canonical decimal range: ${s}`);
  return s;
}

export const pairKey = (hba1c, glucose) => `${canonicalValue(hba1c)}|${canonicalValue(glucose)}`;

/** Exact joint support of HbA1c and blood glucose: whether each value is a recorded training value,
 *  whether the exact pair occurs in a training record, and in how many (a number, or "<10").
 *  No tolerance and no rounding: an input is never moved to a nearby recorded value. */
export function pairStatus(cov, hba1c, glucose) {
  const recorded = (f, x) => cov.lab[f].values.some((v) => canonicalValue(v) === canonicalValue(x));
  const records = Object.hasOwn(cov.pairs.counts, pairKey(hba1c, glucose)) ? cov.pairs.counts[pairKey(hba1c, glucose)] : null;
  return { hba1c_recorded: recorded(HBA1C, hba1c), glucose_recorded: recorded(GLUCOSE, glucose), recorded_together: records !== null, records };
}

// Python's round(): halves go to the even neighbour (41.5 -> 42, 42.5 -> 42), unlike Math.round.
function roundHalfEven(v) {
  const r = Math.round(v);
  return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

/** Age or BMI: supported, sparse or unsupported, by the training records near the value's grid point. */
export function denseStatus(cov, feature, x) {
  const d = cov.dense[feature];
  const step = d.grid_step;
  const g = roundHalfEven(Math.min(Math.max(roundHalfEven(x / step) * step, d.grid[0]), d.grid[1]) * 10) / 10;
  for (const r of d.runs) if (r.lo - 1e-9 <= g && g <= r.hi + 1e-9) return r.status;
  return 'supported';
}

/** Index of the band [edges[i], edges[i + 1]) that holds x, clamped to the first and last band. */
export function band(x, edges) {
  let i = 0;
  while (i + 1 < edges.length && edges[i + 1] <= x) i++;
  return Math.min(Math.max(i, 0), edges.length - 2);
}

/** The coarse combination cell: age band x BMI band x glucose range x HbA1c range x hypertension x
 *  heart disease. Gender and smoking history are not part of it. */
export function cellBands(layout, p) {
  return {
    age: band(p.age, layout.age_bands),
    bmi: band(p.bmi, layout.bmi_bands),
    glucose: band(p[GLUCOSE], [-Infinity, ...layout.glucose_regimes, Infinity]),
    hba1c: band(p[HBA1C], [-Infinity, ...layout.hba1c_regimes, Infinity]),
    hypertension: p.hypertension ? 1 : 0,
    heart_disease: p.heart_disease ? 1 : 0,
  };
}

export function cellIndex(layout, p) {
  const b = cellBands(layout, p);
  const nb = layout.bmi_bands.length - 1;
  const ng = layout.glucose_regimes.length + 1;
  const nh = layout.hba1c_regimes.length + 1;
  return ((((b.age * nb + b.bmi) * ng + b.glucose) * nh + b.hba1c) * 2 + b.hypertension) * 2 + b.heart_disease;
}

/** The same result as analysis.coverage.assess, for a profile with the form's field names. */
export function assess(cov, p) {
  const cell = cellIndex(cov.combinations.layout, p);
  return {
    [GLUCOSE]: labStatus(cov, GLUCOSE, p[GLUCOSE]),
    [HBA1C]: labStatus(cov, HBA1C, p[HBA1C]),
    age: denseStatus(cov, 'age', p.age),
    bmi: denseStatus(cov, 'bmi', p.bmi),
    combination: cov.combinations.well_represented.includes(cell) ? 'well represented' : 'poorly represented',
    pair: pairStatus(cov, p[HBA1C], p[GLUCOSE]),
  };
}

/** The limitations to report, one per affected input (and one for the combination), each with a kind:
 *  transition, between, isolated, sparse, unsupported or combination. Individual inputs and the
 *  combination are kept separate. Gaps next to an isolated value are reported as "between": no
 *  observations lie inside them, and the data do not change regime there. A lab value outside the
 *  recorded range has no recorded value near it and is reported as unsupported; the form keeps inputs
 *  inside the recorded range, so this does not occur on the page. */
export function limitations(cov, p) {
  const a = assess(cov, p);
  const out = [];
  for (const f of [GLUCOSE, HBA1C]) {
    const s = a[f];
    if (s.status === 'transition') out.push({ kind: 'transition', feature: f, lo: s.lo, hi: s.hi });
    else if (s.status === 'between' || s.status === 'beside isolated value') out.push({ kind: 'between', feature: f, lo: s.lo, hi: s.hi });
    else if (s.status === 'sparse value') out.push({ kind: 'sparse', feature: f });
    else if (s.status === 'outside') out.push({ kind: 'unsupported', feature: f });
    else if (s.isolated) out.push({ kind: 'isolated', feature: f });
  }
  for (const f of ['age', 'bmi']) {
    if (a[f] === 'sparse') out.push({ kind: 'sparse', feature: f });
    else if (a[f] === 'unsupported') out.push({ kind: 'unsupported', feature: f });
  }
  if (a.combination === 'poorly represented') out.push({ kind: 'combination', bands: cellBands(cov.combinations.layout, p) });
  return out;
}
