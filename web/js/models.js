// Browser-side model runtime. Pure functions, no DOM: tested with `node --test tests/js/`.

const SMOKING_COLUMNS = {
  never: 'smoking_never',
  former: 'smoking_former',
  current: 'smoking_current',
  'not current': 'smoking_not_current',
  ever: 'smoking_ever',
};

/** Turn a patient object into a feature vector in `features` order.
 *  Accepts raw form values ({gender, smoking_history, ...}) or already-encoded features. */
export function vectorize(features, input) {
  const encoded = { ...input };
  if ('gender' in input) encoded.gender_male = input.gender === 'Male' ? 1 : 0;
  if ('smoking_history' in input) {
    for (const col of Object.values(SMOKING_COLUMNS)) encoded[col] = 0;
    const col = SMOKING_COLUMNS[input.smoking_history];
    if (col) encoded[col] = 1;
  }
  return features.map((f) => Number(encoded[f] ?? 0));
}

/** Logistic regression on standardised features. */
export function predictLR(model, x) {
  let z = model.intercept;
  for (let i = 0; i < x.length; i++) {
    z += model.coef[i] * ((x[i] - model.mean[i]) / model.scale[i]);
  }
  return 1 / (1 + Math.exp(-z));
}

/** Random forest: average of each tree's leaf probability.
 *  sklearn casts inputs to float32 before comparing, so we do the same with Math.fround. */
export function predictRF(model, x) {
  const xf = x.map(Math.fround);
  let total = 0;
  for (const tree of model.trees) {
    let n = 0;
    while (tree.f[n] !== -1) {
      n = xf[tree.f[n]] <= tree.t[n] ? tree.l[n] : tree.r[n];
    }
    total += tree.v[n];
  }
  return total / model.trees.length;
}

/** Monotone piecewise-linear GAM (web/data/model_gam.json, schema ramp-gam-v1), on the logit scale:
 *  intercept, plus one piecewise-linear term per listed feature, plus linear terms. Each term's input
 *  is clipped to its knot range; ramp j rises from 0 at knot j to 1 at knot j + 1 and is flat outside.
 *  The glucose and HbA1c coefficients are non-negative, so the estimate never falls as they rise.
 *  Pure arithmetic in the export's own feature order, the same as tests/js/gam-reference.mjs. */
export function gamLogit(model, x) {
  const at = (name) => x[model.features.indexOf(name)];
  let z = model.intercept;
  for (const term of model.terms) {
    const k = term.knots;
    const v = Math.min(Math.max(at(term.feature), term.clip[0]), term.clip[1]);
    for (let j = 0; j < term.coef.length; j++) {
      const r = Math.min(Math.max((v - k[j]) / (k[j + 1] - k[j]), 0), 1);
      z += term.coef[j] * r;
    }
  }
  for (const [name, coef] of Object.entries(model.linear)) z += coef * at(name);
  return z;
}

export function predictGAM(model, x) {
  return 1 / (1 + Math.exp(-gamLogit(model, x)));
}

/** The predictor's starting profile, also used when a number box is emptied or invalid. Chosen for how
 *  well the training data represent it (docs/three-model-pipeline.md, "Default inputs"), never for the
 *  estimates it produces: HbA1c 5.7% and glucose 140 mg/dL are recorded values with many training
 *  records; BMI 26.5 is the median of the training BMIs other than the concentrated value 27.32, and its
 *  +-0.5 window does not include that value; age 42 is the step-aligned training mean. */
export const DEFAULT_PROFILE = Object.freeze({
  gender: 'Female', age: 42, bmi: 26.5, HbA1c_level: 5.7, blood_glucose_level: 140,
  smoking_history: 'No Info', hypertension: 0, heart_disease: 0,
});

/** Parse a typed value; empty or invalid falls back to the mean, out-of-range is clamped. */
export function clampInput(value, { min, max, mean }) {
  const n = typeof value === 'number' ? value : parseFloat(String(value).trim());
  if (Number.isNaN(n)) return mean;
  // Infinity (e.g. '1e400') clamps like any other out-of-range value.
  return Math.min(max, Math.max(min, n));
}

/** Features that push the logistic-regression score up most versus the training-set averages.
 *  Smoking categories are left out: their coefficients mostly reflect who has no smoking
 *  record (largely children) rather than an effect of smoking, so naming them misleads. */
export function explainLR(model, x, { threshold = 0.15, limit = 2 } = {}) {
  return model.features
    .map((f, i) => ({ f, c: model.coef[i] * ((x[i] - model.mean[i]) / model.scale[i]) }))
    .filter((d) => !d.f.startsWith('smoking_') && d.c > threshold)
    .sort((a, b) => b.c - a.c)
    .slice(0, limit)
    .map((d) => d.f);
}

/** Slider bounds and start value aligned to the step, so arrow keys land on round values. */
export function stepAlign({ p01, p99, mean, step }) {
  const decimals = step < 1 ? 1 : 0;
  const round = (v) => Number(v.toFixed(decimals));
  const lo = round(Math.floor(p01 / step + 1e-9) * step);
  const hi = round(Math.ceil(p99 / step - 1e-9) * step);
  const start = round(Math.min(hi, Math.max(lo, Math.round(mean / step) * step)));
  return { lo, hi, start };
}

// ---------- presentation of the estimates (Phase I5A) ----------
// Pure functions: they read the unrounded model outputs and never change them (no clipping, smoothing,
// tolerance or transformation). They take no part in the model calculations above.

/** How one estimate is shown, from the unrounded output `p` (0 to 1):
 *  - exactly 0 → "0%", exactly 1 → "100%" (checked first, before any rounding; `exact` is true);
 *  - 0 < p < 0.0001 → "<0.01%", 0.9999 < p < 1 → ">99.99%", so an output near either end is never
 *    shown as 0% or 100%;
 *  - otherwise a percentage with two decimals.
 *  Returns the parts of the text: an optional '<' or '>' prefix, the percentage as a number and its
 *  number of decimals. The page formats the number with its own decimal separator (i18n.js). */
export function estimateParts(p) {
  if (p === 0) return { prefix: '', percent: 0, digits: 0, exact: true };
  if (p === 1) return { prefix: '', percent: 100, digits: 0, exact: true };
  if (p > 0 && p < 0.0001) return { prefix: '<', percent: 0.01, digits: 2, exact: false };
  if (p > 0.9999 && p < 1) return { prefix: '>', percent: 99.99, digits: 2, exact: false };
  return { prefix: '', percent: Math.round(p * 10000) / 100, digits: 2, exact: false };
}

/** The difference between the highest and lowest of the models' unrounded outputs, in percentage
 *  points (unrounded). Computed from the outputs themselves, never from the formatted text. */
/** How a model disagreement (percentage points, from disagreement()) is shown: exactly zero as 0.00, a
 *  positive difference below 0.01 as <0.01, anything else to two decimals. No tolerance: only an exact
 *  zero is shown as 0.00. */
export function disagreementParts(gap) {
  if (gap === 0) return { prefix: '', value: 0 };
  if (gap > 0 && gap < 0.01) return { prefix: '<', value: 0.01 };
  return { prefix: '', value: gap };
}

export function disagreement(outputs) {
  const values = Object.values(outputs);
  return 100 * (Math.max(...values) - Math.min(...values));
}
