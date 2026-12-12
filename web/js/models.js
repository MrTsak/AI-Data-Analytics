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

/** The one definition of the estimate categories. They are relative to the dataset's base rate
 *  (Moderate from 2x, High from 5x) and are not clinical risk categories. The cards, their
 *  colours and the scale segments all derive from these multiples. */
export const BAND_MULTIPLES = Object.freeze({ Moderate: 2, High: 5 });
export const BANDS = Object.freeze(['Low', 'Moderate', 'High']);

/** Where each category starts on the 0–1 probability scale, for a given base rate. */
export function bandEdges(base) {
  return { Low: 0, Moderate: BAND_MULTIPLES.Moderate * base, High: BAND_MULTIPLES.High * base };
}

/** Each category's share of the 0–1 scale: [from, to), the last one ending at 1. */
export function bandSegments(base) {
  const edges = bandEdges(base);
  return BANDS.map((band, i) => ({ band, from: edges[band], to: i + 1 < BANDS.length ? edges[BANDS[i + 1]] : 1 }));
}

/** A category starts at its edge: p equal to an edge belongs to the higher category. `base` is the
 *  dataset's positive rate (summary.json), passed in so no second copy of it lives here. */
export function riskBand(p, base) {
  const edges = bandEdges(base);
  if (p >= edges.High) return 'High';
  if (p >= edges.Moderate) return 'Moderate';
  return 'Low';
}

/** How an estimate is shown: a percentage with two decimals, as a whole number of hundredths of a
 *  percent (`hundredths`, 1764 for 17.64%), plus '<' or '>' at the ends of the scale.
 *  Ordinary rounding is used, except where it would put the shown value in a different category
 *  from the estimate itself: an estimate just below an edge is then rounded down, never up to the
 *  edge, so the number shown always belongs to the category shown. Only the text changes; the
 *  estimate, its category and the marker position use the unrounded value. */
export function displayPercent(p, base) {
  if (p < 0.00005) return { prefix: '<', hundredths: 1 };
  if (p >= 0.99995) return { prefix: '>', hundredths: 9999 };
  const band = BANDS.indexOf(riskBand(p, base));
  let hundredths = Math.round(p * 10000);
  const shown = BANDS.indexOf(riskBand(hundredths / 10000, base));
  if (shown > band) hundredths = Math.floor(p * 10000);
  else if (shown < band) hundredths = Math.ceil(p * 10000);
  return { prefix: '', hundredths };
}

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
