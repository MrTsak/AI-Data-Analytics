// Sensitivity curves: how each model's estimate changes as one lab value moves across the form's range,
// with every other input held at the predictor's current values. Pure functions, no DOM (tested with
// node --test). Every value comes from the production evaluators in models.js; nothing is smoothed.
//
// Random Forest: its estimate is piecewise constant in one input, changing only at the forest's split
// thresholds on that input. The thresholds come from the exported trees; the forest compares
// Math.fround(x) <= threshold, so a value belongs to the segment whose upper threshold it does not
// exceed after that rounding. Each segment's value is the evaluator's output at a point inside it.
// Logistic Regression and GAM: evaluated on a fine grid that also contains every GAM knot, every
// recorded training value and the current input.
import { predictGAM, predictLR, predictRF, vectorize } from './models.js';

export const PREDICT = { lr: predictLR, rf: predictRF, gam: predictGAM };

/** Fine sampling steps for the smooth curves (well below the form's steps of 1 and 0.1). */
export const SAMPLE_STEP = { blood_glucose_level: 0.1, HbA1c_level: 0.005 };
/** The predictor's own increments: one step for the "largest one-step change". */
export const FORM_STEP = { blood_glucose_level: 1, HbA1c_level: 0.1 };

const round = (x, step) => Number((Math.round(x / step) * step).toFixed(step < 1 ? 4 : 0));

/** The estimate of one model for the profile with `feature` set to x. */
export function estimate(key, model, profile, feature, x) {
  return PREDICT[key](model, vectorize(model.features, { ...profile, [feature]: x }));
}

/** Distinct split thresholds of the forest on `feature` strictly inside (lo, hi), ascending. */
export function rfThresholds(rf, feature, lo, hi) {
  const fi = rf.features.indexOf(feature);
  const set = new Set();
  for (const tree of rf.trees) {
    for (let n = 0; n < tree.f.length; n++) if (tree.f[n] === fi && tree.t[n] > lo && tree.t[n] < hi) set.add(tree.t[n]);
  }
  return [...set].sort((a, b) => a - b);
}

/** Index of the forest segment holding x, with the forest's own comparison (float32 x <= threshold). */
export function rfSegmentIndex(thresholds, x) {
  const xf = Math.fround(x);
  let i = 0;
  while (i < thresholds.length && xf > thresholds[i]) i++;
  return i;
}

/** The forest as constant segments [x1, x2] over [lo, hi]. A segment's value is evaluated at its
 *  midpoint, which lies strictly inside it. Neighbouring segments may share a value. */
export function rfSegments(rf, profile, feature, lo, hi) {
  const cuts = [lo, ...rfThresholds(rf, feature, lo, hi), hi];
  const out = [];
  for (let i = 0; i + 1 < cuts.length; i++) {
    const mid = (cuts[i] + cuts[i + 1]) / 2;
    out.push({ x1: cuts[i], x2: cuts[i + 1], y: estimate('rf', rf, profile, feature, mid) });
  }
  return out;
}

/** The forest's estimate at x read from its segments (equal to the evaluator; see the tests). */
export function rfFromSegments(segments, thresholds, x) {
  return segments[rfSegmentIndex(thresholds, x)].y;
}

/** Sample points for the smooth models: a fine grid plus the GAM knots, recorded values and extras. */
export function samplePoints(feature, lo, hi, { knots = [], recorded = [], extra = [] } = {}) {
  const step = SAMPLE_STEP[feature];
  const xs = new Set();
  for (let i = 0; ; i++) {
    const x = round(lo + i * step, step);
    if (x > hi + 1e-9) break;
    xs.add(x);
  }
  for (const x of [...knots, ...recorded, ...extra]) if (x >= lo && x <= hi) xs.add(x);
  xs.add(hi);
  return [...xs].sort((a, b) => a - b);
}

/** GAM knots of one feature. */
export function gamKnots(gam, feature) {
  return gam.terms.find((term) => term.feature === feature)?.knots ?? [];
}

/** The selectable values of the form for one lab input. */
export function formGrid(feature, lo, hi) {
  const step = FORM_STEP[feature];
  const out = [];
  for (let i = 0; ; i++) {
    const x = round(lo + i * step, step);
    if (x > hi + 1e-9) break;
    out.push(x);
  }
  return out;
}

/** The largest absolute change between two neighbouring selectable values, per model. */
export function largestStep(values, grid) {
  let best = { change: 0, from: grid[0], to: grid[1] };
  for (let i = 1; i < grid.length; i++) {
    const d = values[i] - values[i - 1];
    if (Math.abs(d) > Math.abs(best.change)) best = { change: d, from: grid[i - 1], to: grid[i] };
  }
  return best;
}

/** Every curve for one feature and one held profile. `models` holds model_lr / model_rf / model_gam. */
export function computeCurves(models, profile, feature, lo, hi, recorded = []) {
  const xs = samplePoints(feature, lo, hi, { knots: gamKnots(models.gam, feature), recorded });
  const smooth = (key) => xs.map((x) => ({ x, y: estimate(key, models[key], profile, feature, x) }));
  const thresholds = rfThresholds(models.rf, feature, lo, hi);
  const segments = rfSegments(models.rf, profile, feature, lo, hi);
  const grid = formGrid(feature, lo, hi);
  const onGrid = {
    lr: grid.map((x) => estimate('lr', models.lr, profile, feature, x)),
    rf: grid.map((x) => rfFromSegments(segments, thresholds, x)),
    gam: grid.map((x) => estimate('gam', models.gam, profile, feature, x)),
  };
  return {
    feature, lo, hi, thresholds, segments, lr: smooth('lr'), gam: smooth('gam'), grid,
    steps: { lr: largestStep(onGrid.lr, grid), rf: largestStep(onGrid.rf, grid), gam: largestStep(onGrid.gam, grid) },
  };
}

/** Estimates of the three models at x (the evaluators themselves, for the current value and table). */
export function estimatesAt(models, profile, feature, x) {
  return { lr: estimate('lr', models.lr, profile, feature, x), rf: estimate('rf', models.rf, profile, feature, x), gam: estimate('gam', models.gam, profile, feature, x) };
}

/** The held inputs that identify a cached curve: everything except the varied feature. */
export function heldKey(profile, feature) {
  return JSON.stringify(Object.keys(profile).sort().filter((k) => k !== feature).map((k) => [k, profile[k]])) + feature;
}

/** Recorded-value ticks for a chart whose plot area is `plotWidth` pixels wide over [lo, hi]. Each tick's
 *  foot stays at its exact value (`x`). Values closer together than `minGap` pixels are grouped, and the
 *  tops of their ticks (`top`) are spread evenly around the group's mean so that they are `minGap` apart,
 *  kept inside [lo, hi]. Values with room keep straight ticks (`top === x`). Nothing is dropped. */
export function fanTicks(values, lo, hi, plotWidth, minGap = 3.5) {
  const scale = plotWidth / (hi - lo);
  const sorted = [...values].sort((a, b) => a - b);
  const px = sorted.map((v) => (v - lo) * scale);
  const groups = [];
  const place = (g) => {
    const mean = g.px.reduce((a, b) => a + b, 0) / g.px.length;
    const span = (g.px.length - 1) * minGap;
    g.left = Math.min(Math.max(mean - span / 2, 0), Math.max(plotWidth - span, 0));
  };
  for (const p of px) {
    const g = { px: [p] };
    place(g);
    groups.push(g);
    // Merge with the group before while the two would come closer than minGap.
    while (groups.length > 1) {
      const b = groups[groups.length - 1];
      const a = groups[groups.length - 2];
      if (b.left - (a.left + (a.px.length - 1) * minGap) >= minGap - 1e-9) break;
      groups.splice(-2, 2, { px: [...a.px, ...b.px] });
      place(groups[groups.length - 1]);
    }
  }
  const out = [];
  for (const g of groups) {
    g.px.forEach((_, i) => {
      const x = sorted[out.length];
      out.push({ x, top: g.px.length === 1 ? x : lo + (g.left + i * minGap) / scale });
    });
  }
  return out;
}
