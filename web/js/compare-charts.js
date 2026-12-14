// Charts of the three-model comparison: exact ROC and precision-recall curves (web/data/curves.json),
// the reliability diagram (models.json calibration bins), permutation importance (importance.json) and
// the confusion matrices. Plotted from generated data only; nothing is smoothed, resampled or invented.
// Axis titles are HTML text beside the SVG, so they wrap when space is short and never touch a tick.
import { base, palette } from './charts.js';
import { ABBR, DASH, KEYS, LINE_WIDTH, SYMBOL, glyph } from './identity.js';
import { num, pct, t } from './i18n.js';

const Plot = globalThis.Plot;

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') node.className = v;
    else node.setAttribute(k, v);
  }
  node.append(...children);
  return node;
}

/** The plot with its axis titles as text: y above the plot (left), x below it (centred). */
export function framed(svg, { x, y }) {
  const frame = el('div', { class: 'chart-frame' });
  if (y) frame.append(el('p', { class: 'axis-title axis-y' }, y));
  frame.append(svg);
  if (x) frame.append(el('p', { class: 'axis-title axis-x' }, x));
  return frame;
}

const frameMargins = { marginLeft: 40, marginRight: 14, marginTop: 10, marginBottom: 28 };

// y on the straight segment of a polyline at x (the last segment that reaches x, so a vertical segment
// at x gives its top).
function along(xs, ys, x) {
  let i = 0;
  while (i + 1 < xs.length && xs[i + 1] <= x) i++;
  if (i + 1 >= xs.length || xs[i + 1] === xs[i]) return ys[i];
  return ys[i] + ((ys[i + 1] - ys[i]) * (x - xs[i])) / (xs[i + 1] - xs[i]);
}

const lineMark = (rows, k, c, extra = {}) => Plot.line(rows, {
  x: 'x', y: 'y', stroke: c.models[k], strokeWidth: LINE_WIDTH, strokeDasharray: DASH[k], strokeLinecap: k === 'gam' ? 'round' : 'butt', className: `curve-${k}`, ...extra,
});
const markerMark = (rows, k, c, extra = {}) => Plot.dot(rows, {
  x: 'x', y: 'y', symbol: () => SYMBOL[k], fill: c.models[k], r: 4.5, stroke: c.surface, strokeWidth: 1.25, className: `marker-${k}`, ...extra,
});

// Where each model's identifying marker sits on a curve: spread out, so the three never overlap.
const MARK_AT = { lr: 0.08, rf: 0.2, gam: 0.32 };

/** Exact ROC curves: straight lines between the exported vertices (their area is the ROC-AUC). */
export function rocChart(curves, names, width) {
  const c = palette();
  const N = curves.negatives;
  const P = curves.positives;
  const marks = [Plot.line([[0, 0], [1, 1]], { stroke: c.soft, strokeDasharray: '2 4', strokeWidth: 1, className: 'mark-diagonal' })];
  const at = [];
  names.forEach((name, i) => {
    const k = KEYS[i];
    const { fp, tp } = curves.models[name].roc;
    const xs = fp.map((v) => v / N);
    const ys = tp.map((v) => v / P);
    marks.push(lineMark(xs.map((x, j) => ({ x, y: ys[j] })), k, c));
    at.push([k, { x: MARK_AT[k], y: along(xs, ys, MARK_AT[k]) }]);
  });
  for (const [k, p] of at) marks.push(markerMark([p], k, c));
  return Plot.plot({
    ...base(c, width), ...frameMargins, height: Math.round(Math.min(360, width * 0.78)),
    x: { domain: [0, 1], label: null, ticks: [0, 0.2, 0.4, 0.6, 0.8, 1] },
    y: { domain: [0, 1], label: null, grid: true, insetBottom: 8, ticks: [0, 0.2, 0.4, 0.6, 0.8, 1] },
    marks,
  });
}

/** Reliability diagram on linear axes: one point per actual quantile bin (merged boundaries kept). */
export function calibrationChart(metrics, names, width) {
  const c = palette();
  const marks = [Plot.line([[0, 0], [1, 1]], { stroke: c.soft, strokeDasharray: '2 4', strokeWidth: 1, className: 'mark-diagonal' })];
  names.forEach((name, i) => {
    const k = KEYS[i];
    const rows = metrics[name].calibration.map((b) => ({ x: b.mean_estimate, y: b.observed, n: b.n }));
    marks.push(lineMark(rows, k, c, { strokeWidth: 1.75 }));
    marks.push(markerMark(rows, k, c, {
      tip: true,
      title: (d) => `${ABBR[k]} · n = ${num(d.n)}\n${pct(d.x, 1)} → ${pct(d.y, 1)}`,
    }));
  });
  const fmt = (d) => `${num(d * 100)}%`;
  return Plot.plot({
    ...base(c, width), ...frameMargins, marginLeft: 46, marginRight: 24, height: Math.round(Math.min(360, width * 0.78)),
    x: { domain: [0, 1], label: null, ticks: 5, tickFormat: fmt },
    y: { domain: [0, 1], label: null, grid: true, insetBottom: 8, ticks: 5, tickFormat: fmt },
    marks,
  });
}

/** Exact precision-recall step curves: each recall interval takes the precision at its right end, so
 *  the area under each curve is its average precision. Baseline: share of records with diabetes. */
export function prChart(curves, names, width, baselineLabel) {
  const c = palette();
  const P = curves.positives;
  const prevalence = P / (P + curves.negatives);
  const marks = [Plot.ruleY([prevalence], { stroke: c.soft, strokeDasharray: '2 4', strokeWidth: 1, className: 'mark-baseline' }),
    // The label sits at the left end of the baseline: there every curve is at the top of the chart, while
    // at the right end (recall 1) all three curves fall to the baseline and would run through the label.
    Plot.text([{ x: 0, y: prevalence }], { x: 'x', y: 'y', text: () => baselineLabel, textAnchor: 'start', dx: 4, dy: -8, fill: c.soft, className: 'mark-baseline-label' })];
  const at = [];
  names.forEach((name, i) => {
    const k = KEYS[i];
    const { fp, tp } = curves.models[name].pr;
    const rows = [{ x: 0, y: tp[0] / (tp[0] + fp[0]) }, ...fp.map((f, j) => ({ x: tp[j] / P, y: tp[j] / (tp[j] + f) }))];
    marks.push(lineMark(rows, k, c, { curve: 'step-before' }));
    const target = { lr: 0.3, rf: 0.5, gam: 0.7 }[k];
    const j = rows.findIndex((r) => r.x >= target);
    at.push([k, { x: rows[j].x, y: rows[j].y }]);
  });
  for (const [k, p] of at) marks.push(markerMark([p], k, c));
  return Plot.plot({
    ...base(c, width), ...frameMargins, height: Math.round(Math.min(340, width * 0.75)),
    x: { domain: [0, 1], label: null, ticks: [0, 0.2, 0.4, 0.6, 0.8, 1] },
    y: { domain: [0, 1], label: null, grid: true, insetBottom: 8, ticks: [0, 0.2, 0.4, 0.6, 0.8, 1] },
    marks,
  });
}

/** Permutation importance: per input, three rows (LR, RF, GAM): the mean decrease in ROC-AUC and its
 *  2.5th–97.5th percentile range over the repeats. Input names sit above their rows, so the plot keeps
 *  its full width on a phone. Negative values are drawn as they are. */
export function importanceChart(importance, names, order, labelOf, width) {
  const c = palette();
  const rows = [];
  order.forEach((input, g) => names.forEach((name, i) => {
    const r = importance.models[name].inputs[input];
    rows.push({ k: KEYS[i], g, y: g + 0.42 + i * 0.2, mean: r.mean, lo: r.p2_5, hi: r.p97_5 });
  }));
  const hi = Math.max(...rows.map((r) => r.hi));
  const lo = Math.min(0, ...rows.map((r) => r.lo));
  const marks = [
    Plot.ruleX([0], { stroke: c.soft }),
    Plot.text(order.map((input, g) => ({ g, label: labelOf(input) })), {
      x: lo, y: (d) => d.g + 0.12, text: 'label', textAnchor: 'start', fill: c.ink, fontWeight: 600, dx: 2,
    }),
  ];
  for (const k of KEYS) {
    const r = rows.filter((d) => d.k === k);
    marks.push(Plot.ruleY(r, { y: 'y', x1: 'lo', x2: 'hi', stroke: c.models[k], strokeWidth: 1.5, className: `range-${k}` }));
    marks.push(Plot.dot(r, { x: 'mean', y: 'y', symbol: () => SYMBOL[k], fill: c.models[k], r: 4.25, stroke: c.surface, strokeWidth: 1.25, className: `marker-${k}`,
      tip: true, title: (d) => `${ABBR[k]} · ${num(d.mean, 4)} (${num(d.lo, 4)}–${num(d.hi, 4)})` }));
  }
  return Plot.plot({
    ...base(c, width), ...frameMargins, marginLeft: 24, marginRight: 24, height: 16 + order.length * 62 + 28,
    x: { domain: [lo, hi * 1.04], label: null, grid: true, ticks: Math.max(3, Math.floor(width / 90)), nice: true },
    y: { domain: [0, order.length], label: null, axis: null, reverse: true },
    marks,
  });
}

// ---------- confusion matrices: HTML tables, so labels wrap only when their column is too narrow ----------

const hex = (s) => {
  const m = s.trim().replace('#', '');
  const v = m.length === 3 ? [...m].map((d) => d + d).join('') : m;
  return [0, 2, 4].map((i) => parseInt(v.slice(i, i + 2), 16));
};
const mix = (a, b, w) => a.map((x, i) => Math.round(x * w + b[i] * (1 - w)));
const luminance = (rgb) => {
  const l = rgb.map((x) => { const s = x / 255; return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4; });
  return 0.2126 * l[0] + 0.7152 * l[1] + 0.0722 * l[2];
};
export const contrast = (a, b) => { const [x, y] = [luminance(a), luminance(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); };
const css = (rgb) => `rgb(${rgb.join(', ')})`;

/** Cell shading: the share of the cell's actual class, on one scale (0–100%) for every matrix. The scale
 *  runs from a faint tint of the accent to the strongest tint on which the theme's text still has a
 *  contrast ratio of at least 4.5:1, so every cell keeps the same ink and stays readable. */
const MIN_CONTRAST = 4.5;
export function shadeScale(c) {
  const [accent, surface, ink] = [hex(c.accent), hex(c.surface), hex(c.ink)];
  let top = 0.06;
  while (top < 0.9 && contrast(mix(accent, surface, top + 0.01), ink) >= MIN_CONTRAST + 0.1) top += 0.01;
  return { lo: 0.06, hi: top };
}
export function shade(share, c, scale = shadeScale(c)) {
  const fill = mix(hex(c.accent), hex(c.surface), scale.lo + (scale.hi - scale.lo) * share);
  const ink = hex(c.ink);
  return { fill: css(fill), ink: css(ink), ratio: contrast(fill, ink) };
}

export function confusionTable(cm, key, name, labels) {
  const c = palette();
  const classes = [t('No diabetes'), t('Diabetes')];
  const caption = el('caption', {}, el('span', { class: 'cm-title' }, glyph(key), el('span', { class: 'model-abbr', 'aria-hidden': 'true' }, ABBR[key]), el('span', {}, name)));
  const head1 = el('tr', {}, el('td', { class: 'cm-corner' }), el('th', { scope: 'colgroup', colspan: '2', class: 'cm-axis' }, labels.prediction));
  const head2 = el('tr', {}, el('th', { scope: 'col', class: 'cm-axis cm-actual' }, labels.actual),
    ...classes.map((x) => el('th', { scope: 'col', class: 'cm-class' }, x)));
  const scale = shadeScale(c);
  const body = el('tbody');
  cm.forEach((row, i) => {
    const total = row[0] + row[1];
    const tr = el('tr', {}, el('th', { scope: 'row', class: 'cm-class' }, classes[i]));
    row.forEach((count) => {
      const share = count / total;
      const s = shade(share, c, scale);
      const td = el('td', { 'data-count': String(count), 'data-share': String(share) },
        el('span', { class: 'cm-count' }, num(count)), el('span', { class: 'cm-share' }, pct(share, 1)));
      td.style.background = s.fill;
      td.style.color = s.ink;
      tr.append(td);
    });
    body.append(tr);
  });
  return el('table', { class: 'cm', 'data-key': key }, caption, el('thead', {}, head1, head2), body);
}
