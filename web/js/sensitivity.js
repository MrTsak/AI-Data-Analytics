// The sensitivity section: one lab value (glucose or HbA1c) varies across the form's range while every
// other input stays at the predictor's current value. Curves come from sensitivity-data.js (the production
// evaluators); training-data annotations from coverage.json (recorded values, transition gaps, isolated
// values; joint laboratory pairs, I5C-3B-1). Curves are cached by the held inputs: moving the varied input
// only moves the current-value line. The inspector (I5C-3B-2) reads the evaluators directly at one
// selectable value: it never interpolates the drawn curves, never recomputes them and never changes the
// predictor.
import { LABELS, base, describe, palette } from './charts.js';
import { framed } from './compare-charts.js';
import { CONTENT } from './content.js';
import { ABBR, DASH, KEYS, LINE_WIDTH, SYMBOL, glyph, lineSample } from './identity.js';
import { FORM_STEP, computeCurves, estimatesAt, exactOutput, fanTicks, heldKey, inspectionCoverage, inspectionValue, jointCoverage } from './sensitivity-data.js';
import { estimatePercent, featureLabel, isGreek, locale, modelName, num, pick, t } from './i18n.js';

const Plot = globalThis.Plot;
const FEATURES = ['blood_glucose_level', 'HbA1c_level'];
const DECIMALS = { blood_glucose_level: 0, HbA1c_level: 1, age: 0, bmi: 1 };
const UNITS = { age: ['years', 'έτη'], bmi: ['kg/m²', 'kg/m²'], HbA1c_level: ['%', '%'], blood_glucose_level: ['mg/dL', 'mg/dL'] };
const SHORT = { age: 'Age', bmi: 'BMI', HbA1c_level: 'HbA1c', blood_glucose_level: 'Blood glucose' };
const CACHE_LIMIT = 24;
const MARGIN_LEFT = 46; // the chart's left margin; MARGIN_X is both margins together
const MARGIN_X = 60;
// Overlapping curves and markers (I5C-3B-1). Positions are never moved: legibility comes from the drawing
// order and graded sizes only. Random Forest (solid) is drawn first and wider, so where another curve lies
// on it, it still shows at both edges and through the other line's dash gaps; GAM (dotted) next; LR
// (dashed, the longest gaps) on top. The current-value markers follow the same order, largest first:
// a covered marker keeps a visible outer part of its own shape.
const DRAW_ORDER = ['rf', 'gam', 'lr'];
const CURVE_WIDTH = { lr: LINE_WIDTH, rf: 4.5, gam: LINE_WIDTH };
const MARKER_R = { rf: 8, gam: 5.5, lr: 4.25 };
// The annotation strip under the 0% line (in units of the y scale): the isolated-value marker, the heads
// of the recorded-value ticks (filled: recorded together with the held lab value; hollow: recorded on
// its own) and the coverage rail, on which every tick's foot sits at its exact value.
const STRIP = { below: -0.2, isolated: -0.07, head: -0.125, rail: -0.185 };
const HEAD_GAP = 7; // px between fanned tick heads (head diameter 5.5 plus its outline)
// Plot height: 380 px at most; at least 320 px, so that on a phone the curves keep about 230 px above the
// annotation strip (I5C-3B-2; previously at least 260 px).
const plotHeight = (width) => Math.round(Math.min(380, Math.max(320, width * 0.62)));
const ANNOUNCE_MS = 500; // the live region speaks once the inspection value has settled
let hatchId = 0;

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') node.className = v;
    else node.setAttribute(k, v);
  }
  node.append(...children);
  return node;
}

const SVG_NS = 'http://www.w3.org/2000/svg';
function keySvg(className, viewBox, tag, attrs) {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('class', className);
  svg.setAttribute('viewBox', viewBox);
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('focusable', 'false');
  const shape = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) shape.setAttribute(k, v);
  svg.append(shape);
  return svg;
}

const value = (f, x) => x.toLocaleString(locale, { minimumFractionDigits: DECIMALS[f], maximumFractionDigits: Math.max(2, DECIMALS[f]) });
// A space before a unit, except the percent sign (6.7%, 6,7%), as in the coverage notice.
const withUnit = (f, x) => { const u = pick(...UNITS[f]); return `${value(f, x)}${u === '%' ? '%' : ` ${u}`}`; };
// An input's name inside an English sentence starts in lower case ("blood glucose"), abbreviations unchanged.
const inSentence = (label) => (isGreek || /^[A-Z][A-Za-z0-9]*[A-Z0-9]/.test(label) ? label : label[0].toLowerCase() + label.slice(1));
const pp = (d) => `${d >= 0 ? '+' : '−'}${num(Math.abs(d) * 100, 1)}`;

export function setupSensitivity(data) {
  const section = document.getElementById('sensitivity');
  const models = { lr: data.model_lr, rf: data.model_rf, gam: data.model_gam };
  const names = data.models.models;
  const cache = new Map();
  let computations = 0;
  let feature = FEATURES[0];
  let profile = null;

  // Toggle: a radio group, so arrow keys move between the two options.
  const group = el('div', { class: 'segmented', role: 'radiogroup', 'aria-label': CONTENT.S2() }, ...FEATURES.map((f) => {
    const radio = el('input', { type: 'radio', name: 'sens-feature', value: f });
    if (f === feature) radio.checked = true;
    radio.addEventListener('change', () => { feature = f; render(); });
    return el('label', {}, radio, el('span', {}, t(SHORT[f])));
  }));
  document.getElementById('sens-controls').replaceChildren(group);

  // The inspector (I5C-3B-2): a native range input over the selectable values of the varied input. It is
  // independent of the predictor: it starts at the predictor's current value, follows that value while it
  // has not been moved away from it, keeps an independently chosen value through other predictor updates
  // (its outputs are recomputed with the new fixed inputs), and starts again at the current value when the
  // varied input changes. Outputs come from the evaluators at the inspected value (estimatesAt).
  let guide = null;
  let inspected = null;
  let inspectedFeature = null;
  let followedCurrent = null;
  let announceTimer = 0;
  const range = document.getElementById('sens-inspect-range');
  const live = document.getElementById('sens-inspect-live');
  const read = () => { const { min, max } = data.form.numeric[feature]; return inspectionValue(feature, range.value, min, max); };
  range.addEventListener('input', () => inspect(read()));
  // "change" follows a deliberate choice (a key press, or the end of a drag): only then is it announced.
  range.addEventListener('change', () => { inspect(read()); announceSoon(); });
  document.getElementById('sens-inspect-reset').addEventListener('click', () => { if (profile) { inspect(profile[feature]); announceSoon(); } });

  function configureRange() {
    const { min, max } = data.form.numeric[feature];
    range.min = String(min);
    range.max = String(max);
    range.step = String(FORM_STEP[feature]);
  }

  function inspect(x) {
    if (!profile) return;
    inspected = x;
    if (range.value !== String(x)) range.value = String(x);
    range.setAttribute('aria-valuetext', withUnit(feature, x));
    document.getElementById('sens-inspect-value').textContent = withUnit(feature, x);
    section.dataset.inspected = String(x);
    moveGuide(x, profile[feature]);
    const e = estimatesAt(models, profile, feature, x);
    // Model estimates: the page's formatting; an exact 0 or 1 (strict equality) also gets its label.
    let exact = false;
    document.getElementById('sens-inspect-est').replaceChildren(...KEYS.map((k, i) => {
      const end = exactOutput(e[k]);
      if (end !== null) exact = true;
      return el('li', { 'data-key': k, 'data-raw': String(e[k]) }, glyph(k), el('span', { class: 'model-abbr', 'aria-hidden': 'true' }, ABBR[k]),
        el('span', { class: 'model-name' }, modelName(names[i])), el('span', { class: 'sr-only' }, ': '),
        el('span', { class: 'sens-inspect-num' }, estimatePercent(e[k])),
        ...(end === null ? [] : [el('span', { class: 'sens-inspect-endpoint', 'data-exact': String(end) }, end === 1 ? CONTENT.Iexact1() : CONTENT.Iexact0())]));
    }));
    document.getElementById('sens-inspect-exact').hidden = !exact;
    // Training coverage of the inspected value (exact-match metadata; never inferred when missing).
    const other = FEATURES.find((f) => f !== feature);
    const cov = inspectionCoverage(data.coverage, feature, x, profile[other]);
    const rows = !cov.available ? [['unavailable', CONTENT.Iunavailable()]] : [
      cov.recorded ? ['recorded', CONTENT.Irecorded()] : ['unrecorded', CONTENT.Iunrecorded()],
      cov.pair ? ['pair', CONTENT.Ipair()] : ['nopair', CONTENT.Inopair()],
      ...(cov.inGap ? [['gap', CONTENT.Igap()]] : []),
      ...(cov.isolated ? [['isolated', CONTENT.S3isolated()]] : []),
    ];
    document.getElementById('sens-inspect-cov').replaceChildren(...rows.map(([k, text]) => el('li', { 'data-status': k }, text)));
    document.getElementById('sens-inspect-iso').hidden = !(cov.available && cov.isolated);
  }

  // One polite announcement once a deliberate change has settled: the three estimates (the range input
  // itself already speaks its value).
  function announceSoon() {
    clearTimeout(announceTimer);
    announceTimer = setTimeout(() => {
      const e = estimatesAt(models, profile, feature, inspected);
      live.textContent = `${CONTENT.Iestimates()}: ${KEYS.map((k, i) => CONTENT.S9model(modelName(names[i]), estimatePercent(e[k]))).join(CONTENT.summarySeparator())}`;
    }, ANNOUNCE_MS);
  }

  function curvesFor(p) {
    const key = heldKey(p, feature);
    if (!cache.has(key)) {
      const { min, max } = data.form.numeric[feature];
      cache.set(key, computeCurves(models, p, feature, min, max, data.coverage?.lab[feature].values ?? []));
      computations += 1;
      section.dataset.computations = String(computations);
      if (cache.size > CACHE_LIMIT) cache.delete(cache.keys().next().value);
    }
    return cache.get(key);
  }

  // The held laboratory value stays visible; the other fixed inputs (labels, values and units as before)
  // are listed inside the closed-by-default "Other fixed inputs" disclosure. Only the contents change on
  // an update, so the disclosure keeps its open or closed state.
  function held(p) {
    const yesNo = (v) => t(v ? 'Yes' : 'No');
    const other = FEATURES.find((f) => f !== feature);
    document.getElementById('sens-held-lab').replaceChildren(el('span', { class: 'sens-held-k' }, `${CONTENT.S7label()}: `),
      el('strong', {}, `${t(SHORT[other])} ${withUnit(other, p[other])}`));
    const parts = [
      `${t('Gender')}: ${t(p.gender)}`,
      `${t(SHORT.age)}: ${withUnit('age', p.age)}`,
      `${SHORT.bmi}: ${withUnit('bmi', p.bmi)}`,
      `${t(LABELS.hypertension)}: ${yesNo(p.hypertension)}`,
      `${t(LABELS.heart_disease)}: ${yesNo(p.heart_disease)}`,
      `${t('Smoking history')}: ${t(data.form.smoking.find((s) => s.value === p.smoking_history)?.label ?? p.smoking_history)}`,
    ];
    document.getElementById('sens-fixed-list').replaceChildren(...parts.map((x) => el('li', {}, x)));
  }

  // The joint-coverage sentence: the count, or the dedicated sentence when no recorded value of the varied
  // input occurs with the held lab value. One template per held laboratory input (I5C-3B-2).
  function jointText(joint, p) {
    const other = FEATURES.find((f) => f !== feature);
    const v = withUnit(other, p[other]);
    if (other === 'HbA1c_level') return joint.count === 0 ? CONTENT.jointNoneHbA1c(v) : CONTENT.jointHbA1c(num(joint.count), num(joint.total), v);
    return joint.count === 0 ? CONTENT.jointNoneGlucose(v) : CONTENT.jointGlucose(num(joint.count), num(joint.total), v);
  }

  // Model legend: shape, line sample, abbreviation and full name (the name is visible on wider screens and
  // screen-reader-only on narrow ones, styles.css), then the current-value guide.
  function legend() {
    const items = KEYS.map((k, i) => {
      const sample = lineSample(k);
      sample.querySelector('line').setAttribute('stroke-width', CURVE_WIDTH[k]);
      return el('span', { class: 'legend-item', 'data-key': k }, glyph(k), sample, el('span', { class: 'model-abbr', 'aria-hidden': 'true' }, ABBR[k]), el('span', { class: 'model-name' }, modelName(names[i])));
    });
    items.push(el('span', { class: 'legend-item', 'data-mark': 'current' }, keySvg('key-tick current', '0 0 6 12', 'line', { x1: 3, y1: 0, x2: 3, y2: 12, 'stroke-width': 1.5, 'stroke-dasharray': '1.5 2' }), CONTENT.S3current()));
    items.push(el('span', { class: 'legend-item', 'data-mark': 'inspect' }, inspectKey(), CONTENT.S3inspect()));
    return el('p', { class: 'legend sens-legend-items' }, ...items);
  }

  // Coverage legend, next to the rail: its title (W-A5), then only the marks the chart shows.
  function coverageLegend(lab, joint) {
    const items = [el('span', { class: 'legend-title' }, CONTENT.S3coverage())];
    if (joint.count > 0) items.push(el('span', { class: 'legend-item', 'data-mark': 'pair' }, keySvg('key-head pair', '0 0 12 12', 'circle', { cx: 6, cy: 6, r: 3.5, 'stroke-width': 1.25 }), CONTENT.S3pair()));
    if (joint.count < joint.total) items.push(el('span', { class: 'legend-item', 'data-mark': 'single' }, keySvg('key-head single', '0 0 12 12', 'circle', { cx: 6, cy: 6, r: 3.5, 'stroke-width': 1.25 }), CONTENT.S3single()));
    items.push(el('span', { class: 'legend-item', 'data-mark': 'unrecorded' }, keySvg('key-rail', '0 0 22 12', 'line', { x1: 1, y1: 6, x2: 21, y2: 6, 'stroke-width': 1.5, 'stroke-dasharray': '2 3' }), CONTENT.S3unrecorded()));
    if (lab.gaps.some((g) => g.status === 'transition')) items.push(el('span', { class: 'legend-item', 'data-mark': 'gap' }, gapKey(), CONTENT.S3gap()));
    if (lab.isolated_values.length) items.push(el('span', { class: 'legend-item', 'data-mark': 'isolated' }, keySvg('key-iso', '0 0 12 12', 'path', { d: 'M6 1 11 6 6 11 1 6z', 'stroke-width': 1.5 }), CONTENT.S3isolated()));
    return el('p', { class: 'legend sens-legend-items sens-coverage-items' }, ...items);
  }

  // The inspection guide's key: a solid line under a small downward triangle, as in the chart.
  function inspectKey() {
    const svg = keySvg('key-inspect', '0 0 10 14', 'line', { x1: 5, y1: 4, x2: 5, y2: 14, 'stroke-width': 2 });
    const head = document.createElementNS(SVG_NS, 'path');
    head.setAttribute('d', 'M1 0 9 0 5 5z');
    svg.append(head);
    return svg;
  }

  // The transition-gap key: a faint box with diagonal hatching and solid edges, as in the chart.
  function gapKey() {
    const svg = keySvg('key-box gap', '0 0 18 12', 'rect', { width: 18, height: 12 });
    for (const x of [-6, 0, 6, 12]) {
      const line = document.createElementNS(SVG_NS, 'line');
      for (const [k, v] of Object.entries({ x1: x, y1: 12, x2: x + 12, y2: 0, class: 'hatch' })) line.setAttribute(k, v);
      svg.append(line);
    }
    for (const x of [0.5, 17.5]) {
      const line = document.createElementNS(SVG_NS, 'line');
      for (const [k, v] of Object.entries({ x1: x, y1: 0, x2: x, y2: 12, class: 'edge' })) line.setAttribute(k, v);
      svg.append(line);
    }
    return svg;
  }

  function chart(curves, now, width, lab, joint) {
    const c = palette();
    const { below } = STRIP;
    const hatch = `sens-hatch-${++hatchId}`;
    const marks = [];
    if (lab) {
      // Transition gaps: a faint fill with diagonal hatching and solid edges at the two recorded endpoints.
      const gaps = lab.gaps.filter((g) => g.status === 'transition');
      marks.push(Plot.rect(gaps, { x1: 'lo', x2: 'hi', y1: below, y2: 1, fill: c.soft, fillOpacity: 0.07, className: 'mark-gap' }));
      marks.push(Plot.rect(gaps, { x1: 'lo', x2: 'hi', y1: 0, y2: 1, fill: `url(#${hatch})`, className: 'mark-gap-hatch' }));
      marks.push(Plot.ruleX(gaps.flatMap((g) => [g.lo, g.hi]), { y1: 0, y2: 1, stroke: c.soft, strokeOpacity: 0.75, strokeWidth: 1, className: 'mark-gap-edge' }));
      // The coverage rail: the whole range carries no training observation except at the recorded values.
      marks.push(Plot.ruleY([{ y: STRIP.rail, x1: curves.lo, x2: curves.hi }], { y: 'y', x1: 'x1', x2: 'x2', stroke: c.soft, strokeWidth: 1.5, strokeDasharray: '2 3', className: 'mark-rail' }));
      // One tick per recorded value, its foot on the rail at the exact value. Where values lie closer together
      // than the chart can show apart (e.g. 158, 159 and 160 mg/dL on a phone), the tick heads fan out to a
      // readable spacing, so every value stays visible and none is dropped or moved.
      const together = new Set(joint.values.filter((v) => v.together).map((v) => v.x));
      const ticks = fanTicks(lab.values, curves.lo, curves.hi, width - MARGIN_X, HEAD_GAP).map((d) => ({ ...d, together: together.has(d.x) }));
      marks.push(Plot.link(ticks, { x1: 'x', x2: 'top', y1: STRIP.rail, y2: STRIP.head, stroke: c.ink, strokeWidth: 1.5, className: 'mark-recorded' }));
      marks.push(Plot.dot(ticks.filter((d) => d.together), { x: 'top', y: STRIP.head, r: 2.75, fill: c.ink, stroke: c.ink, strokeWidth: 1.25, className: 'mark-pair' }));
      marks.push(Plot.dot(ticks.filter((d) => !d.together), { x: 'top', y: STRIP.head, r: 2.75, fill: c.surface, stroke: c.ink, strokeWidth: 1.25, className: 'mark-single' }));
      // S8: the isolated value's tooltip (an SVG <title>); its meaning is also visible under the chart.
      marks.push(Plot.dot(lab.isolated_values, { x: (d) => d, y: STRIP.isolated, symbol: 'diamond2', r: 4.5, stroke: c.ink, strokeWidth: 1.5, fill: c.surface, className: 'mark-isolated', title: () => CONTENT.S8() }));
    }
    marks.push(Plot.ruleY([0], { stroke: c.soft }));
    marks.push(Plot.ruleX([now.x], { y1: below, y2: 1, stroke: c.ink, strokeWidth: 1.25, strokeDasharray: '1.5 3', className: 'mark-current' }));
    for (const k of DRAW_ORDER) {
      if (k === 'rf') {
        // Separate horizontal segments, no connecting lines: nothing implies values between the steps.
        const rows = curves.segments.flatMap((s, i) => [{ x: s.x1, y: s.y, seg: i }, { x: s.x2, y: s.y, seg: i }]);
        marks.push(Plot.line(rows, { x: 'x', y: 'y', z: 'seg', stroke: c.models.rf, strokeWidth: CURVE_WIDTH.rf, className: 'curve-rf' }));
      } else {
        marks.push(Plot.line(curves[k], { x: 'x', y: 'y', stroke: c.models[k], strokeWidth: CURVE_WIDTH[k], strokeDasharray: DASH[k], strokeLinecap: k === 'gam' ? 'round' : 'butt', className: `curve-${k}` }));
      }
    }
    for (const k of DRAW_ORDER) marks.push(Plot.dot([{ x: now.x, y: now[k] }], { x: 'x', y: 'y', symbol: () => SYMBOL[k], fill: c.models[k], r: MARKER_R[k], stroke: c.surface, strokeWidth: 1.5, className: `marker-${k}` }));
    const fmt = (d) => `${num(d * 100)}%`;
    const svg = Plot.plot({
      ...base(c, width), marginLeft: MARGIN_LEFT, marginRight: MARGIN_X - MARGIN_LEFT, marginTop: 10, marginBottom: 28,
      height: plotHeight(width),
      x: { domain: [curves.lo, curves.hi], label: null, ticks: Math.max(4, Math.floor(width / 80)), tickSize: 0, tickPadding: 6 },
      y: { domain: [below, 1], label: null, grid: true, ticks: [0, 0.25, 0.5, 0.75, 1], tickFormat: fmt },
      marks,
    });
    // The hatching pattern for the transition gaps (presentation attributes only: no style attribute, CSP).
    const defs = document.createElementNS(SVG_NS, 'defs');
    const pattern = document.createElementNS(SVG_NS, 'pattern');
    for (const [k, v] of Object.entries({ id: hatch, patternUnits: 'userSpaceOnUse', width: 6, height: 6, patternTransform: 'rotate(45)' })) pattern.setAttribute(k, v);
    const line = document.createElementNS(SVG_NS, 'line');
    for (const [k, v] of Object.entries({ x1: 0, y1: 0, x2: 0, y2: 6, stroke: c.soft, 'stroke-width': 1, 'stroke-opacity': 0.45, class: 'hatch' })) line.setAttribute(k, v);
    pattern.append(line);
    defs.append(pattern);
    svg.prepend(defs);
    // The inspection guide (I5C-3B-2): a solid line under a small downward triangle in the top margin, drawn
    // after the gaps and before the coverage rail, the recorded-value ticks, the isolated-value marker, the
    // current-value guide, the curves and the markers, so it never covers any of them. Its position is set
    // by the inspector (moveGuide), without redrawing the chart.
    const X = svg.scale('x');
    const Y = svg.scale('y');
    const g = document.createElementNS(SVG_NS, 'g');
    g.setAttribute('class', 'mark-inspect');
    g.setAttribute('aria-hidden', 'true');
    const top = Y.apply(1);
    const rule = document.createElementNS(SVG_NS, 'line');
    for (const [k, v] of Object.entries({ x1: 0, x2: 0, y1: Y.apply(below), y2: top, stroke: c.ink, 'stroke-width': 2 })) rule.setAttribute(k, v);
    const head = document.createElementNS(SVG_NS, 'path');
    for (const [k, v] of Object.entries({ d: `M-4.5 ${top - 9} 4.5 ${top - 9} 0 ${top - 2}z`, fill: c.ink })) head.setAttribute(k, v);
    g.append(rule, head);
    svg.insertBefore(g, svg.querySelector('g.mark-rail') ?? svg.querySelector('g.mark-current') ?? svg.querySelector('g.curve-rf'));
    guide = { g, X };
    return svg;
  }

  // Places the inspection guide at x. Where it would coincide with the current-input guide, only the
  // current-input guide is drawn (both mean the same position; neither is moved).
  function moveGuide(x, current) {
    if (!guide) return;
    guide.g.setAttribute('transform', `translate(${guide.X.apply(x)},0)`);
    if (x === current) guide.g.setAttribute('display', 'none');
    else guide.g.removeAttribute('display');
    guide.g.dataset.x = String(x);
  }

  // Rows: the current value, both ends of each transition gap, and the largest one-step change. Wide
  // screens: one column per model. Narrow screens: one row group per value with a row per model, so the
  // table fits 320px without smaller text. Both are real tables with header cells.
  function table(curves, now, lab, p, narrow) {
    const f = feature;
    const points = [[CONTENT.S6current(), now.x, 'current']];
    for (const g of (lab?.gaps ?? []).filter((x) => x.status === 'transition')) points.push([CONTENT.S6gapStart(), g.lo, 'gap'], [CONTENT.S6gapEnd(), g.hi, 'gap']);
    const modelCell = (k, i, tag = 'th', scope = 'col') => el(tag, { scope }, glyph(k), el('span', { class: 'model-abbr', 'aria-hidden': 'true' }, ABBR[k]), el('span', { class: 'sr-only' }, modelName(names[i])));
    // S10: the visible short form is hidden from screen readers, which read the long form instead.
    const stepText = (k) => {
      // W-A3: only a model whose evaluator outputs are equal at every selectable value is "no change".
      if (curves.constant[k]) return [el('span', { class: 'step-none' }, CONTENT.S10constant())];
      const st = curves.steps[k];
      return [el('span', { 'aria-hidden': 'true' }, CONTENT.S10value(value(f, st.from), value(f, st.to), pp(st.change))),
        el('span', { class: 'sr-only' }, CONTENT.S10long(withUnit(f, st.from), withUnit(f, st.to), pp(st.change)))];
    };
    if (!narrow) {
      const head = el('thead', {}, el('tr', {}, el('th', { scope: 'col' }, CONTENT.S6value()), ...KEYS.map((k, i) => modelCell(k, i))));
      const body = el('tbody', {}, ...points.map(([label, x, cls]) => {
        const e = estimatesAt(models, p, f, x);
        return el('tr', { class: cls, 'data-x': String(x) }, el('th', { scope: 'row' }, `${label} ${withUnit(f, x)}`), ...KEYS.map((k) => el('td', {}, estimatePercent(e[k]))));
      }));
      body.append(el('tr', { class: 'steps' }, el('th', { scope: 'row' }, CONTENT.S10label()), ...KEYS.map((k) => el('td', {}, ...stepText(k)))));
      return el('table', { class: 'metrics sens-table' }, head, body);
    }
    const groups = points.map(([label, x, cls]) => {
      const e = estimatesAt(models, p, f, x);
      return el('tbody', { class: cls, 'data-x': String(x) }, el('tr', { class: 'group' }, el('th', { scope: 'rowgroup', colspan: '2' }, `${label} ${withUnit(f, x)}`)),
        ...KEYS.map((k, i) => el('tr', {}, modelCell(k, i, 'th', 'row'), el('td', {}, estimatePercent(e[k])))));
    });
    groups.push(el('tbody', { class: 'steps' }, el('tr', { class: 'group' }, el('th', { scope: 'rowgroup', colspan: '2' }, CONTENT.S10label())),
      ...KEYS.map((k, i) => el('tr', {}, modelCell(k, i, 'th', 'row'), el('td', {}, ...stepText(k))))));
    return el('table', { class: 'metrics full sens-table stacked' }, ...groups);
  }

  let last = null;
  function render(p = profile) {
    if (!p) return;
    profile = p;
    const lab = data.coverage ? data.coverage.lab[feature] : null;
    const curves = curvesFor(p);
    const now = { x: p[feature], ...estimatesAt(models, p, feature, p[feature]) };
    const host = document.getElementById('sens-chart');
    const width = Math.max(260, Math.floor(host.getBoundingClientRect().width));
    const { min, max } = data.form.numeric[feature];
    const gapCount = lab ? lab.gaps.filter((g) => g.status === 'transition').length : 0;
    const other = FEATURES.find((f) => f !== feature);
    const joint = lab ? jointCoverage(data.coverage, feature, p[other]) : null;
    let label = CONTENT.S9(inSentence(t(SHORT[feature])), withUnit(feature, min), withUnit(feature, max), num(gapCount), withUnit(feature, now.x),
      KEYS.map((k, i) => CONTENT.S9model(modelName(names[i]), estimatePercent(now[k]))).join(CONTENT.summarySeparator()));
    // W-A4 and W-B7: where training observations exist, and the joint coverage with its qualification.
    if (joint) label += ` ${CONTENT.S9coverage()} ${jointText(joint, p)} ${CONTENT.jointNote()}`;
    host.replaceChildren(framed(describe(chart(curves, now, width, lab, joint), label), { x: featureLabel(feature, LABELS), y: CONTENT.S4y() }));
    host.dataset.feature = feature;
    host.dataset.current = String(now.x);
    if (last !== feature || !document.getElementById('sens-legend').firstChild) document.getElementById('sens-legend').replaceChildren(legend());
    last = feature;
    held(p);
    // The inspector: a new varied input starts at its current value; otherwise an inspection that has not
    // been moved away from the current value follows it, and an independent one stays where it is.
    const current = p[feature];
    if (inspectedFeature !== feature) { inspectedFeature = feature; configureRange(); inspected = current; }
    else if (inspected === followedCurrent) inspected = current;
    followedCurrent = current;
    inspect(inspected);
    const coverage = document.getElementById('sens-coverage');
    coverage.hidden = !joint;
    if (joint) {
      document.getElementById('sens-coverage-legend').replaceChildren(coverageLegend(lab, joint));
      const j = document.getElementById('sens-joint');
      j.textContent = jointText(joint, p);
      j.dataset.count = String(joint.count);
      j.dataset.total = String(joint.total);
      document.getElementById('sens-joint-note').textContent = CONTENT.jointNote();
    }
    const wrap = document.getElementById('sens-table');
    // The wrap may be inside a closed disclosure (no width): the section's width decides.
    wrap.replaceChildren(table(curves, now, lab, p, section.getBoundingClientRect().width < 560));
  }

  document.addEventListener('predictor:change', (e) => render(e.detail));
  document.addEventListener('dashboard:redraw', () => { last = null; render(); });
  return { render };
}
