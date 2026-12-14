// The sensitivity section: one lab value (glucose or HbA1c) varies across the form's range while every
// other input stays at the predictor's current value. Curves come from sensitivity-data.js (the production
// evaluators); training-data annotations from coverage.json (recorded values, transition gaps, isolated
// values). Curves are cached by the held inputs: moving the varied input only moves the current-value line.
import { LABELS, base, describe, palette } from './charts.js';
import { framed } from './compare-charts.js';
import { CONTENT } from './content.js';
import { ABBR, DASH, KEYS, LINE_WIDTH, SYMBOL, glyph, lineSample } from './identity.js';
import { displayPercent } from './models.js';
import { computeCurves, estimatesAt, fanTicks, heldKey } from './sensitivity-data.js';
import { featureLabel, isGreek, locale, modelName, num, pick, t } from './i18n.js';

const Plot = globalThis.Plot;
const FEATURES = ['blood_glucose_level', 'HbA1c_level'];
const DECIMALS = { blood_glucose_level: 0, HbA1c_level: 1, age: 0, bmi: 1 };
const UNITS = { age: ['years', 'έτη'], bmi: ['kg/m²', 'kg/m²'], HbA1c_level: ['%', '%'], blood_glucose_level: ['mg/dL', 'mg/dL'] };
const SHORT = { age: 'Age', bmi: 'BMI', HbA1c_level: 'HbA1c', blood_glucose_level: 'Blood glucose' };
const CACHE_LIMIT = 24;
const MARGIN_LEFT = 46; // the chart's left margin; MARGIN_X is both margins together
const MARGIN_X = 60;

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
const estimateText = (p, prior) => { const { prefix, hundredths } = displayPercent(p, prior); return `${prefix}${num(hundredths / 100, 2)}%`; };
// An input's name inside an English sentence starts in lower case ("blood glucose"), abbreviations unchanged.
const inSentence = (label) => (isGreek || /^[A-Z][A-Za-z0-9]*[A-Z0-9]/.test(label) ? label : label[0].toLowerCase() + label.slice(1));
const pp = (d) => `${d >= 0 ? '+' : '−'}${num(Math.abs(d) * 100, 1)}`;

export function setupSensitivity(data) {
  const section = document.getElementById('sensitivity');
  const models = { lr: data.model_lr, rf: data.model_rf, gam: data.model_gam };
  const names = data.models.models;
  const prior = data.summary.positive_rate;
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

  function held(p) {
    const yesNo = (v) => t(v ? 'Yes' : 'No');
    const other = FEATURES.find((f) => f !== feature);
    const parts = [
      `${t('Gender')}: ${t(p.gender)}`,
      `${t(SHORT.age)}: ${withUnit('age', p.age)}`,
      `${SHORT.bmi}: ${withUnit('bmi', p.bmi)}`,
      `${t(SHORT[other])}: ${withUnit(other, p[other])}`,
      `${t(LABELS.hypertension)}: ${yesNo(p.hypertension)}`,
      `${t(LABELS.heart_disease)}: ${yesNo(p.heart_disease)}`,
      `${t('Smoking history')}: ${t(data.form.smoking.find((s) => s.value === p.smoking_history)?.label ?? p.smoking_history)}`,
    ];
    return CONTENT.S7(parts.join(' · '));
  }

  function legend(lab) {
    const items = KEYS.map((k, i) => el('span', { class: 'legend-item', 'data-key': k }, glyph(k), lineSample(k), el('span', { class: 'model-abbr', 'aria-hidden': 'true' }, ABBR[k]), el('span', { class: 'sr-only' }, modelName(names[i]))));
    if (lab) {
      if (lab.gaps.some((g) => g.status === 'transition')) items.push(el('span', { class: 'legend-item', 'data-mark': 'gap' }, keySvg('key-box gap', '0 0 18 12', 'rect', { width: 18, height: 12 }), CONTENT.S3gap()));
      items.push(el('span', { class: 'legend-item', 'data-mark': 'recorded' }, keySvg('key-tick', '0 0 6 12', 'line', { x1: 3, y1: 1, x2: 3, y2: 11, 'stroke-width': 1.5 }), CONTENT.S3recorded()));
      if (lab.isolated_values.length) items.push(el('span', { class: 'legend-item', 'data-mark': 'isolated' }, keySvg('key-iso', '0 0 12 12', 'path', { d: 'M6 1 11 6 6 11 1 6z', 'stroke-width': 1.5 }), CONTENT.S3isolated()));
    }
    items.push(el('span', { class: 'legend-item', 'data-mark': 'current' }, keySvg('key-tick current', '0 0 6 12', 'line', { x1: 3, y1: 0, x2: 3, y2: 12, 'stroke-width': 1.5, 'stroke-dasharray': '1.5 2' }), CONTENT.S3current()));
    return el('p', { class: 'legend sens-legend-items' }, ...items);
  }

  function chart(curves, now, width, lab) {
    const c = palette();
    const below = -0.15; // the annotation strip under the 0% line: isolated markers above, recorded ticks below
    const marks = [];
    if (lab) {
      const gaps = lab.gaps.filter((g) => g.status === 'transition');
      marks.push(Plot.rect(gaps, { x1: 'lo', x2: 'hi', y1: below, y2: 1, fill: c.soft, fillOpacity: 0.16, className: 'mark-gap' }));
      // One tick per recorded value, its foot at the exact value. Where values lie closer together than
      // the chart can show apart (e.g. 158, 159 and 160 mg/dL on a phone), the tops of their ticks fan
      // out to a readable spacing, so every value stays visible and none is dropped or moved.
      marks.push(Plot.link(fanTicks(lab.values, curves.lo, curves.hi, width - MARGIN_X), {
        x1: 'x', x2: 'top', y1: below + 0.01, y2: below + 0.065, stroke: c.ink, strokeWidth: 1.5, className: 'mark-recorded',
      }));
      // S8: the isolated value's tooltip (an SVG <title>) explains the marker.
      marks.push(Plot.dot(lab.isolated_values, { x: (d) => d, y: -0.05, symbol: 'diamond2', r: 4.5, stroke: c.ink, strokeWidth: 1.5, fill: c.surface, className: 'mark-isolated', title: () => CONTENT.S8() }));
    }
    marks.push(Plot.ruleY([0], { stroke: c.soft }));
    marks.push(Plot.ruleX([now.x], { y1: below, y2: 1, stroke: c.ink, strokeWidth: 1.25, strokeDasharray: '1.5 3', className: 'mark-current' }));
    for (const k of KEYS) {
      if (k === 'rf') {
        // Separate horizontal segments, no connecting lines: nothing implies values between the steps.
        const rows = curves.segments.flatMap((s, i) => [{ x: s.x1, y: s.y, seg: i }, { x: s.x2, y: s.y, seg: i }]);
        marks.push(Plot.line(rows, { x: 'x', y: 'y', z: 'seg', stroke: c.models.rf, strokeWidth: LINE_WIDTH, className: 'curve-rf' }));
      } else {
        marks.push(Plot.line(curves[k], { x: 'x', y: 'y', stroke: c.models[k], strokeWidth: LINE_WIDTH, strokeDasharray: DASH[k], strokeLinecap: k === 'gam' ? 'round' : 'butt', className: `curve-${k}` }));
      }
    }
    for (const k of KEYS) marks.push(Plot.dot([{ x: now.x, y: now[k] }], { x: 'x', y: 'y', symbol: () => SYMBOL[k], fill: c.models[k], r: 5, stroke: c.surface, strokeWidth: 1.5, className: `marker-${k}` }));
    const fmt = (d) => `${num(d * 100)}%`;
    return Plot.plot({
      ...base(c, width), marginLeft: MARGIN_LEFT, marginRight: MARGIN_X - MARGIN_LEFT, marginTop: 10, marginBottom: 28,
      height: Math.round(Math.min(380, Math.max(260, width * 0.62))),
      x: { domain: [curves.lo, curves.hi], label: null, ticks: Math.max(4, Math.floor(width / 80)), tickSize: 0, tickPadding: 6 },
      y: { domain: [below, 1], label: null, grid: true, ticks: [0, 0.25, 0.5, 0.75, 1], tickFormat: fmt },
      marks,
    });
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
      const st = curves.steps[k];
      return [el('span', { 'aria-hidden': 'true' }, CONTENT.S10value(value(f, st.from), value(f, st.to), pp(st.change))),
        el('span', { class: 'sr-only' }, CONTENT.S10long(withUnit(f, st.from), withUnit(f, st.to), pp(st.change)))];
    };
    if (!narrow) {
      const head = el('thead', {}, el('tr', {}, el('th', { scope: 'col' }, CONTENT.S6value()), ...KEYS.map((k, i) => modelCell(k, i))));
      const body = el('tbody', {}, ...points.map(([label, x, cls]) => {
        const e = estimatesAt(models, p, f, x);
        return el('tr', { class: cls, 'data-x': String(x) }, el('th', { scope: 'row' }, `${label} ${withUnit(f, x)}`), ...KEYS.map((k) => el('td', {}, estimateText(e[k], prior))));
      }));
      body.append(el('tr', { class: 'steps' }, el('th', { scope: 'row' }, CONTENT.S10label()), ...KEYS.map((k) => el('td', {}, ...stepText(k)))));
      return el('table', { class: 'metrics sens-table' }, head, body);
    }
    const groups = points.map(([label, x, cls]) => {
      const e = estimatesAt(models, p, f, x);
      return el('tbody', { class: cls, 'data-x': String(x) }, el('tr', { class: 'group' }, el('th', { scope: 'rowgroup', colspan: '2' }, `${label} ${withUnit(f, x)}`)),
        ...KEYS.map((k, i) => el('tr', {}, modelCell(k, i, 'th', 'row'), el('td', {}, estimateText(e[k], prior)))));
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
    const label = CONTENT.S9(inSentence(t(SHORT[feature])), withUnit(feature, min), withUnit(feature, max), num(gapCount), withUnit(feature, now.x),
      KEYS.map((k, i) => CONTENT.S9model(modelName(names[i]), estimateText(now[k], prior))).join(CONTENT.summarySeparator()));
    host.replaceChildren(framed(describe(chart(curves, now, width, lab), label), { x: featureLabel(feature, LABELS), y: CONTENT.S4y() }));
    host.dataset.feature = feature;
    host.dataset.current = String(now.x);
    if (last !== feature || !document.getElementById('sens-legend').firstChild) document.getElementById('sens-legend').replaceChildren(legend(lab));
    last = feature;
    document.getElementById('sens-held').textContent = held(p);
    const wrap = document.getElementById('sens-table');
    // The wrap may be inside a closed disclosure (no width): the section's width decides.
    wrap.replaceChildren(table(curves, now, lab, p, section.getBoundingClientRect().width < 560));
  }

  document.addEventListener('predictor:change', (e) => render(e.detail));
  document.addEventListener('dashboard:redraw', () => { last = null; render(); });
  return { render };
}
