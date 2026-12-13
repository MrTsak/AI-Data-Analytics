// Model predictions: builds the form and updates all three models' estimates on every input.
import { DEFAULT_PROFILE, predictLR, predictRF, predictGAM, vectorize, riskBand, bandSegments, displayPercent, clampInput, explainLR, stepAlign } from './models.js';
import { LABELS } from './charts.js';
import { limitations, GLUCOSE, HBA1C } from './coverage.js';
import { t, pick, num, modelName, locale } from './i18n.js';
import { CONTENT } from './content.js';

const SLIDERS = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level'];
const UNITS = { age: 'years', bmi: 'kg/m²', HbA1c_level: '%', blood_glucose_level: 'mg/dL' };
const UNITS_EL = { age: 'έτη', bmi: 'kg/m²', HbA1c_level: '%', blood_glucose_level: 'mg/dL' };
const SHORT = { age: 'Age', bmi: 'BMI', HbA1c_level: 'HbA1c', blood_glucose_level: 'Blood glucose' };
const SHORT_EL = { age: 'Ηλικία', bmi: 'BMI', HbA1c_level: 'HbA1c', blood_glucose_level: 'Γλυκόζη αίματος' };
const BAND_VAR = { Low: '--neg', Moderate: '--mid', High: '--pos' };
// The segments sit behind all three lanes, so they are paler than on the old single track.
const BAND_OPACITY = { Low: 0.16, Moderate: 0.2, High: 0.16 };
const PREDICT = { lr: predictLR, rf: predictRF, gam: predictGAM };
// Short identifiers shown with each model's shape (circle, square, triangle) in the rows and lanes.
const ABBR = { lr: 'LR', rf: 'RF', gam: 'GAM' };
const SVG_NS = 'http://www.w3.org/2000/svg';
const SHAPES = {
  lr: ['circle', { cx: 8, cy: 8, r: 6.2 }],
  rf: ['rect', { x: 2, y: 2, width: 12, height: 12, rx: 1.5 }],
  gam: ['path', { d: 'M8 1.5 15 14.5H1z' }],
};

// Approved coverage wording (docs/content-inventory.md, V1–V8), exactly as supplied. Do not edit here
// without new approved text.
const COVERAGE = {
  heading: () => pick('Training data coverage', 'Κάλυψη δεδομένων εκπαίδευσης'),
  summary: {
    transition: () => pick('An input falls within a gap in the training data.', 'Μια τιμή εισόδου βρίσκεται σε κενό των δεδομένων εκπαίδευσης.'),
    multiple: () => pick('Multiple limitations in training data coverage.', 'Πολλαπλοί περιορισμοί στην κάλυψη των δεδομένων εκπαίδευσης.'),
    unsupported: () => pick('An input has insufficient coverage in the training data.', 'Μια τιμή εισόδου δεν καλύπτεται επαρκώς από τα δεδομένα εκπαίδευσης.'),
    sparse: () => pick('Few training observations are available near an input value.', 'Υπάρχουν λίγες παρατηρήσεις εκπαίδευσης κοντά σε μια τιμή εισόδου.'),
    combination: () => pick('The combination of characteristics is poorly represented.', 'Ο συνδυασμός χαρακτηριστικών δεν εκπροσωπείται επαρκώς.'),
    between: () => pick('An input lies between recorded training values.', 'Μια τιμή εισόδου βρίσκεται μεταξύ καταγεγραμμένων τιμών.'),
    isolated: () => pick('An input has an unusual pattern in the training data.', 'Μια τιμή εισόδου παρουσιάζει ασυνήθιστο μοτίβο στα δεδομένα εκπαίδευσης.'),
  },
  detail: {
    recorded: () => pick('This value is present in the training data.', 'Η τιμή αυτή υπάρχει στα δεδομένα εκπαίδευσης.'),
    between: (lo, hi) => pick(`No training observations between ${lo} and ${hi}.`, `Δεν υπάρχουν παρατηρήσεις εκπαίδευσης μεταξύ ${lo} και ${hi}.`),
    transition: (lo, hi) => pick(`No observations between ${lo} and ${hi}, where observed diabetes rates differ sharply.`,
      `Δεν υπάρχουν παρατηρήσεις μεταξύ ${lo} και ${hi}, όπου τα ποσοστά διαβήτη διαφέρουν σημαντικά.`),
    sparse: () => pick('Few training observations near this value.', 'Λίγες παρατηρήσεις εκπαίδευσης κοντά σε αυτή την τιμή.'),
    unsupported: () => pick('Insufficient training observations near this value.', 'Ανεπαρκείς παρατηρήσεις εκπαίδευσης κοντά σε αυτή την τιμή.'),
    isolated: () => pick('The observed diabetes rate differs sharply from those at neighbouring recorded values.',
      'Το παρατηρούμενο ποσοστό διαβήτη διαφέρει σημαντικά από εκείνα των γειτονικών καταγεγραμμένων τιμών.'),
    combination: () => pick('Few or no training observations share these ranges and conditions.',
      'Λίγες ή καθόλου παρατηρήσεις εκπαίδευσης αντιστοιχούν σε αυτά τα εύρη τιμών και τις παθήσεις.'),
  },
  disclaimer: () => pick('This indicator describes training data coverage, not prediction confidence or medical reliability. It does not change your inputs or the model estimates.',
    'Η ένδειξη αυτή αφορά την κάλυψη των δεδομένων εκπαίδευσης και όχι τη βεβαιότητα των εκτιμήσεων ή την ιατρική αξιοπιστία τους. Δεν μεταβάλλει τις τιμές εισόδου ούτε τις εκτιμήσεις των μοντέλων.'),
  show: () => pick('Show details', 'Εμφάνιση λεπτομερειών'),
  hide: () => pick('Hide details', 'Απόκρυψη λεπτομερειών'),
  // Shown if coverage.json fails to load (V9).
  unavailable: () => pick('Training data coverage is currently unavailable. Model estimates remain available, but coverage limitations cannot be assessed.',
    'Η ένδειξη κάλυψης των δεδομένων εκπαίδευσης δεν είναι προσωρινά διαθέσιμη. Οι εκτιμήσεις των μοντέλων παραμένουν διαθέσιμες, αλλά δεν είναι δυνατή η αξιολόγηση των περιορισμών κάλυψης.'),
};
const STEP_DECIMALS = { age: 0, bmi: 1, HbA1c_level: 1, blood_glucose_level: 0 };

// Names as shown on this page: English on the English page, Greek on the Greek page.
const shortName = (feat) => pick(SHORT[feat], SHORT_EL[feat]);
const unitsOf = (feat) => pick(UNITS[feat], UNITS_EL[feat]);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') node.className = v;
    // Styles go through element.style: the Content Security Policy blocks style attributes.
    else if (k === 'style') node.style.cssText = v;
    else node.setAttribute(k, v);
  }
  node.append(...children);
  return node;
}

// A model's shape. Colours come from styles.css classes (CSP: no style attributes on SVG).
function glyph(key, extra = '') {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('class', `glyph ${key} ${extra}`.trim());
  svg.setAttribute('viewBox', '0 0 16 16');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('focusable', 'false');
  const [tag, attrs] = SHAPES[key];
  const shape = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) shape.setAttribute(k, v);
  svg.append(shape);
  return svg;
}

// A neutral information icon (decorative: the heading names the notice).
function infoIcon() {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('class', 'coverage-icon');
  svg.setAttribute('viewBox', '0 0 20 20');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('focusable', 'false');
  const circle = document.createElementNS(SVG_NS, 'circle');
  for (const [k, v] of Object.entries({ cx: 10, cy: 10, r: 8.25, fill: 'none', 'stroke-width': 1.5 })) circle.setAttribute(k, v);
  const dot = document.createElementNS(SVG_NS, 'circle');
  for (const [k, v] of Object.entries({ cx: 10, cy: 6.2, r: 1.1 })) dot.setAttribute(k, v);
  const bar = document.createElementNS(SVG_NS, 'path');
  for (const [k, v] of Object.entries({ d: 'M10 9v5.5', 'stroke-width': 1.8, 'stroke-linecap': 'round' })) bar.setAttribute(k, v);
  svg.append(circle, dot, bar);
  return svg;
}

function sliderRow(feat, r, onChange) {
  const id = `in-${feat}`;
  const { lo, hi } = stepAlign(r);
  // The approved default profile (models.js); an emptied or invalid box also falls back to it.
  const start = Math.min(hi, Math.max(lo, DEFAULT_PROFILE[feat]));
  r = { ...r, mean: DEFAULT_PROFILE[feat] };
  const range = el('input', { type: 'range', id: `${id}-range`, min: lo, max: hi, step: r.step, value: start,
    'aria-label': pick(`${SHORT[feat]} slider`, `${SHORT_EL[feat]} ρυθμιστής`) });
  // No min on the number box: browsers step from min, and the data minimum isn't a round number.
  const number = el('input', { type: 'number', id, step: r.step, value: start, inputmode: 'decimal' });
  range.addEventListener('input', () => { number.value = range.value; onChange(); });
  number.addEventListener('input', () => {
    range.value = clampInput(number.value, r);
    onChange();
  });
  number.addEventListener('change', () => { number.value = clampInput(number.value, r); onChange(); });
  const label = el('label', { for: id }, shortName(feat), ' ', el('small', {}, unitsOf(feat)));
  return { node: el('div', { class: 'row' }, el('div', { class: 'row-head' }, label, number), range), number, range };
}

// Two decimals everywhere; displayPercent keeps the shown number in the category shown.
function formatProb(p, base) {
  const { prefix, hundredths } = displayPercent(p, base);
  return `${prefix}${num(hundredths / 100, 2)}%`;
}

export function setupPredictor(data) {
  const form = document.getElementById('predict-form');
  const result = document.getElementById('predict-result');
  const { numeric, smoking } = data.form;
  const inputs = {};
  const update = () => render();

  // Gender
  const gender = el('div', { class: 'segmented', role: 'radiogroup', 'aria-label': t('Gender') },
    ...['Female', 'Male'].map((g, i) => {
      const radio = el('input', { type: 'radio', name: 'gender', value: g });
      if (g === DEFAULT_PROFILE.gender) radio.checked = true;
      radio.addEventListener('change', update);
      return el('label', {}, radio, el('span', {}, t(g)));
    }));
  form.append(el('div', { class: 'row' }, el('span', { class: 'row-head' }, t('Gender')), gender));

  for (const feat of SLIDERS) {
    const row = sliderRow(feat, numeric[feat], update);
    inputs[feat] = row;
    form.append(row.node);
  }

  const checks = el('div', { class: 'checks' });
  for (const feat of ['hypertension', 'heart_disease']) {
    const box = el('input', { type: 'checkbox', id: `in-${feat}` });
    box.checked = Boolean(DEFAULT_PROFILE[feat]);
    box.addEventListener('change', update);
    inputs[feat] = box;
    checks.append(el('label', { for: `in-${feat}` }, box, t(LABELS[feat])));
  }
  form.append(checks);

  const select = el('select', { id: 'in-smoking' }, ...smoking.map((s) => new Option(t(s.label), s.value)));
  select.value = DEFAULT_PROFILE.smoking_history;
  select.addEventListener('change', update);
  form.append(el('label', { class: 'field', for: 'in-smoking' }, el('span', {}, t('Smoking history')), select));
  form.addEventListener('submit', (e) => e.preventDefault());

  // Result area: one row per model, in a fixed order, all three always shown with equal weight.
  const models = data.models.models.map((name) => {
    const key = data.models.keys[name];
    return { name, key, abbr: ABBR[key], model: data[`model_${key}`], predict: PREDICT[key] };
  });
  const readouts = {};
  const readoutWrap = el('div', { class: 'readouts' });
  for (const m of models) {
    const ids = ['name', 'value', 'band'].map((part) => `readout-${m.key}-${part}`);
    const value = el('p', { class: 'readout-value', id: ids[1] }, '–');
    const band = el('p', { class: 'readout-band', id: ids[2] }, '');
    // The row's accessible name is its own visible text: model, estimate, category.
    const card = el('div', { class: 'readout', 'data-model': m.name, 'data-key': m.key, role: 'group', 'aria-labelledby': ids.join(' ') },
      el('p', { class: 'readout-id' }, glyph(m.key), el('span', { class: 'readout-abbr', 'aria-hidden': 'true' }, m.abbr),
        el('span', { class: 'readout-name', id: ids[0] }, modelName(m.name))),
      value, band);
    readouts[m.name] = { card, value, band };
    readoutWrap.append(card);
  }

  // Shared scale: the category segments are drawn once, behind three aligned lanes (one per model).
  // The segments, lanes and labels share one frame, so a marker sits at exactly its estimate's
  // position, 0% and 100% included, and always inside the segment named in its row.
  const prior = data.summary.positive_rate;
  const segments = bandSegments(prior);
  const width = ({ from, to }) => `width:${(to - from) * 100}%`;
  const track = el('div', { class: 'scale-track', 'aria-hidden': 'true' },
    ...segments.map((s) => el('span', { 'data-band': s.band,
      style: `${width(s)};background:var(${BAND_VAR[s.band]});opacity:${BAND_OPACITY[s.band]}` })));
  const markers = {};
  const lanes = models.map((m) => {
    markers[m.name] = el('span', { class: `marker ${m.key}` }, glyph(m.key, 'marker-glyph'));
    return el('div', { class: 'lane', 'data-key': m.key }, markers[m.name]);
  });
  const laneIds = el('div', { class: 'lane-ids', 'aria-hidden': 'true' },
    ...models.map((m) => el('span', { class: 'lane-id', 'data-key': m.key }, glyph(m.key), m.abbr)));
  // Label widths come from the same segments, as custom properties read by styles.css.
  const labels = el('div', { class: 'scale-labels', style: segments.map((s) => `--w-${s.band}:${(s.to - s.from) * 100}%`).join(';') },
    ...segments.map((s) => el('span', { 'data-band': s.band }, t(s.band))));
  const ends = el('div', { class: 'scale-ends' }, el('span', {}, `${num(0)}%`), el('span', {}, `${num(100)}%`));
  const plot = el('div', { class: 'scale-plot' }, track, el('div', { class: 'lanes', 'aria-hidden': 'true' }, ...lanes), labels, ends);
  const scale = el('div', { class: 'scale', role: 'img', 'aria-label': t('Model estimate scale') }, laneIds, plot);
  const drivers = el('p', { class: 'drivers' });
  const notice = coverageNotice();
  // Link to the sensitivity section (P8); focus moves to its heading.
  const sensLink = el('a', { href: '#sensitivity', class: 'link' }, CONTENT.P8());
  // Handled here rather than by the browser's fragment navigation, which in Firefox completes after any
  // focus change and leaves focus on the body.
  sensLink.addEventListener('click', (e) => {
    const heading = document.getElementById('sensitivity-h');
    if (!heading || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    if (location.hash !== '#sensitivity') history.pushState(null, '', '#sensitivity');
    heading.focus();
  });
  // The page's explanatory note stays after the results.
  result.prepend(readoutWrap, scale, notice.node, drivers, el('p', { class: 'sens-link' }, sensLink));

  // Category labels that would touch (narrow screens, longer Greek words) move to a second row.
  // Only the labels move; segments and markers keep their exact positions.
  function fitLabels() {
    labels.classList.remove('two-rows');
    const r = [...labels.children].map((s) => {
      const range = document.createRange();
      range.selectNodeContents(s);
      return range.getBoundingClientRect();
    });
    if (r.some((b, i) => i && r[i - 1].right + 8 > b.left)) labels.classList.add('two-rows');
  }
  addEventListener('resize', fitLabels);
  document.fonts?.ready.then(fitLabels);

  // Training-data coverage: a compact notice beneath the results, shown only when an input or the
  // combination has a limitation. A native disclosure holds the details; it is updated in place, so its
  // open state and keyboard focus survive input changes. Coverage never changes inputs or estimates.
  function coverageNotice() {
    const heading = el('h3', { id: 'coverage-heading' }, COVERAGE.heading());
    const summaryText = el('p', { class: 'coverage-summary' });
    const toggleText = el('span', {}, COVERAGE.show());
    const list = el('ul', { class: 'coverage-list' });
    const details = el('details', {}, el('summary', {}, toggleText), list, el('p', { class: 'coverage-disclaimer' }, COVERAGE.disclaimer()));
    details.addEventListener('toggle', () => { toggleText.textContent = details.open ? COVERAGE.hide() : COVERAGE.show(); });
    const node = el('div', { class: 'coverage', role: 'group', 'aria-labelledby': 'coverage-heading', hidden: '' },
      infoIcon(), el('div', { class: 'coverage-body' }, heading, summaryText, details));
    // A space before a unit, except the percent sign (6.7%, 6,7%).
    const unit = (f) => (!UNITS[f] ? '' : UNITS[f] === '%' ? '%' : ` ${unitsOf(f)}`);
    const fmt = (f, v) => v.toLocaleString(locale, { minimumFractionDigits: STEP_DECIMALS[f], maximumFractionDigits: Math.max(2, STEP_DECIMALS[f]) });
    const label = (name, value, u = '') => el('span', { class: 'coverage-label' }, `${name}: ${value}${u}`);
    // A combination band, in the form's own steps: "< 126", "126–219", "≥ 220".
    const range = (f, edges, i, step) => {
      const lo = edges[i]; const hi = edges[i + 1];
      const open = { below: lo === -Infinity || lo < numeric[f].min, above: hi === Infinity || hi > numeric[f].max };
      if (open.below) return `< ${fmt(f, hi)}`;
      if (open.above) return `≥ ${fmt(f, lo)}`;
      return `${fmt(f, lo)}–${fmt(f, Math.round((hi - step) * 10) / 10)}`;
    };
    function item(l, p) {
      if (l.kind === 'combination') {
        const lay = data.coverage.combinations.layout;
        const b = l.bands;
        const yesNo = (v) => t(v ? 'Yes' : 'No');
        return el('li', {}, el('span', { class: 'coverage-detail' }, COVERAGE.detail.combination()),
          el('ul', { class: 'coverage-bands' },
            el('li', {}, label(shortName('age'), range('age', lay.age_bands, b.age, 1), unit('age'))),
            el('li', {}, label(shortName('bmi'), range('bmi', lay.bmi_bands, b.bmi, 0.1), unit('bmi'))),
            el('li', {}, label(shortName(GLUCOSE), range(GLUCOSE, [-Infinity, ...lay.glucose_regimes, Infinity], b.glucose, 1), unit(GLUCOSE))),
            el('li', {}, label(shortName(HBA1C), range(HBA1C, [-Infinity, ...lay.hba1c_regimes, Infinity], b.hba1c, 0.1), unit(HBA1C))),
            el('li', {}, label(t(LABELS.hypertension), yesNo(b.hypertension))),
            el('li', {}, label(t(LABELS.heart_disease), yesNo(b.heart_disease)))));
      }
      const f = l.feature;
      const text = {
        transition: () => COVERAGE.detail.transition(fmt(f, l.lo), fmt(f, l.hi)),
        between: () => COVERAGE.detail.between(fmt(f, l.lo), fmt(f, l.hi)),
        isolated: () => `${COVERAGE.detail.recorded()} ${COVERAGE.detail.isolated()}`,
        sparse: () => COVERAGE.detail.sparse(),
        unsupported: () => COVERAGE.detail.unsupported(),
      }[l.kind]();
      return el('li', { 'data-kind': l.kind }, label(shortName(f), fmt(f, p[f]), unit(f)), el('span', { class: 'coverage-detail' }, text));
    }
    return {
      node,
      update(p) {
        if (!data.coverage) {
          // Without the metadata, the inputs are never presented as adequately represented.
          summaryText.textContent = COVERAGE.unavailable();
          details.hidden = true;
          node.hidden = false;
          node.dataset.state = 'unavailable';
          return summaryText.textContent;
        }
        const found = limitations(data.coverage, p);
        node.hidden = found.length === 0;
        node.dataset.state = found.length ? 'limited' : 'none';
        node.dataset.kinds = found.map((l) => l.kind).join(' ');
        if (!found.length) return '';
        summaryText.textContent = found.length > 1 ? COVERAGE.summary.multiple() : COVERAGE.summary[found[0].kind]();
        list.replaceChildren(...found.map((l) => item(l, p)));
        return summaryText.textContent;
      },
    };
  }

  function patient() {
    const p = {
      gender: form.querySelector('input[name="gender"]:checked').value,
      smoking_history: select.value,
      hypertension: inputs.hypertension.checked ? 1 : 0,
      heart_disease: inputs.heart_disease.checked ? 1 : 0,
    };
    for (const feat of SLIDERS) p[feat] = clampInput(inputs[feat].number.value, { ...numeric[feat], mean: DEFAULT_PROFILE[feat] });
    return p;
  }

  function render() {
    fitLabels();
    const p = patient();
    // Each model's own estimate, unchanged: no smoothing, averaging or adjustment.
    const probs = Object.fromEntries(models.map((m) => [m.name, m.predict(m.model, vectorize(m.model.features, p))]));
    for (const [name, prob] of Object.entries(probs)) {
      const band = riskBand(prob, prior);
      const r = readouts[name];
      r.card.dataset.band = band;
      r.card.style.setProperty('--band', `var(${BAND_VAR[band]})`);
      r.value.textContent = formatProb(prob, prior);
      r.band.textContent = pick(`${band} model estimate`, `${t(band)} εκτίμηση του μοντέλου`);
      markers[name].dataset.band = band;
      // Exact position: never moved away from the estimate's value (no clamping at the ends).
      markers[name].style.left = `${prob * 100}%`;
      markers[name].dataset.prob = String(prob);
    }
    drivers.textContent = explain(p);
    const coverageSummary = notice.update(p);
    const spoken = Object.entries(probs)
      .map(([name, prob]) => `${modelName(name)} ${formatProb(prob, prior)}, ${pick(riskBand(prob, prior).toLowerCase(), t(riskBand(prob, prior)).toLowerCase())}`)
      .join('; ');
    scale.setAttribute('aria-label', `${t('Model estimate scale')}: ${spoken}`);
    announce(coverageSummary ? `${spoken}. ${coverageSummary}` : spoken);
    // The sensitivity section follows the same inputs (sensitivity.js).
    document.dispatchEvent(new CustomEvent('predictor:change', { detail: p }));
  }

  // Screen readers hear one short summary once the inputs settle, not every slider step.
  const summary = document.getElementById('predict-summary');
  let announceTimer;
  function announce(text) {
    clearTimeout(announceTimer);
    announceTimer = setTimeout(() => { if (summary) summary.textContent = text; }, 700);
  }

  function explain(p) {
    const names = explainLR(data.model_lr, vectorize(data.model_lr.features, p))
      .map((f) => shortName(f) ?? t(LABELS[f] ?? f))
      .map((name) => (['HbA1c', 'BMI'].includes(name) ? name : name.toLowerCase()));
    const model = modelName('Logistic Regression');
    if (!names.length) {
      return pick(
        `${model}: no value raises the estimate noticeably above the training-set averages.`,
        `${model}: δεν εντοπίζεται θετική συμβολή των επιμέρους τιμών σε σχέση με τις τιμές αναφοράς του μοντέλου (τους μέσους όρους του συνόλου εκπαίδευσης).`,
      );
    }
    return pick(
      `${model}: compared with the training-set averages, the biggest push upward comes from ${names.join(' and ')}.`,
      `${model}: οι μεταβλητές που συμβάλλουν περισσότερο στην αύξηση της εκτίμησης, σε σχέση με τους μέσους όρους του συνόλου εκπαίδευσης, είναι: ${names.join(' και ')}.`,
    );
  }

  render();
}
