// Model predictions: builds the form and updates all three models' estimates on every input.
import { DEFAULT_PROFILE, predictLR, predictRF, predictGAM, vectorize, disagreement, estimateParts, clampInput, explainLR, stepAlign } from './models.js';
import { LABELS } from './charts.js';
import { limitations, pairStatus, GLUCOSE, HBA1C } from './coverage.js';
import { t, pick, num, englishModelName, locale, estimatePercent, disagreementNumber } from './i18n.js';
import { CONTENT } from './content.js';

const SLIDERS = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level'];
const UNITS = { age: 'years', bmi: 'kg/m²', HbA1c_level: '%', blood_glucose_level: 'mg/dL' };
const UNITS_EL = { age: 'έτη', bmi: 'kg/m²', HbA1c_level: '%', blood_glucose_level: 'mg/dL' };
const SHORT = { age: 'Age', bmi: 'BMI', HbA1c_level: 'HbA1c', blood_glucose_level: 'Blood glucose' };
const SHORT_EL = { age: 'Ηλικία', bmi: 'BMI', HbA1c_level: 'HbA1c', blood_glucose_level: 'Γλυκόζη αίματος' };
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
  // Approved I5B wording (exactly as supplied by the owner). The I5B coverage disclaimer supersedes the
  // earlier one.
  disclaimer: () => pick('This information describes training data coverage, not prediction confidence or medical reliability. It does not change your inputs or the model estimates.',
    'Οι πληροφορίες αυτές περιγράφουν την κάλυψη των δεδομένων εκπαίδευσης και όχι τη βεβαιότητα των προβλέψεων ή την ιατρική αξιοπιστία τους. Δεν μεταβάλλουν τις τιμές που έχεις εισαγάγει ούτε τις εκτιμήσεις των μοντέλων.'),
  pair: {
    label: () => pick('Laboratory combination', 'Συνδυασμός εργαστηριακών τιμών'),
    recorded: () => pick('Recorded', 'Καταγεγραμμένη τιμή'),
    notRecorded: () => pick('Not recorded', 'Μη καταγεγραμμένη τιμή'),
    together: () => pick('Recorded together', 'Καταγεγραμμένος συνδυασμός'),
    notTogether: () => pick('Not recorded together', 'Μη καταγεγραμμένος συνδυασμός'),
    explainTogether: () => pick('This exact combination of HbA1c and blood glucose appears in the training data.',
      'Ο συγκεκριμένος συνδυασμός HbA1c και γλυκόζης αίματος υπάρχει στα δεδομένα εκπαίδευσης.'),
    explainNotTogether: () => pick('Both laboratory values appear individually in the training data, but no training record contains this exact combination.',
      'Και οι δύο εργαστηριακές τιμές εμφανίζονται μεμονωμένα στα δεδομένα εκπαίδευσης, αλλά καμία εγγραφή δεν περιέχει τον συγκεκριμένο συνδυασμό.'),
    explainValueMissing: () => pick('At least one laboratory value is absent from the training data. This exact combination has therefore not been observed during training.',
      'Τουλάχιστον μία από τις εργαστηριακές τιμές απουσιάζει από τα δεδομένα εκπαίδευσης. Επομένως, ο συγκεκριμένος συνδυασμός δεν έχει παρατηρηθεί κατά την εκπαίδευση των μοντέλων.'),
    records: () => pick('Training records with this combination', 'Εγγραφές εκπαίδευσης με αυτόν τον συνδυασμό'),
    limitation: () => pick('A recorded laboratory combination does not establish that the complete input profile is represented in the training data.',
      'Η παρουσία ενός συνδυασμού εργαστηριακών τιμών δεν συνεπάγεται ότι το σύνολο των χαρακτηριστικών που έχουν εισαχθεί εκπροσωπείται στα δεδομένα εκπαίδευσης.'),
  },
  show: () => pick('Show details', 'Εμφάνιση λεπτομερειών'),
  hide: () => pick('Hide details', 'Απόκρυψη λεπτομερειών'),
  // Shown if coverage.json fails to load (V9).
  unavailable: () => pick('Training data coverage is currently unavailable. Model estimates remain available, but coverage limitations cannot be assessed.',
    'Η ένδειξη κάλυψης των δεδομένων εκπαίδευσης δεν είναι προσωρινά διαθέσιμη. Οι εκτιμήσεις των μοντέλων παραμένουν διαθέσιμες, αλλά δεν είναι δυνατή η αξιολόγηση των περιορισμών κάλυψης.'),
};
// Approved I5A wording, exactly as supplied by the owner (EN and EL). Do not edit here without new
// approved text.
const COMPARISON = {
  heading: () => pick('Educational model comparison', 'Εκπαιδευτική σύγκριση μοντέλων'),
  role: {
    lr: () => pick('Linear baseline', 'Γραμμικό μοντέλο αναφοράς'),
    rf: () => pick('Tree ensemble', 'Σύνολο δέντρων αποφάσεων'),
    gam: () => pick('Constrained additive model', 'Προσθετικό μοντέλο με περιορισμούς'),
  },
  exact: () => pick('Exact model output', 'Ακριβής τιμή εξόδου του μοντέλου'),
  exactNote: () => pick('An exact 0% or 100% is a property of the model\'s output. It does not establish medical certainty.',
    'Η ακριβής τιμή 0% ή 100% αποτελεί χαρακτηριστικό της εξόδου του μοντέλου και δεν συνεπάγεται ιατρική βεβαιότητα.'),
  reference: () => pick('Dataset positive-label rate', 'Ποσοστό θετικών καταγραφών στο σύνολο δεδομένων'),
  referenceNote: () => pick('The proportion of records labelled positive in the cleaned dataset. This is a descriptive reference, not a medical threshold or an estimate of population prevalence.',
    'Το ποσοστό των εγγραφών που έχουν χαρακτηριστεί ως θετικές στο σύνολο δεδομένων μετά τον καθαρισμό του. Αποτελεί περιγραφικό σημείο αναφοράς και όχι ιατρικό όριο ή εκτίμηση του επιπολασμού στον γενικό πληθυσμό.'),
  disagreement: () => pick('Model disagreement', 'Απόκλιση μεταξύ μοντέλων'),
  unit: () => pick('percentage points', 'ποσοστιαίες μονάδες'),
  disagreementNote: () => pick('The difference between the highest and lowest model estimates. This is not a measure of prediction uncertainty.',
    'Η διαφορά μεταξύ της υψηλότερης και της χαμηλότερης εκτίμησης των μοντέλων. Δεν αποτελεί μέτρο της αβεβαιότητας των προβλέψεων.'),
  // The compact results strip's note, shown only while a model gives exactly 0% or 100% (approved I5C-1 closure wording).
  stripExactNote: () => pick('An exact 0% or 100% model output does not imply medical certainty.',
    'Η ακριβής τιμή 0% ή 100% ενός μοντέλου δεν συνεπάγεται ιατρική βεβαιότητα.'),
  // Always shown beneath the model disagreement (approved I5C-2B wording; replaces the last sentence of the
  // "Understanding the model estimates" paragraph).
  differences: () => pick('Differences between model estimates reflect model structure and dataset limitations, not established differences in medical risk.',
    'Οι διαφορές μεταξύ των εκτιμήσεων οφείλονται στη δομή των μοντέλων και στους περιορισμούς του συνόλου δεδομένων και δεν τεκμηριώνουν διαφορές στον ιατρικό κίνδυνο.'),
};
// Scale ticks, as fractions of the 0–100% scale.
const TICKS = [0, 0.25, 0.5, 0.75, 1];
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

  // Result area: one row per model, in a fixed order, all three always shown with equal weight. Each
  // card is identified by its model (colour, shape, abbreviation, name and a permanent role line); the
  // estimate itself is shown in the neutral text colour, never coloured by its size.
  const models = data.models.models.map((name) => {
    const key = data.models.keys[name];
    return { name, key, abbr: ABBR[key], model: data[`model_${key}`], predict: PREDICT[key] };
  });
  const readouts = {};
  const readoutWrap = el('div', { class: 'readouts' });
  for (const m of models) {
    const ids = ['name', 'value', 'role', 'exact'].map((part) => `readout-${m.key}-${part}`);
    const value = el('p', { class: 'readout-value', id: ids[1] }, '–');
    const role = el('p', { class: 'readout-role', id: ids[2] }, COMPARISON.role[m.key]());
    // Holds its text only while shown, so the page's text never carries a descriptor that does not apply.
    const exact = el('p', { class: 'readout-exact', id: ids[3], hidden: '' });
    // The row's accessible name is its own visible text: model, estimate, role (and, for an exact 0% or
    // 100%, the exact-output descriptor; render() adds it only while it is shown).
    const card = el('div', { class: 'readout', 'data-model': m.name, 'data-key': m.key, role: 'group', 'aria-labelledby': ids.slice(0, 3).join(' ') },
      el('p', { class: 'readout-id' }, glyph(m.key), el('span', { class: 'readout-abbr', 'aria-hidden': 'true' }, m.abbr),
        el('span', { class: 'readout-name', id: ids[0] }, englishModelName(m.name))),
      value, role, exact);
    readouts[m.name] = { card, value, exact, ids };
    readoutWrap.append(card);
  }
  // Shown once, beneath the cards, while any model gives exactly 0% or 100%.
  const exactNote = el('p', { class: 'exact-note', id: 'exact-note', hidden: '' });

  // Shared scale: a neutral 0–100% track behind three aligned lanes (one per model), with ticks at 0, 25,
  // 50, 75 and 100% and a dashed reference line at the dataset's positive-label rate (summary.json; not a
  // threshold). The track, lanes, ticks and reference line share one frame, inset by half a marker on
  // each side, so a marker sits at exactly its estimate's position and is drawn whole at 0% and 100%.
  const rate = data.summary.positive_rate;
  const rateText = `${num(rate * 100, 2)}%`;
  const track = el('div', { class: 'scale-track', 'aria-hidden': 'true' },
    ...TICKS.slice(1, -1).map((f) => el('span', { class: 'scale-grid', style: `left:${f * 100}%` })),
    el('span', { class: 'scale-ref', style: `left:${rate * 100}%` }));
  const markers = {};
  const lanes = models.map((m) => {
    markers[m.name] = el('span', { class: `marker ${m.key}` }, glyph(m.key, 'marker-glyph'));
    return el('div', { class: 'lane', 'data-key': m.key }, markers[m.name]);
  });
  const laneIds = el('div', { class: 'lane-ids', 'aria-hidden': 'true' },
    ...models.map((m) => el('span', { class: 'lane-id', 'data-key': m.key }, glyph(m.key), m.abbr)));
  const ticks = el('div', { class: 'scale-ticks', 'aria-hidden': 'true' },
    ...TICKS.map((f) => el('span', { 'data-tick': String(f * 100), style: `left:${f * 100}%` }, `${num(f * 100)}%`)));
  const plot = el('div', { class: 'scale-plot' }, track, el('div', { class: 'lanes', 'aria-hidden': 'true' }, ...lanes), ticks);
  const scale = el('div', { class: 'scale', role: 'img', 'aria-label': t('Model estimate scale') }, laneIds, plot);
  // The reference line's key, beneath the scale: its name, value and what it is (and is not).
  const reference = el('div', { class: 'scale-key' },
    el('p', { class: 'scale-key-label' }, el('span', { class: 'scale-key-line', 'aria-hidden': 'true' }),
      el('span', {}, `${COMPARISON.reference()}: `, el('span', { class: 'scale-key-value' }, rateText))),
    el('p', { class: 'scale-key-note' }, COMPARISON.referenceNote()));

  // Model disagreement, always shown beneath the chart: the highest minus the lowest unrounded estimate.
  const spreadValue = el('span', { class: 'disagreement-number' }, '–');
  const spread = el('div', { class: 'disagreement', role: 'group', 'aria-labelledby': 'disagreement-h' },
    el('h4', { id: 'disagreement-h' }, COMPARISON.disagreement()),
    el('p', { class: 'disagreement-value' }, spreadValue, ` ${COMPARISON.unit()}`),
    el('p', { class: 'disagreement-note' }, COMPARISON.disagreementNote()));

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
  // Reading order of the results column (I5C-2B), in the DOM itself rather than by CSS:
  //   the comparison group: heading, cards, exact-output note (while shown), the section's educational
  //   disclaimer, scale, reference key, disagreement and the model-differences qualification;
  //   then the coverage notice, the "Understanding the model estimates" disclosure (closed by default,
  //   holding the Logistic Regression driver sentence and the model explanation) and the sensitivity link.
  // The disclaimer is the page's own paragraph (HTML, after the predictor grid), moved next to the
  // estimates; without this script it stays where the HTML puts it.
  const disclaimer = document.querySelector('#predict > .disclaimer');
  const differences = el('p', { class: 'differences-note' }, COMPARISON.differences());
  const comparison = el('div', { class: 'comparison', role: 'group', 'aria-labelledby': 'comparison-h' },
    el('h3', { id: 'comparison-h', class: 'comparison-h' }, COMPARISON.heading()),
    readoutWrap, exactNote, ...(disclaimer ? [disclaimer] : []), scale, reference, spread, differences);
  // A native disclosure (HTML): no script opens, closes or remembers it. The driver sentence is updated by
  // render() whether it is open or closed, and is never announced (the live summary is unchanged).
  const interpretation = result.querySelector('details.estimate-note');
  if (interpretation) interpretation.querySelector('summary').after(drivers);
  else result.append(drivers);
  result.prepend(comparison, notice.node);
  result.append(el('p', { class: 'sens-link' }, sensLink));

  // Results strip (I5C-1): a compact copy of the three estimates and the model disagreement directly beneath
  // the laboratory inputs, shown only while the form and the results are stacked (narrow screens; see
  // styles.css), so the estimates stay in view while a laboratory value is edited. It repeats the cards'
  // own text, set in render() from the same values (nothing is recalculated or re-rounded), and is hidden
  // from assistive technology, which already reaches the cards and hears the one live-region summary.
  const stripValues = {};
  const stripGap = el('span', { class: 'strip-value' }, '–');
  // Beneath the disagreement, only while a model's raw output is exactly 0 or 1 (estimateParts, as for the cards).
  const stripExact = el('p', { class: 'strip-exact', hidden: '' });
  const strip = el('div', { class: 'result-strip', 'aria-hidden': 'true' },
    ...models.map((m) => {
      stripValues[m.name] = el('span', { class: 'strip-value' }, '–');
      return el('div', { class: 'strip-model', 'data-key': m.key },
        el('span', { class: 'strip-id' }, glyph(m.key), el('span', { class: 'strip-abbr' }, m.abbr)), stripValues[m.name]);
    }),
    el('p', { class: 'strip-gap' }, `${COMPARISON.disagreement()}: `, stripGap, ` ${COMPARISON.unit()}`), stripExact);
  inputs.blood_glucose_level.node.after(strip);

  // Training-data coverage: a compact panel beneath the results, shown for every valid input (I5B). It
  // summarises whether HbA1c and blood glucose are recorded training values and whether the exact pair
  // occurs in a training record; the earlier limitations (gaps, unusual recorded values, the coarse
  // combination) follow with a native disclosure for their details. Everything is updated in place, so
  // the disclosure's open state and keyboard focus survive input changes. Coverage describes the training
  // data only: it never changes inputs or estimates and is not a confidence or reliability measure.
  function coverageNotice() {
    const heading = el('h3', { id: 'coverage-heading' }, COVERAGE.heading());
    // Compact laboratory summary, shown for every valid input: each value recorded or not, and the exact
    // pair recorded together or not (with its number of training records). Plain text, no badge or colour.
    const row = (labelText, cls) => {
      const dd = el('dd', {});
      return { node: el('div', { class: `coverage-row ${cls}` }, el('dt', {}, labelText), dd), dd };
    };
    const rows = {
      hba1c: row(shortName(HBA1C), 'coverage-row-hba1c'),
      glucose: row(shortName(GLUCOSE), 'coverage-row-glucose'),
      pair: row(COVERAGE.pair.label(), 'coverage-row-pair'),
      records: row(COVERAGE.pair.records(), 'coverage-row-records'),
    };
    const lab = el('dl', { class: 'coverage-lab' }, ...Object.values(rows).map((r) => r.node));
    const pairNote = el('p', { class: 'coverage-pair-note' });
    const pairLimit = el('p', { class: 'coverage-pair-limit' }, COVERAGE.pair.limitation());
    const summaryText = el('p', { class: 'coverage-summary' });
    const toggleText = el('span', {}, COVERAGE.show());
    const list = el('ul', { class: 'coverage-list' });
    const details = el('details', {}, el('summary', {}, toggleText), list);
    details.addEventListener('toggle', () => { toggleText.textContent = details.open ? COVERAGE.hide() : COVERAGE.show(); });
    const disclaimer = el('p', { class: 'coverage-disclaimer' }, COVERAGE.disclaimer());
    const node = el('div', { class: 'coverage', role: 'group', 'aria-labelledby': 'coverage-heading' },
      infoIcon(), el('div', { class: 'coverage-body' }, heading, lab, pairNote, pairLimit, summaryText, details, disclaimer));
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
        const parts = [lab, pairNote, pairLimit, summaryText, details, disclaimer];
        if (!data.coverage) {
          // Without the metadata, the inputs are never presented as adequately represented.
          summaryText.textContent = COVERAGE.unavailable();
          for (const part of parts) part.hidden = part !== summaryText;
          node.dataset.state = 'unavailable';
          delete node.dataset.pair;
          return summaryText.textContent;
        }
        // Exact lookup of the two laboratory values as entered: never rounded or moved to a recorded value.
        const pair = pairStatus(data.coverage, p[HBA1C], p[GLUCOSE]);
        rows.hba1c.dd.textContent = pair.hba1c_recorded ? COVERAGE.pair.recorded() : COVERAGE.pair.notRecorded();
        rows.glucose.dd.textContent = pair.glucose_recorded ? COVERAGE.pair.recorded() : COVERAGE.pair.notRecorded();
        rows.pair.dd.textContent = pair.recorded_together ? COVERAGE.pair.together() : COVERAGE.pair.notTogether();
        rows.records.node.hidden = !pair.recorded_together;
        rows.records.dd.textContent = !pair.recorded_together ? '' : typeof pair.records === 'number' ? num(pair.records) : pair.records;
        const state = pair.recorded_together ? 'recorded' : pair.hba1c_recorded && pair.glucose_recorded ? 'not-recorded' : 'value-not-recorded';
        pairNote.textContent = { recorded: COVERAGE.pair.explainTogether, 'not-recorded': COVERAGE.pair.explainNotTogether,
          'value-not-recorded': COVERAGE.pair.explainValueMissing }[state]();
        pairLimit.hidden = !pair.recorded_together;
        lab.hidden = pairNote.hidden = disclaimer.hidden = false;
        node.dataset.pair = state;
        node.dataset.records = pair.recorded_together ? String(pair.records) : '';
        // The earlier limitations (gaps, unusual recorded values, coarse combination), with their details.
        const found = limitations(data.coverage, p);
        node.dataset.state = found.length ? 'limited' : 'none';
        node.dataset.kinds = found.map((l) => l.kind).join(' ');
        summaryText.hidden = details.hidden = found.length === 0;
        summaryText.textContent = !found.length ? '' : found.length > 1 ? COVERAGE.summary.multiple() : COVERAGE.summary[found[0].kind]();
        list.replaceChildren(...found.map((l) => item(l, p)));
        return [`${COVERAGE.pair.label()}: ${rows.pair.dd.textContent}`, summaryText.textContent].filter(Boolean).join('. ');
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
    const p = patient();
    // Each model's own estimate, unchanged: no smoothing, averaging or adjustment.
    const probs = Object.fromEntries(models.map((m) => [m.name, m.predict(m.model, vectorize(m.model.features, p))]));
    let anyExact = false;
    for (const [name, prob] of Object.entries(probs)) {
      const r = readouts[name];
      const { exact } = estimateParts(prob);
      anyExact ||= exact;
      r.value.textContent = estimatePercent(prob);
      stripValues[name].textContent = r.value.textContent;
      r.exact.hidden = !exact;
      r.exact.textContent = exact ? COMPARISON.exact() : '';
      r.card.toggleAttribute('data-exact', exact);
      r.card.setAttribute('aria-labelledby', (exact ? r.ids : r.ids.slice(0, 3)).join(' '));
      if (exact) r.card.setAttribute('aria-describedby', exactNote.id);
      else r.card.removeAttribute('aria-describedby');
      // Exact position: never moved away from the estimate's value (no clamping at the ends).
      markers[name].style.left = `${prob * 100}%`;
      markers[name].dataset.prob = String(prob);
    }
    exactNote.hidden = !anyExact;
    exactNote.textContent = anyExact ? COMPARISON.exactNote() : '';
    stripExact.hidden = !anyExact;
    stripExact.textContent = anyExact ? COMPARISON.stripExactNote() : '';
    // From the unrounded estimates, never from the text shown in the cards.
    const gap = disagreement(probs);
    spreadValue.textContent = disagreementNumber(gap);
    stripGap.textContent = spreadValue.textContent;
    spread.dataset.value = String(gap);
    drivers.textContent = explain(p);
    const coverageSummary = notice.update(p);
    const spoken = Object.entries(probs)
      .map(([name, prob]) => `${englishModelName(name)} ${estimatePercent(prob)}${estimateParts(prob).exact ? `, ${COMPARISON.exact()}` : ''}`)
      .join('; ');
    scale.setAttribute('aria-label', `${t('Model estimate scale')}: ${spoken}. ${COMPARISON.reference()}: ${rateText}`);
    const spokenGap = `${COMPARISON.disagreement()}: ${disagreementNumber(gap)} ${COMPARISON.unit()}`;
    announce([spoken, spokenGap, coverageSummary].filter(Boolean).join('. '));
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
    const model = englishModelName('Logistic Regression');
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
