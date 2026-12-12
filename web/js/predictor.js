// Model predictions: builds the form and updates both models' estimates on every input.
import { predictLR, predictRF, vectorize, riskBand, bandSegments, displayPercent, clampInput, explainLR, stepAlign } from './models.js';
import { LABELS } from './charts.js';
import { t, pick, num, modelName } from './i18n.js';

const SLIDERS = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level'];
const UNITS = { age: 'years', bmi: 'kg/m²', HbA1c_level: '%', blood_glucose_level: 'mg/dL' };
const UNITS_EL = { age: 'έτη', bmi: 'kg/m²', HbA1c_level: '%', blood_glucose_level: 'mg/dL' };
const SHORT = { age: 'Age', bmi: 'BMI', HbA1c_level: 'HbA1c', blood_glucose_level: 'Blood glucose' };
const SHORT_EL = { age: 'Ηλικία', bmi: 'BMI', HbA1c_level: 'HbA1c', blood_glucose_level: 'Γλυκόζη αίματος' };
const BAND_VAR = { Low: '--neg', Moderate: '--mid', High: '--pos' };
const BAND_OPACITY = { Low: 0.35, Moderate: 0.45, High: 0.45 };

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

function sliderRow(feat, r, onChange) {
  const id = `in-${feat}`;
  const { lo, hi, start } = stepAlign(r);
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
      if (i === 0) radio.checked = true;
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
    box.addEventListener('change', update);
    inputs[feat] = box;
    checks.append(el('label', { for: `in-${feat}` }, box, t(LABELS[feat])));
  }
  form.append(checks);

  const select = el('select', { id: 'in-smoking' }, ...smoking.map((s) => new Option(t(s.label), s.value)));
  select.addEventListener('change', update);
  form.append(el('label', { class: 'field', for: 'in-smoking' }, el('span', {}, t('Smoking history')), select));
  form.addEventListener('submit', (e) => e.preventDefault());

  // Result area
  const cards = data.summary.best === 'Logistic Regression'
    ? ['Logistic Regression', 'Random Forest'] : ['Random Forest', 'Logistic Regression'];
  const readouts = {};
  const readoutWrap = el('div', { class: 'readouts' });
  for (const name of cards) {
    const value = el('p', { class: 'readout-value' }, '–');
    const band = el('p', { class: 'readout-band' }, '');
    const card = el('div', { class: 'readout', 'data-model': name },
      el('p', { class: 'readout-name' }, modelName(name)), value, band);
    readouts[name] = { card, value, band };
    readoutWrap.append(card);
  }
  const markers = {
    'Random Forest': el('span', { class: 'marker rf' }, 'RF'),
    'Logistic Regression': el('span', { class: 'marker lr' }, 'LR'),
  };
  // The scale segments and their labels are sized from the same edges riskBand uses, so a marker
  // always sits in the segment named on its card.
  const prior = data.summary.positive_rate;
  const segments = bandSegments(prior);
  const width = ({ from, to }) => `width:${(to - from) * 100}%`;
  const track = el('div', { class: 'scale-track', 'aria-hidden': 'true' },
    ...segments.map((s) => el('span', { 'data-band': s.band,
      style: `${width(s)};background:var(${BAND_VAR[s.band]});opacity:${BAND_OPACITY[s.band]}` })));
  const scale = el('div', { class: 'scale', role: 'img', 'aria-label': t('Model estimate scale') },
    markers['Random Forest'], track, markers['Logistic Regression'],
    // Label widths come from the same segments, as custom properties read by styles.css.
    el('div', { class: 'scale-labels', style: segments.map((s) => `--w-${s.band}:${(s.to - s.from) * 100}%`).join(';') },
      ...segments.map((s) => el('span', { 'data-band': s.band }, t(s.band)))));
  const drivers = el('p', { class: 'drivers' });
  // The page's explanatory note stays after the results.
  result.prepend(readoutWrap, scale, drivers);

  function patient() {
    const p = {
      gender: form.querySelector('input[name="gender"]:checked').value,
      smoking_history: select.value,
      hypertension: inputs.hypertension.checked ? 1 : 0,
      heart_disease: inputs.heart_disease.checked ? 1 : 0,
    };
    for (const feat of SLIDERS) p[feat] = clampInput(inputs[feat].number.value, numeric[feat]);
    return p;
  }

  function render() {
    const p = patient();
    const probs = {
      'Random Forest': predictRF(data.model_rf, vectorize(data.model_rf.features, p)),
      'Logistic Regression': predictLR(data.model_lr, vectorize(data.model_lr.features, p)),
    };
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
    }
    drivers.textContent = explain(p);
    const spoken = Object.entries(probs)
      .map(([name, prob]) => `${modelName(name)} ${formatProb(prob, prior)}, ${pick(riskBand(prob, prior).toLowerCase(), t(riskBand(prob, prior)).toLowerCase())}`)
      .join('; ');
    scale.setAttribute('aria-label', `${t('Model estimate scale')}: ${spoken}`);
    announce(spoken);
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
