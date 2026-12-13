// The three-model comparison section: model key, primary metrics table, ROC, calibration and permutation
// importance; and the detailed analysis disclosure (precision-recall curves, complete metrics with
// bootstrap intervals, confusion matrices, definitions). No model is marked as best: the legacy `best`
// key in models.json is not read here.
import { LABELS, describe } from './charts.js';
import { calibrationChart, confusionTable, framed, importanceChart, prChart, rocChart } from './compare-charts.js';
import { CONTENT } from './content.js';
import { ABBR, KEYS, glyph, lineSample } from './identity.js';
import { featureLabel, isGreek, modelName, num, pct, t } from './i18n.js';

const $ = (sel) => document.querySelector(sel);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') node.className = v;
    else node.setAttribute(k, v);
  }
  node.append(...children);
  return node;
}

// "ROC-AUC" never breaks at its hyphen (defect 2): the name is kept on one line.
const metricName = (text) => (text === 'ROC-AUC' ? el('span', { class: 'nowrap' }, text) : text);

const higher = () => CONTENT.K4a();
const lower = () => CONTENT.K4b();
// Primary metrics: [key, label, higher is better].
const PRIMARY = () => [
  ['auc', 'ROC-AUC', true], ['recall', t('Recall'), true], ['precision', t('Precision'), true],
  ['brier', CONTENT.brier(), false], ['log_loss', CONTENT.logLoss(), false],
];
const FULL = () => [
  ['auc', 'ROC-AUC', true], ['average_precision', CONTENT.averagePrecision(), true], ['recall', t('Recall'), true],
  ['precision', t('Precision'), true], ['f1', t('F1 score'), true], ['accuracy', t('Accuracy'), true],
  ['brier', CONTENT.brier(), false], ['log_loss', CONTENT.logLoss(), false], ['ece', CONTENT.ece(), false],
];
// Bootstrap intervals in models.json use the key "pr_auc" for average precision.
const CI_KEY = { average_precision: 'pr_auc' };

/** A metric's value: average precision from curves.json (computed from the same estimates as the
 *  drawn curves; equal to models.json to six decimals), every other metric from models.json. */
export function metricValue(data, name, key) {
  return key === 'average_precision' ? data.curves.models[name].average_precision : data.models.metrics[name][key];
}

function names(data) {
  return data.models.models;
}

function modelHead(key, name) {
  return el('span', { class: 'model-head' }, glyph(key), el('span', { class: 'model-abbr' }, ABBR[key]),
    el('span', { class: 'sr-only' }, modelName(name)));
}

function renderKey(data) {
  $('#model-key').replaceChildren(...names(data).map((name, i) => el('li', { 'data-key': KEYS[i] },
    glyph(KEYS[i]), lineSample(KEYS[i]), el('span', { class: 'model-abbr', 'aria-hidden': 'true' }, ABBR[KEYS[i]]), el('span', {}, modelName(name)))));
}

function directionLabel(up) {
  return [el('span', { class: 'direction', 'aria-hidden': 'true' }, up ? ' ↑' : ' ↓'), el('span', { class: 'sr-only' }, ` (${up ? higher() : lower()})`)];
}

function renderPrimary(data) {
  const ns = names(data);
  const head = el('thead', {}, el('tr', {}, el('th', { scope: 'col' }, t('Metric')),
    ...ns.map((n, i) => el('th', { scope: 'col', 'data-key': KEYS[i] }, modelHead(KEYS[i], n)))));
  const body = el('tbody');
  for (const [key, label, up] of PRIMARY()) {
    body.append(el('tr', { 'data-metric': key }, el('th', { scope: 'row' }, metricName(label), ...directionLabel(up)),
      ...ns.map((n) => el('td', {}, num(metricValue(data, n, key), 3)))));
  }
  $('#metrics-table').replaceChildren(head, body);
}

// The complete metrics, stacked by metric at every width (one row group per metric, rows LR / RF / GAM),
// so the table keeps its semantics and fits 320px without smaller text.
function renderFull(data) {
  const ns = names(data);
  const ci = data.models.bootstrap.ci95;
  // The first column holds the models (row headers); each metric heads its own row group.
  const head = el('thead', {}, el('tr', {}, el('th', { scope: 'col' }, CONTENT.fullModel()), el('th', { scope: 'col' }, CONTENT.fullValue()),
    el('th', { scope: 'col' }, CONTENT.fullInterval())));
  const groups = FULL().map(([key, label, up]) => {
    const tbody = el('tbody', { 'data-metric': key });
    tbody.append(el('tr', { class: 'group' }, el('th', { scope: 'rowgroup', colspan: '3' }, metricName(label), ...directionLabel(up))));
    ns.forEach((n, i) => {
      const [lo, hi] = ci[n][CI_KEY[key] ?? key];
      tbody.append(el('tr', { 'data-key': KEYS[i] }, el('th', { scope: 'row' }, modelHead(KEYS[i], n)),
        el('td', {}, num(metricValue(data, n, key), 3)), el('td', {}, `${num(lo, 3)}–${num(hi, 3)}`)));
    });
    return tbody;
  });
  $('#full-metrics').replaceChildren(el('table', { class: 'metrics full' }, head, ...groups));
}

// Terms in the definitions (K19): the table labels, except the full forms for AP, log loss and ECE (K3).
const TERM = () => ({ average_precision: CONTENT.averagePrecisionFull(), log_loss: CONTENT.logLossFull(), ece: CONTENT.eceFull() });

function renderDefinitions() {
  const term = TERM();
  const rows = FULL().flatMap(([key, label]) => {
    const dd = el('dd', {}, CONTENT.definitions[key]());
    if (key === 'log_loss') dd.append(' ', el('span', { class: 'note' }, CONTENT.logLossNote()));
    return [el('dt', {}, metricName(term[key] ?? label)), dd];
  });
  $('#definitions').replaceChildren(...rows);
}

/** K6 caption: the actual number of calibration bins of each model. */
function renderCalibrationCaption(data) {
  const bins = names(data).map((n) => data.models.metrics[n].calibration.length);
  $('#calibration-caption').textContent = CONTENT.calCaption(...bins);
}

/** The two inputs named in finding K13a: the two largest mean decreases, which must be the top two of
 *  every model (throws otherwise, so an export that breaks the statement fails loudly in the tests). */
export function findingInputs(importance) {
  const top = importanceOrder(importance).slice(0, 2);
  for (const [name, m] of Object.entries(importance.models)) {
    const own = Object.keys(m.inputs).sort((a, b) => m.inputs[b].mean - m.inputs[a].mean).slice(0, 2);
    if (own.length !== 2 || !own.every((g) => top.includes(g))) throw new Error(`K13a does not hold for ${name}: ${own}`);
  }
  return top;
}

/** Text parts of the comparison (no charts). */
export function renderCompareText(data) {
  renderKey(data);
  renderPrimary(data);
  renderFull(data);
  renderDefinitions();
  renderCalibrationCaption(data);
}

// Input order of the importance chart: by the mean decrease over the three models, largest first.
export function importanceOrder(importance) {
  const inputs = Object.keys(Object.values(importance.models)[0].inputs);
  const mean = (g) => Object.values(importance.models).reduce((s, m) => s + m.inputs[g].mean, 0);
  return inputs.sort((a, b) => mean(b) - mean(a));
}

const INPUT_LABELS = {
  gender: 'Gender', age: 'Age', hypertension: 'Hypertension', heart_disease: 'Heart disease', bmi: 'BMI',
  HbA1c_level: 'HbA1c', blood_glucose_level: 'Blood glucose', smoking_history: 'Smoking history',
};
export const inputLabel = (g) => featureLabel(g, INPUT_LABELS);
/** An input's name inside an English sentence starts in lower case ("blood glucose"); names that are
 *  abbreviations (HbA1c, BMI) and Greek names are unchanged. Standalone labels keep inputLabel. */
export const inputInSentence = (g) => {
  const label = inputLabel(g);
  return isGreek || /^[A-Z][A-Za-z0-9]*[A-Z0-9]/.test(label) ? label : label[0].toLowerCase() + label.slice(1);
};

const widthOf = (node) => Math.max(260, Math.floor(node.getBoundingClientRect().width));

/** Charts of the main comparison. */
export function renderCompareCharts(data) {
  const ns = names(data);
  const roc = $('#roc-chart');
  const join = (parts) => parts.join(CONTENT.summarySeparator());
  roc.replaceChildren(framed(describe(rocChart(data.curves, ns, widthOf(roc)),
    CONTENT.descRoc(join(ns.map((n) => CONTENT.descRocModel(modelName(n), num(data.models.metrics[n].auc, 3)))))),
  { x: t('False positive rate'), y: t('True positive rate (recall)') }));

  const cal = $('#calibration-chart');
  cal.replaceChildren(framed(describe(calibrationChart(data.models.metrics, ns, widthOf(cal)),
    CONTENT.descCal(join(ns.map((n) => CONTENT.descCalModel(modelName(n), num(data.models.metrics[n].calibration.length)))))),
  { x: CONTENT.calX(), y: CONTENT.calY() }));

  const imp = $('#importance-chart');
  const order = importanceOrder(data.importance);
  const topOf = (n) => { const m = data.importance.models[n].inputs; return Object.keys(m).sort((a, b) => m[b].mean - m[a].mean)[0]; };
  imp.replaceChildren(framed(describe(importanceChart(data.importance, ns, order, inputLabel, widthOf(imp)),
    CONTENT.descImp(join(ns.map((n) => CONTENT.descImpModel(modelName(n), inputInSentence(topOf(n)), num(data.importance.models[n].inputs[topOf(n)].mean, 3)))))),
  { x: CONTENT.impX() }));
}

/** Charts inside the detailed-analysis disclosure: drawn when it is open (a closed disclosure has no width). */
export function renderAnalysisCharts(data) {
  if (!$('#analysis').open) return;
  const ns = names(data);
  const pr = $('#pr-chart');
  const prevalence = data.curves.positives / (data.curves.positives + data.curves.negatives);
  pr.replaceChildren(framed(describe(prChart(data.curves, ns, widthOf(pr), CONTENT.prBaseline(pct(prevalence, 1))),
    CONTENT.descPr(pct(prevalence, 1), ns.map((n) => CONTENT.descPrModel(modelName(n), num(data.curves.models[n].average_precision, 3))).join(CONTENT.summarySeparator()))),
  { x: t('Recall'), y: t('Precision') }));
  // Each matrix is described (K20) by a visually hidden sentence with its four counts.
  $('#confusion-charts').replaceChildren(...ns.flatMap((n, i) => {
    const cm = data.models.metrics[n].confusion;
    const table = confusionTable(cm, KEYS[i], modelName(n), { prediction: t('Model prediction'), actual: t('Actual class') });
    const id = `cm-desc-${KEYS[i]}`;
    table.setAttribute('aria-describedby', id);
    const [[tn, fp], [fn, tp]] = cm;
    return [table, el('p', { class: 'sr-only', id }, CONTENT.descConf(modelName(n), num(tn), num(fp), num(fn), num(tp)))];
  }));
}
