// Greek text for the project page's scripts: charts, generated sentences and the predictor.
// web/el/index.html sets lang="el" and holds the page's own Greek text; the English page is unchanged.
import { estimateParts, disagreementParts } from './models.js';

export const isGreek = document.documentElement.lang === 'el';
export const locale = isGreek ? 'el-GR' : 'en-US';

// Chart axes are drawn by Observable Plot with d3's number format. On the Greek page, give d3 the
// Greek separators (0,5 and 1.000), so ticks match the rest of the page. Only the labels change.
if (isGreek && globalThis.d3?.formatDefaultLocale) {
  globalThis.d3.formatDefaultLocale({ decimal: ',', thousands: '.', grouping: [3], currency: ['', '\u00a0€'] });
}

/** Pick the English or Greek text. */
export const pick = (en, gr) => (isGreek ? gr : en);

/** Static English text to Greek. Unknown text is returned unchanged. */
const GREEK = {
  'Age (years)': 'Ηλικία (έτη)',
  Age: 'Ηλικία',
  'Blood glucose': 'Γλυκόζη αίματος',
  'Blood glucose (mg/dL)': 'Γλυκόζη αίματος (mg/dL)',
  'Heart disease': 'Καρδιοπάθεια',
  Hypertension: 'Υπέρταση',
  Gender: 'Φύλο',
  'Smoking history': 'Ιστορικό καπνίσματος',
  Diabetes: 'Διαβήτης',
  'No diabetes': 'Χωρίς διαβήτη',
  Male: 'Άνδρας',
  Female: 'Γυναίκα',
  No: 'Όχι',
  Yes: 'Ναι',
  'No info': 'Χωρίς στοιχεία',
  'Never smoked': 'Δεν έχει καπνίσει ποτέ',
  'Former smoker': 'Πρώην καπνιστής',
  'Current smoker': 'Καπνίζει',
  'Not currently smoking': 'Δεν καπνίζει τώρα',
  'Has smoked': 'Έχει καπνίσει',
  'Records with diabetes (%)': 'Ποσοστό διαβήτη (%)',
  '% of group': 'Ποσοστό της ομάδας (%)',
  'False positive rate': 'Ποσοστό ψευδώς θετικών (FPR)',
  'True positive rate (recall)': 'Ποσοστό αληθώς θετικών (TPR)',
  'Feature importance': 'Σημαντικότητα μεταβλητής',
  'Which variables the Random Forest uses most': 'Ποιες μεταβλητές χρησιμοποιεί περισσότερο το Random Forest',
  'Model prediction': 'Πρόβλεψη μοντέλου',
  'Actual class': 'Πραγματική κατηγορία',
  'Random Forest': 'Random Forest',
  // Theme button
  Dark: 'Σκούρο θέμα',
  Light: 'Φωτεινό θέμα',
  // Charts, metrics, hypotheses and feature notes
  'An HbA1c of 5.7–6.4% indicates prediabetes, which raises the chance of developing type 2 diabetes; 6.5% or above indicates diabetes': 'Τιμή HbA1c 5,7–6,4% υποδηλώνει προδιαβήτη, που αυξάνει την πιθανότητα εμφάνισης διαβήτη τύπου 2· από 6,5% και πάνω υποδηλώνει διαβήτη.',
  'Overweight and obesity are associated with a higher risk of type 2 diabetes': 'Το υπερβολικό βάρος και η παχυσαρκία συνδέονται με αυξημένο κίνδυνο εμφάνισης διαβήτη τύπου 2.',
  'The risk of type 2 diabetes increases with age, especially from age 35': 'Ο κίνδυνος εμφάνισης διαβήτη τύπου 2 αυξάνεται με την ηλικία, ιδίως από τα 35 έτη και άνω.',
  'A fasting blood glucose of 100–125 mg/dL indicates prediabetes; 126 mg/dL or above indicates diabetes': 'Γλυκόζη αίματος νηστείας 100–125 mg/dL υποδηλώνει προδιαβήτη· από 126 mg/dL και πάνω υποδηλώνει διαβήτη.',
  source: 'πηγή',
  'Lowest risk': 'Χαμηλότερο ποσοστό διαβήτη',
  'Middle risk': 'Ενδιάμεσο ποσοστό διαβήτη',
  'Highest risk': 'Υψηλότερο ποσοστό διαβήτη',
  // K2 (approved Phase D wording)
  'Metric': 'Μετρική',
  'ROC-AUC': 'ROC-AUC',
  Recall: 'Ανάκληση (recall)',
  Precision: 'Ορθότητα θετικών προβλέψεων (precision)',
  'F1 score': 'F1',
  Accuracy: 'Ποσοστό σωστών προβλέψεων (accuracy)',
  // Predictor
  'Model estimate scale': 'Κλίμακα εκτίμησης του μοντέλου',
};

/** Static English text to Greek (unchanged on the English page). */
export const t = (text) => (isGreek && GREEK[text]) || text;

/** Chart labels for features and categories. */
export const featureLabel = (key, labels) => t(labels[key] ?? key);

// Display names that differ from the name in the generated metadata (models.json keeps the full
// technical name, "Monotone piecewise-linear GAM").
const DISPLAY_NAMES = { 'Monotone piecewise-linear GAM': 'Generalised Additive Model' };

/** Model names as displayed, on both pages: the English names (Logistic Regression, Random Forest,
 *  Generalised Additive Model) are approved for the English and Greek interfaces (I5B, U1). Every caller
 *  uses the name as a stand-alone label, a legend or table entry, a "name: value" item or in apposition
 *  ("το μοντέλο …"), so no Greek sentence grammar changes. Greek prose that names a model is unchanged
 *  and awaits approved wording (phase-i5b-greek-wording-inventory.md). */
export const modelName = (name) => DISPLAY_NAMES[name] ?? name;
export const englishModelName = modelName;

/** Format a number with the page's decimal separator. */
export const num = (x, digits = 0) =>
  x.toLocaleString(locale, { minimumFractionDigits: digits, maximumFractionDigits: digits });

/** A model estimate as shown on this page (estimateParts in models.js), with the page's decimal separator:
 *  "0%", "<0,01%", "17,64%", ">99,99%", "100%". */
export const estimatePercent = (p) => { const e = estimateParts(p); return `${e.prefix}${num(e.percent, e.digits)}%`; };

/** A model disagreement in percentage points, with the page's decimal separator: "0,00", "<0,01", "91,77". */
export const disagreementNumber = (gap) => { const d = disagreementParts(gap); return `${d.prefix}${num(d.value, 2)}`; };

/** Format a fraction (0.123) as a percentage with the page's separator. */
export const pct = (fraction, digits = 1) => `${num(fraction * 100, digits)}%`;
