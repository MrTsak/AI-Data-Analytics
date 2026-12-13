// Phase D wording (docs/content-inventory.md: H1, K1–K22, S1–S10, P8). The English and Greek text below
// is the approved wording, pasted verbatim; numbers are filled in by code from the generated data with
// the page's number formatting. All entries now hold approved text; hasPlaceholders() guards against an
// unapproved ‹ID› placeholder returning. Do not write, translate or edit wording here without approved text.
import { pick } from './i18n.js';

/** 1e-12 → "10⁻¹²" (tolerances and constants in the approved text use this form). */
export function powerOfTen(x) {
  const e = Math.round(Math.log10(x));
  const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  return `10${[...String(e)].map((c) => SUP[c]).join('')}`;
}

export const CONTENT = {
  // H1: hero lede. {n_duplicates}, {n_rows} are formatted numbers.
  H1: (nDuplicates, nRows) => pick(
    `After removing ${nDuplicates} duplicate records and completing data preparation, ${nRows} records were used to develop and evaluate three predictive models: Logistic Regression, Random Forest and a Generalised Additive Model. Their performance, limitations and responses to different inputs are explored through interactive visualisations.`,
    `Μετά την αφαίρεση ${nDuplicates} διπλότυπων εγγραφών και την ολοκλήρωση της προεπεξεργασίας, χρησιμοποιήθηκαν ${nRows} εγγραφές για την ανάπτυξη και αξιολόγηση τριών μοντέλων πρόβλεψης: Λογιστική Παλινδρόμηση, Random Forest και Γενικευμένο Προσθετικό Μοντέλο. Η απόδοση, οι περιορισμοί και η συμπεριφορά τους για διαφορετικές τιμές εισόδου παρουσιάζονται μέσα από διαδραστικές οπτικοποιήσεις.`,
  ),

  // Comparison section (K1, K4, K10 and the other static paragraphs are in the HTML of each page).
  K4a: () => pick('Higher is better', 'Καλύτερη η υψηλότερη τιμή'), // accessible text after ↑
  K4b: () => pick('Lower is better', 'Καλύτερη η χαμηλότερη τιμή'), // accessible text after ↓
  // K3 metric labels (tables)
  brier: () => pick('Brier score', 'Δείκτης Brier'),
  logLoss: () => pick('Log loss', 'Λογ. απώλεια'),
  averagePrecision: () => pick('Avg. precision', 'Μέση ακρίβεια'),
  ece: () => 'ECE',
  // K3 full terms (definitions)
  averagePrecisionFull: () => pick('Average precision (AP)', 'Μέση ακρίβεια (AP)'),
  eceFull: () => pick('Expected calibration error (ECE)', 'Αναμενόμενο σφάλμα βαθμονόμησης (ECE)'),
  logLossFull: () => pick('Log loss', 'Λογαριθμική απώλεια'),
  // K5, K6 diagonal references
  rocDiagonal: () => pick('No discrimination', 'Χωρίς διακριτική ικανότητα'),
  calDiagonal: () => pick('Perfect calibration', 'Ιδανική βαθμονόμηση'),
  // K6 axes
  calX: () => pick('Mean model estimate (%)', 'Μέση εκτίμηση (%)'),
  calY: () => pick('Observed positive share (%)', 'Ποσοστό θετικών (%)'),
  // K6 caption: {bins_*} are the actual numbers of calibration bins.
  calCaption: (lr, rf, gam) => pick(
    `The chart compares mean model estimates with observed positive proportions across groups of test records. Ten quantile bins were requested per model, but repeated estimates can merge bin boundaries, resulting in ${lr} bins for LR, ${rf} for RF and ${gam} for GAM, with potentially unequal sizes. Calibration on this dataset does not establish clinical validity.`,
    `Το διάγραμμα συγκρίνει τις μέσες εκτιμήσεις των μοντέλων με τα παρατηρούμενα ποσοστά θετικών περιπτώσεων σε ομάδες εγγραφών του συνόλου ελέγχου. Για κάθε μοντέλο ορίστηκαν αρχικά δέκα ομάδες βάσει ποσοστημορίων, αλλά οι επαναλαμβανόμενες εκτιμήσεις μπορούν να οδηγήσουν σε συγχώνευση των ορίων τους, με αποτέλεσμα ${lr} ομάδες για το LR, ${rf} για το RF και ${gam} για το GAM, ενδεχομένως διαφορετικού μεγέθους. Η βαθμονόμηση στο συγκεκριμένο σύνολο δεδομένων δεν τεκμηριώνει κλινική εγκυρότητα.`,
  ),
  // K10 axis
  impX: () => pick('Decrease in ROC-AUC', 'Μείωση ROC-AUC'),
  // K7 baseline label; {prevalence} is a formatted percentage (with its % sign).
  prBaseline: (prevalence) => pick(`Positive share: ${prevalence}`, `Θετικές: ${prevalence}`),
  // K22 detailed table headers (the caption and K21 note are in the HTML).
  fullModel: () => pick('Model', 'Μοντέλο'),
  fullValue: () => pick('Value', 'Τιμή'),
  fullInterval: () => pick('95% interval', 'Διάστημα 95%'),
  // K19 definitions
  definitions: {
    auc: () => pick('Measures how well the model ranks positive records above negative records across classification thresholds.', 'Μετρά την ικανότητα του μοντέλου να κατατάσσει τις θετικές εγγραφές υψηλότερα από τις αρνητικές.'),
    average_precision: () => pick('Summarises precision across recall levels, weighting each precision value by the corresponding increase in recall.', 'Συνοψίζει την ακρίβεια σε διαφορετικά επίπεδα ανάκλησης, σταθμίζοντάς την βάσει της αντίστοιχης αύξησης της ανάκλησης.'),
    recall: () => pick('The proportion of actual positive records correctly classified as positive.', 'Το ποσοστό των πραγματικά θετικών εγγραφών που ταξινομούνται σωστά ως θετικές.'),
    precision: () => pick('The proportion of predicted positive records that are actually positive.', 'Το ποσοστό των εγγραφών που προβλέπονται ως θετικές και είναι πράγματι θετικές.'),
    f1: () => pick('The harmonic mean of precision and recall.', 'Ο αρμονικός μέσος της ακρίβειας και της ανάκλησης.'),
    accuracy: () => pick('The proportion of all records classified correctly.', 'Το ποσοστό του συνόλου των εγγραφών που ταξινομούνται σωστά.'),
    brier: () => pick('The mean squared difference between predicted probabilities and observed binary outcomes.', 'Η μέση τετραγωνική διαφορά μεταξύ των εκτιμώμενων πιθανοτήτων και των πραγματικών δυαδικών αποτελεσμάτων.'),
    log_loss: () => pick('Measures probability-estimation error, penalising confident incorrect estimates more heavily.', 'Μετρά το σφάλμα εκτίμησης πιθανοτήτων, επιβαρύνοντας περισσότερο τις λανθασμένες εκτιμήσεις υψηλής βεβαιότητας.'),
    ece: () => pick('The weighted mean absolute difference between estimated probabilities and observed positive proportions across bins.', 'Η σταθμισμένη μέση απόλυτη διαφορά μεταξύ εκτιμώμενων πιθανοτήτων και παρατηρούμενων ποσοστών θετικών περιπτώσεων.'),
  },
  logLossNote: () => pick('Probabilities are clipped to [10⁻⁷, 1 − 10⁻⁷] for numerical stability.', 'Για αριθμητική ευστάθεια, οι πιθανότητες περιορίζονται στο διάστημα [10⁻⁷, 1 − 10⁻⁷].'),

  // K20 chart descriptions. {model_summaries} is the per-model parts joined with summarySeparator.
  summarySeparator: () => pick('; ', ' · '),
  descRoc: (summaries) => pick(
    `ROC curves comparing the discrimination of the three models. ${summaries}.`,
    `Καμπύλες ROC που συγκρίνουν τη διακριτική ικανότητα των τριών μοντέλων. ${summaries}.`,
  ),
  descRocModel: (name, auc) => `${name}: ROC-AUC ${auc}`,
  descCal: (summaries) => pick(
    `Calibration curves comparing mean estimates with observed positive proportions. ${summaries}.`,
    `Καμπύλες βαθμονόμησης που συγκρίνουν τις μέσες εκτιμήσεις με τα παρατηρούμενα ποσοστά θετικών περιπτώσεων. ${summaries}.`,
  ),
  descCalModel: (name, bins) => pick(`${name}: ${bins} calibration bins`, `${name}: ${bins} ομάδες βαθμονόμησης`),
  descImp: (summaries) => pick(
    `Permutation importance measured by the decrease in ROC-AUC. ${summaries}.`,
    `Σημαντικότητα μεταβλητών μέσω αναδιάταξης, με βάση τη μείωση του ROC-AUC. ${summaries}.`,
  ),
  descImpModel: (name, feature, value) => pick(
    `${name}: highest importance for ${feature}, mean decrease ${value}`,
    `${name}: μεγαλύτερη σημαντικότητα για τη μεταβλητή ${feature}, μέση μείωση ${value}`,
  ),
  // {prevalence} is a formatted percentage (with its % sign).
  descPr: (prevalence, summaries) => pick(
    `Precision–recall curves with a positive-class reference of ${prevalence}. ${summaries}.`,
    `Καμπύλες ακρίβειας–ανάκλησης με ποσοστό αναφοράς θετικής κλάσης ${prevalence}. ${summaries}.`,
  ),
  descPrModel: (name, ap) => `${name}: AP ${ap}`,
  descConf: (name, tn, fp, fn, tp) => pick(
    `Confusion matrix for ${name}: ${tn} true negatives, ${fp} false positives, ${fn} false negatives and ${tp} true positives.`,
    `Πίνακας σύγχυσης για το μοντέλο ${name}: ${tn} αληθώς αρνητικές, ${fp} ψευδώς θετικές, ${fn} ψευδώς αρνητικές και ${tp} αληθώς θετικές περιπτώσεις.`,
  ),

  // K13 findings
  findingImportance: (top1, top2) => pick(
    `Across all three models, ${top1} and ${top2} have the greatest measured permutation importance. Shuffling either variable produces a larger decrease in ROC-AUC than shuffling the remaining inputs.`,
    `Και στα τρία μοντέλα, οι μεταβλητές ${top1} και ${top2} παρουσιάζουν τη μεγαλύτερη εκτιμώμενη σημαντικότητα μέσω αναδιάταξης. Η τυχαία αναδιάταξη των τιμών καθεμιάς προκαλεί μεγαλύτερη μείωση του ROC-AUC σε σχέση με τις υπόλοιπες μεταβλητές.`,
  ),
  findingModels: (lr, rf, gam) => pick(
    `Logistic Regression, Random Forest and GAM achieve ROC-AUC values of ${lr}, ${rf} and ${gam}, respectively. GAM achieves the highest measured ROC-AUC and average precision on this test partition, while the results of Random Forest and GAM remain close and vary by evaluation metric.`,
    `Η Λογιστική Παλινδρόμηση, το Random Forest και το GAM επιτυγχάνουν τιμές ROC-AUC ίσες με ${lr}, ${rf} και ${gam}, αντίστοιχα. Το GAM καταγράφει τις υψηλότερες τιμές ROC-AUC και μέσης ακρίβειας στο συγκεκριμένο σύνολο ελέγχου, ενώ οι επιδόσεις του Random Forest και του GAM παραμένουν κοντά και διαφοροποιούνται ανάλογα με τη μετρική αξιολόγησης.`,
  ),
  // K16 methods: implementation checks; counts and tolerances from web/js/checks.js (the values the tests use).
  methodChecks: (published, extended, lr, rf, gam) => pick(
    `The Python and browser implementations were compared using ${published} published test cases and ${extended} additional synthetic inputs. The extended numerical parity checks use tolerances of ${lr} for Logistic Regression, ${rf} for Random Forest and ${gam} for GAM.`,
    `Οι υλοποιήσεις σε Python και JavaScript συγκρίθηκαν με ${published} δημοσιευμένες περιπτώσεις ελέγχου και ${extended} πρόσθετες συνθετικές εισόδους. Οι εκτεταμένοι έλεγχοι αριθμητικής συμφωνίας χρησιμοποιούν όρια ανοχής ${lr} για τη Λογιστική Παλινδρόμηση, ${rf} για το Random Forest και ${gam} για το GAM.`,
  ),

  // P8: predictor link to the sensitivity section
  P8: () => pick('Explore model sensitivity', 'Δείτε την ευαισθησία των μοντέλων'),
  // Sensitivity section (S1 heading and intro, S5 caption, S6 summary and S10 note are in the HTML)
  S2: () => pick('Input to vary', 'Μεταβλητή προς διερεύνηση'),
  S3gap: () => pick('Transition gap', 'Κενό δεδομένων με απότομη μετάβαση'),
  S3recorded: () => pick('Recorded training value', 'Καταγεγραμμένη τιμή εκπαίδευσης'),
  S3isolated: () => pick('Isolated recorded value', 'Μεμονωμένη καταγεγραμμένη τιμή'),
  S3current: () => pick('Current input value', 'Τρέχουσα τιμή εισόδου'),
  S4y: () => pick('Model estimate (%)', 'Εκτίμηση μοντέλου (%)'),
  S6value: () => pick('Input value', 'Τιμή εισόδου'),
  S6current: () => pick('Current value', 'Τρέχουσα τιμή'),
  S6gapStart: () => pick('Gap start', 'Αρχή κενού'),
  S6gapEnd: () => pick('Gap end', 'Τέλος κενού'),
  // S7: {held_inputs} is the list of fixed inputs with their localised labels, values and units.
  S7: (held) => pick(`Fixed inputs: ${held}`, `Σταθερές τιμές εισόδου: ${held}`),
  // S8: tooltip and accessible description of the isolated recorded value marker.
  S8: () => pick(
    'Recorded value with an unusual observed positive proportion compared with neighbouring values.',
    'Καταγεγραμμένη τιμή με ασυνήθιστο ποσοστό θετικών περιπτώσεων σε σχέση με τις γειτονικές τιμές.',
  ),
  // S9: values are formatted with their units; {model_summaries} joined with summarySeparator.
  S9: (feature, min, max, gapCount, current, summaries) => pick(
    `Model sensitivity to ${feature}, ranging from ${min} to ${max}, with ${gapCount} transition gaps in the training data. At the current input value of ${current}, the estimates are ${summaries}.`,
    `Ευαισθησία των μοντέλων ως προς τη μεταβλητή ${feature}, με εύρος τιμών από ${min} έως ${max} και ${gapCount} κενά απότομης μετάβασης στα δεδομένα εκπαίδευσης. Για την τρέχουσα τιμή εισόδου ${current}, οι εκτιμήσεις είναι ${summaries}.`,
  ),
  S9model: (name, estimate) => `${name}: ${estimate}`,
  // S10: largest one-step change (the predictor's increment: 1 mg/dL, 0.1 percentage points of HbA1c).
  S10label: () => pick('Largest step change', 'Μέγιστη μεταβολή'),
  S10value: (from, to, change) => pick(`${from} → ${to}: ${change} pp`, `${from} → ${to}: ${change} π.μ.`),
  S10long: (from, to, change) => pick(
    `From ${from} to ${to}, a change of ${change} percentage points.`,
    `Από ${from} σε ${to}, μεταβολή ${change} ποσοστιαίων μονάδων.`,
  ),
};

const SAMPLE_ARGS = ['1', '2', '3', '4', '5'];
const texts = (v) => (typeof v === 'function' ? [v(...SAMPLE_ARGS)] : Object.values(v).flatMap(texts));

/** True while any Phase D string is still a placeholder (tests use it to block release). */
export const hasPlaceholders = () => texts(CONTENT).some((s) => s.includes('‹')) || document.body.textContent.includes('‹');

export { pick };
