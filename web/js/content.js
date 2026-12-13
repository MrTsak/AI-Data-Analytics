// Phase D wording (docs/content-inventory.md: K1–K22, S1–S10, P8). Approved English and Greek text is
// supplied separately and pasted here verbatim; until then each entry shows its inventory ID as a
// placeholder ‹ID›. Do not write, translate or edit wording here without approved text.
import { pick } from './i18n.js';

const placeholder = (id) => () => `‹${id}›`;

export const CONTENT = {
  // Comparison section
  K1: placeholder('K1'),
  K4: placeholder('K4'),
  K4a: placeholder('K4a'), // hidden: higher is better
  K4b: placeholder('K4b'), // hidden: lower is better
  brier: placeholder('K3 Brier'),
  logLoss: placeholder('K3 log loss'),
  averagePrecision: placeholder('K3 AP'),
  ece: placeholder('K3 ECE'),
  rocTitle: placeholder('K5 title'),
  rocDiagonal: placeholder('K5 diagonal'),
  calTitle: placeholder('K6 title'),
  calX: placeholder('K6 x'),
  calY: placeholder('K6 y'),
  calCaption: placeholder('K6 caption'),
  impTitle: placeholder('K10 title'),
  impX: placeholder('K10 x'),
  impCaption: placeholder('K10 caption'),
  details: placeholder('K9'),
  prTitle: placeholder('K7 title'),
  prBaseline: placeholder('K7 baseline'),
  prCaption: placeholder('K7 caption'),
  confHeading: placeholder('K8 heading'),
  confLegend: placeholder('K8 legend'),
  fullCaption: placeholder('K22 caption'),
  fullValue: placeholder('K22 value'),
  fullInterval: placeholder('K22 interval'),
  bootstrapNote: placeholder('K21'),
  definitionsHeading: placeholder('K19 heading'),
  definitions: {
    auc: placeholder('K19 ROC-AUC'), average_precision: placeholder('K19 AP'), recall: placeholder('K19 recall'),
    precision: placeholder('K19 precision'), f1: placeholder('K19 F1'), accuracy: placeholder('K19 accuracy'),
    brier: placeholder('K19 Brier'), log_loss: placeholder('K19 log loss'), ece: placeholder('K19 ECE'),
  },
  notesHeading: placeholder('K11 heading'),
  modelNotes: { lr: placeholder('K11 LR'), rf: placeholder('K11 RF'), gam: placeholder('K11 GAM') },
  limitationNotes: { lr: placeholder('K12 LR'), rf: placeholder('K12 RF'), gam: placeholder('K12 GAM') },
  protocol: placeholder('K17'),
  heldOut: placeholder('K18'),
  // Chart descriptions (K20): lead-in phrases; the numbers are added by code.
  descRoc: placeholder('K20 ROC'),
  descCal: placeholder('K20 calibration'),
  descImp: placeholder('K20 importance'),
  descPr: placeholder('K20 PR'),
  descConf: placeholder('K20 confusion'),
  // Findings and methods
  findingImportance: placeholder('K13a'),
  findingModels: placeholder('K13b'),
  methodModels: placeholder('K14'),
  methodEvaluation: placeholder('K15'),
  methodChecks: placeholder('K16'),
  // Predictor link
  P8: placeholder('P8'),
  // Sensitivity section
  S1heading: placeholder('S1 heading'),
  S1intro: placeholder('S1 intro'),
  S2: placeholder('S2'),
  S3gap: placeholder('S3a'),
  S3recorded: placeholder('S3b'),
  S3isolated: placeholder('S3c'),
  S3current: placeholder('S3d'),
  S4y: placeholder('S4'),
  S5: placeholder('S5'),
  S6summary: placeholder('S6 summary'),
  S6value: placeholder('S6 input value'),
  S6current: placeholder('S6 current'),
  S6gapStart: placeholder('S6 gap start'),
  S6gapEnd: placeholder('S6 gap end'),
  S7: placeholder('S7'),
  S9: placeholder('S9'),
  S10label: placeholder('S10 label'),
  S10note: placeholder('S10 note'),
};

/** True while any Phase D string is still a placeholder (tests use it to block release). */
export const hasPlaceholders = () => JSON.stringify(Object.values(CONTENT).map((v) => (typeof v === 'function' ? v() : Object.values(v).map((f) => f())))).includes('‹');

export { pick };
