# Three-model pipeline: technical reference

Technical documentation for maintainers. It is not website content: the dashboard text, the README's
user-facing sections and all Greek text are written and approved separately.

## Files

| File | Role |
|---|---|
| `config/pipeline.json` | Frozen configuration: dataset hash, split, cross-validation, model settings, evaluation settings, coverage rules, export schema versions and the expected export hashes. |
| `analysis/config.py` | Loads the configuration and refuses it unless it matches the frozen experiment record (`experiments/2026-12-optimisation/results/`). |
| `analysis/models.py` | Split, preprocessing and training of the three models; evaluation of each on the same test rows. |
| `analysis/gam.py` | The monotone piecewise-linear GAM. |
| `analysis/evaluation.py` | Every metric, curve, bootstrap interval and sensitivity result. |
| `analysis/coverage.py` | Coverage metadata for the future coverage indicator, and a reference evaluator (`assess`). |
| `analysis/exported.py` | Python evaluators for the three JSON exports, mirroring the browser. |
| `scripts/export_web.py` | Runs the pipeline and writes `web/data/` and `reproducibility/manifest.json`. |
| `scripts/export_evaluation.py` | Writes `web/data/curves.json` and `web/data/importance.json` from the frozen model exports (no refitting), and `reproducibility/evaluation_manifest.json`. |
| `scripts/verify_frozen.py` | Refits from the raw dataset and checks everything against the frozen record (needs the dataset). |
| `scripts/build_fixtures.py` | Regenerates `tests/fixtures/model_scenarios.json` and `parity_extended.json` (needs the dataset). |
| `scripts/validate_coverage.py` | Validates the coverage transition rule on resamples of the training partition (needs the dataset). |
| `reproducibility/` | Generated, aggregate records: manifest, verification report, coverage validation, historical baseline. |

## Models

| | Logistic Regression | Random Forest | Monotone piecewise-linear GAM |
|---|---|---|---|
| Status | Frozen: `web/data/model_lr.json` is kept byte for byte and never rewritten | Optimised configuration `rf_opt` | Selected configuration `gam_ramp` |
| Settings | StandardScaler, C 0.1, max_iter 1000, seed 42 | 150 trees, max_features 1.0, min_samples_leaf 40, max_depth 10, min_samples_split 8, seed 42 | ridge lam 1e-5; L-BFGS-B, maxiter 5000, ftol 1e-12, gtol 1e-8, start at zero |
| Export | `model_lr.json` (lr-standardised-v1) | `model_rf.json` (rf-trees-v1) | `model_gam.json` (ramp-gam-v1) |
| Browser evaluator | `predictLR` in `web/js/models.js` | `predictRF` in `web/js/models.js` | `predictGAM` in `web/js/models.js`; checked against the isolated evaluator `tests/js/gam-reference.mjs` |

All three use the same features in the same order (`analysis/data.py` FEATURES), the same cleaning, the
same stratified 80/20 split (seed 42) and training-partition means for missing continuous values.

The GAM's glucose and HbA1c knots are every distinct value in the training partition. Between two of them
the logit is a straight line, an assumption of the model rather than something the data show. Glucose and
HbA1c segment slopes are constrained to be non-negative, so the estimate never decreases as either rises.

The forest published before this phase (depth 7) is kept only as a documented baseline:
`reproducibility/historical_rf_depth7.json` and the `rf_depth7` values in the scenario fixture.

### Logistic Regression is never refitted

With the original dataset (identified by SHA-256), `scripts/export_web.py` rebuilds the scikit-learn
pipeline from the published `model_lr.json` (`analysis.models.lr_from_export`). It copies the file byte
for byte, and every Logistic Regression metric comes from that published model. A refit differs from it
by at most about 1e-15 in its parameters. `scripts/verify_frozen.py` reports that difference, but the
refit is never written. With any other dataset, a replacement or the synthetic test data, the model is
fitted with the same settings.

## Evaluation

All metrics are computed on the held-out test partition (19,226 rows, 1,696 with diabetes) by
`analysis/evaluation.py`; see its module docstring for the definitions. `web/data/models.json` (metrics-v2)
holds for each model:

- the threshold metrics: accuracy, precision, recall, F1 and the confusion matrix, all at 0.5;
- ROC-AUC, PR-AUC (average precision), Brier score, log loss (clipped at 1e-7), ECE and MCE (10 quantile bins);
- ROC points on a 101-point false-positive-rate grid;
- interpolated precision on a 101-point recall grid;
- the calibration bins.

It also holds 95% bootstrap intervals (1,000 resamples, seed 2026, the same resamples for every model) and
paired differences between every pair of models.

Equal estimates share a quantile bin. Many of the Random Forest's estimates are identical, so its ECE uses
6 bins rather than 10. The experiment computed it the same way.

The test partition was examined during the earlier investigation of the published models and again for
the single held-out check of the frozen candidates. No setting was tuned or chosen on it, but it is not an
independent external validation set.

The legacy "best" and "best_auc" fields are retained for compatibility with the historical two-model
implementation. They are calculated over Logistic Regression and Random Forest only and are not used by the
current web application. They do not represent a comparison with the Generalised Additive Model. These fields
remain in the frozen exports to preserve artifact integrity and reproducibility.

### Exact curves and permutation importance

`scripts/export_evaluation.py` computes two further aggregate files from the published model exports
(`web/data/model_*.json`, read through `analysis/exported.py`). It never refits a model and leaves the
model exports and `models.json` unchanged.

- `web/data/curves.json` (curves-v1): the exact ROC and precision-recall curves on the test partition, as
  cumulative false- and true-positive counts at each retained vertex; no estimates, thresholds or row
  identifiers. Straight lines between the ROC vertices reproduce ROC-AUC (the vertical segment at a
  false-positive rate of 0 is kept). Precision-recall is a step curve whose area is the average precision
  (scikit-learn's step-wise definition, not the trapezoidal area). Both come from the same estimates, and
  agree with `models.json` to six decimals. The dashboard draws ROC, precision-recall and average precision
  from this file; the 101-point grids in `models.json` are no longer drawn.
- `web/data/importance.json` (permutation-importance-v1): the decrease in ROC-AUC when one of the eight
  original inputs is shuffled across the test partition (the five smoking columns together), 30 repeats,
  seed 2026, with the same row permutations for every model. It reports the mean and the 2.5th-97.5th
  percentile over the repeats: permutation variability, not a confidence interval. Negative values are kept.
  Shuffling can create unrealistic combinations, correlated inputs share their effect, and the result
  describes each model globally; it is not causal, explains no individual estimate, and was not used to
  select inputs or change any model.
- `reproducibility/evaluation_manifest.json` records the dataset, configuration and model hashes, the
  partition, the importance settings, the library versions, the consistency checks against `models.json`
  and each output's SHA-256 and size. Two consecutive runs produce byte-identical files
  (`tests/test_evaluation_exports.py`).

### Sensitivity results

`models.json` → `sensitivity` holds, for each model, three synthetic profiles and each lab feature on the
website's input grid (glucose 80–300 in steps of 1, HbA1c 3.5–9.0 in steps of 0.1):

- the largest change between neighbouring grid values, and where it occurs;
- the number of steps larger than 5 and 20 percentage points;
- the number of downward steps larger than 0.5 points;
- the range of the estimates;
- the number of gaps between recorded values that contain an estimate outside the range of the estimates at
  the gap's two ends.

Each model is varied through its own evaluator. No model's coefficients are applied to another model.

## Probability-parity references

The probability-parity fixtures record the Python reference predictions that the browser evaluators must
reproduce: scikit-learn's `predict_proba` for Logistic Regression and Random Forest, and the project's own
`analysis.gam.MonoRampGAM` for the GAM. The descriptive `about` strings in `tests/fixtures/model_scenarios.json` and `parity_extended.json` were
written when the fixtures were generated and describe all three references as scikit-learn. The fixtures
are frozen, so they are not regenerated to correct that description.

## Coverage metadata (`web/data/coverage.json`, coverage-v1)

Computed from the training partition only. Statuses, rules and the cell layout are documented in
`analysis/coverage.py`. Summary:

| Input | Status | Meaning |
|---|---|---|
| Glucose, HbA1c | observed | equals a recorded value with at least 100 training records |
| | sparse value | equals a recorded value with fewer than 100 records (none in this dataset) |
| | between | between two neighbouring recorded values; no training record has it |
| | transition | between, and the observed share with diabetes changes sharply across the gap |
| | beside isolated value | between, next to an isolated recorded value |
| | outside | below the lowest or above the highest recorded value |
| Age, BMI | supported / sparse / unsupported | at least 100 / 20–99 / fewer than 20 training records within ±1 year or ±0.5 BMI |
| Combination | well / poorly represented | cell (age band × BMI band × glucose range × HbA1c range × hypertension × heart disease) with at least 20 training records / fewer, including none |

The export holds recorded values, gap statuses, runs of grid values that are not supported, and the ids of
well-represented cells. It never holds a record, a rate, or a count of records in a cell.

**Exact laboratory pairs (`pairs`, added in phase I5B).** An additive section of coverage-v1 (the schema
identifier and every existing field are unchanged). `pairs.counts` maps each exact HbA1c × blood-glucose pair
that occurs in the training partition to its number of training records, keyed `"<HbA1c>|<glucose>"` with each
value's shortest round-trip decimal string (`analysis.coverage.canonical_value`; JavaScript's `String(x)`).
Lookups are exact: an input is never rounded or moved to a nearby recorded value. The individual laboratory lookup (`lab_status` / `labStatus`) uses the same exact-value membership since the I5B corrections (it previously accepted values within 1e-9 of a recorded value); any other value inside the recorded range is reported in the gap between its two neighbouring recorded values. Counts from 1 to 9 would be
exported as `"<10"`; none occurs (the smallest is 27). No outcome count or rate is exported for a pair. The
training partition holds 269 of the 324 pairs of recorded values; the other 55 are the boundary-conflict pairs
found in phase I3. `python -m scripts.export_coverage` regenerates `coverage.json` alone, without training a
model, and updates only its entry in `reproducibility/manifest.json`.

### Transition rule and the minimum-support condition

A gap is a transition only if all three conditions hold:

1. **Minimum support.** Both neighbouring values have at least 100 training records.
2. **Significance.** A two-proportion z-test of their shares gives p < 0.001.
3. **Size.** The shares differ by more than 20 points, or one is 0 and the other is above 5%.

A recorded value is **isolated** when both gaps beside it pass the rule but its two neighbours do not
differ from each other. The gaps beside an isolated value are reported as "beside isolated value".

Results on the training partition:

| Feature | Transitions | Isolated values |
|---|---|---|
| Glucose | 100–126, 200–220 | 158 |
| HbA1c | 5.0–5.7, 6.6–6.8 | none |

**The glucose 155–158 flag.** The planning prototype flagged 155–158 (and 158–159) as transitions. The
planning review put this down to sparse data. That was wrong:

- Glucose 158 has 5,398 training records and none of them is positive.
- Its neighbours 155 and 159 have shares of 8.0% and 8.9%.
- The zero share holds within each HbA1c range that occurs at 158 (no record at 158 has HbA1c of 6.8 or more).

Minimum support therefore cannot remove the flag, and neither can significance. The isolated-value
condition does: the change is a single recorded value departing from neighbours that agree with each other,
not a change of regime. The published models barely react there. Between glucose 155 and 159, with the
default profile used at the time (Phase A), the estimates move by at most 0.07 points (LR), 0.09 (RF) and 0.11 (GAM).

`scripts/validate_coverage.py` compares four variants of the rule on several resamples
(`reproducibility/coverage_validation.json`):

- **Variants:** the prototype; plus minimum support; plus significance; plus the isolated-value condition.
- **Resamples:** the 15 training folds; 200 bootstrap resamples; 200 subsamples each at 2% and 5% of the
  training partition.

On the folds and the bootstraps, every rule flags the same gaps in 100% of resamples. The final rule also
identifies glucose 158 as isolated in 100% of them. The subsamples show what minimum support does: once
values fall below 100 records, it suppresses transition flags that rest on too few records. Those values
are then reported as sparse instead.

## Default inputs

The predictor starts from, and an emptied number box falls back to, one profile (`DEFAULT_PROFILE` in
`web/js/models.js`): female, age 42, BMI 26.5, HbA1c 5.7%, glucose 140 mg/dL, smoking history "No info",
no hypertension, no heart disease. It was chosen for how well the training data represent it, never for the
estimates it gives:

- HbA1c 5.7 and glucose 140 are recorded values with thousands of training records each (the previous
  defaults, the means 5.5 and 138, are not recorded values: both fall inside gaps).
- About a fifth of training records share one BMI value, 27.32. BMI 26.5 is the median of the other values,
  and its ±0.5 window, which has thousands of records, does not include 27.32.
- Age 42 is the training mean, aligned to the form's step.
- The full profile is observed or supported on every input and its combination cell is well represented, so
  the coverage notice is hidden at the start (`tests/js/coverage.test.mjs`, `tests/js/coverage-notice.test.mjs`).

Historical scenario fixtures (`tests/fixtures/model_scenarios.json`) are unchanged: they record their own
inputs.

## Coverage notice

`web/js/coverage.js` is a direct port of `analysis/coverage.py`; `tests/fixtures/coverage_cases.json`
(built by `scripts/build_coverage_cases.py` from the published metadata only, no records) holds 2,310
synthetic profiles whose Python results the JavaScript evaluator must match exactly. The predictor turns
the statuses into a list of limitations:

| Metadata status | Shown as |
|---|---|
| observed lab value, or supported age/BMI, in a well-represented cell | nothing |
| transition | gap with sharply different observed rates (approved V1 / V6 transition) |
| between | between recorded values (V8a / V6 between) |
| beside isolated value | between recorded values (no separate wording) |
| observed value marked isolated (glucose 158) | recorded, then isolated (V8b / V6) |
| sparse (age, BMI) | sparse (V4 / V6) |
| unsupported (age, BMI); outside (lab values, unreachable from the form) | unsupported (V3 / V6) |
| poorly represented cell | combination (V5 / V6), with the cell's ranges and conditions; gender and smoking are not part of the cell |

Recorded endpoints of a gap are observed values and are never flagged; only values strictly inside a gap
are. Two or more limitations show the "multiple" summary (V2). The notice is a native `<details>`
disclosure below the scale, updated in place so its open state and the keyboard focus survive edits. It is
hidden when there is no limitation, shows no counts, never changes inputs or estimates, and stores nothing.
`coverage.json` loads separately from the model files: if it fails, the estimates still appear and the
notice states that coverage is unavailable (approved wording V9).

## Reproducibility

- `reproducibility/manifest.json` records each export's SHA-256, size and schema version. It also records
  the configuration hash, the dataset hash, the split, the cross-validation, all seeds, the model settings
  and the library versions that produced the files. `tests/test_reproducibility.py` checks it in CI, where
  no dataset is available.
- `reproducibility/verification.json` is the report of `scripts/verify_frozen.py`, run locally with the
  dataset.
- The published exports were produced with Python 3.13, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0 and
  SciPy 1.18.1, which are the versions in `constraints.txt`.
- The experiments used scikit-learn 1.9.1, NumPy 2.5.3, SciPy 1.16.3 and pandas 3.0.5. Both environments
  produce byte-identical exports.
- Other platforms or BLAS libraries could change the GAM's coefficients in the last bits; the verification
  script would then report a hash mismatch.

To reproduce, with the dataset saved at `data/sample.csv` (gitignored):

```bash
python -m scripts.verify_frozen        # refit and compare; writes reproducibility/verification.json
python scripts/export_web.py           # rewrite web/data/ (stops if RF or GAM differ from the frozen exports)
python -m scripts.export_evaluation    # rewrite curves.json and importance.json (about 2 minutes)
python -m scripts.build_fixtures       # regenerate the model-specific test fixtures
python -m scripts.validate_coverage    # rerun the coverage-rule validation
```
