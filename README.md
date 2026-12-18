# Diabetes Prediction & Data Analytics

**An interactive machine learning and data analytics project with browser-based inference and an offline application.**

[![Tests](https://github.com/MrTsak/AI-Data-Analytics/actions/workflows/tests.yml/badge.svg)](https://github.com/MrTsak/AI-Data-Analytics/actions/workflows/tests.yml)

Originally developed in 2025 as a CustomTkinter application for a Gatehouse Awards qualification, this project was rebuilt and extended in 2026 into a reproducible machine learning and interactive data analytics application. It explores a diabetes dataset, compares three predictive models and demonstrates how their estimates respond to different input values.

The application combines Python-based data analysis and model development with client-side JavaScript inference, interactive visualisations and a lightweight local launcher. The web and offline versions use the same frozen model artifacts and do not require access to the original dataset during normal use.

> [!IMPORTANT]
> This project is intended exclusively for educational and technical demonstration purposes. Its model estimates are not clinically validated and must not be used for medical diagnosis or clinical decision-making.

## Contents

- [At a glance](#at-a-glance)
- [Live demonstration and screenshots](#live-demonstration-and-screenshots)
- [Getting started](#getting-started)
- [Features and analytical findings](#features-and-analytical-findings)
- [Model performance](#model-performance)
- [Data preparation and methodology](#data-preparation-and-methodology)
- [Offline application and performance](#offline-application-and-performance)
- [Architecture and technology stack](#architecture-and-technology-stack)
- [Testing and reproducibility](#testing-and-reproducibility)
- [Repository structure](#repository-structure)
- [Project history](#project-history)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Dataset attribution](#dataset-attribution)
- [Licence and third-party notices](#licence-and-third-party-notices)

## At a glance

| Item | Detail |
|---|---|
| Original dataset records | 100,000 |
| Records after preprocessing | 96,128 |
| Training / held-out test records | 76,902 / 19,226 (stratified 80/20 split) |
| Predictive models | Logistic Regression, Random Forest and a monotone Generalised Additive Model |
| Model selection | 15 repeated stratified cross-validation folds on the training partition |
| Inference | In the browser, in JavaScript, from frozen JSON model exports |
| Offline use | `python desktop.py`: Python standard library only, no third-party packages, no dataset |
| Languages and themes | English and Greek; light and dark |

No single model is presented as the best: the Random Forest and the GAM perform similarly, and each leads on different metrics (see [Model performance](#model-performance)).

## Live demonstration and screenshots

- [Live application (English)](https://tsakioan.com/projects/diabetes/)
- [Live application (Greek)](https://tsakioan.com/projects/diabetes/el/)

The hosted application runs entirely in the browser. No installation is required.

<img src="docs/screenshots/overview-light.png" alt="The application's opening section in the light theme, with navigation links, the question &quot;What does the data show about diabetes?&quot;, a summary of the three predictive models and a disclaimer that the project is not intended for medical use.">

<img src="docs/screenshots/predictor-coverage-dark.png" width="560" alt="The model-estimate results and training-data coverage notice in the dark theme for a synthetic profile with HbA1c 6.7% and blood glucose 170 mg/dL. Logistic Regression estimates 10.88%, Random Forest 2.08% and the Generalised Additive Model 30.91%. The notice explains that both input values fall in ranges with no training observations.">

<img src="docs/screenshots/predictor-mobile-el.png" width="390" alt="The Greek interface on a phone, showing the three model estimates and their positions on a low-to-high scale for the default synthetic profile.">

[Application gallery](docs/gallery.md)

## Getting started

### Run the application offline

Clone the repository and start the local launcher. It needs Python 3.11 or later, and nothing else: no
third-party packages, no dataset and no internet connection.

```bash
git clone https://github.com/MrTsak/AI-Data-Analytics.git
cd AI-Data-Analytics
python desktop.py
```

On Windows, `py desktop.py` also works. The launcher prints a local address such as
`http://127.0.0.1:<port>/` and opens it in the default browser. Press **Ctrl+C** in the terminal to stop it.

| Option | Effect |
|---|---|
| `--no-browser` | Start the local server and print its address without opening a browser |
| `-h`, `--help` | Show the available options |

<img src="docs/screenshots/offline-launcher.png" alt="Composite image: terminal output of python desktop.py --no-browser reporting the local address, above the application page served from that address.">

*Composite illustration showing the offline launcher's actual terminal output and the application served locally. Model inference runs entirely in the browser.*

### Available workflows

| Workflow | What it is | Python packages | Dataset |
|---|---|---|---|
| Hosted web demonstration | The current application, served as a static website | None (browser only) | Not needed |
| Local offline application | `python desktop.py`: the same web application served from this computer | None (standard library, Python 3.11+) | Not needed |
| Python research and reproducibility pipeline | Training, evaluation, export and verification in `analysis/` and `scripts/` | `requirements.txt` | Required |
| Preserved historical application | `python -m legacy.customtkinter.main`: the corrected 2026 version of the original CustomTkinter desktop application | `requirements-desktop.txt` and Tkinter | Required |
| Original 2025 archival version | The original application code at the tag [`original-customtkinter-2025`](https://github.com/MrTsak/AI-Data-Analytics/tree/original-customtkinter-2025) (commit `9fe8198`; run there with `python main.py`) | As listed in that version | Required |

### Set up the Python environment

The research pipeline and the historical application need a Python environment. Python 3.11 to 3.14 are
tested in continuous integration.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt  # analysis pipeline
```

| Requirements file | Installs |
|---|---|
| `requirements.txt` | NumPy, pandas, scikit-learn and SciPy for the analysis pipeline |
| `requirements-desktop.txt` | The above, plus Matplotlib, seaborn and CustomTkinter for the historical application |
| `requirements-dev.txt` | The above, plus pytest |

`constraints.txt` pins the exact versions verified on Python 3.12 under Linux (x86-64):
`pip install -r requirements-dev.txt -c constraints.txt`.

### Obtain the dataset

The dataset is needed only for the research pipeline and the historical application. Download it from its
[Kaggle page](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset), subject to its
terms, and save the CSV file as `data/sample.csv`. The `data/` folder is excluded from version control. See
[Dataset attribution](#dataset-attribution).

### Run the research pipeline

With the dataset in place:

```bash
python -m scripts.verify_frozen        # refit the models and check them against the frozen record
python scripts/export_web.py           # rewrite web/data/ (stops if a model differs from its frozen export)
python -m scripts.export_evaluation    # rewrite the exact curves and permutation importance
python -m scripts.build_fixtures       # regenerate the model-specific test fixtures
```

The pipeline and its reproducibility records are described in
[docs/three-model-pipeline.md](docs/three-model-pipeline.md).

### Run the historical application

From the repository root, after installing `requirements-desktop.txt` and obtaining the dataset:

```bash
python -m legacy.customtkinter.main
```

Tkinter is required. On Linux it may need the `python3-tk` system package. The application retrains its
models at start-up. See [Historical application](#historical-application) for how it differs from the
current application.

## Features and analytical findings

### Application features

- **Data exploration:** distributions of age, BMI, HbA1c and blood glucose, compared between records with
  and without diabetes, and correlations between the variables.
- **Grouping the records:** K-means clustering (three groups) on age, BMI and HbA1c, without the diabetes
  outcome. The published chart uses cells of at least five records.
- **Model comparison:** held-out metrics, exact ROC curves, calibration, permutation importance and, in a
  detailed section, precision–recall curves and confusion matrices for all three models.
- **Interactive predictions:** each model's estimate, calculated in the browser, for values entered by the
  user. A coverage notice explains when the entered values fall in gaps or sparse regions of the training
  data. Inputs are not sent anywhere or stored.
- **Sensitivity analysis:** how each model's estimate changes as blood glucose or HbA1c varies while the
  other inputs stay fixed, with the gaps in the training data shaded.
- **Interface:** English and Greek pages, light and dark themes, responsive layouts from 320 px wide, and
  charts with text descriptions for screen readers.

Estimates are shown in three categories, Low, Moderate and High, relative to the dataset's 8.8% rate of
records labelled as having diabetes: Moderate starts at twice that rate and High at five times. These are
dataset-relative categories for comparing the models, not clinical risk categories.

### Analytical findings

These describe this dataset and these models only.

- **HbA1c and blood glucose dominate all three models.** Permuting HbA1c reduces the test ROC-AUC by 0.164
  (Logistic Regression), 0.201 (Random Forest) and 0.151 (GAM); permuting blood glucose reduces it by
  0.062, 0.125 and 0.091. Age follows (0.022–0.028), then BMI (0.005–0.009).
- **The labels follow sharp patterns in the laboratory values.** In the cleaned data, every record with
  blood glucose of at least 220 mg/dL (3,264 records) or HbA1c of at least 6.8% (3,888 records) is labelled
  as having diabetes, and no record with blood glucose below 126 mg/dL or HbA1c below 5.7% is (52,106
  records). The dataset's documentation does not describe how the labels were assigned, so whether they
  were generated by rules cannot be verified.
- **The laboratory values are coarse.** Blood glucose and HbA1c each take only 18 distinct values in the
  training partition. Nothing is recorded, for example, between 200 and 220 mg/dL or between 6.6% and 6.8%.
  Each model's estimates inside these gaps reflect its structure, not observed data: the Random Forest
  changes in steps, the GAM interpolates linearly on the logit scale, and Logistic Regression changes
  smoothly.
- **Observed concentrations.** A BMI of exactly 27.32 occurs in 22.5% of records and an age of 80 in 5.1%.
  These may reflect filled-in or capped values in the source data, but this cannot be confirmed.

<img src="docs/screenshots/sensitivity-glucose-light.png" alt="Line chart of each model's estimate as blood glucose varies from 80 to 300 mg/dL with all other inputs fixed. Shaded bands mark ranges with no training observations. The Random Forest changes in steps, and the Generalised Additive Model rises steeply between 200 and 220 mg/dL. Below the chart, the inspector lists the three estimates and the training-data coverage at a chosen value.">

## Model performance

Held-out test partition: 19,226 records, of which 1,696 (8.82%) are labelled as having diabetes.
Threshold-based metrics use a decision threshold of 0.5. Values are rounded to four decimal places.

| Metric | Better | Logistic Regression | Random Forest | GAM |
|---|:---:|---:|---:|---:|
| ROC-AUC | higher | 0.9596 | 0.9744 | 0.9753 |
| Average precision | higher | 0.8138 | 0.8743 | 0.8770 |
| Accuracy | higher | 0.9587 | 0.9718 | 0.9715 |
| Precision | higher | 0.8596 | 0.9882 | 0.9775 |
| Recall | higher | 0.6356 | 0.6887 | 0.6928 |
| F1 score | higher | 0.7308 | 0.8117 | 0.8109 |
| Brier score | lower | 0.0333 | 0.0238 | 0.0238 |
| Log loss | lower | 0.1186 | 0.0855 | 0.0851 |
| Expected calibration error | lower | 0.0050 | 0.0039 | 0.0024 |

The Random Forest and GAM Brier scores are equal only after rounding: unrounded, they are 0.023843 and
0.023756. Expected calibration error uses 10 quantile bins; equal estimates share a bin, so the Random Forest
has 6 effective bins.

Random Forest and the Generalised Additive Model achieved similar overall performance on the held-out test partition. GAM achieved slightly higher ROC-AUC, average precision and recall, while Random Forest achieved higher precision and accuracy. Neither model led on every evaluation metric.

<img src="docs/screenshots/model-comparison-light.png" alt="Model comparison section showing ROC-AUC, recall, precision, Brier score and log loss for Logistic Regression, Random Forest and the Generalised Additive Model, alongside their ROC curves and calibration plots on the held-out test set.">

| Confusion matrix | True negatives | False positives | False negatives | True positives |
|---|---:|---:|---:|---:|
| Logistic Regression | 17,354 | 176 | 618 | 1,078 |
| Random Forest | 17,516 | 14 | 528 | 1,168 |
| GAM | 17,503 | 27 | 521 | 1,175 |

**Paired bootstrap.** All three models were evaluated on the same 1,000 bootstrap resamples of the test
partition (seed 2026, 95% percentile intervals). For the Random Forest minus the GAM, the interval for the
ROC-AUC difference is −0.0015 to −0.0001 and for average precision −0.0050 to −0.0003; the intervals for
the Brier score and log loss differences include zero. These intervals describe variation from resampling
this one test partition only, not variation in training, model selection or other populations. A
difference whose interval excludes zero is not necessarily of practical importance: the ROC-AUC difference
is about 0.001.

**The test partition is not independent external validation.** It was examined during development, in an
earlier investigation of the published models and again for a single held-out check of the frozen
candidates. No setting was tuned or chosen on it.

The definitions, bootstrap intervals and paired differences for every metric are in
[docs/three-model-pipeline.md](docs/three-model-pipeline.md#evaluation) and `web/data/models.json`.

## Data preparation and methodology

### Data preparation

| Stage | Records |
|---|---:|
| Original dataset | 100,000 |
| Duplicate records removed | 3,854 |
| Records with the gender category "Other" removed (too few to model) | 18 |
| Records after preprocessing | 96,128 |
| Training partition (6,786 with diabetes) | 76,902 |
| Held-out test partition (1,696 with diabetes) | 19,226 |

- Duplicates are removed before the split, so identical records cannot appear in both partitions.
- The split is a stratified 80/20 `train_test_split` with seed 42.
- Smoking history is one-hot encoded, with "No Info" as the baseline category, to avoid an artificial
  ordering.
- **The dataset contains no missing values.** The preprocessing pipeline supports imputation (the most
  common value for binary inputs, training-partition means for continuous inputs, "No Info" for missing or
  unrecognised smoking history, and removal of records without an outcome), but imputation was not
  required for this dataset.

### Model selection

The Random Forest and GAM settings were chosen by a documented experiment
([experiments/2026-12-optimisation](experiments/2026-12-optimisation/README.md)):

- repeated stratified 5-fold cross-validation with three repetitions (15 folds, seed 2026) on the training
  partition only;
- a selection protocol written and hashed before the search, with mean out-of-fold log loss as the
  primary metric;
- the selected candidates frozen and hashed before the held-out test partition was read.

`config/pipeline.json` holds the frozen configuration, and the production pipeline refuses to train if it
differs from the frozen experimental record.

| Cross-validation (mean ± SD, 15 folds) | ROC-AUC | Average precision | Brier score | Log loss |
|---|---|---|---|---|
| Logistic Regression | 0.9621 ± 0.0021 | 0.8210 ± 0.0070 | 0.0327 ± 0.0008 | 0.1160 ± 0.0026 |
| Random Forest | 0.9769 ± 0.0016 | 0.8812 ± 0.0065 | 0.0239 ± 0.0008 | 0.0844 ± 0.0027 |
| GAM | 0.9773 ± 0.0016 | 0.8839 ± 0.0065 | 0.0237 ± 0.0008 | 0.0840 ± 0.0027 |

### Models

All three models use the same eight inputs (gender, age, hypertension, heart disease, smoking history, BMI,
HbA1c and blood glucose), the same preprocessing and the same split.

| Model | Implementation | Configuration |
|---|---|---|
| Logistic Regression | scikit-learn `StandardScaler` and `LogisticRegression` | C = 0.1, 1,000 iterations, seed 42. The published export is frozen and kept byte for byte. |
| Random Forest | scikit-learn `RandomForestClassifier` | 150 trees, maximum depth 10, minimum 40 records per leaf, minimum 8 records to split, all inputs considered at each split, seed 42 |
| Generalised Additive Model (GAM) | The project's own `MonoRampGAM` (`analysis/gam.py`), fitted with SciPy's L-BFGS-B optimiser | Described below |

The GAM adds separate effects on the logit (log-odds) scale:

- **Blood glucose and HbA1c:** monotone piecewise-linear ramp functions with a knot at every distinct value
  in the training partition (18 knots, so 17 segments, for each). Segment slopes are constrained to be
  non-negative, so the estimate never decreases as either value rises. Between two recorded values the
  logit is a straight line: an assumption of the model, not something the data show.
- **Age and BMI:** unconstrained piecewise-linear functions on 12 fixed knots each (11 segments); inputs
  outside the knot range are clipped to it.
- **Other inputs:** one linear coefficient each.
- **Regularisation:** a ridge penalty of 1e-5 on all slopes, which keeps the logit finite where the training
  labels are fully deterministic.

### Evaluation and interpretation

- **Exact curves.** The ROC and precision–recall charts are drawn from exact curves exported to
  `web/data/curves.json`. The historical 101-point curve grids remain in `models.json` for compatibility;
  the current application does not draw them.
- **Calibration.** Brier score, log loss, expected calibration error and calibration bins, computed on the
  test partition.
- **Permutation importance.** The decrease in test ROC-AUC when one input is shuffled, averaged over 30
  repeated permutations (the same permutations for every model; the smoking columns are shuffled together).
  It is a global description of each model, not causal, and it does not explain individual estimates.
- **Training-data coverage.** Coverage metadata computed from the training partition marks recorded values,
  gaps, sharp transitions in the observed rates and poorly represented combinations of inputs. The
  application uses it for the coverage notice and the shaded gaps. Transitions occur at blood glucose
  100–126 and 200–220 mg/dL and HbA1c 5.0–5.7% and 6.6–6.8%; glucose 158 mg/dL is an isolated recorded
  value with no training records labelled as having diabetes.
- **Sensitivity analysis.** For each model, estimates over the full input grid for blood glucose (80–300
  mg/dL) and HbA1c (3.5–9.0%), with the largest step between neighbouring values and the number of large
  steps.

The full methodology, including the coverage rules and their validation, is in
[docs/three-model-pipeline.md](docs/three-model-pipeline.md).

## Offline application and performance

`desktop.py` serves the web application from this computer. It does not train models or calculate
estimates: the browser loads the same files as the hosted version and runs the same JavaScript inference.

- Uses the Python standard library only, and needs Python 3.11 or later.
- Reads the 37 application files it serves into memory at start-up and answers from that copy.
- Exits with code 0 when stopped, 2 if application files are missing or unreadable, and 3 if the server
  cannot start.

### Security controls

| Control | Behaviour |
|---|---|
| Loopback only | Listens on 127.0.0.1, on a port chosen by the operating system |
| Host validation | Each request must carry exactly one `Host` header naming this server, which blocks DNS rebinding from other websites |
| Explicit allowlist | Only 37 listed files are served. Other files in `web/`, the repository, the dataset and Git metadata cannot be reached. Symbolic links and Windows junctions are refused. |
| Request methods | Only GET and HEAD are answered |
| Response headers | `nosniff`, no referrer, no framing, same-origin opener and resource policies |
| Content Security Policy | Each page permits scripts, styles, fonts and data from its own origin only, with no `unsafe-inline` or `unsafe-eval` |
| Trusted Types | Required by the policy where the browser supports it, blocking HTML-string writes to the page |

The application does not transmit or store prediction inputs. It stores one preference, the chosen colour
theme, in the browser's local storage. Browser history, caching and other browser-managed data are
controlled by the browser, not by the application. The launcher does not protect against other programs
already running on the same computer, which can also connect to 127.0.0.1.

### Performance

Measured on one Linux virtual machine (4 vCPUs, Python 3.13, headless Chromium 158) at commit `5d331d3`.
Medians, rounded:

| Measure | Median |
|---|---:|
| Launcher start to address printed (launcher only, no browser) | 50 ms |
| Navigation to initial dashboard render | 0.25 s |
| Launcher start to initial dashboard render (browser already running) | 0.31 s |
| Additional rendering of the detailed-analysis charts | 39 ms |
| Launcher memory (RSS), idle / after the detailed charts | 20.8 / 21.2 MiB |
| Chromium memory (PSS of the browser's process tree) | 243 MiB |
| Shutdown after Ctrl+C, idle / after serving | 0.21 / 0.22 s |

The launcher figures cover the Python process only, not the whole application. The English page requested
31 of the 35 allowlisted files. These measurements do not describe Windows, macOS, other browsers or other
hardware. The method, raw values and limitations are in
[docs/offline-launcher-benchmark.md](docs/offline-launcher-benchmark.md).

## Architecture and technology stack

```mermaid
flowchart TB
    subgraph L1["1 · Python research and model development"]
        direction LR
        DS[("Dataset<br/>obtained locally")] --> PRE["Preprocessing<br/>and analysis"] --> TRN["Training and evaluation<br/>LR · RF · GAM"]
    end

    subgraph L2["2 · Artifacts and distribution"]
        direction LR
        ART[("Frozen JSON<br/>web/data/")] --> WEB["Static web app<br/>web/"]
        WEB --> HOST["Hosted website"]
        WEB --> LAUNCH["Offline launcher<br/>desktop.py<br/>serves files only"]
    end

    subgraph L3["3 · Browser runtime"]
        direction LR
        IN(["User input"]) --> INF["JavaScript inference<br/>LR · RF · GAM"] --> OUT["Estimates and<br/>visualisations"]
    end

    subgraph LEG["Historical workflow"]
        direction LR
        CTK["CustomTkinter app<br/>legacy/customtkinter/<br/>reads the dataset<br/>retrains LR and RF"]
    end

    L1 -- "exported once" --> L2
    L2 -- "same files, hosted or local" --> L3
    L3 ~~~ LEG

    style LEG stroke-dasharray: 5 4
    classDef legacy stroke-dasharray: 5 4
    class CTK legacy
```

1. **Python research and model development.** Preprocessing, training and evaluation run in Python and
   need the dataset. They run only when the models are developed or verified, not when the application is
   used.
2. **Frozen artifacts and distribution.** The results are frozen as JSON files in `web/data/`: model
   parameters, metrics, curves, importance, coverage metadata and aggregate statistics, never individual
   records. The same static web application, with the same files, is published as the hosted website and
   served locally by the offline launcher. The launcher only serves files; it performs no inference and no
   training.
3. **Browser runtime.** All three models are evaluated in JavaScript in the user's browser, which also
   draws the estimates and charts.

The historical CustomTkinter application (dashed) is a separate, secondary workflow with its own models. It
is not the front end of the current offline application.

| Area | Technologies |
|---|---|
| Analysis and modelling | Python, pandas, NumPy, scikit-learn, SciPy |
| Web application | HTML, CSS and JavaScript modules, D3.js, Observable Plot; no build step |
| Offline launcher | Python standard library (`http.server`, `socketserver`, `webbrowser`) |
| Historical application | CustomTkinter, Matplotlib, seaborn |
| Testing | pytest, Node.js test runner, Playwright (Chromium, Firefox, WebKit) |
| Continuous integration | GitHub Actions |

## Testing and reproducibility

### Test suites

Local results were recorded at commit `76fc514`. Continuous-integration results were recorded at commit
`ddf469a`, which differs from `76fc514` only in the browser job's time limit in
`.github/workflows/tests.yml`.

| Suite | Commit | Result |
|---|---|---|
| Python tests, run locally with the original dataset | `76fc514` | 251 passed |
| Historical desktop application tests, run locally with the dataset, under Xvfb | `76fc514` | 8 passed |
| Offline launcher tests, run locally, Python 3.12 and 3.13 | `76fc514` | 78 passed on each |
| Frozen-artifact verification (`scripts/verify_frozen.py`), run locally with the dataset | `76fc514` | 27 of 27 checks passed |
| JavaScript and browser tests, in continuous integration | `ddf469a` | 174 passed |
| Continuous integration | `ddf469a` | 14 of 14 jobs passed |

The suites overlap in what they check and are counted in different units (tests, checks and jobs), so
their counts should not be added together. Some tests are skipped in continuous integration because of
the environment, not because they fail: the dataset is not available there, so each Python job skips the
23 tests that need it and the desktop job skips 4; on Windows, the 4 launcher tests that rely on POSIX
signal delivery are skipped; and on macOS and Windows, 1 launcher test is skipped because the browser
opener falls back to the system browser.

### Continuous integration

The GitHub Actions workflow runs 14 jobs on pull requests, on pushes to `master` and on demand:

| Job | Platforms |
|---|---|
| Python tests | Ubuntu; Python 3.11, 3.12, 3.13 and 3.14 (3.12 with the exact versions in `constraints.txt`) |
| Lowest direct dependencies | Ubuntu; Python 3.11 and 3.12, with each dependency at the lowest version its requirements allow |
| Historical desktop application | Ubuntu, Python 3.12, under Xvfb |
| Offline launcher | Ubuntu, Windows and macOS; Python 3.11 and 3.14 |
| JavaScript and browser tests | Ubuntu, Node.js 22, Playwright 1.63.0 with Chromium, Firefox and WebKit |

No job needs the dataset or any secret. On Windows, the launcher tests that rely on POSIX signal delivery
are skipped.

### What the tests check

- **Probability parity.** The JavaScript evaluators must reproduce the Python reference predictions:
  scikit-learn for Logistic Regression and the Random Forest, and the project's `MonoRampGAM` for the GAM.

  | Fixture group | Cases | Enforced tolerance (absolute probability difference) |
  |---|---:|---|
  | Published parity cases (`web/data/parity.json`) | 198 | 1e-6 |
  | Extended synthetic parity cases (`tests/fixtures/parity_extended.json`) | 3,277 | LR 1e-12, RF 1e-8, GAM 1e-12 |

  The tolerances are the limits the tests enforce. The largest differences measured on the extended cases
  are much smaller: about 7e-16 (LR), 6e-10 (RF, whose leaf values are exported to eight decimals) and
  2e-15 (GAM). Parity shows that the browser reproduces the trained models; it says nothing about their
  medical accuracy.
- **Training-data coverage.** 2,310 synthetic coverage cases (`tests/fixtures/coverage_cases.json`) check
  that the JavaScript coverage evaluator matches its Python reference exactly. They are not
  probability-parity cases.
- **Responsive layout.** A viewport sweep loads every width from 320 to 1440 px, in 1 px steps, in
  Chromium, Firefox and WebKit, for the English and Greek pages in light and dark themes, and checks that
  nothing overflows. A separate test draws the confusion matrices in every container width from 200 to
  700 px. Other tests check fixed widths, the Content Security Policy, colour contrast and the consistency of
  the two languages.
- **Offline launcher.** Security behaviour (Host validation, the allowlist, methods and headers), exit codes,
  and signal handling, including regression tests for stop requests that arrive just after start-up and
  repeated stop requests during shutdown. In a stress test of 1,800 runs with signals sent at those moments,
  there were no failures. This reduces the risk of a shutdown failure but does not prove that one cannot
  occur.
- **Frozen artifacts.** `scripts/verify_frozen.py` refits the models from the dataset and checks that the
  Random Forest and GAM exports are byte-identical to the frozen record.

### Reproducibility

- `config/pipeline.json` fixes the dataset hash, split, folds, seeds and model settings.
- `reproducibility/manifest.json` records the SHA-256 hash and size of every export, the configuration and
  the library versions; `reproducibility/verification.json` is the latest refit report.
- The published exports were produced with Python 3.13, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0 and
  SciPy 1.18.1. Other platforms or numerical libraries could change the GAM's coefficients in the last
  digits, which the verification script would report.

Details: [docs/three-model-pipeline.md](docs/three-model-pipeline.md#reproducibility). Maintenance of the
security policy, dependencies, bilingual content and frozen artifacts is described in
[docs/maintenance.md](docs/maintenance.md).

## Repository structure

```text
AI-Data-Analytics/
├── desktop.py                  Offline launcher (Python standard library only)
├── analysis/                   Shared Python pipeline: data, models, GAM, evaluation, coverage
├── config/pipeline.json        Frozen pipeline configuration
├── scripts/                    Export, evaluation, verification, fixture and benchmark scripts
├── web/                        Static web application (English and Greek pages)
│   ├── js/                     Application code and JavaScript model evaluators
│   ├── data/                   Frozen model exports and aggregate statistics (JSON)
│   └── vendor/                 D3.js, Observable Plot and fonts, with their licences
├── reproducibility/            Export manifest, verification report and validation records
├── experiments/                Archived model-selection experiment and report
├── tests/                      Python tests, fixtures, and JavaScript and browser tests (tests/js/)
├── legacy/customtkinter/       Preserved historical desktop application
├── docs/                       Technical documentation, maintenance guides, benchmarks, screenshots and application gallery
├── requirements*.txt           Python dependencies for each workflow
├── constraints.txt             Exact versions verified on Python 3.12 (Linux x86-64)
└── .github/workflows/          Continuous integration
```

## Project history

### Original application — 2025

The project originated as a Python and CustomTkinter application developed for a Gatehouse Awards
qualification in 2025. It combined exploratory data analysis, clustering and predictive modelling in a
desktop interface.

### Rebuild and extension — 2026

The project was subsequently rebuilt around a shared analysis pipeline, a static bilingual web application,
browser-based inference and reproducible model artifacts. Further development introduced a third predictive
model, expanded statistical evaluation, training-data coverage indicators, interactive sensitivity analysis
and an offline launcher.

### Historical application

The corrected 2026 version of the original CustomTkinter application is preserved in
[`legacy/customtkinter/`](legacy/customtkinter/main.py). It is retained for historical and educational
purposes and differs from the current three-model application:

- it retrains a Logistic Regression and a Random Forest from the dataset each time it starts, and needs the
  dataset to run;
- it does not include the GAM;
- its input defaults are the dataset's column means, unlike the current application's defaults;
- its estimate categories use fixed probability thresholds (High from 0.7, Moderate from 0.4) instead of
  the current application's categories relative to the dataset rate;
- it identifies a "best model" by comparing only its two models.

<img src="docs/screenshots/history/customtkinter-2026-synthetic.png" alt="Historical CustomTkinter application — corrected 2026 version, running with a synthetic dataset.">

*Historical CustomTkinter application — corrected 2026 version, running with a synthetic dataset. This screenshot illustrates the earlier desktop-based workflow, not the current application or the original 2025 submission.*

The original 2025 application code is preserved by the annotated tag
[`original-customtkinter-2025`](https://github.com/MrTsak/AI-Data-Analytics/tree/original-customtkinter-2025), which points to commit
`9fe8198cfeeab8c1d4d9ab12794cd9fafa30c171`. Its application code is identical to the final May 2025 version and remained unchanged until the
November 2026 rebuild. The exact Gatehouse Awards submission commit has not been independently established.

## Limitations and responsible use

**Scientific limitations**

- One public dataset whose original provenance and labelling process are not documented.
- No independent external validation and no clinical validation.
- The held-out test partition was examined during development, so it is not an untouched evaluation.
- The training data have gaps between recorded laboratory values and unusual concentrations of values.
  Between recorded values, each model's behaviour reflects its own structure, not observed data.
- Permutation importance describes the models, not causes of diabetes.
- The differences between the Random Forest and the GAM are small and measured on one partition.
- The decision threshold of 0.5 is a convention, not a clinically chosen operating point.

**Technical limitations**

- The performance figures come from one Linux virtual machine and do not describe other systems.
- The frozen exports are verified against one recorded environment; refitting needs the private dataset.
- The historical application differs from the current web and offline versions.

The estimates show how the trained models respond to their inputs. They must not be interpreted as an
individual's probability of having or developing diabetes, and probability parity between Python and
JavaScript does not demonstrate medical accuracy.

## Dataset attribution

This project uses the [Diabetes prediction dataset](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset)
published on Kaggle by Mohammed Mustafa (`iammustafatz`). Its original provenance is not documented.

The original dataset is not included in the current repository contents. Users wishing to reproduce the training and analysis pipeline must obtain it separately from its original source, subject to the applicable terms. The dataset is listed under the designation 'Data files © Original Authors', which does not itself establish permission for redistribution.

The published JSON files contain model parameters and aggregate statistics, not individual records.
The parity and coverage tests use synthetic inputs.

## Licence and third-party notices

Copyright (c) 2025-2026 Ioannis Tsakalidis.

The project's own source code is released under the [MIT Licence](LICENSE). The MIT Licence applies to the
project's code only. It grants no rights to the third-party dataset, which remains subject to its own terms.

Bundled third-party components keep their own licences:

| Component | Licence | Notice |
|---|---|---|
| D3.js | ISC Licence | [web/vendor/d3-LICENSE](web/vendor/d3-LICENSE) |
| Observable Plot | ISC Licence | [web/vendor/plot-LICENSE](web/vendor/plot-LICENSE) |
| DM Sans | SIL Open Font License 1.1 | [web/vendor/fonts/DMSans-OFL.txt](web/vendor/fonts/DMSans-OFL.txt) |
| Manrope | SIL Open Font License 1.1 | [web/vendor/fonts/Manrope-OFL.txt](web/vendor/fonts/Manrope-OFL.txt) |

---

Developed by [Ioannis Tsakalidis](https://tsakioan.com/) ·
[Portfolio](https://tsakioan.com/) · [GitHub](https://github.com/MrTsak) · [LinkedIn](https://www.linkedin.com/in/tsak/)
