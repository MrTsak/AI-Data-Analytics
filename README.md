# Diabetes Data Analysis

**Machine Learning · Data Analysis · Interactive Visualisation**

An end-to-end educational machine learning project combining Python-based data analysis, predictive modelling and interactive browser-based visualisation.

Originally developed as a desktop application for a Gatehouse Awards qualification, the project was later rebuilt with a shared Python analysis pipeline and a bilingual web application that runs entirely in the browser.

[Live application](https://tsakioan.com/projects/diabetes/) · [Greek version](https://tsakioan.com/projects/diabetes/el/) · [Portfolio](https://tsakioan.com/)

| Cleaned data records | Best test-set ROC-AUC | Browser parity test cases |
|:---:|:---:|:---:|
| **96,128** | **0.963** | **198** |

![Diabetes Data Analysis dashboard](docs/screenshots/hero.png)

> **Educational machine learning project. Not intended for medical use, diagnosis or clinical decision-making.** The results describe this dataset only and have not been clinically validated.

## Project overview

This project demonstrates the complete machine learning workflow, from data preparation and exploratory analysis to model training, evaluation and deployment in an interactive web application.

The Python pipeline prepares the dataset, performs statistical analysis and clustering, trains predictive models and exports the results for use in the browser.

The web application allows users to explore the dataset, compare model performance and interact with both predictive models without requiring a backend server.

## Key features

- Data cleaning, preprocessing and feature encoding.
- Exploratory statistical analysis and interactive data visualisations.
- K-means clustering with data-driven group descriptions.
- Random Forest and Logistic Regression model comparison.
- ROC curves, confusion matrices and feature importance visualisations.
- Interactive model predictions calculated locally in the browser.
- Responsive layouts with light and dark themes.
- English and Greek language support.
- Automated Python, JavaScript and browser testing in continuous integration.
- Static deployment without external runtime dependencies.

## Screenshots and demonstration

| Interactive model predictions | Model performance comparison |
|---|---|
| ![Interactive model predictions](docs/screenshots/predictor.png) | ![Model performance comparison](docs/screenshots/models.png) |

| Dark theme | Mobile interface |
|---|---|
| ![Data exploration in dark mode](docs/screenshots/explore-dark.png) | ![Mobile model predictions interface](docs/screenshots/phone.png) |

**[Explore the live application](https://tsakioan.com/projects/diabetes/)**

## Technology stack

| Area | Technologies |
|---|---|
| Programming | Python, JavaScript |
| Data processing | Pandas, NumPy |
| Machine learning | scikit-learn |
| Statistical visualisation | Matplotlib, Seaborn |
| Web visualisation | D3.js, Observable Plot |
| Web development | HTML, CSS, JavaScript |
| Desktop application | CustomTkinter |
| Testing | pytest, Node.js test runner, Playwright |
| Continuous integration | GitHub Actions |
| Deployment | GitHub Pages |

## Data preparation and methodology

### Data preparation

The original dataset contains 100,000 records, including demographic information, health indicators and diabetes outcomes.

| Preparation stage | Records |
|---|---:|
| Original dataset | 100,000 |
| Duplicate records removed | 3,854 |
| Records with gender recorded as "Other" excluded | 18 |
| Final cleaned dataset | 96,128 |

Duplicate records are removed before splitting to prevent identical records from appearing in both the training and test sets.

The 18 records with gender recorded as "Other" are excluded because the sample is too small to support reliable modelling for that category.

Smoking history is one-hot encoded, with "No info" used as the baseline category, avoiding an artificial numerical ordering.

The preprocessing pipeline also handles missing outcomes, missing numerical and categorical values, and unrecognised categories:

- Records without a diabetes outcome are removed.
- Missing hypertension and heart disease values are replaced with the most common value.
- Blank or unrecognised gender values are excluded in the same way as "Other".
- Missing or unrecognised smoking history values are treated as "No info".

Continuous missing values are filled using means calculated from the training set only, preventing information from the test set from influencing model training.

### Exploratory data analysis

The application explores:

- Age, BMI, HbA1c and blood glucose distributions.
- Differences between records with and without diabetes.
- Relationships involving gender, smoking history, hypertension and heart disease.
- Correlations between numerical variables.
- Four research hypotheses supported by referenced sources.

### Clustering

K-means clustering groups records using age, BMI and HbA1c without using the diabetes outcome.

Three clusters are generated and described using their actual centres and proportions of records labelled as having diabetes.

### Predictive modelling

The cleaned dataset is divided into stratified training and test sets using an 80/20 split.

Two classification models are trained and evaluated:

- Random Forest with 150 trees and a maximum depth of 7.
- Logistic Regression.

Both models are trained without class weights.

### Model performance

The models were evaluated on a held-out test set containing 19,226 records.

| Metric | Random Forest | Logistic Regression |
|---|:---:|:---:|
| ROC-AUC | **0.963** | 0.960 |
| Recall | **0.680** | 0.636 |
| Precision | **1.000** | 0.860 |
| F1 score | **0.809** | 0.731 |
| Accuracy | **0.972** | 0.959 |

ROC-AUC is used as the primary model comparison metric because only 8.8% of the records are labelled as having diabetes, making accuracy alone potentially misleading.

On the held-out test set, Random Forest correctly identified 1,153 of the 1,696 records labelled as having diabetes (68.0% recall), with no false positives. Logistic Regression correctly identified 1,078 records (63.6% recall) and produced 176 false positives.

Random Forest performed better across all five reported evaluation metrics on this particular test set.

The application's Low, Moderate and High model estimate bands are relative to the dataset's 8.8% rate, with Moderate beginning at twice that rate and High at five times that rate. They are dataset-relative categories for comparing model outputs, not clinically validated risk categories. A single definition in `web/js/models.js` (`BAND_MULTIPLES`, `bandEdges` and `bandSegments`) sets the category of each card, its colour, and the width and label of each segment of the probability scale, so a marker always sits in the segment named on its card. Estimates are shown with two decimals. Where ordinary rounding would show a value on the other side of a category edge (for example 17.64% for an estimate just below the 17.64% edge), the shown value is rounded towards the estimate's own category instead (17.63%), so the number and the category always agree. The category and the marker use the unrounded estimate.

These estimates demonstrate how changes in input variables affect model outputs. They must not be interpreted as an individual's actual probability of developing diabetes.

### Methodological limitations

- The reported results are based on a single 80/20 train-test split rather than cross-validation.
- Classification metrics are reported at a decision threshold of 0.5.
- The dataset exhibits unusually strong separation between classes in some HbA1c and blood glucose ranges. This may contribute to the high reported model performance.
- The origin and labelling process of the dataset have not been independently verified.
- The reported metrics describe performance on the selected test set and do not establish clinical validity or generalisability to real-world populations.
- The application is intended for educational purposes only and must not be used for medical diagnosis or clinical decision-making.

### Model behaviour and dataset audit

A later audit examined why the Random Forest's estimate can change sharply for a one-unit change in an input. For example, for a 52-year-old woman with a BMI of 33.3, no hypertension or heart disease and no smoking information, the estimate rises from 6.5% to 86% when blood glucose changes from 210 to 211 mg/dL at an HbA1c of 6.0%, and from 6.5% to 89% when HbA1c changes from 6.7% to 6.8% at 210 mg/dL. The Logistic Regression estimate changes smoothly over the same steps (21% to 22%, and 57% to 63%).

The figures below are aggregates. They can be reproduced with the original dataset by running `python -m scripts.audit_model_behaviour`, which prints counts and scores only. `tests/test_model_scenarios.py` checks them: the tree-threshold figures without the dataset, the dataset figures when it is present.

**Confirmed observations**

- **Implementation.** The browser implementation reproduces scikit-learn on these scenarios: Random Forest differences are below 0.000000001 (the exported leaf values carry eight decimals) and Logistic Regression differences are at the level of floating-point rounding. The sharp changes come from the trained Random Forest, not from the export or the JavaScript.
- **Gaps in the observed values.** Blood glucose takes 18 distinct values in the dataset, and HbA1c takes 18. No record has a blood glucose value between 200 and 220 mg/dL, and none has an HbA1c value between 6.6% and 6.8%.
- **Shared decision-tree thresholds.** scikit-learn places a split midway between neighbouring observed values. All 150 trees in the published Random Forest contain the splits `blood_glucose_level <= 210` and `HbA1c_level <= 6.7`, so the averaged forest does not smooth the change.
- **Trees affected.** For the example above, 128 of the 150 trees reach a different leaf when blood glucose changes from 210 to 211 mg/dL, and 132 do when HbA1c changes from 6.7% to 6.8%. In every one of those trees, the leaf's share of records with diabetes rises from below 0.3 to at least 0.5, usually 1.0.
- **Labels and glucose or HbA1c.** After cleaning (96,128 records), every record with blood glucose of at least 220 mg/dL is labelled as having diabetes (3,264 of 3,264), as is every record with HbA1c of at least 6.8% (3,888 of 3,888). No record with blood glucose below 126 mg/dL or HbA1c below 5.7% is labelled as having diabetes (0 of 52,106). Between those values (38,351 records, 7.3% labelled as having diabetes), the rate for each combination of glucose and HbA1c value lies between 5.5% and 10.2%, except at 158 mg/dL, where no record is labelled as having diabetes, and shows no trend with either value. In that range the rate varies instead with age, BMI, hypertension and heart disease.
- **Random Forest classifications and a simple rule.** At the 0.5 decision threshold, the Random Forest's classifications are identical to the rule "blood glucose of at least 220 mg/dL or HbA1c of at least 6.8%" for all 19,226 test records. Both give the confusion matrix shown above (no false positives, 1,153 of 1,696 records with diabetes identified). The reported precision of 1.000 and recall of 0.680 therefore reflect how the dataset is labelled rather than what the model has learned. The rule alone reaches a ROC-AUC of 0.840. On the 18,073 test records outside the rule, the ROC-AUC is 0.885 for the Random Forest and 0.888 for Logistic Regression.
- **Calibration.** On the test set, the Brier score is 0.025 for the Random Forest and 0.033 for Logistic Regression (0.080 for always predicting the 8.8% rate), and the log loss is 0.104 and 0.119 (0.298). The mean estimates, 8.9% for both models, match the observed 8.8%. Calibration is uneven by region: for the test records inside the rule, all of which are labelled as having diabetes, the Random Forest's estimates average 91.7% (lowest 81.5%) and the Logistic Regression's average 83.4% (lowest 0.6%). The Random Forest's estimates are concentrated near 0 and near 1, with none between 44% and 80%.
- **Cross-validation and sensitivity.** Five-fold stratified cross-validation on the training records gives a ROC-AUC of 0.967 ± 0.002 for the Random Forest and 0.962 ± 0.001 for Logistic Regression, close to the test results, so the models do not appear overfitted. In experimental models that were not published, the sharp change at 210 to 211 mg/dL remained with tree depths of 4, 10 and unlimited, with minimum leaf sizes of 50 and 200, and with every feature considered at each split. Weighting the classes made the estimates markedly less calibrated (Brier score 0.068).
- **Duplicates.** Exact duplicate records are removed before the split. Of the remaining test records, 25 (0.13%) share every input value with a training record. 91 combinations of input values appear with both labels.

**Hypotheses, not confirmed**

- The labelling pattern is consistent with labels generated by rules: fixed above and below certain glucose and HbA1c values, and related to age, BMI, hypertension and heart disease between them. These values are close to, but not the same as, commonly used diagnostic thresholds. The dataset's documentation does not describe how the labels were assigned, so this cannot be verified.
- The small number of distinct glucose and HbA1c values, and a BMI of exactly 27.32 in 22.5% of records, suggest that values were rounded, grouped or filled in before publication.

**Interpretation**

- The label records existing diabetes status at a single point in time. It is not a measure of future risk.
- The sharp changes in the Random Forest's estimates are expected for this model on this dataset. They reflect the gaps and labelling patterns in the training data, not a sudden change in medical risk at 210 mg/dL or 6.7%. Estimates for glucose values between 200 and 220 mg/dL, and HbA1c values between 6.6% and 6.8%, fall in ranges the dataset does not contain.
- The reported results describe predictive performance on this dataset only. They are not evidence of clinical validity. The original evaluation results above are kept as they were produced; this section explains their limitations.
- The published models were not retrained or changed as a result of the audit.

## Project architecture

The project separates data analysis and model training from the browser-based presentation layer.

```mermaid
flowchart TD
    A[Original CSV dataset] --> B[Data preparation]
    B --> C[Exploratory analysis]
    B --> D[K-means clustering]
    B --> E[Model training and evaluation]
    C --> F[JSON export]
    D --> F
    E --> F
    F --> G[Interactive web application]
    G --> H[Data visualisations]
    G --> I[Browser-based model predictions]
    B --> J[Desktop application]
    C --> J
    D --> J
    E --> J
```

### Browser-based inference

Model training takes place in Python. The export pipeline produces:

- Statistical summaries and clustering results.
- Logistic Regression scaler parameters, coefficients and intercept.
- Random Forest tree structures, split thresholds and leaf probabilities.

The JavaScript implementation reproduces the trained models' prediction logic, including scikit-learn's float32 input conversion.

Browser predictions are validated against Python model outputs using 198 synthetic test inputs, including edge cases and inputs located at tree split thresholds.

The absolute numerical difference must be smaller than 0.000001.

The application requires no backend inference service and sends no prediction inputs to an external server.

## Project structure

```text
AI-Data-Analytics/
├── analysis/                   Shared Python analysis pipeline
│   ├── data.py                 Loading, cleaning and feature encoding
│   ├── models.py               Model training and evaluation
│   └── clustering.py           K-means clustering and group descriptions
├── scripts/
│   ├── export_web.py           Runs the pipeline and writes web/data/*.json
│   └── audit_model_behaviour.py Prints the aggregate audit figures (needs the dataset)
├── main.py                     Desktop application (CustomTkinter)
├── web/                        Static web application
│   ├── index.html              English page
│   ├── el/
│   │   └── index.html          Greek page
│   ├── styles.css
│   ├── favicon.svg
│   ├── og-image.png            English link-preview image
│   ├── og-image-el.png         Greek link-preview image
│   ├── js/
│   │   ├── app.js              Page set-up and section content
│   │   ├── charts.js           Chart builders
│   │   ├── predictor.js        Interactive model predictions
│   │   ├── models.js           Browser implementation of both models
│   │   └── i18n.js             Greek text generated by the scripts
│   ├── data/                   Generated statistics and exported models (JSON)
│   └── vendor/                 D3.js, Observable Plot, DM Sans and Manrope, with their licences
├── tests/
│   ├── synthetic.py            Deterministic synthetic test data generator
│   ├── test_*.py               Python pipeline, export, published-export and desktop tests
│   ├── fixtures/               Recorded scikit-learn outputs for the audit scenarios
│   └── js/                     JavaScript parity and browser tests
├── docs/
│   ├── screenshots/            README screenshots
│   └── superpowers/            Design specification and implementation plan
├── .github/
│   ├── workflows/tests.yml     GitHub Actions workflow
│   └── dependabot.yml          Monthly dependency updates
├── requirements.txt            Core analysis dependencies
├── requirements-desktop.txt    Desktop application dependencies (includes the core)
├── requirements-dev.txt        Full development environment (desktop plus pytest)
├── constraints.in              Input for constraints.txt
├── constraints.txt             Exact versions verified on Python 3.12 (Linux x86-64)
└── LICENSE
```

## Installation and usage

### Clone the repository

```bash
git clone https://github.com/MrTsak/AI-Data-Analytics.git
cd AI-Data-Analytics
```

### Run the web application

The committed model exports and statistical summaries allow the web application to run without downloading the original dataset or retraining the models.

```bash
python -m http.server -d web 8000
```

Open:

- English: http://localhost:8000/
- Greek: http://localhost:8000/el/

No frontend build process is required.

### Set up the Python environment

Python 3.11 to 3.14 are supported and tested in continuous integration. Python 3.12 is the primary tested environment.

Create and activate a virtual environment before installing the project dependencies.

Linux and macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Windows (Command Prompt):

```bat
py -m venv .venv
.venv\Scripts\activate.bat
```

Then install the dependencies you need. Each file includes the one above it.

Core analysis and web export (`analysis/` and `scripts/export_web.py`):

```bash
pip install -r requirements.txt
```

Desktop application (`main.py`):

```bash
pip install -r requirements-desktop.txt
```

Full development environment, including the tests:

```bash
pip install -r requirements-dev.txt
```

To install the exact versions verified on Python 3.12 under Linux (x86-64), add the constraints file:

```bash
pip install -r requirements-dev.txt -c constraints.txt
```

The constraints file applies to Python 3.12. This exact environment has been verified only on Linux (x86-64), not independently on Windows or macOS. On other supported Python versions, install without it. See [Reproducibility](#reproducibility) for what these versions do and do not represent.

### Run the desktop application

The desktop application represents the original version developed for the Gatehouse Awards qualification and uses the shared Python analysis pipeline.

Install the desktop dependencies and download the dataset as described in the [Dataset and attribution](#dataset-and-attribution) section before running:

```bash
python main.py
```

Tkinter is required. On Linux, this may require installing the `python3-tk` system package.

### Regenerate the web data

After obtaining the dataset and installing at least the core dependencies:

```bash
python scripts/export_web.py
```

This runs the analysis pipeline and generates the JSON files used by the web application.

### Static deployment

The `web/` directory is a self-contained static website using relative paths and bundled runtime dependencies.

It can be deployed to GitHub Pages or another static hosting service without a frontend build process or backend server.

When deploying under a subdirectory, use a trailing slash in the application URL to ensure relative paths resolve correctly.

### Content Security Policy

Both pages carry a Content Security Policy and a referrer policy as `<meta>` tags, directly after `<meta charset>` and before anything that runs or loads. Meta tags are used because GitHub Pages, which hosts the live application, cannot send custom HTTP headers.

```text
default-src 'none'; script-src 'self' <inline script hash>; style-src 'self' <Plot style hash>;
img-src 'self'; font-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none';
object-src 'none'; require-trusted-types-for 'script'; trusted-types 'none'
```

- Scripts, styles, fonts, images and data load only from the site itself. Nothing is loaded from another origin.
- No inline code runs except the small theme script in each page's `<head>`, allowed by its SHA-256 hash. `'unsafe-inline'` and `'unsafe-eval'` are not used.
- `style-src` allows the stylesheet and the one `<style>` element that Observable Plot adds when it draws a chart, by its hash. Inline `style="…"` attributes are blocked, so the scripts set styles through `element.style`, which the policy allows.
- Trusted Types (`require-trusted-types-for 'script'` with no policies) blocks HTML-string DOM writes such as `innerHTML`. The scripts build the page with DOM methods and `textContent`. Trusted Types is enforced in Chrome and Edge 83+, Firefox 148+ and Safari 26+. Older browsers ignore these two directives and still apply the rest of the policy; the application does not use the Trusted Types API, so it works the same in every browser.
- `<meta name="referrer" content="strict-origin-when-cross-origin">` sends only the site's origin, never the page address, to other sites, and nothing over HTTP.

A meta-tag policy cannot set `frame-ancestors`, violation reporting or `sandbox`, and cannot replace headers such as HSTS or `X-Content-Type-Options`; these need a host that can send HTTP headers.

**When you change an inline script or the vendored libraries:**

- Any change to the theme script, even whitespace, changes its hash. Avoid new inline scripts and styles: put code in `web/js/` and styles in `styles.css`. If an inline script must change, update the hash in the CSP of both pages. `node --test tests/js/csp.test.mjs` fails and prints the expected hash.
- Do not use `innerHTML`, `insertAdjacentHTML`, `document.write`, D3's `selection.html()`, `eval`, `new Function` or `setAttribute('style', …)`. The tests reject them, and the browser would block them.
- The `style-src` hash belongs to the runtime stylesheet of Observable Plot 0.6.16. After upgrading Plot, run the CSP tests: if Plot's stylesheet changed, the browser test fails and shows the new hash. Replace `PLOT_STYLE_HASHES` in `tests/js/csp.test.mjs` and the hash in both pages' CSP.
- The live copy in the portfolio repository is synchronised from `web/` unchanged, so the policy is maintained here.

## Testing and reproducibility

The project includes Python pipeline tests, model export tests, JavaScript prediction parity tests and browser-based integration tests.

### Python tests

The Python tests fall into three groups:

- **Synthetic tests** run the data preparation, model training, evaluation, clustering and export code on a deterministic synthetic dataset generated by `tests/synthetic.py`. The synthetic files are written only to temporary test directories. These tests need no download and run in continuous integration.
- **Published export tests** check the committed files in `web/data/` without the dataset, including that both exported models reproduce the 198 browser parity test cases. `tests/test_model_scenarios.py` checks the four reported prediction scenarios and their neighbouring threshold values against the scikit-learn outputs recorded in `tests/fixtures/model_scenarios.json`, and the decision-tree thresholds described in [Model behaviour and dataset audit](#model-behaviour-and-dataset-audit).
- **Original-dataset tests** check the published results against the original dataset at `data/sample.csv`. They are skipped, with the reason stated, when the dataset is not present.

Run every test that your environment supports. `-rs` lists each skipped test with its reason:

```bash
python -m pytest tests -rs
```

The synthetic tests show that the code behaves as intended. Their model scores describe synthetic data only and are not evidence of real-world or medical validity. The published results are validated only by the original-dataset tests.

To validate against the original dataset, download it as described in the [Dataset and attribution](#dataset-and-attribution) section, then set `REQUIRE_DATASET=1`, so that the original-dataset tests fail instead of skipping if the file is missing:

```bash
REQUIRE_DATASET=1 python -m pytest tests -rs
```

In Windows PowerShell, set the variable first with `$env:REQUIRE_DATASET = "1"`.

The desktop tests currently require Tkinter and an X display, detected through the `DISPLAY` environment variable. They may therefore be skipped on Windows and macOS. Each desktop test runs on the synthetic dataset and, when it is present, on the original dataset. On headless Linux systems, a virtual display can be used:

```bash
xvfb-run -a python -m pytest tests -rs
```

Continuous integration also sets `REQUIRE_SYNTHETIC=1`, which fails the run unless every synthetic, published export and synthetic desktop test that was collected runs and passes. The original-dataset tests are then the only permitted skips.

To run only the desktop tests, and make them fail if Tkinter or the display is missing or if any synthetic desktop test does not run and pass, set `REQUIRE_DESKTOP=1`, as continuous integration does:

```bash
REQUIRE_DESKTOP=1 xvfb-run -a python -m pytest tests/test_desktop.py -rs
```

### JavaScript and browser tests

The GitHub Actions workflow uses Node.js 22. Install Playwright 1.63.0 and its Chromium browser with the same commands as the workflow:

```bash
npm install --no-save --no-package-lock playwright@1.63.0
npx playwright install --with-deps chromium
```

Then run:

```bash
node --test tests/js/*.test.mjs
```

These tests verify model prediction parity, chart rendering, interactive model predictions and consistency between the English and Greek pages.

`tests/js/models.test.mjs` also checks the reported scenarios and their neighbouring threshold values against the same recorded scikit-learn outputs, and the category boundaries just below, at and just above each edge. `tests/js/predictor-scale.test.mjs` runs the reported scenarios on both pages, in both themes, at 1440, 1280, 1024, 768, 390 and 320 pixels wide, and checks that each card's category, value, label and colours, the marker position, and the scale segments and labels agree. Like the CSP tests, it runs in Chromium, and in Firefox and WebKit when they are installed.

`tests/js/layout.test.mjs` checks, at the same widths, in both languages and both themes, that the whole page fits the screen without hiding overflow, that the model metrics table fits its column with no clipped cells, and that the longest estimate the cards can show fits its card. It runs in the same browsers.

`tests/js/sweep.test.mjs` steps through every page width from 320 to 1440 pixels, 1 pixel apart, in both languages and both themes, and checks that the page fits the screen, that every part of the header stays on screen, and that no labels of the confusion matrices overlap or leave their chart. It also draws the confusion matrices at every width from 250 to 700 pixels and checks the same for their labels. It runs in the same browsers and takes several minutes.

`tests/js/csp.test.mjs` checks the [Content Security Policy](#content-security-policy). Static checks confirm that the policy is strict, comes first in `<head>`, and lists exactly the hashes of the inline scripts, and that the pages and scripts contain no inline event handlers, style attributes or HTML-string DOM writes. Browser checks use every section, both languages and both themes with zero CSP violations, confirm that the only runtime `<style>` is Plot's hashed stylesheet, and show that injected inline scripts, event handlers, style attributes, external resources and `innerHTML` writes are blocked. They run in Chromium, and also in Firefox and WebKit when those are installed (`npx playwright install firefox webkit`). Set `REQUIRE_ALL_BROWSERS=1` to make a missing browser fail the run, as continuous integration does.

The committed export files allow the JavaScript and browser tests to run without access to the original dataset.

### Continuous integration

The GitHub Actions workflow runs on every pull request and on every push to `master`:

- **JavaScript and browser tests**, as described above, with the CSP, prediction-scale, layout and width-sweep tests in Chromium, Firefox and WebKit.
- **Python tests** on Python 3.11, 3.12, 3.13 and 3.14: the synthetic tests and the published export tests. Python 3.12 installs the exact versions in `constraints.txt`. The other versions install the newest versions the requirement ranges allow.
- **Desktop tests** on Python 3.12 under Xvfb, with `REQUIRE_DESKTOP=1`.
- **Lowest direct dependencies** on Python 3.11 and 3.12: every direct dependency is installed at the lowest version its requirements file allows, and the Python and desktop tests are run against it.

No job needs the original dataset, a Kaggle account or any secret. The original-dataset tests are skipped in continuous integration.

Dependabot proposes grouped dependency and GitHub Actions updates once a month. They change only the test environment and never regenerate the published exports.

### Reproducibility

Regenerating the original model results requires access to the dataset and a compatible Python environment.

The original dataset is not distributed with this repository, and the exact dependency versions used to generate the published model exports have not been recorded.

The pinned dependency constraints describe a newly verified testing environment. They do not represent the historical training environment used to generate the published model exports. Identical retraining results cannot currently be guaranteed.

During the [model behaviour audit](#model-behaviour-and-dataset-audit), retraining with the current code on the original dataset reproduced the published Random Forest exactly and the Logistic Regression to within floating-point rounding, using Python 3.13 with scikit-learn 1.9.1, NumPy 2.5.3 and pandas 3.0.5 on Linux (x86-64). This shows that the published models can be reproduced in that environment. It does not identify the environment originally used.

`constraints.txt` was generated from `constraints.in` on Ubuntu 24.04 (x86-64) with Python 3.12.3, pip 26.1.1, pip-tools 7.5.3 and click 8.2.1. It has been verified on Python 3.12 under Linux (x86-64) only: locally and in the Ubuntu jobs of continuous integration. It has not been independently verified on Windows or macOS:

```bash
python -m pip install pip==26.1.1 pip-tools==7.5.3 click==8.2.1
pip-compile --strip-extras --output-file=constraints.txt constraints.in
```

pip-tools 7.5.3 is the version Dependabot uses. With click 8.3 or later, it records an incorrect `--no-index` option in the file's header, so click 8.2.1 is used.

## Dataset and attribution

The project uses the [Diabetes Prediction Dataset by iammustafatz](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset), available on Kaggle.

The dataset's original provenance is not documented.

The dataset is not included in this repository. Its Kaggle licence is listed as "Data files © Original Authors" and does not grant permission to redistribute the file.

To obtain the dataset:

1. Visit the dataset page and review its licence terms.
2. Download the CSV file.
3. Save it as `data/sample.csv` inside the repository.

The dataset is excluded from Git tracking.

The published JSON files contain statistical summaries and trained model parameters rather than individual dataset records. Cluster visualisations use groups of at least five records, and browser parity tests use synthetic inputs.

## Maintenance and development

The English and Greek web pages are maintained separately while sharing the same application scripts.

Greek text generated dynamically by JavaScript is maintained in `web/js/i18n.js`.

Changes to the English page should be reflected in the Greek page. Automated tests verify that their structures remain consistent.

The live application is hosted as part of the [personal portfolio repository](https://github.com/MrTsak/tsakioan-portfolio). Updates should be synchronised using the documented workflow in that repository. This repository is the source of truth for the application, including the Content Security Policy in its pages: make changes here first, then copy `web/` to the portfolio unchanged.

## Licence

Copyright (c) 2025-2026 Ioannis Tsakalidis.

The original project source code is distributed under the MIT Licence. See [LICENSE](LICENSE).

Bundled third-party dependencies retain their respective licences:

- D3.js — ISC Licence.
- Observable Plot — ISC Licence.
- DM Sans — SIL Open Font License.
- Manrope — SIL Open Font License.

The dataset is subject to its own licence and is not redistributed with this project.

---

Developed by [Ioannis Tsakalidis](https://tsakioan.com/).

[Portfolio](https://tsakioan.com/) · [GitHub](https://github.com/MrTsak) · [LinkedIn](https://www.linkedin.com/in/tsak/)
