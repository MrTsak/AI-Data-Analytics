# Diabetes Data Analysis

An educational machine-learning project with an initial set of 100,000 records: explore the data, compare two models and see how their estimates change, in your browser.

**Live demo:** [tsakioan.com/projects/diabetes](https://tsakioan.com/projects/diabetes/) · Greek version: [tsakioan.com/projects/diabetes/el](https://tsakioan.com/projects/diabetes/el/)

The Greek page (`web/el/index.html`) is a hand-written translation of `web/index.html`; both load the same scripts, and `web/js/i18n.js` holds the Greek text the scripts generate. When you change one page, change the other: `tests/js/pages.test.mjs` fails if their structure drifts apart.

![Dashboard hero](docs/screenshots/hero.png)

> **Educational machine-learning project. Not intended for medical use or diagnosis.** The results describe this dataset only and are not clinically validated. The model estimates do not measure anyone's actual personal risk of diabetes.

The project started as a CustomTkinter desktop app for a Gatehouse Awards qualification. It has since been rebuilt with a shared, tested Python pipeline and an interactive web version that runs entirely in the browser.

## What it does

- **Explore the data.** Compare the distributions of HbA1c, blood glucose, BMI and age for records with and without diabetes, plus the share of records with diabetes by gender, smoking history, hypertension and heart disease. A correlation heatmap and four research hypotheses with sources sit alongside.
- **Group the records.** K-means clustering on age, BMI and HbA1c splits the records into three groups without using the diabetes outcome. Each group is then described by its actual centre and its proportion of records with diabetes.
- **Compare models.** A Random Forest and a Logistic Regression are compared on ROC-AUC, recall, precision, F1 and accuracy, with ROC curves, confusion matrices and feature importance.
- **Explore model predictions.** Change gender, age, BMI, HbA1c, glucose, hypertension, heart disease and smoking history, and both models' estimates update instantly in the browser; nothing is sent anywhere.

| Predictor | Model comparison |
|---|---|
| ![Model predictions](docs/screenshots/predictor.png) | ![Model comparison](docs/screenshots/models.png) |

| Dark mode | Phone |
|---|---|
| ![Explore section in dark mode](docs/screenshots/explore-dark.png) | ![Model predictions on a phone](docs/screenshots/phone.png) |

## Results

On a held-out test set of 19,226 records (stratified 80/20 split):

| Metric | Random Forest | Logistic Regression |
|---|---|---|
| ROC-AUC | **0.963** | 0.960 |
| Recall (share of records with diabetes found) | **0.680** | 0.636 |
| Precision (share of positive predictions that have diabetes) | **1.000** | 0.860 |
| F1 | **0.809** | 0.731 |
| Accuracy | **0.972** | 0.959 |

The best model is chosen by ROC-AUC, not accuracy, because only 8.8% of the records have diabetes. The Random Forest ranks records slightly better (0.963 against 0.960), but it is a conservative detector: it classifies a record as positive only when it is confident. On the held-out test set, Random Forest correctly identified 1,153 of the 1,696 records labelled as having diabetes (68.0% recall), with no false positives. Logistic Regression correctly identified 1,078 records (63.6% recall) and produced 176 false positives. Random Forest performed better across all five reported evaluation metrics on this particular test set. Neither model is suitable for medical screening, and the results describe this dataset only.

Both models are trained without class weights. The Low/Moderate/High model estimate bands are relative to the 8.8% rate (Moderate from 2×, High from 5×). The model predictions section is for comparing how inputs move each model's estimate, not for reading off anyone's actual risk. HbA1c and blood glucose carry most of the predictive signal.

## Methodological limitations

- The reported results are based on a single 80/20 train-test split rather than cross-validation.
- Classification metrics are reported at a decision threshold of 0.5.
- The dataset exhibits unusually strong separation between classes in some HbA1c and blood glucose ranges. This may contribute to the high reported model performance.
- The origin and labelling process of the dataset have not been independently verified.
- The reported metrics describe performance on the selected test set and do not establish clinical validity or generalisability to real-world populations.
- The application is intended for educational purposes only and must not be used for medical diagnosis or clinical decision-making.

## Dataset

The dataset’s origin is not documented, so treat the results as illustrative.

The data file is **not included** in this repository. Its licence on Kaggle is "Data files © Original Authors", which does not grant permission to redistribute it, so the file is not published here.

To run the analysis or the tests:

1. Open the [Diabetes Prediction Dataset by iammustafatz on Kaggle](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset) and read its licence terms.
2. Download the CSV file and save it in this repository as `data/sample.csv`. The file stays on your machine and is ignored by git.

The published results in `web/data/` are summaries and models trained on the data. They contain no individual records: the cluster chart counts groups of at least 5 records, and the browser parity test uses synthetic inputs.

## Data preparation

The dataset (`data/sample.csv`, not included, see below) has 100,000 records with gender, age, hypertension, heart disease, smoking history, BMI, HbA1c, blood glucose and the diabetes outcome. Preparation steps:

- **3,854 exact duplicate rows are removed** before splitting, so identical records can't appear in both the training and test sets and inflate scores.
- **18 records with gender "Other" are excluded.** That's too few to learn anything reliable from.
- **Smoking history is one-hot encoded**, with "No info" as the baseline. Earlier versions used an arbitrary 0–5 number, which implied a false ordering.
- In a replacement dataset, rows with no diabetes outcome are dropped, missing yes/no values (hypertension, heart disease) take the most common value, missing continuous values are filled with the training-set mean after the split (so test rows never influence it), blank or unrecognised genders are excluded like "Other", and unknown smoking values count as "No info".

## Project structure

```
analysis/            Shared Python pipeline (used by both versions)
  data.py            load, dedupe, encode
  models.py          train + evaluate Random Forest and Logistic Regression
  clustering.py      K-means with stable, data-driven group labels
scripts/
  export_web.py      run the pipeline, write web/data/*.json
web/                 Static site: copy this folder to deploy
  index.html, styles.css
  js/                app.js, charts.js, predictor.js, models.js (model runtime)
  data/              generated results and exported models
  vendor/            d3, Observable Plot, DM Sans and Manrope fonts (with licences)
main.py              Desktop app (original Gatehouse version, fixed)
tests/               pytest, Node and browser tests
```

## Running it

Python 3.10 or newer is needed. Add the dataset first (see [Dataset](#dataset)).

```bash
git clone https://github.com/MrTsak/AI-Data-Analytics.git
cd AI-Data-Analytics
pip install -r requirements-dev.txt
```

**Web version locally:**

```bash
python -m http.server -d web 8000
# open http://localhost:8000
```

**Desktop version** (needs Tk; on Linux install `python3-tk`):

```bash
python main.py
```

**Regenerate the web data** after changing the pipeline or dataset:

```bash
python scripts/export_web.py
```

## Deploying to a website

`web/` is a self-contained static site. It makes no external requests, uses only relative paths, and needs no build step. Copy the whole folder to your host under any path, for example:

```
your-site/
  projects/
    diabetes/   ← contents of web/
```

It then works at `https://your-site/projects/diabetes/`. Link to it with the trailing slash, since some hosts don't add it automatically and the page's relative paths need it. Any static host works (plain HTML hosting, GitHub Pages, Netlify and so on).

## How the browser predictions work

Training happens in Python. `export_web.py` writes:

- the Logistic Regression's scaler means and scales, coefficients and intercept (`model_lr.json`)
- every Random Forest tree as compact arrays of split feature, threshold, children and leaf probability (`model_rf.json`, about 240 KB)

`web/js/models.js` reimplements prediction for both, including scikit-learn's float32 input cast. A parity test checks that the browser's probabilities match scikit-learn's to within 1e-6 on 198 cases, including extreme values and inputs that sit exactly on split thresholds.

## Tests

The tests and the export script need the dataset file in `data/sample.csv` (see [Dataset](#dataset)).

```bash
python -m pytest tests                 # pipeline, export, desktop (desktop tests need a display)
xvfb-run -a python -m pytest tests     # include desktop tests on a headless Linux box
node --test tests/js/*.test.mjs        # JS/Python parity + browser smoke test (Playwright)
```

The smoke test serves `web/` under `/projects/diabetes/`, checks that every chart renders, and checks that the model estimates respond to input.

## Licence

MIT, see [LICENSE](LICENSE). Bundled third-party files in `web/vendor/` keep their own licences: d3 (ISC), Observable Plot (ISC), and the DM Sans and Manrope fonts (SIL Open Font License), the same fonts as tsakioan.com.
