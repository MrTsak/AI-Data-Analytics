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
- Automated Python, JavaScript and browser tests, with JavaScript and browser tests currently run in continuous integration.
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

The application's Low, Moderate and High model estimate bands are relative to the dataset's 8.8% rate, with Moderate beginning at twice that rate and High at five times that rate.

These estimates demonstrate how changes in input variables affect model outputs. They must not be interpreted as an individual's actual probability of developing diabetes.

### Methodological limitations

- The reported results are based on a single 80/20 train-test split rather than cross-validation.
- Classification metrics are reported at a decision threshold of 0.5.
- The dataset exhibits unusually strong separation between classes in some HbA1c and blood glucose ranges. This may contribute to the high reported model performance.
- The origin and labelling process of the dataset have not been independently verified.
- The reported metrics describe performance on the selected test set and do not establish clinical validity or generalisability to real-world populations.
- The application is intended for educational purposes only and must not be used for medical diagnosis or clinical decision-making.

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
│   └── export_web.py           Runs the pipeline and writes web/data/*.json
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
│   ├── test_*.py               Python pipeline, export and desktop tests
│   └── js/                     JavaScript parity and browser tests
├── docs/
│   ├── screenshots/            README screenshots
│   └── superpowers/            Design specification and implementation plan
├── .github/
│   └── workflows/tests.yml     GitHub Actions workflow
├── requirements.txt            Python dependencies
├── requirements-dev.txt        Python dependencies plus pytest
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

Python 3.10 or newer is the intended environment.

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

Then install the dependencies:

```bash
pip install -r requirements-dev.txt
```

### Run the desktop application

The desktop application represents the original version developed for the Gatehouse Awards qualification and uses the shared Python analysis pipeline.

Download the dataset as described in the [Dataset and attribution](#dataset-and-attribution) section before running:

```bash
python main.py
```

Tkinter is required. On Linux, this may require installing the `python3-tk` system package.

### Regenerate the web data

After obtaining the dataset and installing the Python dependencies:

```bash
python scripts/export_web.py
```

This runs the analysis pipeline and generates the JSON files used by the web application.

### Static deployment

The `web/` directory is a self-contained static website using relative paths and bundled runtime dependencies.

It can be deployed to GitHub Pages or another static hosting service without a frontend build process or backend server.

When deploying under a subdirectory, use a trailing slash in the application URL to ensure relative paths resolve correctly.

## Testing and reproducibility

The project includes Python pipeline tests, model export tests, JavaScript prediction parity tests and browser-based integration tests.

### Python tests

```bash
python -m pytest tests
```

Most Python tests require the original dataset at `data/sample.csv`.

The desktop tests currently require Tkinter and an X display, detected through the `DISPLAY` environment variable. They may therefore be skipped on Windows and macOS. On headless Linux systems, a virtual display can be used:

```bash
xvfb-run -a python -m pytest tests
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

The committed export files allow the JavaScript and browser tests to run without access to the original dataset.

### Reproducibility

Regenerating the original model results requires access to the dataset and a compatible Python environment.

The original dataset is not distributed with this repository, and the exact dependency versions used to generate the published model exports have not been recorded.

Consequently, identical retraining results across different environments cannot currently be guaranteed.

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

The live application is hosted as part of the [personal portfolio repository](https://github.com/MrTsak/tsakioan-portfolio). Updates should be synchronised using the documented workflow in that repository.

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
