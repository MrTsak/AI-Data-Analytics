"""Deterministic SYNTHETIC data for the tests. Not real patient records.

Every value here is produced by a random-number generator with a fixed seed. Nothing is
sampled from, fitted to or derived from the original Kaggle dataset. The files are written
only to pytest's temporary directories and are never committed.

Why the data looks the way it does (each part exists for a behaviour under test):

- Three well-separated groups in (age, BMI, HbA1c): the clustering tests check that K-means
  finds the same three centres from different seeds and orders them by HbA1c. Data without
  real group structure gives no stable answer, so it could not test that behaviour.
- A diabetes label drawn from a stated logistic rule of HbA1c, blood glucose, age, BMI,
  hypertension and heart disease, plus random noise: the model tests need a learnable but
  imperfect signal. The intercept gives a positive rate of roughly 10%, a class imbalance
  similar to the one the stratified split and the reported metrics are designed for.
- Known numbers of exact duplicate rows and of "Other" genders, so the cleaning steps can be
  checked against exact counts.
- Values rounded like the source columns (whole-year ages, BMI to 2 decimals, HbA1c to 1
  decimal, glucose in steps of 5), using the same column names and categories.

`make_messy` adds the gaps and unknown values that a replacement dataset might contain.

Synthetic model performance says nothing about real-world or medical validity: these rows
only exercise the code.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 20261210

N_ROWS = 4000
N_DUPLICATES = 40
N_OTHER_GENDER = 3
N_ORIGINAL = N_ROWS + N_DUPLICATES
N_CLEAN = N_ORIGINAL - N_DUPLICATES - N_OTHER_GENDER

COLUMNS = ["gender", "age", "hypertension", "heart_disease", "smoking_history", "bmi",
           "HbA1c_level", "blood_glucose_level", "diabetes"]
SMOKING = ["No Info", "never", "former", "current", "not current", "ever"]

# Group centres in (age, BMI, HbA1c), their spreads, and the share of rows in each group.
GROUP_CENTRES = np.array([[25.0, 22.0, 4.8], [50.0, 29.0, 5.9], [68.0, 36.0, 7.6]])
GROUP_SPREAD = np.array([6.0, 2.5, 0.25])
GROUP_SHARES = [0.5, 0.3, 0.2]


def make_synthetic(seed: int = SEED) -> pd.DataFrame:
    """Return N_ORIGINAL synthetic rows with the original dataset's columns."""
    rng = np.random.default_rng(seed)
    n = N_ROWS
    group = rng.choice(3, n, p=GROUP_SHARES)
    a, b, h = (GROUP_CENTRES[group] + rng.normal(0, 1, (n, 3)) * GROUP_SPREAD).T
    age = np.clip(a, 1, 80).round(0)
    bmi = np.clip(b, 12, 60).round(2)
    hba1c = np.clip(h, 3.5, 9.0).round(1)
    glucose = rng.choice(np.arange(80, 301, 5), n).astype(float)
    hypertension = rng.binomial(1, 0.08 + 0.002 * age)
    heart_disease = rng.binomial(1, 0.04 + 0.001 * age)
    logit = (-17 + 1.3 * hba1c + 0.02 * glucose + 0.02 * age + 0.03 * bmi
             + 0.6 * hypertension + 0.5 * heart_disease)
    diabetes = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    df = pd.DataFrame({
        "gender": rng.choice(["Female", "Male"], n), "age": age, "hypertension": hypertension,
        "heart_disease": heart_disease, "smoking_history": rng.choice(SMOKING, n), "bmi": bmi,
        "HbA1c_level": hba1c, "blood_glucose_level": glucose, "diabetes": diabetes,
    })
    df.loc[df.index[:N_OTHER_GENDER], "gender"] = "Other"
    # Exact copies of later rows (not the "Other" rows), so both counts stay independent.
    duplicates = df.iloc[N_OTHER_GENDER:N_OTHER_GENDER + N_DUPLICATES]
    return pd.concat([df, duplicates], ignore_index=True)[COLUMNS]


def make_messy(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of `df` (from make_synthetic) with the gaps a replacement dataset might have.

    Rows are chosen after the duplicates and "Other" rows, so those counts are unchanged.
    """
    out = df.copy()
    rows = out.index[100:]
    out.loc[rows[0:10], "gender"] = None           # blank gender: excluded like "Other"
    out.loc[rows[10:15], "gender"] = "Unknown"     # unrecognised gender: excluded
    out.loc[rows[15:25], "smoking_history"] = "sometimes"  # unknown category -> "No info"
    out.loc[rows[25:30], "smoking_history"] = None  # missing category -> "No info"
    out.loc[rows[30:40], "hypertension"] = None    # missing yes/no -> most common value
    out.loc[rows[40:50], "heart_disease"] = None
    out.loc[rows[50:60], "bmi"] = None             # missing continuous -> training-set mean
    out.loc[rows[60:65], "HbA1c_level"] = None
    out.loc[rows[65:70], "diabetes"] = None        # missing outcome: row dropped
    return out
