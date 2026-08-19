# Data

Both datasets were downloaded from the UCI Machine Learning Repository on 2026-08-19.

## Heart Disease (Cleveland)

- **Source:** <https://archive.ics.uci.edu/ml/datasets/Heart+Disease>
- **File:** `heart.csv` — processed Cleveland subset (303 rows, 14 attributes)
- **License:** CC BY 4.0 (per UCI repository terms as of 2024). Original collectors: Robert Detrano, M.D., Ph.D., V.A. Medical Center, Long Beach and Cleveland Clinic Foundation.

## German Credit (Statlog)

- **Source:** <https://archive.ics.uci.edu/ml/datasets/Statlog+%28German+Credit+Data%29>
- **File:** `german.data` — 1000 rows, 20 attributes + class
- **License:** CC BY 4.0 (per UCI repository terms as of 2024). Original donor: Professor Dr. Hans Hofmann, Universität Hamburg.

## Breast Cancer Wisconsin

Loaded at runtime via `sklearn.datasets.load_breast_cancer()`. Not stored on disk — it ships with scikit-learn.
