# Telco customer churn

CM2604 Machine Learning coursework, Part 01. This project predicts whether a
telecom customer will churn (cancel their service). It compares KNN, logistic
regression and random forest on the Kaggle Telco Customer Churn dataset.

## Project structure

| Path | Purpose |
|---|---|
| `src/data.py` | Loads and validates the CSV; makes the stratified 80/20 train/test split |
| `src/preprocessing.py` | Median/most-frequent imputation, scaling and one-hot encoding |
| `src/models.py` | The baseline, the three models and their tuning grids |
| `src/train.py` | Five-fold cross-validation, default comparison and grid search tuning |
| `src/evaluate.py` | Final evaluation of the frozen settings on the held-out test set |
| `notebooks/01_data_exploration.ipynb` | Exploratory data analysis with charts |
| `notebooks/02_model_comparison.ipynb` | Default versus tuned model comparison |
| `outputs/` | Saved tables, figures and the frozen model settings |

## Setup

Use Python 3.12. In PowerShell, from the repository root:

```powershell
py -3.12 -m venv "$env:USERPROFILE\venvs\cm2604-telco-churn"
& "$env:USERPROFILE\venvs\cm2604-telco-churn\Scripts\python.exe" -m pip install -r requirements.txt
```

## Dataset

Download [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
and place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in `data/source/`. The CSV is
not stored in Git. The loader checks its SHA-256 before use:

```text
88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a
```

The file has 7,043 customers and 21 columns: 5,174 `No` and 1,869 `Yes` churn
labels, and 11 blank `TotalCharges` values.

## Run

Run these from the repository root, in this order:

```powershell
$py = "$env:USERPROFILE\venvs\cm2604-telco-churn\Scripts\python.exe"
& $py -m src.data              # check the dataset
& $py -m src.train             # majority-class baseline
& $py -m src.train --defaults  # compare the three default models
& $py -m src.train --tune      # grid search and freeze the chosen settings
& $py -m src.evaluate          # final evaluation on the test set
```

To view or rerun the notebooks, open them in VS Code or Jupyter, select the
environment above as the kernel, and run all cells from top to bottom.

## Method

- The data is split once: 5,634 training rows and 1,409 test rows, stratified
  by churn with seed 42.
- All preprocessing is fitted inside each pipeline, so the test data never
  influences training.
- Each model is tuned with `GridSearchCV` on five stratified folds, using churn
  F1 as the selection score.
- The best settings are saved in `outputs/frozen_configuration.json` before the
  test set is used. The test set is evaluated once.

## Results

| Model | Tuned settings | CV F1 | Test F1 | Test recall |
|---|---|---:|---:|---:|
| KNN | 31 neighbours, Manhattan distance | 0.6069 | 0.5878 | 0.5775 |
| Logistic regression | C=0.1, balanced class weights | 0.6289 | 0.6176 | 0.7861 |
| **Random forest (selected)** | 100 trees, min leaf 5, balanced class weights | 0.6354 | 0.6316 | 0.7701 |

The selected random forest reaches test ROC-AUC 0.8428. Full results are in
`outputs/tables/final_metrics.csv`.
