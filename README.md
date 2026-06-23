# Credit Card Fraud Detection

A classifier for highly **imbalanced** data: only ~0.17% of transactions are fraud
(about 1 in 580). The project is really about handling that imbalance and choosing
honest metrics — not just calling `.fit()`.

## What it does
- Benchmarks **Logistic Regression, Random Forest, and XGBoost** with
  **stratified 5-fold cross-validation**.
- Handles imbalance with **SMOTE** (synthetic oversampling, applied *inside* each CV
  fold to avoid leakage) and **class weights**.
- Evaluates with the right metrics for imbalance: **ROC-AUC, PR-AUC, recall, precision**
  — never plain accuracy.
- **Tunes the decision threshold** on the precision-recall curve to trade false alarms
  against missed fraud.
- Saves plots (class imbalance, ROC, PR curve, feature importance) to `fraud_plots.png`.

## ⚠️ Get the dataset first (not auto-downloaded)
Kaggle requires a login, so download it manually:
1. Go to https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Download and unzip to get **creditcard.csv** (~144 MB).
3. Put it in a `data/` folder next to the script:
   `fraud-detection/data/creditcard.csv`

## Setup
```powershell
# from this folder
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
> If activation is blocked: `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

## Run
```powershell
python fraud_detection.py
```
Or run cell-by-cell in VSCode using the `# %%` markers.

**Runtime:** ~3–6 minutes (5-fold CV trains every model 5×; SMOTE roughly doubles the
training rows). Reduce `n_estimators` to speed it up while testing.

## Output
- Per-model CV scores, a comparison table, the recall-lift demonstration,
  threshold-tuning results, and a "RESUME METRIC SUMMARY" block with the numbers to quote.

## Key terms (for interviews)
- **SMOTE** — creates synthetic fraud samples so the model stops ignoring the rare class.
- **PR-AUC** — area under the precision-recall curve; the metric that matters when
  positives are rare (ROC-AUC can look great even when fraud detection is poor).
- **Threshold tuning** — the model outputs a probability; 0.5 is arbitrary. We pick a
  cutoff that balances catching fraud (recall) vs false alarms (precision).
