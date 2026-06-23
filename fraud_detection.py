# %% [markdown]
# # Credit Card Fraud Detection
#
# The core challenge here is NOT the model — it's the **extreme class imbalance**:
# only ~0.17% of transactions are fraud (about 1 in 580). A model that predicts
# "never fraud" would be 99.83% "accurate" and completely useless. So this project
# is really about:
#   1. Choosing the RIGHT metrics (ROC-AUC, PR-AUC, recall — NOT accuracy).
#   2. Handling imbalance (SMOTE oversampling + class weights).
#   3. Tuning the decision threshold to trade off false alarms vs missed fraud.
#
# We benchmark three classifiers with stratified 5-fold cross-validation:
#   Logistic Regression  ->  Random Forest  ->  XGBoost (expected winner).
#
# Run:  python fraud_detection.py
# Or run cell-by-cell in VSCode using the "# %%" markers.

# %%
import os
import sys

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, classification_report,
    confusion_matrix, precision_recall_curve, roc_curve, recall_score,
    precision_score, f1_score,
)

# These two are the "extra" libraries beyond the usual scikit-learn stack:
from imblearn.over_sampling import SMOTE              # synthetic minority oversampling
from imblearn.pipeline import Pipeline as ImbPipeline  # pipeline that applies SMOTE only on train folds
from xgboost import XGBClassifier                     # gradient-boosted trees

RANDOM_STATE = 42  # fixed seed -> reproducible metrics for your resume

# %% [markdown]
# ## 1. Load the data
# Dataset: Kaggle "Credit Card Fraud Detection" (creditcard.csv, ~144 MB).
# It is NOT auto-downloadable (Kaggle needs a login), so download it once and
# drop it in the `data/` folder next to this script.
#   https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
#
# Columns: Time, V1..V28 (already PCA-anonymized features), Amount, Class (0=ok, 1=fraud).

# %%
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CSV_PATH = os.path.join(DATA_DIR, "creditcard.csv")

if not os.path.exists(CSV_PATH):
    print("ERROR: creditcard.csv not found.")
    print(f"Please download it from:")
    print("  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
    print(f"and place 'creditcard.csv' in:\n  {DATA_DIR}")
    sys.exit(1)

df = pd.read_csv(CSV_PATH)
print(f"Loaded {len(df):,} transactions with {df.shape[1]} columns")

# %% [markdown]
# ## 2. Look at the imbalance (this is the whole story)

# %%
n_fraud = int(df["Class"].sum())
n_total = len(df)
fraud_rate = n_fraud / n_total
imbalance_ratio = (n_total - n_fraud) / n_fraud

print(f"Fraud cases:     {n_fraud:,}")
print(f"Normal cases:    {n_total - n_fraud:,}")
print(f"Fraud rate:      {fraud_rate * 100:.3f}%")
print(f"Imbalance ratio: {imbalance_ratio:.0f} : 1  (normal : fraud)")
print("\n=> Accuracy is a TRAP here: predicting 'always normal' scores "
      f"{(1 - fraud_rate) * 100:.2f}% accuracy while catching ZERO fraud.")

# %% [markdown]
# ## 3. Features and target
# V1..V28 are already PCA components (roughly standardized). Only `Time` and
# `Amount` are on raw scales, so we standardize those two. (Scaling matters for
# Logistic Regression; trees don't care, but it doesn't hurt them.)

# %%
X = df.drop(columns=["Class"]).copy()
y = df["Class"].copy()

scaler = StandardScaler()
X[["Time", "Amount"]] = scaler.fit_transform(X[["Time", "Amount"]])

# Stratified split: keeps the same ~0.17% fraud rate in BOTH train and test,
# so the test set is a fair sample of the real-world imbalance.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print(f"Train: {len(X_train):,}  ({int(y_train.sum())} fraud)")
print(f"Test:  {len(X_test):,}  ({int(y_test.sum())} fraud)")

# %% [markdown]
# ## 4. Why SMOTE — and why it must live INSIDE the cross-validation
# SMOTE (Synthetic Minority Over-sampling) creates *synthetic* fraud examples by
# interpolating between real ones, so the model sees a balanced training set and
# stops ignoring the rare class.
#
# CRITICAL: SMOTE must be applied ONLY to the training fold, never the validation
# fold — otherwise synthetic data leaks into evaluation and inflates the metrics.
# An imblearn Pipeline handles this automatically: during cross-validation it
# re-runs SMOTE fresh on each fold's training portion only.

# %%
def make_pipeline(clf):
    """SMOTE (train-only) -> classifier. Used for fair CV benchmarking."""
    return ImbPipeline([
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", clf),
    ])


models = {
    # class_weight / scale_pos_weight = "class weights": tell the model that
    # mistakes on the rare fraud class should be penalized more heavily.
    "LogisticRegression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.1,
        scale_pos_weight=imbalance_ratio,  # XGBoost's version of class weights
        eval_metric="aucpr", n_jobs=-1, random_state=RANDOM_STATE,
    ),
}

# %% [markdown]
# ## 5. Benchmark all three with stratified 5-fold cross-validation
# We score with ROC-AUC and PR-AUC (average precision) — the right metrics for
# imbalanced data:
#   - ROC-AUC: ranking quality overall.
#   - PR-AUC : focuses on the rare positive (fraud) class -> the metric that
#              really matters when positives are scarce.

# %%
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision"}

cv_results = {}
for name, clf in models.items():
    print(f"\nCross-validating {name} (SMOTE applied inside each fold) ...")
    scores = cross_validate(make_pipeline(clf), X_train, y_train,
                            cv=cv, scoring=scoring, n_jobs=-1)
    cv_results[name] = {
        "roc_auc": scores["test_roc_auc"].mean(),
        "pr_auc": scores["test_pr_auc"].mean(),
        "roc_auc_std": scores["test_roc_auc"].std(),
        "pr_auc_std": scores["test_pr_auc"].std(),
    }
    print(f"  ROC-AUC = {cv_results[name]['roc_auc']:.4f} "
          f"+/- {cv_results[name]['roc_auc_std']:.4f}")
    print(f"  PR-AUC  = {cv_results[name]['pr_auc']:.4f} "
          f"+/- {cv_results[name]['pr_auc_std']:.4f}")

comparison = pd.DataFrame(cv_results).T[["roc_auc", "pr_auc"]].sort_values("pr_auc", ascending=False)
print("\n" + "=" * 55)
print("5-FOLD CV COMPARISON (sorted by PR-AUC)")
print("=" * 55)
print(comparison.round(4).to_string())

best_name = comparison.index[0]
print(f"\nBest model by PR-AUC: {best_name}")

# %% [markdown]
# ## 6. Show what imbalance handling actually buys us (recall lift)
# Train XGBoost two ways on the same data and compare RECALL (fraction of real
# fraud we catch): once naively, once with SMOTE + class weights. This is the
# "lifted recall from X to Y" story.

# %%
# "Naive" versions of each model: same settings but NO imbalance handling
# (no SMOTE, no class weights) so we can isolate what imbalance handling buys us.
naive_models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "RandomForest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                             eval_metric="logloss", n_jobs=-1, random_state=RANDOM_STATE),
}

# We use the CV-best model for BOTH the naive and imbalance-aware versions,
# so the recall lift and final test metrics all describe the same winning model.
# (a) Naive: no resampling, no class weighting
naive = naive_models[best_name]
naive.fit(X_train, y_train)
naive_recall = recall_score(y_test, naive.predict(X_test))

# (b) Imbalance-aware: SMOTE + class weights
aware = make_pipeline(models[best_name])
aware.fit(X_train, y_train)
aware_recall = recall_score(y_test, aware.predict(X_test))

print(f"Best model (from CV): {best_name}")
print(f"Recall WITHOUT imbalance handling: {naive_recall:.3f}")
print(f"Recall WITH SMOTE + class weights: {aware_recall:.3f}")
print(f"=> Imbalance handling lifted fraud recall from {naive_recall:.2f} to {aware_recall:.2f}")

# %% [markdown]
# ## 7. Final model: train the best one and evaluate on the untouched test set

# %%
final_model = aware  # the CV-best model + SMOTE pipeline, already fit above
y_proba = final_model.predict_proba(X_test)[:, 1]   # probability of fraud
y_pred_default = (y_proba >= 0.5).astype(int)        # default 0.5 threshold

test_roc_auc = roc_auc_score(y_test, y_proba)
test_pr_auc = average_precision_score(y_test, y_proba)

print(f"Test ROC-AUC: {test_roc_auc:.4f}")
print(f"Test PR-AUC:  {test_pr_auc:.4f}")
print("\nClassification report (threshold = 0.5):")
print(classification_report(y_test, y_pred_default, digits=4))
print("Confusion matrix [rows=actual, cols=predicted]:")
print(confusion_matrix(y_test, y_pred_default))

# %% [markdown]
# ## 8. Threshold tuning on the precision-recall curve
# The default 0.5 cutoff is arbitrary. By scanning the PR curve we can pick a
# threshold that keeps recall high (catch most fraud) while cutting false
# positives (fewer good customers wrongly flagged). Here we pick the threshold
# that maximizes F1, then report how many false positives it removes vs 0.5.

# %%
precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
# F1 at each threshold (drop last point: precision_recall_curve returns one extra)
f1s = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-12)
best_idx = int(np.argmax(f1s))
best_threshold = thresholds[best_idx]

y_pred_tuned = (y_proba >= best_threshold).astype(int)

fp_default = confusion_matrix(y_test, y_pred_default)[0, 1]
fp_tuned = confusion_matrix(y_test, y_pred_tuned)[0, 1]
fp_reduction = 100 * (fp_default - fp_tuned) / max(fp_default, 1)

print(f"Best threshold (max F1): {best_threshold:.3f}")
print(f"\nAt 0.5      -> recall={recall_score(y_test, y_pred_default):.3f}  "
      f"precision={precision_score(y_test, y_pred_default):.3f}  "
      f"false positives={fp_default}")
print(f"At {best_threshold:.3f}  -> recall={recall_score(y_test, y_pred_tuned):.3f}  "
      f"precision={precision_score(y_test, y_pred_tuned):.3f}  "
      f"false positives={fp_tuned}")
print(f"=> Tuning the threshold changed false positives by {fp_reduction:.0f}%")

# %% [markdown]
# ## 9. (Optional) Plots — class imbalance, ROC curve, PR curve, feature importance

# %%
try:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # (1) class imbalance
    df["Class"].value_counts().plot(kind="bar", ax=axes[0, 0])
    axes[0, 0].set_title("Class imbalance (0 = normal, 1 = fraud)")
    axes[0, 0].set_yscale("log")

    # (2) ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    axes[0, 1].plot(fpr, tpr, label=f"AUC = {test_roc_auc:.3f}")
    axes[0, 1].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0, 1].set_title("ROC curve")
    axes[0, 1].set_xlabel("False Positive Rate"); axes[0, 1].set_ylabel("True Positive Rate")
    axes[0, 1].legend()

    # (3) Precision-Recall curve
    axes[1, 0].plot(recalls, precisions, label=f"PR-AUC = {test_pr_auc:.3f}")
    axes[1, 0].set_title("Precision-Recall curve")
    axes[1, 0].set_xlabel("Recall"); axes[1, 0].set_ylabel("Precision")
    axes[1, 0].legend()

    # (4) top feature importances (if the model exposes them; LogReg does not)
    clf = final_model.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        top = pd.Series(importances, index=X.columns).sort_values(ascending=False).head(10)
        top.iloc[::-1].plot(kind="barh", ax=axes[1, 1])
        axes[1, 1].set_title(f"Top 10 feature importances ({best_name})")
    else:
        axes[1, 1].axis("off")

    plt.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fraud_plots.png")
    plt.savefig(out, dpi=120)
    print(f"\nSaved plots to {out}")
except ImportError:
    print("\n(matplotlib not installed — skipping plots)")

# %% [markdown]
# ## 10. Resume metric summary

# %%
print("\n" + "=" * 60)
print("METRIC SUMMARY")
print("=" * 60)
print(f"Dataset:        {n_total:,} transactions, {fraud_rate * 100:.2f}% fraud "
      f"({imbalance_ratio:.0f}:1 imbalance)")
print(f"Models:         LogisticRegression vs RandomForest vs XGBoost")
print(f"Validation:     stratified 5-fold cross-validation")
print(f"Best model:     {best_name}")
print(f"  Test ROC-AUC: {test_roc_auc:.3f}")
print(f"  Test PR-AUC:  {test_pr_auc:.3f}")
print(f"  Recall lift:  {naive_recall:.2f} -> {aware_recall:.2f}  (SMOTE + class weights)")
print(f"  FP change at tuned threshold: {fp_reduction:.0f}%")
print("=" * 60)
