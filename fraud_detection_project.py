"""Fraud Detection System for a Digital Payments Platform.

Converted from the supplied Jupyter notebook for direct execution in VS Code.
Run from the project root: python fraud_detection_project.py
Required dataset: data/transactions_project.csv (or CSV beside this script).
"""

# Fraud Detection System for a Digital Payments Platform
# The data is simulated. The target is `fraud` (1 = fraudulent, 0 = genuine). Run all cells from top to bottom.

# 0. Setup
# On Colab, upload the CSV to the session files (or a `data/` folder). To use Google Drive, mount it first and set `DATA_PATH` to the file's full path.

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, IsolationForest
from sklearn.model_selection import (train_test_split, StratifiedKFold, cross_val_score,
                                     cross_val_predict, GridSearchCV)
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             average_precision_score, roc_auc_score, confusion_matrix)
from sklearn.utils import resample

sns.set_theme(style="whitegrid")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "transactions_project.csv")
if not os.path.exists(DATA_PATH):
    DATA_PATH = os.path.join(BASE_DIR, "transactions_project.csv")
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        "transactions_project.csv not found. Put it in the project's data/ folder "
        "or beside fraud_detection_project.py."
    )
SEED = 42
COST_FN, COST_FP = 200, 5
CAT_COLS = ["merchant_category", "payment_method", "device_type"]

def metrics(y_true, proba, threshold=0.5):
    """Test metrics from fraud probabilities."""
    pred = (proba >= threshold).astype(int)
    return {"Accuracy": round(float(accuracy_score(y_true, pred)), 4),
            "Precision": round(float(precision_score(y_true, pred, zero_division=0)), 3),
            "Recall": round(float(recall_score(y_true, pred)), 3),
            "PR_AUC": round(float(average_precision_score(y_true, proba)), 3),
            "ROC_AUC": round(float(roc_auc_score(y_true, proba)), 3)}

def make_preprocessor():
    """A fresh, unfitted preprocessor on every call."""
    return ColumnTransformer([("num", StandardScaler(), NUM_COLS),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS)])

def make_pipeline(model):
    return Pipeline([("pre", make_preprocessor()), ("model", model)])

def oversample(X_part, y_part):
    """Resample fraud rows (with replacement) up to the number of genuine rows, then shuffle."""
    data = X_part.assign(fraud=y_part)
    genuine, fraud = data[data["fraud"] == 0], data[data["fraud"] == 1]
    fraud_up = resample(fraud, replace=True, n_samples=len(genuine), random_state=SEED)
    out = pd.concat([genuine, fraud_up]).sample(frac=1, random_state=SEED)
    return out.drop(columns="fraud"), out["fraud"]

# Task 1 · Explore and clean the transactions

df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
df.info()
print(df.describe())
print("Missing values per column:")
print(df.isna().sum())

# Cleaning order: 1 duplicates -> 2 category labels -> 3 impossible rows
rows_start = len(df)
duplicates_removed = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)

labels_before = int(df["merchant_category"].nunique())
for col in CAT_COLS:
    df[col] = df[col].str.strip().str.title()
labels_after = int(df["merchant_category"].nunique())

impossible = (df["amount_usd"] <= 0) | (df["account_age_days"] < 0)   # NaN age is not "impossible"
impossible_removed = int(impossible.sum())
df = df[~impossible].reset_index(drop=True)
rows_kept = len(df)

print("Duplicates removed:", duplicates_removed)
print("Merchant labels before / after:", labels_before, "/", labels_after)
print("Impossible rows removed:", impossible_removed)
print("Rows:", rows_start, "->", rows_kept)

# 4 count missing -> 5 fill with medians -> add the engineered feature
FILL_COLS = ["account_age_days", "distance_from_home_km", "ip_risk_score"]
missing = df[FILL_COLS].isna().sum()
medians = df[FILL_COLS].median()
print("Missing:\n", missing, sep="")
print("Medians:\n", medians, sep="")
df[FILL_COLS] = df[FILL_COLS].fillna(medians)
print("Missing values left in the table:", int(df.isna().sum().sum()))
assert df.isna().sum().sum() == 0
df["amount_ratio"] = df["amount_usd"] / df["avg_amount_30d"]

fraud_count = int(df["fraud"].sum())
fraud_rate = float(df["fraud"].mean())
always_genuine_accuracy = float((df["fraud"] == 0).mean())
mismatch_rate = df.groupby("country_mismatch")["fraud"].mean()
category_rate = df.groupby("merchant_category")["fraud"].mean().sort_values(ascending=False)
print(f"Fraud count: {fraud_count}, fraud rate: {fraud_rate:.4f}")
print(f"Accuracy of 'every transaction is genuine': {always_genuine_accuracy:.4f}")
print(f"Fraud rate, country_mismatch=1: {mismatch_rate[1]:.3f}; =0: {mismatch_rate[0]:.3f}")
print("Fraud rate by merchant category:")
print(category_rate.round(3))

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
counts = df["fraud"].value_counts().sort_index()
bars = axes[0].bar(["Genuine (0)", "Fraud (1)"], counts.values, color=["#4c72b0", "#c44e52"])
axes[0].bar_label(bars)
axes[0].set(title="Transaction count by class", xlabel="Class", ylabel="Transactions")

axes[1].barh(category_rate.index[::-1], category_rate.values[::-1], color="#dd8452")
axes[1].set(title="Fraud rate by merchant category", xlabel="Fraud rate", ylabel="Merchant category")

bins = np.logspace(np.log10(df["amount_ratio"].min()), np.log10(df["amount_ratio"].max()), 50)
for label, name, color in [(0, "Genuine", "#4c72b0"), (1, "Fraud", "#c44e52")]:
    axes[2].hist(df.loc[df["fraud"] == label, "amount_ratio"], bins=bins, density=False,
                 weights=np.full((df["fraud"] == label).sum(), 1 / (df["fraud"] == label).sum()),
                 alpha=0.6, label=name, color=color)
axes[2].set_xscale("log")
axes[2].set(title="Amount relative to the account's usual amount",
            xlabel="amount_ratio (log scale)", ylabel="Share of each class")
axes[2].legend()
plt.tight_layout()
plt.show()

results_1 = {
    "rows_start": rows_start, "duplicates_removed": duplicates_removed,
    "category_labels_before": labels_before, "category_labels_after": labels_after,
    "impossible_removed": impossible_removed, "rows_kept": rows_kept,
    "missing_age": int(missing["account_age_days"]),
    "missing_distance": int(missing["distance_from_home_km"]),
    "missing_ip_risk": int(missing["ip_risk_score"]),
    "median_age": float(medians["account_age_days"]),
    "median_distance": float(medians["distance_from_home_km"]),
    "median_ip_risk": float(medians["ip_risk_score"]),
    "fraud_count": fraud_count, "fraud_rate": round(fraud_rate, 4),
    "always_genuine_accuracy": round(always_genuine_accuracy, 4),
    "fraud_rate_mismatch_1": round(float(mismatch_rate[1]), 3),
    "fraud_rate_mismatch_0": round(float(mismatch_rate[0]), 3),
    "top_fraud_category": (category_rate.index[0], round(float(category_rate.iloc[0]), 3)),
}
print(results_1)

NUM_COLS = [c for c in df.columns if c not in ["txn_id", "fraud"] + CAT_COLS]
X = df[NUM_COLS + CAT_COLS]
y = df["fraud"]
print("Numeric columns:", len(NUM_COLS), NUM_COLS)
print("Columns in X:", X.shape[1])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED, stratify=y)
transformed_columns = make_preprocessor().fit(X_train).transform(X_train).shape[1]
print("Columns after preprocessing:", transformed_columns)
print(f"Train: {len(X_train)} rows, {int(y_train.sum())} frauds")
print(f"Test:  {len(X_test)} rows, {int(y_test.sum())} frauds")

def fit_and_score(model, X_fit, y_fit, name):
    pipe = make_pipeline(model).fit(X_fit, y_fit)
    scores = metrics(y_test, pipe.predict_proba(X_test)[:, 1])
    print(name, scores)
    return pipe, scores

_, lr_plain = fit_and_score(LogisticRegression(max_iter=1000, random_state=SEED),
                            X_train, y_train, "LR plain      ")
_, lr_balanced = fit_and_score(LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced"),
                               X_train, y_train, "LR balanced   ")
X_over, y_over = oversample(X_train, y_train)            # training set only
print("Oversampled training rows:", len(X_over))
_, lr_oversampled = fit_and_score(LogisticRegression(max_iter=1000, random_state=SEED),
                                  X_over, y_over, "LR oversampled")

# **Leakage demonstration (deliberately wrong).** The whole table is oversampled *before* splitting, so copies of one fraud row can land in both train and test. Separate variables are used and nothing here feeds later tasks.

X_leak, y_leak = oversample(X.copy(), y.copy())
Xl_train, Xl_test, yl_train, yl_test = train_test_split(X_leak, y_leak, test_size=0.25,
                                                        random_state=SEED, stratify=y_leak)
leak_model = make_pipeline(RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5,
                                                  random_state=SEED, n_jobs=2)).fit(Xl_train, yl_train)
leak_rf = metrics(yl_test, leak_model.predict_proba(Xl_test)[:, 1])
print("Leaky Random Forest:", leak_rf)
shared = Xl_test.index[yl_test == 1].isin(Xl_train.index[yl_train == 1]).mean()
print(f"Share of fraud test rows that also appear in training: {shared:.1%}")

results_2 = {
    "input_columns": int(X.shape[1]), "transformed_columns": int(transformed_columns),
    "train_n": len(X_train), "test_n": len(X_test),
    "train_fraud": int(y_train.sum()), "test_fraud": int(y_test.sum()),
    "oversampled_rows": len(X_over),
    "lr_plain": lr_plain, "lr_balanced": lr_balanced, "lr_oversampled": lr_oversampled,
    "leak_rf": leak_rf,
}
print(results_2)

def make_rf():
    return RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5,
                                  class_weight="balanced_subsample", random_state=SEED, n_jobs=2)

_, rf = fit_and_score(make_rf(), X_train, y_train, "Random Forest    ")
_, gb = fit_and_score(GradientBoostingClassifier(random_state=SEED), X_train, y_train, "Gradient Boosting")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
candidates = {
    "LR balanced": LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced"),
    "Random Forest": make_rf(),
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
}
cv_mean, cv_std = {}, {}
for name, model in candidates.items():
    s = cross_val_score(make_pipeline(model), X_train, y_train, cv=cv, scoring="average_precision")
    cv_mean[name], cv_std[name] = round(float(s.mean()), 3), round(float(s.std()), 3)
    print(f"{name:18s} CV PR-AUC: mean {cv_mean[name]:.3f}, std {cv_std[name]:.3f}")
best_by_cv = max(cv_mean, key=cv_mean.get)
print("Best by cross-validation:", best_by_cv)

results_3 = {"rf": rf, "gb": gb, "cv_mean": cv_mean, "cv_std": cv_std, "best_by_cv": best_by_cv}
print(results_3)

grid = GridSearchCV(make_pipeline(make_rf()),
                    {"model__max_depth": [6, 10, 14], "model__min_samples_leaf": [10, 20, 40]},
                    scoring="average_precision", cv=cv, n_jobs=2)
grid.fit(X_train, y_train)
best_params = {k.replace("model__", ""): v for k, v in grid.best_params_.items()}
best_cv_pr_auc = round(float(grid.best_score_), 3)
best_model = grid.best_estimator_                       # refitted on the whole training set
print("Best parameters:", best_params)
print("Best CV PR-AUC:", best_cv_pr_auc)

test_proba = best_model.predict_proba(X_test)[:, 1]
tuned_test = metrics(y_test, test_proba)
print("Tuned Random Forest (test):", tuned_test)

def total_cost(y_true, proba, t):
    pred = proba >= t
    missed = int(((y_true == 1) & ~pred).sum())
    false_alarms = int(((y_true == 0) & pred).sum())
    return COST_FN * missed + COST_FP * false_alarms

# Out-of-fold probabilities: every training row is scored by a model that did not see it
oof = cross_val_predict(best_model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
thresholds = np.round(np.arange(0.02, 0.96, 0.02), 2)
costs = [total_cost(y_train, oof, t) for t in thresholds]
threshold = float(thresholds[int(np.argmin(costs))])     # argmin takes the first on a tie
cost_at_t, cost_at_05 = min(costs), total_cost(y_train, oof, 0.5)
print(f"Best threshold: {threshold}")
print(f"Training (out-of-fold) cost: ${cost_at_t:,} at {threshold}, ${cost_at_05:,} at 0.5")

plt.figure(figsize=(9, 5))
plt.plot(thresholds, costs, marker="o", ms=3)
plt.axvline(threshold, color="green", ls="--", label=f"Minimum cost: {threshold}")
plt.axvline(0.5, color="red", ls=":", label="Default: 0.5")
plt.title("Total cost against decision threshold (training, out-of-fold)")
plt.xlabel("Threshold")
plt.ylabel("Total cost (USD)")
plt.legend()
plt.show()

def evaluate_at(t):
    pred = (test_proba >= t).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_test, pred).ravel())
    p, r = tp / (tp + fp), tp / (tp + fn)
    cost = total_cost(y_test, test_proba, t)
    print(f"Threshold {t}: TN={tn} FP={fp} FN={fn} TP={tp} | precision {p:.3f}, recall {r:.3f}, cost ${cost:,}")
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp, "cost": cost}, round(p, 3), round(r, 3)

test_at_0_5, precision_05, recall_05 = evaluate_at(0.5)
test_at_threshold, precision_t, recall_t = evaluate_at(threshold)

results_4 = {
    "best_params": best_params, "best_cv_pr_auc": best_cv_pr_auc, "tuned_test": tuned_test,
    "threshold": threshold,
    "train_cost_at_threshold": cost_at_t, "train_cost_at_0_5": cost_at_05,
    "test_at_0_5": test_at_0_5,
    "test_at_threshold": {**test_at_threshold, "precision": precision_t, "recall": recall_t},
}
print(results_4)

pre = make_preprocessor()
Z_train = pre.fit_transform(X_train)
Z_test = pre.transform(X_test)
iso_model = IsolationForest(n_estimators=200, contamination=float(y_train.mean()), random_state=SEED)
iso_model.fit(Z_train)                                  # no labels used in fitting
iso_score = -iso_model.score_samples(Z_test)
iso = {"PR_AUC": round(float(average_precision_score(y_test, iso_score)), 3),
       "ROC_AUC": round(float(roc_auc_score(y_test, iso_score)), 3)}
print("Isolation Forest:", iso)

names = [n.split("__", 1)[1] for n in best_model.named_steps["pre"].get_feature_names_out()]
importance = pd.Series(best_model.named_steps["model"].feature_importances_, index=names)
top3 = importance.sort_values(ascending=False).head(3)
print(top3.round(3))

plt.figure(figsize=(8, 5))
importance.sort_values().tail(10).plot.barh(color="#55a868")
plt.title("Top 10 feature importances, tuned Random Forest")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

def action_for(prob):
    if prob >= 0.60:
        return "BLOCK"
    return "REVIEW" if prob >= threshold else "APPROVE"

def score_transaction(txn):
    """Return (risk from 0 to 100, action) for one transaction dictionary."""
    row = dict(txn)                                     # do not modify the caller's dictionary
    row["amount_ratio"] = row["amount_usd"] / row["avg_amount_30d"]
    table = pd.DataFrame([row])[list(X_train.columns)]  # same columns, same order
    prob = float(best_model.predict_proba(table)[0, 1])
    return round(prob * 100, 1), action_for(prob)

fields = ["hour", "day_of_week", "amount_usd", "merchant_category", "payment_method", "device_type",
          "is_new_device", "account_age_days", "txns_last_24h", "avg_amount_30d", "failed_logins_24h",
          "distance_from_home_km", "is_international", "country_mismatch", "ip_risk_score",
          "is_first_time_merchant"]
inputs = {
    "Txn A": [12, 2, 38.0, "Restaurants", "Card", "Mobile", 0, 1100, 1, 44.0, 0, 5.0, 0, 0, 12, 0],
    "Txn B": [15, 5, 850.0, "Electronics", "Card", "Desktop", 1, 300, 2, 110.0, 1, 3800.0, 1, 1, 55, 1],
    "Txn C": [2, 6, 520.0, "Digital Goods", "Wallet Balance", "Mobile", 1, 9, 8, 30.0, 3, 12.0, 0, 0, 48, 1],
}
scored = {}
for name, values in inputs.items():
    scored[name] = score_transaction(dict(zip(fields, values)))
    print(name, "-> risk %.1f, %s" % scored[name])

ORDER = ["APPROVE", "REVIEW", "BLOCK"]
actions = pd.Series([action_for(p) for p in test_proba], index=y_test.index)
n_by_action = {a: int((actions == a).sum()) for a in ORDER}
fraud_by_action = {a: int(y_test[actions == a].sum()) for a in ORDER}
summary = pd.DataFrame({"transactions": n_by_action, "frauds": fraud_by_action})
summary["fraud_share"] = (summary["frauds"] / summary["transactions"]).round(3)
print(summary)

results_5 = {
    "iso": iso,
    "top3_features": {k: round(float(v), 3) for k, v in top3.items()},
    "Txn A": scored["Txn A"], "Txn B": scored["Txn B"], "Txn C": scored["Txn C"],
    "actions": {"transactions": n_by_action, "frauds": fraud_by_action},
}
print(results_5)

