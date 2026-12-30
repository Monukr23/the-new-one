import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)

print("=" * 55)
print("STAGE 5: CLASSIFICATION & AUGMENTATION COMPARISON")
print("=" * 55)

os.makedirs("outputs", exist_ok=True)

# 1. Load datasets
train_real = pd.read_csv("data/processed/train_real.csv")
test_real = pd.read_csv("data/processed/test_real.csv")
syn_ctgan = pd.read_csv("data/processed/synthetic_ctgan.csv")
syn_tvae = pd.read_csv("data/processed/synthetic_tvae.csv")

TARGET_COL = "label" if "label" in train_real.columns else "severity"

for frame in (train_real, test_real, syn_ctgan, syn_tvae):
    frame[TARGET_COL] = frame[TARGET_COL].astype(int)

feature_cols = [c for c in train_real.columns if c != TARGET_COL]
X_test = test_real[feature_cols]
y_test = test_real[TARGET_COL]
all_classes = sorted(y_test.unique().tolist())
is_binary = len(all_classes) == 2

print(f"\n1. Untouched test_real.csv: {test_real.shape} (target='{TARGET_COL}')")
print(f"   Classes in test set: {all_classes} ({'binary' if is_binary else 'multiclass'})")

# 2. Build the 5 experimental training setups
experiments = {
    "Real only": train_real,
    "Real + CTGAN": pd.concat([train_real, syn_ctgan], ignore_index=True),
    "Real + TVAE": pd.concat([train_real, syn_tvae], ignore_index=True),
    "CTGAN only (TSTR)": syn_ctgan,
    "TVAE only (TSTR)": syn_tvae,
}


def make_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            n_jobs=-1,
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6 if len(train_real) >= 1000 else 4,
            learning_rate=0.05,
            eval_metric="logloss" if is_binary else "mlogloss",
            n_jobs=-1,
            random_state=42,
        ),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=500,
                early_stopping=len(train_real) >= 1000,
                random_state=42,
            )),
        ]),
    }


# 3. Train & evaluate every (setup, model) on the SAME untouched test set
rows = []
for exp_name, train_part in experiments.items():
    X_train = train_part[feature_cols]
    y_train = train_part[TARGET_COL]

    # Encode labels safely in case a synthetic dataset misses a class
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)

    for model_name, clf in make_models().items():
        clf.fit(X_train, y_train_enc)

        y_pred_enc = clf.predict(X_test)
        y_pred = le.inverse_transform(y_pred_enc)

        # Compute ROC-AUC safely for both binary and multiclass setups
        roc_auc = np.nan
        if set(all_classes).issubset(set(le.classes_)):
            try:
                y_prob_enc = clf.predict_proba(X_test)
                col_idx = [list(le.classes_).index(c) for c in all_classes]
                if is_binary:
                    roc_auc = roc_auc_score(y_test, y_prob_enc[:, col_idx[1]])
                else:
                    roc_auc = roc_auc_score(
                        y_test,
                        y_prob_enc[:, col_idx],
                        labels=all_classes,
                        multi_class="ovr",
                        average="macro",
                    )
            except ValueError:
                roc_auc = np.nan

        rows.append({
            "Setup": exp_name,
            "Train_Rows": len(train_part),
            "Model": model_name,
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Macro_Precision": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "Macro_Recall": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "Macro_F1": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "ROC_AUC": round(float(roc_auc), 4) if not np.isnan(roc_auc) else np.nan,
        })

results_df = pd.DataFrame(rows)

print("\n2. Final Comparison (evaluated on untouched test_real.csv):")
print(results_df.to_string(index=False))

results_df.to_csv("outputs/model_comparison.csv", index=False)
print("\n3. Saved table: outputs/model_comparison.csv")

# 4. Plot Macro F1 comparison chart
pivot = results_df.pivot(index="Setup", columns="Model", values="Macro_F1")
pivot = pivot.reindex(list(experiments.keys()))

ax = pivot.plot(kind="bar", figsize=(11, 5.5), width=0.75)
ax.set_title("Malware Classification: Macro F1 Across Training Setups")
ax.set_ylabel("Macro F1-Score (on untouched real test set)")
ax.set_xlabel("")
ax.set_ylim(0, 1.05)
ax.grid(axis="y", linestyle="--", alpha=0.5)
plt.xticks(rotation=20, ha="right")
plt.legend(title="Classifier", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig("outputs/model_comparison_f1.png", dpi=150, bbox_inches="tight")
plt.close()

print("4. Saved chart: outputs/model_comparison_f1.png")
print("\nSTAGE 5 COMPLETED!")
