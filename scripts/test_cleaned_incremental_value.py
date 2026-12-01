
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

INPUT = Path("results/cleaned_agreement/query_results.csv")
OUT = Path("results/cleaned_incremental")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
BOOTSTRAPS = 2000

df = pd.read_csv(INPUT)

# Outcome: was the hybrid's top result incorrect?
y = df["hybrid_error"].to_numpy(dtype=int)

if len(np.unique(y)) != 2:
    raise ValueError("Both correct and incorrect queries are required.")

# Conventional confidence features.
baseline_features = [
    "semantic_top_score",
    "semantic_margin",
]

# Test incremental value of agreement.
proposed_features = baseline_features + [
    "agreement_at_3",
]

if df[proposed_features].isna().any().any():
    raise ValueError("Missing feature values detected.")

X_base = df[baseline_features].to_numpy(dtype=float)
X_proposed = df[proposed_features].to_numpy(dtype=float)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

def out_of_fold_predictions(X):
    predictions = np.zeros(len(y), dtype=float)

    for train_idx, test_idx in cv.split(X, y):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                random_state=SEED
            )
        )

        model.fit(X[train_idx], y[train_idx])

        predictions[test_idx] = model.predict_proba(
            X[test_idx]
        )[:, 1]

    return predictions


base_risk = out_of_fold_predictions(X_base)
proposed_risk = out_of_fold_predictions(X_proposed)

base_auc = roc_auc_score(y, base_risk)
proposed_auc = roc_auc_score(y, proposed_risk)
observed_difference = proposed_auc - base_auc

# Paired bootstrap of the held-out predictions.
rng = np.random.default_rng(SEED)
differences = []
base_samples = []
proposed_samples = []

for _ in range(BOOTSTRAPS):
    indices = rng.integers(
        0, len(y), size=len(y)
    )

    sampled_y = y[indices]

    if len(np.unique(sampled_y)) < 2:
        continue

    auc_base = roc_auc_score(
        sampled_y, base_risk[indices]
    )

    auc_proposed = roc_auc_score(
        sampled_y, proposed_risk[indices]
    )

    base_samples.append(auc_base)
    proposed_samples.append(auc_proposed)
    differences.append(auc_proposed - auc_base)

def interval(values):
    return [
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5))
    ]


# Compare how many existing errors are flagged
# if 25% of queries are selected for verification.
verification_budget = max(1, round(0.25 * len(y)))

def verification_diagnostics(risk):
    indices = np.argsort(-risk, kind="stable")
    flagged = indices[:verification_budget]
    accepted = indices[verification_budget:]

    return {
        "verification_budget": verification_budget,
        "errors_flagged": int(y[flagged].sum()),
        "fraction_of_all_errors_flagged": float(
            y[flagged].sum() / y.sum()
        ),
        "accepted_queries": int(len(accepted)),
        "error_rate_among_accepted": float(
            y[accepted].mean()
        )
    }


summary = {
    "evaluation": "five-fold out-of-fold predictions",
    "queries": int(len(y)),
    "hybrid_errors": int(y.sum()),
    "baseline_features": baseline_features,
    "proposed_features": proposed_features,
    "baseline_auroc": float(base_auc),
    "baseline_95pct_ci": interval(base_samples),
    "proposed_auroc": float(proposed_auc),
    "proposed_95pct_ci": interval(proposed_samples),
    "auroc_difference": float(observed_difference),
    "difference_95pct_ci": interval(differences),
    "verification_diagnostics": {
        "baseline": verification_diagnostics(base_risk),
        "proposed": verification_diagnostics(proposed_risk)
    },
    "cautions": [
        "Judged-candidate reranking, not full-repository retrieval.",
        "Bootstrap intervals condition on existing out-of-fold predictions.",
        "This is a fixed-policy diagnostic, not actual verification.",
        "No independent external test set.",
        "An improvement is not established solely by positive point estimates."
    ]
}

df["baseline_oof_error_risk"] = base_risk
df["proposed_oof_error_risk"] = proposed_risk

df.to_csv(
    OUT / "predictions.csv", index=False
)

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nINCREMENTAL VALUE EXPERIMENT COMPLETED")
print(json.dumps(summary, indent=2))
