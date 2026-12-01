
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

ROOT = Path("results")
OUT = ROOT / "cleaned_controller"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
BUDGETS = [0.20, 0.40]
N_BOOT = 2000

df = pd.read_csv(
    ROOT / "cleaned_agreement" / "query_results.csv"
)

# Predict SEMANTIC retrieval failure, not hybrid failure.
y = 1 - df["semantic_correct"].to_numpy(dtype=int)

semantic_correct = df["semantic_correct"].to_numpy(dtype=int)
hybrid_correct = df["hybrid_correct"].to_numpy(dtype=int)

features_base = [
    "semantic_top_score",
    "semantic_margin"
]

features_agreement = features_base + [
    "agreement_at_3"
]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)


def oof_predict(features):
    X = df[features].to_numpy(dtype=float)

    if not np.isfinite(X).all():
        raise ValueError("Nonfinite model features.")

    predictions = np.zeros(len(df))

    for train_idx, test_idx in cv.split(X, y):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                random_state=SEED
            )
        )

        model.fit(X[train_idx], y[train_idx])

        predictions[test_idx] = (
            model.predict_proba(X[test_idx])[:, 1]
        )

    return predictions


risk_base = oof_predict(features_base)
risk_agreement = oof_predict(features_agreement)


def evaluate_policy(risk, budget):
    n = round(len(df) * budget)

    order = np.argsort(-risk, kind="stable")

    flagged = order[:n]

    # The controller starts with the semantic result.
    final_correct = semantic_correct.copy()

    # Verification substitutes the RRF top result.
    final_correct[flagged] = hybrid_correct[flagged]

    rescued = int(
        (
            (semantic_correct[flagged] == 0)
            & (hybrid_correct[flagged] == 1)
        ).sum()
    )

    harmed = int(
        (
            (semantic_correct[flagged] == 1)
            & (hybrid_correct[flagged] == 0)
        ).sum()
    )

    return final_correct, flagged, rescued, harmed


rows = []
rng = np.random.default_rng(SEED)

for budget in BUDGETS:
    for name, risk in [
        ("confidence_only", risk_base),
        ("confidence_plus_agreement", risk_agreement)
    ]:
        final, flagged, rescued, harmed = (
            evaluate_policy(risk, budget)
        )

        difference = final - semantic_correct

        # Paired query bootstrap, conditional on the
        # existing out-of-fold policy decisions.
        boot = []

        for _ in range(N_BOOT):
            sample = rng.integers(
                0, len(df), len(df)
            )
            boot.append(
                float(difference[sample].mean())
            )

        ci = np.percentile(boot, [2.5, 97.5])

        rows.append({
            "policy": name,
            "verification_budget": budget,
            "verified_queries": len(flagged),
            "rescued_errors": rescued,
            "harmed_correct_results": harmed,
            "baseline_semantic_accuracy":
                float(semantic_correct.mean()),
            "controller_accuracy": float(final.mean()),
            "accuracy_change": float(difference.mean()),
            "change_ci_lower": float(ci[0]),
            "change_ci_upper": float(ci[1])
        })

results = pd.DataFrame(rows)

results.to_csv(
    OUT / "controller_results.csv",
    index=False
)

df["semantic_error"] = y
df["confidence_only_oof_risk"] = risk_base
df["agreement_aware_oof_risk"] = risk_agreement

df.to_csv(
    OUT / "query_decisions.csv",
    index=False
)

summary = {
    "protocol": "expert-judged candidate reranking",
    "initial_retriever": "UniXcoder",
    "verification_action": "replace top result with RRF top result",
    "risk_prediction": "5-fold out-of-fold logistic regression",
    "semantic_accuracy": float(semantic_correct.mean()),
    "always_hybrid_accuracy": float(hybrid_correct.mean()),
    "budgets": BUDGETS,
    "limitations": [
        "This is an offline reranking-policy evaluation.",
        "It does not execute an autonomous coding agent.",
        "Candidate pools contain only expert-judged methods.",
        "Verification may rescue or harm retrieval.",
        "Reported bootstrap intervals condition on "
        "out-of-fold predictions.",
        "Budgets are exploratory, not selected using "
        "an independent validation set."
    ]
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nCONTROLLER EXPERIMENT COMPLETED")
print(results.to_string(index=False))
print("\nSaved to:", OUT)
