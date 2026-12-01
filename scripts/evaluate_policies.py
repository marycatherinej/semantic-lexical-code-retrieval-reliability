
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path("results")
OUT = ROOT / "policies"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    ROOT / "incremental" / "predictions.csv"
)

required = [
    "semantic_correct",
    "lexical_correct",
    "hybrid_correct",
    "baseline_oof_error_risk",
    "proposed_oof_error_risk"
]

if df[required].isna().any().any():
    raise ValueError("Missing values in evaluation data.")

# ---------------------------------------------------
# PART A: COMPARE RETRIEVAL SYSTEMS
# ---------------------------------------------------

systems = {
    "UniXcoder": df["semantic_correct"].to_numpy(),
    "TF-IDF": df["lexical_correct"].to_numpy(),
    "Hybrid RRF": df["hybrid_correct"].to_numpy()
}

print("\nRETRIEVAL ACCURACY")
for name, values in systems.items():
    print(
        f"{name}: {values.mean():.4f} "
        f"({values.sum()}/{len(values)})"
    )

# Paired bootstrap: hybrid versus semantic.
rng = np.random.default_rng(42)
differences = []

semantic = systems["UniXcoder"]
hybrid = systems["Hybrid RRF"]

for _ in range(5000):
    idx = rng.integers(
        0, len(df), size=len(df)
    )
    differences.append(
        hybrid[idx].mean() - semantic[idx].mean()
    )

accuracy_difference = float(
    hybrid.mean() - semantic.mean()
)

difference_ci = np.percentile(
    differences, [2.5, 97.5]
)

print("\nHYBRID MINUS SEMANTIC ACCURACY")
print("Difference:", round(accuracy_difference, 4))
print("95% bootstrap interval:", difference_ci)


# ---------------------------------------------------
# PART B: SELECTIVE RETRIEVAL
# ---------------------------------------------------

# The existing risk models predict HYBRID errors.
errors = 1 - hybrid

policies = {
    "Confidence only": df[
        "baseline_oof_error_risk"
    ].to_numpy(),

    "Confidence + agreement": df[
        "proposed_oof_error_risk"
    ].to_numpy(),

    "Agreement only": 1 - df[
        "agreement_at_3"
    ].to_numpy()
}

budgets = [0.10, 0.20, 0.25, 0.30, 0.40, 0.50]
rows = []

for fraction in budgets:
    n_flagged = round(fraction * len(df))

    for name, risk in policies.items():
        order = np.argsort(-risk, kind="stable")

        flagged = order[:n_flagged]
        accepted = order[n_flagged:]

        rows.append({
            "policy": name,
            "verification_fraction": fraction,
            "flagged_queries": int(len(flagged)),
            "flagged_errors": int(errors[flagged].sum()),
            "error_detection_recall": float(
                errors[flagged].sum() / errors.sum()
            ),
            "accepted_queries": int(len(accepted)),
            "coverage": float(
                len(accepted) / len(df)
            ),
            "accepted_error_rate": float(
                errors[accepted].mean()
            )
        })

results = pd.DataFrame(rows)

results.to_csv(
    OUT / "risk_coverage.csv", index=False
)

summary = {
    "queries": int(len(df)),
    "semantic_accuracy": float(semantic.mean()),
    "lexical_accuracy": float(
        systems["TF-IDF"].mean()
    ),
    "hybrid_accuracy": float(hybrid.mean()),
    "hybrid_minus_semantic_accuracy": accuracy_difference,
    "hybrid_minus_semantic_95pct_ci": [
        float(x) for x in difference_ci
    ],
    "note": (
        "Selective analysis uses existing out-of-fold "
        "predictions of hybrid retrieval errors. "
        "Flagging is not actual verification."
    )
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nRISK-COVERAGE COMPARISON")
print(
    results[
        [
            "policy",
            "verification_fraction",
            "flagged_errors",
            "accepted_error_rate"
        ]
    ].to_string(index=False)
)

print("\nSaved:", OUT)
