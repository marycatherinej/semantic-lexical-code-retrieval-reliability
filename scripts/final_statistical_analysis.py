
from pathlib import Path
from itertools import combinations
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest

OUT = Path("results/final_statistics")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
N_BOOT = 10000

df = pd.read_csv(
    "results/cleaned_agreement/query_results.csv"
)

models = {
    "UniXcoder": df.semantic_correct.to_numpy(dtype=int),
    "TF-IDF": df.lexical_correct.to_numpy(dtype=int),
    "RRF": df.hybrid_correct.to_numpy(dtype=int)
}

rng = np.random.default_rng(SEED)

rows = []

for a, b in combinations(models, 2):

    x = models[a]
    y = models[b]

    a_only = int(((x == 1) & (y == 0)).sum())
    b_only = int(((x == 0) & (y == 1)).sum())

    discordant = a_only + b_only

    p_value = (
        binomtest(
            a_only,
            discordant,
            p=0.5
        ).pvalue
        if discordant > 0 else 1.0
    )

    difference = x - y

    samples = rng.integers(
        0, len(df),
        size=(N_BOOT, len(df))
    )

    boot = difference[samples].mean(axis=1)

    ci = np.percentile(boot, [2.5, 97.5])

    rows.append({
        "model_a": a,
        "model_b": b,
        "accuracy_a": x.mean(),
        "accuracy_b": y.mean(),
        "accuracy_difference": difference.mean(),
        "a_correct_b_incorrect": a_only,
        "b_correct_a_incorrect": b_only,
        "mcnemar_p": p_value,
        "ci_lower": ci[0],
        "ci_upper": ci[1]
    })

results = pd.DataFrame(rows)

# Holm correction over the three pairwise tests.
p_values = results.mcnemar_p.to_numpy()

order = np.argsort(p_values)
adjusted = np.zeros(len(p_values))

running_max = 0.0

for rank, index in enumerate(order):

    corrected = (
        len(p_values) - rank
    ) * p_values[index]

    running_max = max(running_max, corrected)

    adjusted[index] = min(1.0, running_max)

results["holm_adjusted_p"] = adjusted

results["significant_at_0.05"] = (
    adjusted < 0.05
)

results.to_csv(
    OUT / "paired_comparisons.csv",
    index=False
)

# Descriptive accuracy table.
accuracy = pd.DataFrame([
    {
        "model": name,
        "correct_queries": int(values.sum()),
        "total_queries": len(values),
        "accuracy": values.mean()
    }
    for name, values in models.items()
])

accuracy.to_csv(
    OUT / "retrieval_accuracy.csv",
    index=False
)

summary = {
    "queries": len(df),
    "bootstrap_repetitions": N_BOOT,
    "random_seed": SEED,
    "significance_threshold": 0.05,
    "statistical_test": "Exact McNemar test",
    "multiple_testing_correction": "Holm",
    "evaluation_scope":
        "Cleaned expert-judged candidate pools",
    "limitations": [
        "Confidence intervals are marginal, not simultaneous.",
        "Statistical inference assumes independent queries.",
        "Comparisons are exploratory.",
        "Incomplete relevance judgments.",
        "No independent external test dataset."
    ]
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nFINAL STATISTICAL ANALYSIS")
print("=" * 65)

print("\nRETRIEVAL ACCURACY")
print(accuracy.to_string(index=False))

print("\nPAIRED STATISTICAL COMPARISONS")
print(results.round(6).to_string(index=False))

print("\nSaved to:", OUT)
