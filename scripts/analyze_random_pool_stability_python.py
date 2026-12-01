
from pathlib import Path
import json

import numpy as np
import pandas as pd

DATA = Path("data/benchmark/cleaned")
OUT = Path("results/random_pool_stability")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
REPEATS = 30
TOP_K = 3
POOL_SIZES = [10, 20, 50, 100, 250, 500, 943]

corpus = pd.read_csv(DATA / "corpus.csv")
queries = pd.read_csv(DATA / "queries.csv")

semantic = np.load(DATA / "semantic_scores.npy")
lexical = np.load(DATA / "lexical_scores.npy")

assert semantic.shape == lexical.shape
assert semantic.shape == (len(queries), len(corpus))

N_DOCS = len(corpus)
assert POOL_SIZES[-1] == N_DOCS
assert all(TOP_K <= n <= N_DOCS for n in POOL_SIZES)

rng = np.random.default_rng(SEED)

def top_k_in_pool(scores, pool, k):
    # Stable document-index tie breaking.
    # Important because many TF-IDF scores may be zero.
    order = np.lexsort((pool, -scores[pool]))
    return set(pool[order[:k]].tolist())

rows = []

for repeat in range(REPEATS):
    for qi in range(len(queries)):

        # Independent of both retrieval rankings.
        # Nested pools share one random permutation.
        permutation = rng.permutation(N_DOCS)

        for pool_size in POOL_SIZES:
            pool = permutation[:pool_size]

            semantic_top = top_k_in_pool(
                semantic[qi], pool, TOP_K
            )
            lexical_top = top_k_in_pool(
                lexical[qi], pool, TOP_K
            )

            agreement = (
                len(semantic_top & lexical_top) / TOP_K
            )

            rows.append({
                "repeat": repeat,
                "query_id": str(queries.iloc[qi]["query_id"]),
                "pool_size": pool_size,
                "agreement_at_3": agreement
            })

results = pd.DataFrame(rows)

results.to_csv(
    OUT / "all_runs.csv",
    index=False
)

# Average repetitions for each query at each pool size.
per_query = (
    results.groupby(["query_id", "pool_size"])
    ["agreement_at_3"]
    .mean()
    .reset_index()
)

per_query.to_csv(
    OUT / "per_query_means.csv",
    index=False
)

summary = (
    per_query.groupby("pool_size")
    .agg(
        mean_agreement=("agreement_at_3", "mean"),
        std_across_queries=("agreement_at_3", "std"),
        queries=("query_id", "nunique")
    )
    .reset_index()
)

summary.to_csv(
    OUT / "summary.csv",
    index=False
)

# Paired query-level bootstrap:
# difference between the smallest and full pool.
wide = per_query.pivot(
    index="query_id",
    columns="pool_size",
    values="agreement_at_3"
)

difference = (
    wide[10] - wide[N_DOCS]
).to_numpy()

bootstrap_rng = np.random.default_rng(SEED + 1)
boots = []

for _ in range(5000):
    indices = bootstrap_rng.integers(
        0, len(difference), len(difference)
    )
    boots.append(float(difference[indices].mean()))

report = {
    "queries": len(queries),
    "documents": N_DOCS,
    "repetitions": REPEATS,
    "top_k": TOP_K,
    "pool_sizes": POOL_SIZES,
    "mean_agreement_by_pool": {
        str(int(row.pool_size)): float(row.mean_agreement)
        for row in summary.itertuples()
    },
    "smallest_minus_full_agreement": float(
        difference.mean()
    ),
    "difference_95pct_bootstrap_ci": [
        float(x)
        for x in np.percentile(boots, [2.5, 97.5])
    ],
    "limitations": [
        "Random candidate pools are not realistic repository tasks.",
        "No relevance judgments are used in this experiment.",
        "This measures agreement sensitivity, not retrieval reliability.",
        "Repeated pools are not independent observations.",
        "Bootstrap intervals use query-level averages."
    ]
}

(OUT / "report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nRANDOM-POOL STABILITY EXPERIMENT COMPLETED")
print(summary.to_string(index=False))
print("\nSmallest-minus-full difference:",
      report["smallest_minus_full_agreement"])
print("95% CI:",
      report["difference_95pct_bootstrap_ci"])
print("\nSaved to:", OUT)
