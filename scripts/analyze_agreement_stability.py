
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path("data/benchmark/cleaned")
OUT = Path("results/agreement_stability")
OUT.mkdir(parents=True, exist_ok=True)

corpus = pd.read_csv(ROOT / "corpus.csv")
queries = pd.read_csv(ROOT / "queries.csv")

semantic = np.load(ROOT / "semantic_scores.npy")
lexical = np.load(ROOT / "lexical_scores.npy")

assert semantic.shape == lexical.shape
assert semantic.shape == (len(queries), len(corpus))

POOL_SIZES = [10, 20, 50, 100, 250, 500, len(corpus)]
TOP_K = 3

# Deterministic random candidate-pool expansion.
rng = np.random.default_rng(42)

rows = []

for qi in range(len(queries)):
    s = semantic[qi]
    l = lexical[qi]

    # Make both models' top-3 full-corpus documents
    # available in every candidate pool.
    s_global_top = np.argsort(-s, kind="stable")[:TOP_K]
    l_global_top = np.argsort(-l, kind="stable")[:TOP_K]

    required = list(
        dict.fromkeys(
            s_global_top.tolist() + l_global_top.tolist()
        )
    )

    remaining = np.setdiff1d(
        np.arange(len(corpus)),
        np.array(required),
        assume_unique=True
    )

    random_order = rng.permutation(remaining)

    for requested_size in POOL_SIZES:
        pool = np.array(
            required + random_order[
                :max(0, requested_size - len(required))
            ].tolist(),
            dtype=int
        )

        s_rank = pool[
            np.argsort(-s[pool], kind="stable")
        ][:TOP_K]

        l_rank = pool[
            np.argsort(-l[pool], kind="stable")
        ][:TOP_K]

        agreement = (
            len(set(s_rank) & set(l_rank)) / TOP_K
        )

        rows.append({
            "query_id": queries.iloc[qi]["query_id"],
            "requested_pool_size": requested_size,
            "actual_pool_size": len(pool),
            "agreement_at_3": agreement,
        })

results = pd.DataFrame(rows)

summary = (
    results.groupby("requested_pool_size")
    .agg(
        queries=("query_id", "nunique"),
        mean_agreement=("agreement_at_3", "mean"),
        std_agreement=("agreement_at_3", "std")
    )
    .reset_index()
)

results.to_csv(OUT / "per_query.csv", index=False)
summary.to_csv(OUT / "summary.csv", index=False)

print("\nAGREEMENT STABILITY EXPERIMENT")
print(summary.to_string(index=False))
