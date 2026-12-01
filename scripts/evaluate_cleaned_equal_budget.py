
from pathlib import Path
import json

import numpy as np
import pandas as pd

DATA = Path("data/benchmark/cleaned")
OUT = Path("results/cleaned_equal_budget")
OUT.mkdir(parents=True, exist_ok=True)

BUDGET = 5
SEED = 42

corpus = pd.read_csv(DATA / "corpus.csv", dtype={"doc_id": str})
queries = pd.read_csv(DATA / "queries.csv", dtype={"query_id": str})
qrels = pd.read_csv(
    DATA / "qrels_expert.csv",
    dtype={"query_id": str, "doc_id": str}
)

semantic = np.load("data/benchmark/cleaned/semantic_scores.npy")
lexical = np.load("data/benchmark/cleaned/lexical_scores.npy")

assert semantic.shape == lexical.shape
assert semantic.shape == (len(queries), len(corpus))
assert not qrels.duplicated(["query_id", "doc_id"]).any()

doc_index = {d: i for i, d in enumerate(corpus["doc_id"])}
query_index = {q: i for i, q in enumerate(queries["query_id"])}

def ordered_union(first, second):
    result = []
    for item in list(first) + list(second):
        item = int(item)
        if item not in result:
            result.append(item)
    return result

def hit(candidates, relevant):
    return int(any(relevant[i] for i in candidates))

rows = []

for qid, group in qrels.groupby("query_id", sort=False):
    qi = query_index[qid]
    indices = np.array([doc_index[d] for d in group["doc_id"]])

    grades = group["relevance"].to_numpy(dtype=float)
    relevant = grades >= 2

    s = semantic[qi, indices]
    l = lexical[qi, indices]

    sr = np.argsort(-s, kind="stable")
    lr = np.argsort(-l, kind="stable")

    n = min(BUDGET, len(indices))

    # Semantic-only, fixed-budget baseline.
    semantic_candidates = sr[:n].tolist()

    # First 3 semantic results, then new lexical
    # results, filling any spare slots from semantic.
    combined = ordered_union(sr[:3], lr)

    if len(combined) < n:
        combined = ordered_union(combined, sr)

    combined = combined[:n]

    # Standard RRF baseline.
    s_positions = np.empty(len(indices), dtype=int)
    l_positions = np.empty(len(indices), dtype=int)

    s_positions[sr] = np.arange(1, len(indices) + 1)
    l_positions[lr] = np.arange(1, len(indices) + 1)

    rrf_scores = (
        1 / (60 + s_positions)
        + 1 / (60 + l_positions)
    )

    rrf_candidates = np.argsort(
        -rrf_scores, kind="stable"
    )[:n].tolist()

    # Original expanded strategy: semantic top 3
    # union lexical top 3 (variable candidate count).
    expanded = ordered_union(sr[:3], lr[:3])

    # Fair paired comparison: semantic top-N where
    # N equals this query's expanded-set size.
    same_size_semantic = sr[:len(expanded)].tolist()

    rows.append({
        "query_id": qid,
        "judged_candidates": len(indices),
        "relevant_candidates": int(relevant.sum()),
        "budget": n,
        "semantic_hit": hit(semantic_candidates, relevant),
        "combined_hit": hit(combined, relevant),
        "rrf_hit": hit(rrf_candidates, relevant),
        "expanded_size": len(expanded),
        "expanded_hit": hit(expanded, relevant),
        "semantic_same_size_hit": hit(
            same_size_semantic, relevant
        )
    })

df = pd.DataFrame(rows)
df.to_csv(OUT / "query_results.csv", index=False)

rng = np.random.default_rng(SEED)

def paired_difference(a, b, iterations=5000):
    diff = (
        df[a].to_numpy(dtype=float)
        - df[b].to_numpy(dtype=float)
    )

    boots = []
    for _ in range(iterations):
        idx = rng.integers(0, len(diff), len(diff))
        boots.append(diff[idx].mean())

    return {
        "difference": float(diff.mean()),
        "ci95": [
            float(x)
            for x in np.percentile(boots, [2.5, 97.5])
        ]
    }

summary = {
    "queries": len(df),
    "fixed_candidate_budget": BUDGET,
    "semantic_hit_rate": float(df["semantic_hit"].mean()),
    "combined_hit_rate": float(df["combined_hit"].mean()),
    "rrf_hit_rate": float(df["rrf_hit"].mean()),
    "combined_minus_semantic": paired_difference(
        "combined_hit", "semantic_hit"
    ),
    "rrf_minus_semantic": paired_difference(
        "rrf_hit", "semantic_hit"
    ),
    "mean_expanded_size": float(
        df["expanded_size"].mean()
    ),
    "expanded_hit_rate": float(df["expanded_hit"].mean()),
    "semantic_same_size_hit_rate": float(
        df["semantic_same_size_hit"].mean()
    ),
    "expanded_minus_same_size_semantic": paired_difference(
        "expanded_hit", "semantic_same_size_hit"
    ),
    "limitations": [
        "Expert-judged candidate pools only.",
        "Relevant-candidate availability is not agent success.",
        "Some queries have fewer than five judged candidates.",
        "Strategies are exploratory and not evaluated on an external test set."
    ]
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nEQUAL-BUDGET EXPERIMENT COMPLETED")
print(json.dumps(summary, indent=2))
