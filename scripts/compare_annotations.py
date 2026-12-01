
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path("data/benchmark/cleaned")
OUT = Path("results/annotation_comparison")
OUT.mkdir(parents=True, exist_ok=True)

corpus = pd.read_csv(ROOT / "corpus.csv", dtype={"doc_id": str})
queries = pd.read_csv(ROOT / "queries.csv", dtype={"query_id": str})

expert = pd.read_csv(
    ROOT / "qrels_expert.csv",
    dtype={"query_id": str, "doc_id": str}
)
expanded = pd.read_csv(
    ROOT / "qrels_expanded_provisional.csv",
    dtype={"query_id": str, "doc_id": str}
)

semantic = np.load(ROOT / "semantic_scores.npy")
lexical = np.load(ROOT / "lexical_scores.npy")

assert semantic.shape == lexical.shape
assert semantic.shape == (len(queries), len(corpus))

doc_index = {d: i for i, d in enumerate(corpus.doc_id)}
query_index = {q: i for i, q in enumerate(queries.query_id)}

# Restrict the comparison to queries that received
# additional AI-assisted judgments.
new_queries = set(
    expanded.loc[
        expanded["source"] == "ai_assisted_provisional",
        "query_id"
    ]
)

def evaluate(qrels, name):
    rows = []

    subset = qrels[qrels.query_id.isin(new_queries)]

    if subset.duplicated(["query_id", "doc_id"]).any():
        raise ValueError("Duplicate query-document judgments")

    for qid, group in subset.groupby("query_id"):
        if len(group) < 2:
            continue

        qi = query_index[qid]
        ids = group.doc_id.tolist()
        positions = np.array([doc_index[d] for d in ids])

        grades = group.relevance.to_numpy(dtype=float)
        relevant = grades >= 2

        s = semantic[qi, positions]
        l = lexical[qi, positions]

        sr = np.argsort(-s, kind="stable")
        lr = np.argsort(-l, kind="stable")

        sp = np.empty(len(sr), dtype=int)
        lp = np.empty(len(lr), dtype=int)

        sp[sr] = np.arange(1, len(sr) + 1)
        lp[lr] = np.arange(1, len(lr) + 1)

        rrf = 1 / (60 + sp) + 1 / (60 + lp)
        hr = np.argsort(-rrf, kind="stable")

        k = min(3, len(sr))

        rows.append({
            "protocol": name,
            "query_id": qid,
            "candidates": len(group),
            "relevant_candidates": int(relevant.sum()),
            "semantic_top1": int(relevant[sr[0]]),
            "lexical_top1": int(relevant[lr[0]]),
            "hybrid_top1": int(relevant[hr[0]]),
            "semantic_hit3": int(relevant[sr[:k]].any()),
            "agreement_at3": len(
                set(sr[:k]) & set(lr[:k])
            ) / k
        })

    return pd.DataFrame(rows)


a = evaluate(expert, "expert_only")
b = evaluate(expanded, "expanded_provisional")

if set(a.query_id) != set(b.query_id):
    raise ValueError("Query sets differ between protocols.")

combined = pd.concat([a, b], ignore_index=True)
combined.to_csv(OUT / "per_query.csv", index=False)

metrics = [
    "candidates",
    "relevant_candidates",
    "semantic_top1",
    "lexical_top1",
    "hybrid_top1",
    "semantic_hit3",
    "agreement_at3"
]

summary = {
    "queries_compared": len(a),
    "expert_only": {
        m: float(a[m].mean()) for m in metrics
    },
    "expanded_provisional": {
        m: float(b[m].mean()) for m in metrics
    },
    "warning": (
        "Candidate pools differ between protocols. "
        "Changes are descriptive, not a controlled "
        "estimate of annotation quality or model improvement. "
        "Expanded labels are AI-assisted and provisional."
    )
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nANNOTATION SENSITIVITY ANALYSIS")
print(json.dumps(summary, indent=2))
