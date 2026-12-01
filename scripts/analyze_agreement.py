
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path("data/benchmark")
OUT = Path("results/agreement")
OUT.mkdir(parents=True, exist_ok=True)

# Grades 2 and 3 count as relevant.
RELEVANCE_THRESHOLD = 2
AGREEMENT_K = 3
RRF_CONSTANT = 60

corpus = pd.read_csv(ROOT / "corpus.csv", dtype={"doc_id": str})
queries = pd.read_csv(ROOT / "queries.csv", dtype={"query_id": str})
qrels = pd.read_csv(
    ROOT / "qrels_expert.csv",
    dtype={"query_id": str, "doc_id": str}
)

semantic = np.load(
    "results/unixcoder/semantic_scores.npy"
)
lexical = np.load(
    "results/tfidf/lexical_scores.npy"
)

assert semantic.shape == lexical.shape
assert semantic.shape == (len(queries), len(corpus))

if qrels.duplicated(["query_id", "doc_id"]).any():
    raise ValueError("Duplicate expert query-document judgments found.")

doc_lookup = {
    doc_id: i
    for i, doc_id in enumerate(corpus["doc_id"])
}

query_lookup = {
    query_id: i
    for i, query_id in enumerate(queries["query_id"])
}

if not qrels["doc_id"].isin(doc_lookup).all():
    raise ValueError("Unknown document ID in expert judgments.")

if not qrels["query_id"].isin(query_lookup).all():
    raise ValueError("Unknown query ID in expert judgments.")


def rank_indices(scores):
    # Stable sorting gives reproducible tie handling.
    return np.argsort(-scores, kind="stable")


def top_margin(scores):
    ordered = np.sort(scores)[::-1]
    if len(ordered) < 2:
        return np.nan
    return float(ordered[0] - ordered[1])


def auroc_or_none(errors, risk_scores):
    errors = np.asarray(errors, dtype=int)
    scores = np.asarray(risk_scores, dtype=float)

    valid = np.isfinite(scores)

    if valid.sum() < 2:
        return None

    if len(np.unique(errors[valid])) < 2:
        return None

    return float(roc_auc_score(errors[valid], scores[valid]))


rows = []

for query_id, group in qrels.groupby(
    "query_id", sort=False
):

    qi = query_lookup[query_id]

    # Restrict evaluation to expert-judged candidates.
    doc_ids = group["doc_id"].tolist()
    indices = np.array(
        [doc_lookup[doc_id] for doc_id in doc_ids]
    )

    grades = group["relevance"].to_numpy(dtype=float)

    if len(indices) < 2:
        continue

    s = semantic[qi, indices]
    l = lexical[qi, indices]

    s_rank = rank_indices(s)
    l_rank = rank_indices(l)

    k = min(AGREEMENT_K, len(indices))

    s_top = set(s_rank[:k].tolist())
    l_top = set(l_rank[:k].tolist())

    agreement = len(s_top & l_top) / k

    # Reciprocal Rank Fusion baseline.
    s_positions = np.empty(len(indices), dtype=int)
    l_positions = np.empty(len(indices), dtype=int)

    s_positions[s_rank] = np.arange(1, len(indices) + 1)
    l_positions[l_rank] = np.arange(1, len(indices) + 1)

    rrf_scores = (
        1 / (RRF_CONSTANT + s_positions)
        + 1 / (RRF_CONSTANT + l_positions)
    )

    rrf_rank = rank_indices(rrf_scores)

    semantic_top = int(s_rank[0])
    lexical_top = int(l_rank[0])
    hybrid_top = int(rrf_rank[0])

    relevant = grades >= RELEVANCE_THRESHOLD

    rows.append({
        "query_id": query_id,
        "query": queries.iloc[qi]["query"],
        "judged_candidates": len(indices),
        "relevant_candidates": int(relevant.sum()),
        "agreement_at_3": agreement,
        "same_top1": int(semantic_top == lexical_top),
        "semantic_top_doc": doc_ids[semantic_top],
        "lexical_top_doc": doc_ids[lexical_top],
        "hybrid_top_doc": doc_ids[hybrid_top],
        "semantic_correct": int(relevant[semantic_top]),
        "lexical_correct": int(relevant[lexical_top]),
        "hybrid_correct": int(relevant[hybrid_top]),
        "semantic_margin": top_margin(s),
        "lexical_margin": top_margin(l),
        "semantic_top_score": float(s[semantic_top]),
        "lexical_top_score": float(l[lexical_top]),
    })

results = pd.DataFrame(rows)

if results.empty:
    raise ValueError("No evaluable expert-judged queries.")

results["hybrid_error"] = 1 - results["hybrid_correct"]

# Error detection: higher score must mean higher error risk.
results["agreement_risk"] = 1 - results["agreement_at_3"]
results["semantic_margin_risk"] = -results["semantic_margin"]
results["lexical_margin_risk"] = -results["lexical_margin"]
results["semantic_score_risk"] = -results["semantic_top_score"]

summary = {
    "evaluation_protocol": "expert-judged candidates only",
    "relevance_threshold": RELEVANCE_THRESHOLD,
    "queries_evaluated": int(len(results)),
    "mean_judged_candidates": float(
        results["judged_candidates"].mean()
    ),
    "mean_agreement_at_3": float(
        results["agreement_at_3"].mean()
    ),
    "same_top1_fraction": float(
        results["same_top1"].mean()
    ),
    "semantic_top1_accuracy": float(
        results["semantic_correct"].mean()
    ),
    "lexical_top1_accuracy": float(
        results["lexical_correct"].mean()
    ),
    "hybrid_top1_accuracy": float(
        results["hybrid_correct"].mean()
    ),
    "hybrid_error_detection_auroc": {
        "agreement": auroc_or_none(
            results["hybrid_error"],
            results["agreement_risk"]
        ),
        "semantic_margin": auroc_or_none(
            results["hybrid_error"],
            results["semantic_margin_risk"]
        ),
        "lexical_margin": auroc_or_none(
            results["hybrid_error"],
            results["lexical_margin_risk"]
        ),
        "semantic_top_score": auroc_or_none(
            results["hybrid_error"],
            results["semantic_score_risk"]
        )
    },
    "limitations": [
        "Expert-judged candidates only; not full-corpus retrieval.",
        "Unjudged documents are excluded, not labelled irrelevant.",
        "No held-out threshold tuning or significance testing yet.",
        "Agreement association does not establish causation."
    ]
}

results.to_csv(
    OUT / "query_results.csv",
    index=False
)

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nEXPERIMENT 1 COMPLETED")
print(json.dumps(summary, indent=2))

print("\nFirst five query results:")
print(
    results[
        [
            "query_id",
            "judged_candidates",
            "agreement_at_3",
            "semantic_correct",
            "lexical_correct",
            "hybrid_correct"
        ]
    ].head().to_string(index=False)
)
