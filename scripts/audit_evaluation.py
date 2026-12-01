
from pathlib import Path
import json
import pandas as pd

ROOT = Path("data/benchmark")
OUT = Path("results/audit")
OUT.mkdir(parents=True, exist_ok=True)

corpus = pd.read_csv(ROOT / "corpus.csv")
queries = pd.read_csv(ROOT / "queries.csv")
qrels = pd.read_csv(ROOT / "qrels_expert.csv")

qrels["relevant"] = (qrels["relevance"] >= 2).astype(int)

audit = qrels.groupby("query_id").agg(
    judged_candidates=("doc_id", "nunique"),
    relevant_candidates=("relevant", "sum")
).reset_index()

audit["has_relevant"] = audit["relevant_candidates"] > 0
audit["pool_at_most_5"] = audit["judged_candidates"] <= 5
audit["pool_at_most_10"] = audit["judged_candidates"] <= 10

summary = {
    "total_corpus_methods": len(corpus),
    "total_queries": len(queries),
    "expert_evaluated_queries": len(audit),
    "expert_judgments": len(qrels),
    "mean_judged_candidates": float(
        audit["judged_candidates"].mean()
    ),
    "min_judged_candidates": int(
        audit["judged_candidates"].min()
    ),
    "max_judged_candidates": int(
        audit["judged_candidates"].max()
    ),
    "queries_with_at_most_5_candidates": int(
        audit["pool_at_most_5"].sum()
    ),
    "queries_with_at_most_10_candidates": int(
        audit["pool_at_most_10"].sum()
    ),
    "queries_with_no_relevant_candidate": int(
        (~audit["has_relevant"]).sum()
    ),
    "queries_with_relevant_candidate": int(
        audit["has_relevant"].sum()
    ),
    "mean_relevant_candidates": float(
        audit["relevant_candidates"].mean()
    ),
    "expert_coverage_of_all_query_document_pairs": (
        len(qrels) / (len(queries) * len(corpus))
    )
}

audit.to_csv(OUT / "per_query.csv", index=False)

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print(json.dumps(summary, indent=2))
