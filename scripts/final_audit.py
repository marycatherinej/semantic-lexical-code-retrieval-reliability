
from pathlib import Path
import json

import numpy as np
import pandas as pd

DATA = Path("data/benchmark/cleaned")
OUT = Path("results/final_audit")
OUT.mkdir(parents=True, exist_ok=True)

corpus = pd.read_csv(DATA / "corpus.csv", dtype={"doc_id": str})
queries = pd.read_csv(DATA / "queries.csv", dtype={"query_id": str})
qrels = pd.read_csv(
    DATA / "qrels_expert.csv",
    dtype={"query_id": str, "doc_id": str}
)

semantic = np.load(DATA / "semantic_scores.npy")
lexical = np.load(DATA / "lexical_scores.npy")

assert semantic.shape == lexical.shape
assert semantic.shape == (len(queries), len(corpus))
assert np.isfinite(semantic).all()
assert np.isfinite(lexical).all()

assert corpus.doc_id.is_unique
assert queries.query_id.is_unique
assert not qrels.duplicated(["query_id", "doc_id"]).any()
assert qrels.relevance.isin([0, 1, 2, 3]).all()

doc_index = {d: i for i, d in enumerate(corpus.doc_id)}
query_index = {q: i for i, q in enumerate(queries.query_id)}

rows = []

for qid, group in qrels.groupby("query_id", sort=True):
    qi = query_index[qid]
    ids = group.doc_id.tolist()
    di = np.array([doc_index[d] for d in ids])

    relevant = group.relevance.to_numpy() >= 2

    s = semantic[qi, di]
    l = lexical[qi, di]

    # Tie-breaking by document ID, independent of CSV row order.
    names = np.array(ids)

    sr = np.lexsort((names, -s))
    lr = np.lexsort((names, -l))

    sp = np.empty(len(sr), dtype=int)
    lp = np.empty(len(lr), dtype=int)

    sp[sr] = np.arange(1, len(sr) + 1)
    lp[lr] = np.arange(1, len(lr) + 1)

    rrf = 1 / (60 + sp) + 1 / (60 + lp)
    hr = np.lexsort((names, -rrf))

    k = min(3, len(ids))

    rows.append({
        "query_id": qid,
        "candidate_count": len(ids),
        "relevant_count": int(relevant.sum()),
        "semantic_correct": int(relevant[sr[0]]),
        "lexical_correct": int(relevant[lr[0]]),
        "hybrid_correct": int(relevant[hr[0]]),
        "agreement_at_3": (
            len(set(sr[:k]) & set(lr[:k])) / k
        )
    })

results = pd.DataFrame(rows)
results.to_csv(OUT / "cleaned_query_results.csv", index=False)

summary = {
    "documents": len(corpus),
    "queries": len(queries),
    "expert_judgments": len(qrels),
    "queries_evaluated": len(results),
    "semantic_top1_accuracy": float(
        results.semantic_correct.mean()
    ),
    "lexical_top1_accuracy": float(
        results.lexical_correct.mean()
    ),
    "hybrid_top1_accuracy": float(
        results.hybrid_correct.mean()
    ),
    "mean_agreement_at_3": float(
        results.agreement_at_3.mean()
    ),
    "queries_without_judged_relevant_code": int(
        (results.relevant_count == 0).sum()
    ),
    "protocol": "Cleaned expert-judged candidate reranking",
    "relevance_threshold": 2,
    "tie_break": "document ID",
    "limitation": (
        "Incomplete relevance judgments; "
        "not full-corpus retrieval accuracy."
    )
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("FINAL EXPERT-ONLY AUDIT")
print(json.dumps(summary, indent=2))
