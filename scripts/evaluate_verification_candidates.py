
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path("data/benchmark")
OUT = Path("results/verification")
OUT.mkdir(parents=True, exist_ok=True)

corpus = pd.read_csv(ROOT / "corpus.csv", dtype={"doc_id": str})
queries = pd.read_csv(ROOT / "queries.csv", dtype={"query_id": str})
qrels = pd.read_csv(
    ROOT / "qrels_expert.csv",
    dtype={"query_id": str, "doc_id": str}
)

semantic = np.load("results/unixcoder/semantic_scores.npy")
lexical = np.load("results/tfidf/lexical_scores.npy")

assert semantic.shape == lexical.shape
assert semantic.shape == (len(queries), len(corpus))

docs = {v: i for i, v in enumerate(corpus["doc_id"])}
query_ids = {v: i for i, v in enumerate(queries["query_id"])}

if qrels.duplicated(["query_id", "doc_id"]).any():
    raise ValueError("Duplicate expert judgments.")

rows = []

for qid, group in qrels.groupby("query_id"):
    qi = query_ids[qid]
    indices = np.array([docs[d] for d in group["doc_id"]])
    relevant = group["relevance"].to_numpy() >= 2

    s = semantic[qi, indices]
    l = lexical[qi, indices]

    sr = np.argsort(-s, kind="stable")
    lr = np.argsort(-l, kind="stable")

    # Candidate sets, not automatically accepted results.
    semantic_3 = set(sr[:3].tolist())
    lexical_3 = set(lr[:3].tolist())
    expanded = semantic_3 | lexical_3

    rows.append({
        "query_id": qid,
        "judged_candidates": len(indices),
        "semantic_top1_hit": int(relevant[sr[0]]),
        "semantic_top3_hit": int(relevant[sr[:3]].any()),
        "lexical_top3_hit": int(relevant[lr[:3]].any()),
        "expanded_hit": int(
            relevant[list(expanded)].any()
        ),
        "expanded_candidate_count": len(expanded),
        "agreement_at_3": (
            len(semantic_3 & lexical_3) / 3
        )
    })

df = pd.DataFrame(rows)

summary = {
    "queries": len(df),
    "semantic_top1_accuracy": float(
        df["semantic_top1_hit"].mean()
    ),
    "semantic_recall_at_3_binary": float(
        df["semantic_top3_hit"].mean()
    ),
    "lexical_recall_at_3_binary": float(
        df["lexical_top3_hit"].mean()
    ),
    "expanded_candidate_hit_rate": float(
        df["expanded_hit"].mean()
    ),
    "mean_expanded_candidate_count": float(
        df["expanded_candidate_count"].mean()
    ),
    "top1_failures_with_relevant_semantic_top3": int(
        (
            (df["semantic_top1_hit"] == 0)
            & (df["semantic_top3_hit"] == 1)
        ).sum()
    ),
    "additional_hits_from_lexical_expansion": int(
        (
            (df["semantic_top3_hit"] == 0)
            & (df["expanded_hit"] == 1)
        ).sum()
    ),
    "evaluation_scope": "expert-judged candidate pools only",
    "caution": (
        "Top-k hit rates measure relevant-candidate availability, "
        "not successful automatic identification or agent task completion."
    )
}

df.to_csv(OUT / "candidate_results.csv", index=False)

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nCANDIDATE VERIFICATION EXPERIMENT")
print(json.dumps(summary, indent=2))
