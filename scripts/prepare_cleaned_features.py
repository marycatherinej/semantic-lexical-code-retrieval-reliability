
from pathlib import Path
import json

import numpy as np
import pandas as pd

DATA = Path("data/benchmark/cleaned")
OUT = Path("results/cleaned_agreement")
OUT.mkdir(parents=True, exist_ok=True)

corpus = pd.read_csv(DATA / "corpus.csv")
queries = pd.read_csv(DATA / "queries.csv")
qrels = pd.read_csv(DATA / "qrels_expert.csv")

semantic = np.load(DATA / "semantic_scores.npy")
lexical = np.load(DATA / "lexical_scores.npy")

assert semantic.shape == lexical.shape
assert semantic.shape == (len(queries), len(corpus))
assert np.isfinite(semantic).all()
assert np.isfinite(lexical).all()

doc_index = {
    d: i for i, d in enumerate(corpus.doc_id)
}

query_index = {
    q: i for i, q in enumerate(queries.query_id)
}

rows = []

for qid, group in qrels.groupby("query_id", sort=True):

    qi = query_index[qid]

    names = group.doc_id.to_numpy(dtype=str)

    di = np.array([
        doc_index[d] for d in names
    ])

    s = semantic[qi, di]
    l = lexical[qi, di]

    relevant = group.relevance.to_numpy() >= 2

    sr = np.lexsort((names, -s))
    lr = np.lexsort((names, -l))

    sp = np.empty(len(sr), dtype=int)
    lp = np.empty(len(lr), dtype=int)

    sp[sr] = np.arange(1, len(sr) + 1)
    lp[lr] = np.arange(1, len(lr) + 1)

    rrf = 1 / (60 + sp) + 1 / (60 + lp)

    hr = np.lexsort((names, -rrf))

    k = min(3, len(names))

    agreement = len(
        set(sr[:k]) & set(lr[:k])
    ) / k

    rows.append({
        "query_id": qid,
        "candidate_count": len(names),
        "relevant_count": int(relevant.sum()),

        "semantic_top_doc": names[sr[0]],
        "lexical_top_doc": names[lr[0]],
        "hybrid_top_doc": names[hr[0]],

        "semantic_top_score": float(s[sr[0]]),
        "semantic_margin": float(
            s[sr[0]] - s[sr[1]]
        ),

        "lexical_top_score": float(l[lr[0]]),
        "lexical_margin": float(
            l[lr[0]] - l[lr[1]]
        ),

        "agreement_at_3": agreement,

        "semantic_correct": int(relevant[sr[0]]),
        "lexical_correct": int(relevant[lr[0]]),
        "hybrid_correct": int(relevant[hr[0]]),

        "semantic_error": 1 - int(relevant[sr[0]]),
        "lexical_error": 1 - int(relevant[lr[0]]),
        "hybrid_error": 1 - int(relevant[hr[0]])
    })

df = pd.DataFrame(rows)

df.to_csv(
    OUT / "query_results.csv",
    index=False
)

# Compare the regenerated features with the original.
original = pd.read_csv(
    "results/agreement/query_results.csv"
)

merged = original.merge(
    df,
    on="query_id",
    suffixes=("_original", "_cleaned"),
    validate="one_to_one"
)

assert len(merged) == len(queries)

comparison = {}

for column in [
    "semantic_top_score",
    "semantic_margin",
    "agreement_at_3",
    "semantic_correct",
    "lexical_correct",
    "hybrid_correct"
]:
    if column in original.columns:

        old = merged[f"{column}_original"].to_numpy()
        new = merged[f"{column}_cleaned"].to_numpy()

        comparison[column] = {
            "changed_queries": int(
                (~np.isclose(
                    old, new,
                    rtol=1e-6,
                    atol=1e-8
                )).sum()
            ),
            "maximum_absolute_difference":
                float(np.max(np.abs(old - new)))
        }

summary = {
    "documents": len(corpus),
    "queries": len(df),
    "expert_judgments": len(qrels),
    "semantic_accuracy": float(
        df.semantic_correct.mean()
    ),
    "lexical_accuracy": float(
        df.lexical_correct.mean()
    ),
    "hybrid_accuracy": float(
        df.hybrid_correct.mean()
    ),
    "mean_agreement": float(
        df.agreement_at_3.mean()
    ),
    "feature_comparison": comparison
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nCLEANED FEATURE GENERATION COMPLETED")
print(json.dumps(summary, indent=2))
print("\nSaved to:", OUT)
