
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("data/benchmark")
OUT = Path("data/review")
OUT.mkdir(parents=True, exist_ok=True)

N_QUERIES = 20
TOP_K = 5

corpus = pd.read_csv(
    ROOT / "corpus.csv", dtype={"doc_id": str}
)
queries = pd.read_csv(
    ROOT / "queries.csv", dtype={"query_id": str}
)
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

expert_lookup = {
    (row.query_id, row.doc_id): row.relevance
    for row in qrels.itertuples()
}

rows = []

for qi in range(min(N_QUERIES, len(queries))):
    query_id = queries.iloc[qi]["query_id"]
    query_text = queries.iloc[qi]["query"]

    semantic_rank = np.argsort(
        -semantic[qi], kind="stable"
    )[:TOP_K]

    lexical_rank = np.argsort(
        -lexical[qi], kind="stable"
    )[:TOP_K]

    candidates = sorted(
        set(semantic_rank.tolist())
        | set(lexical_rank.tolist())
    )

    for di in candidates:
        doc_id = corpus.iloc[di]["doc_id"]
        key = (query_id, doc_id)

        known_grade = expert_lookup.get(key)

        rows.append({
            "query_id": query_id,
            "query": query_text,
            "doc_id": doc_id,
            "code": corpus.iloc[di]["text"],
            "semantic_rank": (
                int(np.where(
                    semantic_rank == di
                )[0][0]) + 1
                if di in semantic_rank else ""
            ),
            "lexical_rank": (
                int(np.where(
                    lexical_rank == di
                )[0][0]) + 1
                if di in lexical_rank else ""
            ),
            "expert_grade": (
                known_grade
                if known_grade is not None else ""
            ),
            "review_grade": "",
            "review_notes": ""
        })

review = pd.DataFrame(rows)

review.to_csv(
    OUT / "full_corpus_review.csv",
    index=False,
    encoding="utf-8-sig"
)

known = pd.to_numeric(
    review["expert_grade"], errors="coerce"
).notna().sum()

print("Queries:", review["query_id"].nunique())
print("Unique query-code pairs:", len(review))
print("Already expert-judged:", known)
print("Require additional review:", len(review) - known)
print("Saved: data/review/full_corpus_review.csv")
