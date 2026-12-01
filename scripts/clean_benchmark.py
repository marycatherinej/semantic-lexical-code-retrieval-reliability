
from pathlib import Path
import json

import numpy as np
import pandas as pd

DATA = Path("data/benchmark")
REVIEW = Path("data/review")
OUT = DATA / "cleaned"
OUT.mkdir(parents=True, exist_ok=True)

# Load original benchmark files.
corpus = pd.read_csv(
    DATA / "corpus.csv",
    dtype={"doc_id": str}
)
queries = pd.read_csv(
    DATA / "queries.csv",
    dtype={"query_id": str}
)
expert = pd.read_csv(
    DATA / "qrels_expert.csv",
    dtype={"query_id": str, "doc_id": str}
)

semantic = np.load(
    "results/unixcoder/semantic_scores.npy"
)
lexical = np.load(
    "results/tfidf/lexical_scores.npy"
)

# Verify that both score matrices match the
# original corpus and query ordering.
expected = (len(queries), len(corpus))

assert semantic.shape == expected
assert lexical.shape == expected
assert corpus["doc_id"].is_unique
assert queries["query_id"].is_unique

# Identify documents with valid source code.
valid = (
    corpus["text"].notna()
    & corpus["text"].astype("string").str.strip().ne("")
).fillna(False).to_numpy(dtype=bool)

removed_ids = corpus.loc[~valid, "doc_id"].tolist()

print("Original documents:", len(corpus))
print("Removed documents:", removed_ids)

# Apply the exact same mask to the corpus
# and to the columns of both score matrices.
clean_corpus = corpus.loc[valid].reset_index(drop=True)
clean_semantic = semantic[:, valid]
clean_lexical = lexical[:, valid]

assert clean_semantic.shape == (
    len(queries), len(clean_corpus)
)
assert clean_lexical.shape == clean_semantic.shape

# Remove judgments for excluded documents.
valid_ids = set(clean_corpus["doc_id"])

clean_expert = expert[
    expert["doc_id"].isin(valid_ids)
].copy()

# Preserve all original expert grades.
clean_expert["source"] = "original_expert"

# Load AI-assisted provisional annotations.
provisional = pd.read_csv(
    REVIEW / "unjudged_review_ai_assisted.csv",
    dtype={"query_id": str, "doc_id": str}
)

provisional["relevance"] = pd.to_numeric(
    provisional["review_grade"],
    errors="coerce"
)

# Only entries with valid code and grades.
provisional = provisional[
    provisional["doc_id"].isin(valid_ids)
    & provisional["relevance"].isin([0, 1, 2, 3])
].copy()

provisional["source"] = "ai_assisted_provisional"

extra = provisional[
    ["query_id", "doc_id", "relevance", "source"]
]

expanded = pd.concat(
    [
        clean_expert[
            ["query_id", "doc_id", "relevance", "source"]
        ],
        extra
    ],
    ignore_index=True
)

# Never silently overwrite conflicting judgments.
if expanded.duplicated(["query_id", "doc_id"]).any():
    raise ValueError(
        "Duplicate query-document judgments detected."
    )

if not expanded["doc_id"].isin(valid_ids).all():
    raise ValueError("Unknown document in expanded judgments.")

if not expanded["query_id"].isin(
    queries["query_id"]
).all():
    raise ValueError("Unknown query in expanded judgments.")

# Save cleaned and aligned datasets.
clean_corpus.to_csv(
    OUT / "corpus.csv", index=False
)
queries.to_csv(
    OUT / "queries.csv", index=False
)
clean_expert.to_csv(
    OUT / "qrels_expert.csv", index=False
)
expanded.to_csv(
    OUT / "qrels_expanded_provisional.csv",
    index=False
)

np.save(
    OUT / "semantic_scores.npy",
    clean_semantic
)
np.save(
    OUT / "lexical_scores.npy",
    clean_lexical
)

summary = {
    "original_documents": len(corpus),
    "clean_documents": len(clean_corpus),
    "removed_document_ids": removed_ids,
    "queries": len(queries),
    "original_expert_judgments": len(expert),
    "clean_expert_judgments": len(clean_expert),
    "ai_assisted_provisional_judgments": len(extra),
    "expanded_provisional_judgments": len(expanded),
    "score_matrix_shape": list(clean_semantic.shape),
    "warning": (
        "AI-assisted provisional labels are not "
        "independent expert judgments."
    )
}

(OUT / "cleaning_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nCLEANING COMPLETED")
print(json.dumps(summary, indent=2))
