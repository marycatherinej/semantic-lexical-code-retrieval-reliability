
from pathlib import Path
import json

import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/benchmark")
OUT.mkdir(parents=True, exist_ok=True)

LANGUAGE = "python"


def load_subset(name):

    df = pd.read_json(
        RAW / f"{name}.jsonl.gz",
        lines=True,
        compression="gzip"
    )

    return df[
        df["language"] == LANGUAGE
    ].copy()


corpus = load_subset("corpus")
queries = load_subset("queries")
qrels = load_subset("qrels")

original_counts = {
    "documents": len(corpus),
    "queries": len(queries),
    "all_judgments": len(qrels),
    "expert_judgments": int(
        (qrels["source"] == "expert").sum()
    ),
    "judge_judgments": int(
        (qrels["source"] == "judge").sum()
    )
}

# Preserve original records.

corpus.to_csv(
    OUT / "python_corpus_raw.csv", index=False
)

queries.to_csv(
    OUT / "python_queries_raw.csv", index=False
)

qrels.to_csv(
    OUT / "python_qrels_raw.csv", index=False
)

# Standardize column names.

corpus = corpus.rename(columns={
    "id": "doc_id",
    "code": "text"
})

queries = queries.rename(columns={
    "search_id": "query_id",
    "search": "query"
})

qrels = qrels.rename(columns={
    "search_id": "query_id",
    "function_id": "doc_id"
})

# Standardize identifiers.

for df, col in [
    (corpus, "doc_id"),
    (queries, "query_id"),
    (qrels, "doc_id"),
    (qrels, "query_id")
]:
    df[col] = df[col].astype(str)

assert corpus["doc_id"].is_unique
assert queries["query_id"].is_unique

assert not qrels.duplicated(
    ["query_id", "doc_id"]
).any()

# Remove missing or empty source code.

valid = (
    corpus["text"].notna()
    & corpus["text"].fillna("").str.strip().ne("")
)

removed_ids = corpus.loc[
    ~valid, "doc_id"
].tolist()

corpus = corpus.loc[valid].copy()

# Remove invalid query-document references.

qrels = qrels[
    qrels["doc_id"].isin(corpus["doc_id"])
    & qrels["query_id"].isin(queries["query_id"])
].copy()

qrels["relevance"] = pd.to_numeric(
    qrels["relevance"],
    errors="raise"
)

assert qrels["relevance"].between(0, 3).all()

# Retain expert judgments for primary evaluation.

expert = qrels[
    qrels["source"] == "expert"
].copy()

corpus = corpus[["doc_id", "text"]]
queries = queries[["query_id", "query"]]

columns = [
    "query_id",
    "doc_id",
    "relevance",
    "source"
]

qrels = qrels[columns]
expert = expert[columns]

# Save benchmark.

corpus.to_csv(
    OUT / "corpus.csv", index=False
)

queries.to_csv(
    OUT / "queries.csv", index=False
)

qrels.to_csv(
    OUT / "qrels_all.csv", index=False
)

expert.to_csv(
    OUT / "qrels_expert.csv", index=False
)

# Annotation coverage.

counts = (
    expert.groupby("query_id")
    .size()
    .reindex(queries["query_id"], fill_value=0)
)

relevant_counts = (
    expert.assign(
        relevant=expert["relevance"] >= 2
    )
    .groupby("query_id")["relevant"]
    .sum()
    .reindex(queries["query_id"], fill_value=0)
)

# Check whether Java and Python share queries.

java_path = Path(
    "../data/benchmark/cleaned/queries.csv"
)

shared_queries = None

if java_path.exists():

    java = pd.read_csv(java_path)

    java_texts = set(
        java["query"].str.strip().str.lower()
    )

    python_texts = set(
        queries["query"].str.strip().str.lower()
    )

    shared_queries = len(
        java_texts & python_texts
    )

summary = {
    "language": LANGUAGE,
    "original_counts": original_counts,
    "clean_documents": len(corpus),
    "queries": len(queries),
    "expert_judgments": len(expert),
    "removed_document_ids": removed_ids,
    "queries_with_expert_judgments": int(
        (counts > 0).sum()
    ),
    "minimum_judgments_per_query": int(
        counts.min()
    ),
    "maximum_judgments_per_query": int(
        counts.max()
    ),
    "mean_judgments_per_query": float(
        counts.mean()
    ),
    "queries_with_judged_relevant_code": int(
        (relevant_counts > 0).sum()
    ),
    "queries_without_judged_relevant_code": int(
        (relevant_counts == 0).sum()
    ),
    "expert_annotation_coverage_percent": float(
        100 * len(expert)
        / (len(corpus) * len(queries))
    ),
    "shared_query_texts_with_java": shared_queries,
    "relevance_threshold": 2
}

(OUT / "benchmark_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nPYTHON BENCHMARK PREPARATION COMPLETED")
print("=" * 60)
print(json.dumps(summary, indent=2))
print("\nSaved to:", OUT.resolve())
