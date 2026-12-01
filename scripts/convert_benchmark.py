
from pathlib import Path
import pandas as pd

root = Path("data/benchmark")

# Load the downloaded Java benchmark.
corpus = pd.read_csv(root / "java_corpus.csv")
queries = pd.read_csv(root / "java_queries.csv")
qrels = pd.read_csv(root / "java_qrels.csv")

# Convert to the column names used by our project.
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

# Normalize IDs to strings for reliable matching.
corpus["doc_id"] = corpus["doc_id"].astype(str)
queries["query_id"] = queries["query_id"].astype(str)
qrels["query_id"] = qrels["query_id"].astype(str)
qrels["doc_id"] = qrels["doc_id"].astype(str)

# Validate key uniqueness.
assert corpus["doc_id"].is_unique, "Duplicate document IDs!"
assert queries["query_id"].is_unique, "Duplicate query IDs!"

# Check relevance links before generating experiment files.
missing_docs = ~qrels["doc_id"].isin(corpus["doc_id"])
missing_queries = ~qrels["query_id"].isin(queries["query_id"])

print("Judgments with missing documents:", missing_docs.sum())
print("Judgments with missing queries:", missing_queries.sum())

if missing_docs.any() or missing_queries.any():
    raise ValueError(
        "Some relevance judgments do not match the Java corpus or queries."
    )

# Preserve both expert and model-generated judgments.
corpus[["doc_id", "text"]].to_csv(
    root / "corpus.csv", index=False
)

queries[["query_id", "query"]].to_csv(
    root / "queries.csv", index=False
)

qrels[["query_id", "doc_id", "relevance", "source"]].to_csv(
    root / "qrels_all.csv", index=False
)

# Keep expert judgments for separate evaluation.
expert = qrels[qrels["source"] == "expert"].copy()

expert[["query_id", "doc_id", "relevance"]].to_csv(
    root / "qrels_expert.csv", index=False
)

print("\nBenchmark conversion completed!")
print("Corpus:", len(corpus))
print("Queries:", len(queries))
print("All judgments:", len(qrels))
print("Expert judgments:", len(expert))
print("Expert-evaluated queries:", expert["query_id"].nunique())
print("Expert relevance distribution:")
print(expert["relevance"].value_counts().sort_index())
