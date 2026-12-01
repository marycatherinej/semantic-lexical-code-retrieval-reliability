
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path("data/benchmark")
OUTPUT = Path("results/tfidf")
OUTPUT.mkdir(parents=True, exist_ok=True)

corpus = pd.read_csv(ROOT / "corpus.csv")
queries = pd.read_csv(ROOT / "queries.csv")

assert corpus["doc_id"].is_unique
assert queries["query_id"].is_unique

code_texts = corpus["text"].fillna("").astype(str).tolist()
query_texts = queries["query"].fillna("").astype(str).tolist()

print("Java methods:", len(code_texts))
print("Queries:", len(query_texts))

# Word-based lexical retrieval baseline.
vectorizer = TfidfVectorizer(
    lowercase=True,
    token_pattern=r"(?u)\b[A-Za-z_][A-Za-z0-9_]*\b",
    ngram_range=(1, 2),
    sublinear_tf=True,
    norm="l2"
)

print("\nFitting TF-IDF on Java methods...")
code_matrix = vectorizer.fit_transform(code_texts)

print("Transforming natural-language queries...")
query_matrix = vectorizer.transform(query_texts)

# Normalized TF-IDF dot product = cosine similarity.
scores = (query_matrix @ code_matrix.T).toarray()

expected_shape = (len(queries), len(corpus))
assert scores.shape == expected_shape
assert np.isfinite(scores).all()

np.save(OUTPUT / "lexical_scores.npy", scores)

rows = []

for qi in range(len(queries)):
    ranked = np.argsort(-scores[qi], kind="stable")[:10]

    for rank, di in enumerate(ranked, start=1):
        rows.append({
            "query_id": str(queries.iloc[qi]["query_id"]),
            "query": str(queries.iloc[qi]["query"]),
            "rank": rank,
            "doc_id": str(corpus.iloc[di]["doc_id"]),
            "score": float(scores[qi, di])
        })

pd.DataFrame(rows).to_csv(
    OUTPUT / "lexical_rankings.csv",
    index=False
)

metadata = {
    "model": "TF-IDF word unigram and bigram",
    "features": len(vectorizer.vocabulary_),
    "queries": len(queries),
    "documents": len(corpus),
    "score_matrix_shape": list(scores.shape)
}

(OUTPUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8"
)

print("\nLEXICAL RETRIEVAL COMPLETED")
print("Score matrix:", scores.shape)
print("Vocabulary size:", len(vectorizer.vocabulary_))
print("Score range:", float(scores.min()), float(scores.max()))
print("Saved to:", OUTPUT)
print("\nFirst five ranked results:")
print(pd.DataFrame(rows).head(5).to_string(index=False))
