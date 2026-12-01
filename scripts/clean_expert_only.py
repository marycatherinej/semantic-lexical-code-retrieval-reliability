from pathlib import Path
import json
import numpy as np
import pandas as pd

DATA = Path("data/benchmark")
OUT = DATA / "cleaned"
OUT.mkdir(parents=True, exist_ok=True)

corpus = pd.read_csv(DATA / "corpus.csv", dtype={"doc_id": str})
queries = pd.read_csv(DATA / "queries.csv", dtype={"query_id": str})
expert = pd.read_csv(
    DATA / "qrels_expert.csv",
    dtype={"query_id": str, "doc_id": str}
)

semantic = np.load("results/unixcoder/semantic_scores.npy")
lexical = np.load("results/tfidf/lexical_scores.npy")

expected = (len(queries), len(corpus))

assert semantic.shape == expected
assert lexical.shape == expected

valid = (
    corpus["text"].notna()
    & corpus["text"].astype("string").str.strip().ne("")
).fillna(False).to_numpy(dtype=bool)

removed = corpus.loc[~valid, "doc_id"].tolist()

clean_corpus = corpus.loc[valid].reset_index(drop=True)
clean_expert = expert[
    expert["doc_id"].isin(clean_corpus["doc_id"])
].copy()

if "source" not in clean_expert.columns:
    clean_expert["source"] = "original_expert"

clean_corpus.to_csv(OUT / "corpus.csv", index=False)
queries.to_csv(OUT / "queries.csv", index=False)
clean_expert.to_csv(OUT / "qrels_expert.csv", index=False)

np.save(OUT / "semantic_scores.npy", semantic[:, valid])
np.save(OUT / "lexical_scores.npy", lexical[:, valid])

summary = {
    "original_documents": len(corpus),
    "clean_documents": len(clean_corpus),
    "removed_document_ids": removed,
    "queries": len(queries),
    "expert_judgments": len(clean_expert),
    "score_matrix_shape": list(semantic[:, valid].shape),
    "annotation_policy": "Expert judgments only",
    "provisional_judgments_included": False
}

(OUT / "expert_only_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("EXPERT-ONLY CLEANING COMPLETED")
print(json.dumps(summary, indent=2))
