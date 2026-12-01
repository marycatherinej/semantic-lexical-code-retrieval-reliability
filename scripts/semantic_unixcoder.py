
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from unixcoder import UniXcoder


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "microsoft/unixcoder-base"
DEVICE = "cpu"
BATCH_SIZE = 2
MAX_LENGTH = 192
TOP_K = 10

ROOT = Path("data/benchmark")
OUTPUT = Path("results/unixcoder")
OUTPUT.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(4)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

corpus = pd.read_csv(ROOT / "corpus.csv")
queries = pd.read_csv(ROOT / "queries.csv")

assert corpus["doc_id"].is_unique
assert queries["query_id"].is_unique

print("Java functions:", len(corpus))
print("Search queries:", len(queries))
print("Execution device:", DEVICE)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

print("\nLoading UniXcoder...")
model = UniXcoder(MODEL_NAME)
model.to(DEVICE)
model.eval()


# --------------------------------------------------
# GENERATE EMBEDDINGS
# --------------------------------------------------

def encode_texts(texts, name):

    vectors = []
    start = time.perf_counter()

    for i in range(0, len(texts), BATCH_SIZE):

        batch = texts[i:i + BATCH_SIZE]

        token_ids = model.tokenize(
            batch,
            mode="<encoder-only>",
            max_length=MAX_LENGTH,
            padding=True
        )

        inputs = torch.tensor(
            token_ids,
            dtype=torch.long,
            device=DEVICE
        )

        with torch.inference_mode():
            _, embeddings = model(inputs)
            embeddings = F.normalize(
                embeddings, p=2, dim=1
            )

        vectors.append(embeddings.cpu().numpy())

        processed = min(i + BATCH_SIZE, len(texts))

        if processed % 20 == 0 or processed == len(texts):
            elapsed = time.perf_counter() - start
            print(
                f"{name}: {processed}/{len(texts)} "
                f"| elapsed {elapsed:.1f}s",
                flush=True
            )

    return np.concatenate(vectors, axis=0)


print("\nEncoding Java methods...")

code_vectors = encode_texts(
    corpus["text"].fillna("").astype(str).tolist(),
    "Code"
)

print("\nEncoding natural-language queries...")

query_vectors = encode_texts(
    queries["query"].fillna("").astype(str).tolist(),
    "Queries"
)


# --------------------------------------------------
# COMPUTE RETRIEVAL SCORES
# --------------------------------------------------

scores = query_vectors @ code_vectors.T

assert scores.shape == (len(queries), len(corpus))
assert np.isfinite(scores).all()

np.save(OUTPUT / "semantic_scores.npy", scores)

np.savez_compressed(
    OUTPUT / "embeddings.npz",
    code=code_vectors,
    queries=query_vectors
)


# --------------------------------------------------
# SAVE RANKED RESULTS
# --------------------------------------------------

rows = []

for query_index in range(len(queries)):

    ranked = np.argsort(
        -scores[query_index],
        kind="stable"
    )[:TOP_K]

    for rank, doc_index in enumerate(ranked, start=1):

        rows.append({
            "query_id": str(
                queries.iloc[query_index]["query_id"]
            ),
            "query": queries.iloc[query_index]["query"],
            "rank": rank,
            "doc_id": str(
                corpus.iloc[doc_index]["doc_id"]
            ),
            "score": float(scores[query_index, doc_index])
        })


rankings = pd.DataFrame(rows)
rankings.to_csv(
    OUTPUT / "semantic_rankings.csv",
    index=False
)

metadata = {
    "model": MODEL_NAME,
    "device": DEVICE,
    "batch_size": BATCH_SIZE,
    "max_length": MAX_LENGTH,
    "queries": len(queries),
    "documents": len(corpus),
    "score_matrix_shape": list(scores.shape),
    "pooling": "UniXcoder official forward",
    "normalization": "L2"
}

(OUTPUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8"
)

print("\nSEMANTIC RETRIEVAL COMPLETED")
print("Score matrix:", scores.shape)
print("Saved to:", OUTPUT)
print("\nTop-ranked examples:")
print(rankings.head(5).to_string(index=False))
