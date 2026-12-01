from pathlib import Path
import numpy as np
import pandas as pd

root = Path("data")

for language, expected_docs in [
    ("java", 757),
    ("python", 943)
]:
    folder = root / language

    corpus = pd.read_csv(folder / "corpus.csv")
    queries = pd.read_csv(folder / "queries.csv")
    qrels = pd.read_csv(folder / "qrels_expert.csv")

    semantic = np.load(folder / "semantic_scores.npy")
    lexical = np.load(folder / "lexical_scores.npy")

    expected_shape = (len(queries), len(corpus))

    assert len(corpus) == expected_docs
    assert len(queries) == 99
    assert semantic.shape == expected_shape
    assert lexical.shape == expected_shape

    print(f"\n{language.upper()}")
    print("Documents:", len(corpus))
    print("Queries:", len(queries))
    print("Expert judgments:", len(qrels))
    print("Score matrix:", semantic.shape)
    print("Validation: PASSED")
