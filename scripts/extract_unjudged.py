
from pathlib import Path
import pandas as pd

root = Path("data/review")

df = pd.read_csv(
    root / "full_corpus_review.csv",
    dtype={"query_id": str, "doc_id": str}
)

# Existing expert grades are retained separately.
unjudged = df[
    pd.to_numeric(
        df["expert_grade"],
        errors="coerce"
    ).isna()
].copy()

# Hide retrieval-model rankings during annotation.
# This helps reduce the risk of reviewer bias.
columns = [
    "query_id",
    "query",
    "doc_id",
    "code",
    "review_grade",
    "review_notes"
]

unjudged = unjudged[columns]

output = root / "unjudged_review.csv"
unjudged.to_csv(
    output,
    index=False,
    encoding="utf-8-sig"
)

print("Unjudged pairs:", len(unjudged))
print("Queries involved:", unjudged["query_id"].nunique())
print("Saved:", output)
