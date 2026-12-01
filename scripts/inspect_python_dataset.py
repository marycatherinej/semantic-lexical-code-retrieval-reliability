
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "Scoolar/codesearchnet-challenge-extended"

OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)

for name in ["corpus", "queries", "qrels"]:

    print("\n" + "=" * 60)
    print("DATASET:", name)
    print("=" * 60)

    path = hf_hub_download(
        repo_id=REPO,
        repo_type="dataset",
        filename=f"{name}.jsonl.gz",
        local_dir=str(OUT)
    )

    df = pd.read_json(
        path,
        lines=True,
        compression="gzip"
    )

    print("Total records:", len(df))
    print("Columns:", df.columns.tolist())

    if "language" in df.columns:

        print("\nLanguage distribution:")
        print(df["language"].value_counts())

        subset = df[
            df["language"].str.lower() == "python"
        ].copy()

    else:
        subset = df.copy()

    print("\nPython records:", len(subset))

    if "source" in subset.columns:
        print("\nAnnotation sources:")
        print(subset["source"].value_counts())

    print("\nMissing values:")
    print(subset.isna().sum())

    print("\nSample record:")

    if not subset.empty:
        for col, value in subset.iloc[0].items():
            print(f"{col}: {str(value)[:250]}")

print("\nDATASET INSPECTION COMPLETED")
