from datasets import load_dataset
import pandas as pd
from pathlib import Path

output = Path("data/benchmark")
output.mkdir(parents=True, exist_ok=True)

dataset_name = "Scoolar/codesearchnet-challenge-extended"

for configuration in ["corpus", "queries", "qrels"]:
    print(f"\nDownloading {configuration}...")

    ds = load_dataset(dataset_name, configuration, split="train")
    df = ds.to_pandas()

    df = df[df["language"].str.lower() == "java"].copy()

    output_file = output / f"java_{configuration}.csv"
    df.to_csv(output_file, index=False)

    print("Rows:", len(df))
    print("Columns:", list(df.columns))
    print("Saved:", output_file)

    if configuration == "qrels":
        print("Judgment sources:")
        print(df["source"].value_counts())

print("\nJava benchmark preparation complete.")
