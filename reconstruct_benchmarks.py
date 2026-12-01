from pathlib import Path
import hashlib
import shutil
import subprocess
import sys

import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
REPO = "Scoolar/codesearchnet-challenge-extended"
REVISION = "287c337a80798145ac16ac4408d04ebdc36ce793"

HASHES = {
    "corpus.jsonl.gz": "6ec0a3a370279b091af17b85f6c91c3609034685f5f596ddeb18bddd35d527f9",
    "queries.jsonl.gz": "0aa4fe16949c8ae144c707ad5cdb4a74c7d8532088d838adf01b7a5ce757b8d9",
    "qrels.jsonl.gz": "dbeb55c643703e748a62cdcbf01ce76968813e0e12e9325e708f77f5581e00bf",
}

RAW = ROOT / "rebuild_from_source" / "raw"
JAVA = ROOT / "rebuild_from_source" / "java"
PYTHON = ROOT / "rebuild_from_source" / "python"

RAW.mkdir(parents=True, exist_ok=True)

def checksum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def run(script, workspace):
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script)],
        cwd=workspace,
        check=True
    )

print("\nSTEP 1: Downloading verified source files")

for filename, expected_hash in HASHES.items():
    source = hf_hub_download(
        repo_id=REPO,
        repo_type="dataset",
        filename=filename,
        revision=REVISION
    )

    target = RAW / filename
    shutil.copy2(source, target)

    if checksum(target) != expected_hash:
        raise ValueError(f"SHA-256 mismatch: {filename}")

    print(f"{filename}: VERIFIED")

print("\nSTEP 2: Reconstructing Java benchmark")

java_output = JAVA / "data" / "benchmark"
java_output.mkdir(parents=True, exist_ok=True)

for name in ("corpus", "queries", "qrels"):
    df = pd.read_json(
        RAW / f"{name}.jsonl.gz",
        lines=True,
        compression="gzip"
    )

    df = df[
        df["language"].astype(str).str.lower() == "java"
    ].copy()

    df.to_csv(
        java_output / f"java_{name}.csv",
        index=False
    )

run("convert_benchmark.py", JAVA)

print("\nSTEP 3: Reconstructing Python benchmark")

python_raw = PYTHON / "data" / "raw"
python_raw.mkdir(parents=True, exist_ok=True)

for filename in HASHES:
    shutil.copy2(RAW / filename, python_raw / filename)

run("prepare_python_benchmark.py", PYTHON)

print("\nSTEP 4: Checking benchmark dimensions")

expected = {
    "java": (758, 99, 769),
    "python": (943, 99, 956)
}

for language, workspace in (
    ("java", JAVA),
    ("python", PYTHON)
):
    base = workspace / "data" / "benchmark"

    counts = (
        len(pd.read_csv(base / "corpus.csv")),
        len(pd.read_csv(base / "queries.csv")),
        len(pd.read_csv(base / "qrels_expert.csv"))
    )

    print(language.upper(), counts)

    if counts != expected[language]:
        raise ValueError(
            f"{language} dimensions incorrect: {counts}"
        )

print("\nSOURCE BENCHMARK RECONSTRUCTION PASSED")
