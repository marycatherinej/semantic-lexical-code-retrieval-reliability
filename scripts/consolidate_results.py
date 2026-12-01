
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import platform
import sys

import numpy as np
import pandas as pd

ROOT = Path(".")
DATA = ROOT / "data/benchmark/cleaned"
RESULTS = ROOT / "results"
OUT = RESULTS / "consolidated"
OUT.mkdir(parents=True, exist_ok=True)


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


# 1. Verify the cleaned benchmark.
corpus = pd.read_csv(DATA / "corpus.csv", dtype={"doc_id": str})
queries = pd.read_csv(DATA / "queries.csv", dtype={"query_id": str})

expert = pd.read_csv(
    DATA / "qrels_expert.csv",
    dtype={"query_id": str, "doc_id": str}
)

expanded = pd.read_csv(
    DATA / "qrels_expanded_provisional.csv",
    dtype={"query_id": str, "doc_id": str}
)

semantic = np.load(DATA / "semantic_scores.npy")
lexical = np.load(DATA / "lexical_scores.npy")

expected_shape = (len(queries), len(corpus))

assert semantic.shape == expected_shape
assert lexical.shape == expected_shape
assert np.isfinite(semantic).all()
assert np.isfinite(lexical).all()

assert corpus["doc_id"].is_unique
assert queries["query_id"].is_unique

assert corpus["text"].notna().all()
assert corpus["text"].astype(str).str.strip().ne("").all()

valid_docs = set(corpus["doc_id"])
valid_queries = set(queries["query_id"])

for name, qrels in [
    ("expert", expert),
    ("expanded", expanded)
]:
    assert not qrels.duplicated(
        ["query_id", "doc_id"]
    ).any(), f"Duplicate judgments: {name}"

    assert qrels["doc_id"].isin(valid_docs).all()
    assert qrels["query_id"].isin(valid_queries).all()
    assert qrels["relevance"].isin([0, 1, 2, 3]).all()


# 2. Inventory experimental result files.
experiment_files = {
    "agreement": "agreement/summary.json",
    "incremental_value": "incremental/summary.json",
    "retrieval_policies": "policies/summary.json",
    "controller": "controller/summary.json",
    "candidate_verification": "verification/summary.json",
    "equal_budget": "equal_budget/summary.json",
    "judgment_audit": "audit/summary.json",
    "annotation_sensitivity":
        "annotation_comparison/summary.json",
    "random_pool_stability":
        "random_pool_stability/report.json"
}

inventory = {}
missing = []

for name, relative in experiment_files.items():
    path = RESULTS / relative

    if path.exists():
        inventory[name] = {
            "path": str(path),
            "sha256": file_hash(path),
            "status": "available"
        }
    else:
        inventory[name] = {
            "path": str(path),
            "status": "missing"
        }
        missing.append(name)


# 3. Save a reproducibility manifest.
manifest = {
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "python": sys.version,
    "platform": platform.platform(),
    "corpus_documents": len(corpus),
    "queries": len(queries),
    "expert_judgments": len(expert),
    "expanded_judgments": len(expanded),
    "score_matrix_shape": list(expected_shape),
    "evaluation_warning": (
        "Expert labels are incomplete. "
        "AI-assisted labels are provisional. "
        "Earlier experiments used different "
        "candidate pools and may need rerunning."
    ),
    "experiments": inventory
}

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)


# 4. Record hashes of source code and key data.
paths = (
    list((ROOT / "src").glob("*.py"))
    + list(DATA.glob("*.csv"))
    + list(DATA.glob("*.npy"))
)

hashes = pd.DataFrame([
    {
        "file": str(path),
        "bytes": path.stat().st_size,
        "sha256": file_hash(path)
    }
    for path in sorted(paths)
    if path.is_file()
])

hashes.to_csv(
    OUT / "file_hashes.csv",
    index=False
)


# 5. Consolidate verified experimental summaries.
rows = []

def record(study, metric, value, scope):
    rows.append({
        "study": study,
        "metric": metric,
        "value": value,
        "evaluation_scope": scope
    })


agreement_path = RESULTS / "agreement/summary.json"

if agreement_path.exists():
    a = load_json(agreement_path)

    for metric in [
        "semantic_top1_accuracy",
        "lexical_top1_accuracy",
        "hybrid_top1_accuracy",
        "mean_agreement_at_3"
    ]:
        record(
            "initial_retrieval",
            metric,
            a.get(metric),
            "original expert-judged pools"
        )


incremental_path = RESULTS / "incremental/summary.json"

if incremental_path.exists():
    a = load_json(incremental_path)

    for metric in [
        "baseline_auroc",
        "proposed_auroc",
        "auroc_difference"
    ]:
        record(
            "incremental_confidence",
            metric,
            a.get(metric),
            "original expert-judged pools"
        )


equal_path = RESULTS / "equal_budget/summary.json"

if equal_path.exists():
    a = load_json(equal_path)

    for metric in [
        "semantic_hit_rate",
        "combined_hit_rate",
        "rrf_hit_rate"
    ]:
        record(
            "equal_budget",
            metric,
            a.get(metric),
            "original expert-judged pools"
        )


stability_path = (
    RESULTS / "random_pool_stability/report.json"
)

if stability_path.exists():
    a = load_json(stability_path)

    for pool_size, value in a[
        "mean_agreement_by_pool"
    ].items():
        record(
            "random_pool_stability",
            f"agreement_at_3_pool_{pool_size}",
            value,
            "random candidate pools"
        )


pd.DataFrame(rows).to_csv(
    OUT / "experimental_results.csv",
    index=False
)

print("\nRESEARCH CONSOLIDATION COMPLETED")
print("--------------------------------")
print("Valid methods:", len(corpus))
print("Queries:", len(queries))
print("Expert judgments:", len(expert))
print("Expanded judgments:", len(expanded))
print("Score matrices:", expected_shape)
print("Experiment summaries available:",
      len(experiment_files) - len(missing))

if missing:
    print("Missing experiment summaries:", missing)

print("\nGenerated files:")
print(OUT / "manifest.json")
print(OUT / "file_hashes.csv")
print(OUT / "experimental_results.csv")
