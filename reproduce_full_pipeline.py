from pathlib import Path
import json
import shutil
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
SOURCE = ROOT / "rebuild_from_source"
OUTPUT = ROOT / "full_pipeline_runs"

EXPECTED = {
    "java": {
        "documents": 757,
        "queries": 99,
        "baseline_auroc": 0.6647058823529413,
        "proposed_auroc": 0.6909502262443439,
    },
    "python": {
        "documents": 943,
        "queries": 99,
        "baseline_auroc": 0.5259259259259259,
        "proposed_auroc": 0.5193415637860083,
    },
}


def run_script(script, cwd):
    print(f"\nRUNNING: {script} | {cwd}", flush=True)

    subprocess.run(
        [sys.executable, str(SCRIPTS / script)],
        cwd=cwd,
        check=True
    )


def copy_file(source, destination):
    destination.parent.mkdir(
        parents=True, exist_ok=True
    )
    shutil.copy2(source, destination)


def prepare_workspace(language):
    source = SOURCE / language / "data" / "benchmark"
    workspace = OUTPUT / language
    benchmark = workspace / "data" / "benchmark"

    benchmark.mkdir(parents=True, exist_ok=True)

    for filename in (
        "corpus.csv",
        "queries.csv",
        "qrels_expert.csv"
    ):
        copy_file(
            source / filename,
            benchmark / filename
        )

    return workspace


def prepare_python_cleaned(workspace):
    benchmark = workspace / "data" / "benchmark"
    cleaned = benchmark / "cleaned"

    for filename in (
        "corpus.csv",
        "queries.csv",
        "qrels_expert.csv"
    ):
        copy_file(
            benchmark / filename,
            cleaned / filename
        )

    copy_file(
        workspace / "results" / "unixcoder" /
        "semantic_scores.npy",
        cleaned / "semantic_scores.npy"
    )

    copy_file(
        workspace / "results" / "tfidf" /
        "lexical_scores.npy",
        cleaned / "lexical_scores.npy"
    )


def verify_results(language, workspace):
    cleaned = (
        workspace / "data" / "benchmark" / "cleaned"
    )

    semantic = np.load(
        cleaned / "semantic_scores.npy"
    )
    lexical = np.load(
        cleaned / "lexical_scores.npy"
    )

    expected = EXPECTED[language]
    shape = (
        expected["queries"],
        expected["documents"]
    )

    assert semantic.shape == shape
    assert lexical.shape == shape

    output = (
        workspace / "results" /
        "cleaned_incremental" / "summary.json"
    )

    with open(output, encoding="utf-8") as f:
        summary = json.load(f)

    for key in ("baseline_auroc", "proposed_auroc"):
        actual = summary[key]
        reference = expected[key]

        if not np.isclose(
            actual,
            reference,
            rtol=0,
            atol=1e-12
        ):
            raise AssertionError(
                f"{language} {key}: "
                f"expected {reference}, received {actual}"
            )

    # Compare full statistical summary to the
    # already-published experimental output.
    published = (
        ROOT / "results" / language /
        "cleaned_incremental" / "summary.json"
    )

    with open(published, encoding="utf-8") as f:
        original_summary = json.load(f)

    if summary != original_summary:
        raise AssertionError(
            f"{language}: statistical summaries differ"
        )

    print(
        f"\n{language.upper()}: VERIFIED",
        f"\n  Shape: {shape}",
        f"\n  Baseline AUROC: {summary['baseline_auroc']}",
        f"\n  Proposed AUROC: {summary['proposed_auroc']}",
        flush=True
    )


def main():
    # Obtain pinned source dataset and reconstruct
    # the original Java and Python benchmarks.
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "reconstruct_benchmarks.py")
        ],
        cwd=ROOT,
        check=True
    )

    for language in ("java", "python"):
        print(
            f"\n========== {language.upper()} ==========",
            flush=True
        )

        workspace = prepare_workspace(language)

        # Always score the original corpus first.
        run_script("lexical_tfidf.py", workspace)
        run_script("semantic_unixcoder.py", workspace)

        # Produce the original agreement results.
        run_script("analyze_agreement.py", workspace)

        if language == "java":
            # Remove invalid Java document after scoring.
            # Use expert annotations only.
            run_script("clean_expert_only.py", workspace)
        else:
            # Python has no excluded functions.
            prepare_python_cleaned(workspace)

        # Requires the original agreement result.
        run_script(
            "prepare_cleaned_features.py",
            workspace
        )

        # Five-fold out-of-fold statistical evaluation.
        run_script(
            "test_cleaned_incremental_value.py",
            workspace
        )

        verify_results(language, workspace)

    print(
        "\nFULL PIPELINE REPRODUCTION PASSED",
        flush=True
    )


if __name__ == "__main__":
    main()
