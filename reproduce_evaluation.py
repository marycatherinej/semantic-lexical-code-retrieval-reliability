from pathlib import Path
import subprocess
import sys
import shutil

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable

for language in ("java", "python"):
    source = ROOT / "data" / language
    workspace = ROOT / f"reproduction_{language}"
    target = workspace / "data" / "benchmark" / "cleaned"

    if not source.exists():
        raise FileNotFoundError(
            f"Missing evaluation inputs: {source}"
        )

    target.mkdir(parents=True, exist_ok=True)

    for file in source.iterdir():
        if file.is_file():
            shutil.copy2(file, target / file.name)

    # Existing intermediate agreement results are inputs
    # to prepare_cleaned_features.py.
    agreement_dir = workspace / "results" / "agreement"
    agreement_dir.mkdir(parents=True, exist_ok=True)

    original_agreement = (
        ROOT / "results" / language /
        "agreement" / "query_results.csv"
    )

    if not original_agreement.exists():
        raise FileNotFoundError(
            f"Missing agreement intermediate: {original_agreement}"
        )

    shutil.copy2(
        original_agreement,
        agreement_dir / "query_results.csv"
    )

    for script in (
        "prepare_cleaned_features.py",
        "test_cleaned_incremental_value.py"
    ):
        subprocess.run(
            [PYTHON, str(ROOT / "scripts" / script)],
            cwd=workspace,
            check=True
        )

    print(f"{language.upper()} evaluation completed")
