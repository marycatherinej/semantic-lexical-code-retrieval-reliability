# Beyond Raw Agreement

## A Cross-Language Empirical Study of Semantic–Lexical Concordance and Retrieval Reliability in Code Search

**Author:** J Mary Catherine

Department of Computer Science
Chevalier T. Thomas College for Women, Chennai, India

## Overview

This repository accompanies the research paper
"Beyond Raw Agreement: A Cross-Language Empirical Study of
Semantic–Lexical Concordance and Retrieval Reliability in Code Search."

The study evaluates semantic, lexical, and hybrid code retrieval
across Java and Python.

## Experimental Dataset

- 1,700 source-code functions
- 99 shared search intents
- 1,724 expert relevance judgments

Dataset:
https://huggingface.co/datasets/Scoolar/codesearchnet-challenge-extended

## Methods

- Semantic retrieval: UniXcoder-base
- Lexical retrieval: TF-IDF
- Hybrid retrieval: Reciprocal Rank Fusion
- Reliability evaluation: Logistic regression and AUROC
- Candidate-pool sensitivity: Raw and chance-adjusted agreement

## Repository Structure

- `scripts/` - Python experimental scripts
- `results/java/` - Java experimental results
- `results/python/` - Python experimental results
- `figures/` - Manuscript figures
- `requirements.txt` - Python dependencies

## Experimental Environment

Python 3.11 was used.

The experiments employed five-fold cross-validation,
paired bootstrap confidence intervals, and statistical testing.

## Reproducibility Status

The repository includes experimental scripts and saved outputs.
End-to-end reproduction from a fresh installation has not
yet been independently verified.

## AI Use Disclosure

OpenAI's ChatGPT assisted with experimental code development,
statistical analysis workflows, literature organization,
manuscript drafting, and language refinement.

The reported numerical results were generated through
locally executed Python experiments.

## Citation

If you use this repository, please cite the accompanying paper
once its publication details become available.
## Reproducing the Statistical Evaluation

The repository contains Java and Python experimental scripts
and saved retrieval evaluation results.

### Environment

Python 3.11 was used for the experiments.

Install dependencies by running:

    python -m pip install -r requirements.txt

### Required Evaluation Inputs

Both data/java and data/python must contain:

- corpus.csv
- queries.csv
- qrels_expert.csv
- semantic_scores.npy
- lexical_scores.npy

The cleaned evaluation inputs are currently excluded
from the public repository.

### Running the Evaluation

After obtaining the required inputs, run:

    python reproduce_evaluation.py

This executes agreement-feature generation and
five-fold retrieval-error prediction for both languages.

### Verification

The regenerated agreement features, AUROC predictions,
and statistical summaries matched the original outputs
exactly for Java and Python.

Full reproduction from raw data through UniXcoder
model inference has not yet been tested.

## Third-Party Software Attribution

This repository includes scripts/unixcoder.py from
Microsoft's CodeBERT/UniXcoder project.

Copyright (c) Microsoft Corporation.
Licensed under the MIT License.

The original copyright and license text are retained in:
third_party_licenses/Microsoft-CodeBERT-MIT.txt

Upstream:
https://github.com/microsoft/CodeBERT/tree/master/UniXcoder

The microsoft/unixcoder-base model weights are separately
distributed under Apache-2.0.

## Benchmark Cleaning and Label Provenance

The Java benchmark originally contained 758 functions
and 769 expert relevance judgments.

Cleaning removed function java/0030, producing
757 functions and 768 expert judgments.

The Python evaluation contains 943 functions,
99 queries, and 956 expert judgments.

AI-assisted provisional labels were not treated as
independent expert judgments.

The exact cleaned score matrices and evaluation inputs
are not currently distributed in this repository.

## Independent Computational Verification

The following stages were rerun locally using the saved
Java and Python benchmark inputs:

| Stage | Java | Python |
|---|---|---|
| TF-IDF scoring | Exact match | Exact match |
| UniXcoder semantic scores | Exact match | Exact match |
| Agreement features | Exact match | Exact match |
| Five-fold AUROC evaluation | Exact match | Exact match |
| Statistical summaries | Exact match | Exact match |

UniXcoder model: microsoft/unixcoder-base
Inference device: CPU
Batch size: 2
Maximum sequence length: 192
Embedding normalization: L2

Both languages reproduced their original semantic score
matrices with maximum absolute difference 0.0.

Java lexical scores were computed using the original
758-function corpus before removing document java/0030.
Fitting TF-IDF after cleaning does not reproduce the
original scores.

The tests reused locally available benchmark inputs.
Independent reconstruction from the downloaded source
dataset remains to be verified.
