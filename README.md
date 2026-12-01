# Beyond Raw Agreement

## A Cross-Language Empirical Study of Semantic-Lexical Concordance and Retrieval Reliability in Code Search

**Author:** J Mary Catherine

Department of Computer Science
Chevalier T. Thomas College for Women, Chennai, India

## Overview

This repository accompanies the research study:

**Beyond Raw Agreement: A Cross-Language Empirical Study of Semantic-Lexical Concordance and Retrieval Reliability in Code Search**

The study evaluates whether agreement between semantic and lexical code retrieval methods provides useful information about retrieval reliability across Java and Python.

It investigates:

- Semantic retrieval using UniXcoder
- Lexical retrieval using TF-IDF
- Hybrid retrieval using Reciprocal Rank Fusion (RRF)
- Semantic-lexical agreement
- Retrieval-error prediction using logistic regression
- The incremental predictive value of agreement

## Experimental Dataset

Source dataset:

https://huggingface.co/datasets/Scoolar/codesearchnet-challenge-extended

Pinned dataset revision:

287c337a80798145ac16ac4408d04ebdc36ce793

The study uses 99 shared search intents across Java and Python.

| Property | Java | Python |
|---|---:|---:|
| Original functions | 758 | 943 |
| Retained functions | 757 | 943 |
| Search queries | 99 | 99 |
| Original expert judgments | 769 | 956 |
| Retained expert judgments | 768 | 956 |

The cleaned evaluation therefore contains:

- 1,700 code functions across both languages
- 99 shared query intents
- 1,724 expert relevance judgments

The original source files are downloaded using their pinned revision and verified using SHA-256 checksums.

## Research Methodology

### Retrieval systems

- Semantic model: `microsoft/unixcoder-base`
- Lexical model: TF-IDF
- Hybrid ranking: Reciprocal Rank Fusion
- Agreement measure: Top-k semantic-lexical concordance

### Reliability evaluation

The evaluation examines whether semantic-lexical agreement contributes predictive information beyond semantic confidence features.

Baseline features:

- Semantic top score
- Semantic score margin

Agreement-enhanced features:

- Semantic top score
- Semantic score margin
- Agreement at 3

The comparison uses five-fold out-of-fold predictions and AUROC.

Paired bootstrap confidence intervals quantify uncertainty in the AUROC differences.

### Evaluation scope

Retrieval rankings are evaluated over expert-judged candidate documents.

This is a judged-candidate reranking evaluation, not unrestricted full-repository retrieval.

Unjudged documents are excluded from the relevance evaluation rather than automatically treated as irrelevant.

## Verified Experimental Results

| Metric | Java | Python |
|---|---:|---:|
| Queries | 99 | 99 |
| Baseline AUROC | 0.664706 | 0.525926 |
| Agreement-enhanced AUROC | 0.690950 | 0.519342 |
| AUROC difference | +0.026244 | -0.006584 |
| Difference 95% CI | [-0.032128, 0.084246] | [-0.105915, 0.095505] |

The confidence intervals for both AUROC differences include zero.

Consequently, the results do not establish a statistically reliable improvement from adding agreement to the baseline features.

The cross-language findings also caution against assuming that agreement is universally predictive of retrieval reliability.

## Repository Structure

- `scripts/` - Retrieval, cleaning, agreement, and evaluation scripts
- `reconstruct_benchmarks.py` - Pinned benchmark reconstruction
- `reproduce_full_pipeline.py` - Complete reproduction workflow
- `reproduce_evaluation.py` - Evaluation using previously prepared inputs
- `results/java/` - Saved Java experimental results
- `results/python/` - Saved Python experimental results
- `figures/` - Research figures
- `requirements.txt` - Installation dependencies
- `requirements-lock.txt` - Recorded dependency versions
- `third_party_licenses/` - Retained third-party license text

Downloaded benchmarks, model-generated matrices, and temporary workspaces are excluded from version control.

## Complete Reproduction

### Requirements

- Python 3.11
- Git
- Internet access for the pinned benchmark and UniXcoder model
- Sufficient disk space for downloaded model files and generated outputs

The verified experiment used CPU inference.

### 1. Clone the repository

```bash
git clone https://github.com/marycatherinej/semantic-lexical-code-retrieval-reliability.git
cd semantic-lexical-code-retrieval-reliability

```

### 2. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Run the complete reproduction

```powershell
.\.venv\Scripts\python.exe .\reproduce_full_pipeline.py
```
## Reproduction Verification

The complete pipeline was executed successfully in the authors' configured Python 3.11 environment.

Both Java and Python experiments reproduced the saved statistical summaries.

| Metric | Java | Python |
|---|---:|---:|
| Baseline AUROC | 0.664706 | 0.525926 |
| Agreement-enhanced AUROC | 0.690950 | 0.519342 |
| AUROC difference | +0.026244 | -0.006584 |
| Difference 95% CI | [-0.032128, 0.084246] | [-0.105915, 0.095505] |

Neither confidence interval excludes zero. The study therefore does not establish a statistically reliable improvement from incorporating agreement.

A separate fresh-clone installation test is still pending.

## Benchmark Cleaning and Annotation Provenance

The Java corpus originally contained 758 functions and 769 expert judgments. Cleaning removed `java/0030`, yielding 757 functions and 768 expert judgments.

The Python corpus contains 943 functions and 956 expert judgments.

Java scoring was performed before removing the invalid document.

AI-assisted provisional annotations were not treated as independent expert judgments.

## Limitations

- Evaluation is restricted to expert-judged candidates rather than unrestricted full-repository search.
- Each language contains 99 search queries.
- AUROC improvements are not statistically established.
- No independent external test set was used.
- Bootstrap confidence intervals condition on the available out-of-fold predictions.
- Agreement does not establish retrieval correctness or causality.

## AI Use Disclosure

OpenAI's ChatGPT assisted with code development, statistical analysis workflows, literature organization, manuscript drafting, and language refinement.

The numerical results were generated by locally executed Python experiments and checked through reproduction.

## Third-Party Software Attribution

This repository includes `scripts/unixcoder.py` from Microsoft's CodeBERT/UniXcoder project.

Copyright (c) Microsoft Corporation. Licensed under the MIT License.

The retained license is available at:

`third_party_licenses/Microsoft-CodeBERT-MIT.txt`

Upstream: https://github.com/microsoft/CodeBERT/tree/master/UniXcoder

The `microsoft/unixcoder-base` model weights are distributed separately under Apache-2.0.

Original benchmark source code may be subject to its respective source repository licenses.

## Citation

Please cite the accompanying research paper once its publication details become available. The versioned GitHub release may be cited separately as the reproducibility artifact.
