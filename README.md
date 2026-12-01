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
