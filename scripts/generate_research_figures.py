
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import roc_curve, roc_auc_score

ROOT = Path("results")
OUT = ROOT / "publication_figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False
})


def save(fig, name):
    fig.tight_layout()

    fig.savefig(
        OUT / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        OUT / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)
    print("Generated:", name)


# Load verified results.

retrieval = pd.read_csv(
    ROOT / "cleaned_agreement/query_results.csv"
)

predictions = pd.read_csv(
    ROOT / "cleaned_incremental/predictions.csv"
)

controller = pd.read_csv(
    ROOT / "cleaned_controller/controller_results.csv"
)

stability = pd.read_csv(
    ROOT / "random_pool_stability/summary.csv"
)

incremental = json.loads(
    (ROOT / "cleaned_incremental/summary.json")
    .read_text(encoding="utf-8")
)


# FIGURE 1: Retrieval performance

names = ["UniXcoder", "TF-IDF", "RRF"]

accuracy = np.array([
    retrieval.semantic_correct.mean(),
    retrieval.lexical_correct.mean(),
    retrieval.hybrid_correct.mean()
]) * 100

fig, ax = plt.subplots(figsize=(6.5, 4.5))

bars = ax.bar(
    names, accuracy,
    edgecolor="black",
    linewidth=0.7
)

ax.bar_label(bars, fmt="%.2f%%", padding=4)
ax.set_ylabel("Top-1 accuracy (%)")
ax.set_ylim(0, 100)
ax.set_title("Retrieval Performance")

save(fig, "fig01_retrieval_performance")


# FIGURE 2: ROC curves

y = predictions.hybrid_error.to_numpy(dtype=int)

base = predictions.baseline_oof_error_risk.to_numpy()

proposed = (
    predictions.proposed_oof_error_risk.to_numpy()
)

fig, ax = plt.subplots(figsize=(6, 5))

for label, risk in [
    ("Confidence only", base),
    ("Confidence + agreement", proposed)
]:

    fpr, tpr, _ = roc_curve(y, risk)
    auc = roc_auc_score(y, risk)

    ax.plot(
        fpr, tpr,
        linewidth=2,
        label=f"{label} (AUC={auc:.3f})"
    )

ax.plot(
    [0, 1], [0, 1],
    linestyle="--",
    label="Chance"
)

ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("Hybrid Retrieval Error Prediction")
ax.legend(loc="lower right", fontsize=9)

save(fig, "fig02_roc_curves")


# FIGURE 3: Incremental AUROC

delta = incremental["auroc_difference"]

lower, upper = incremental[
    "difference_95pct_ci"
]

fig, ax = plt.subplots(figsize=(6.5, 3))

ax.errorbar(
    delta, 0,
    xerr=[[delta - lower], [upper - delta]],
    fmt="o",
    markersize=8,
    capsize=6
)

ax.axvline(0, linestyle="--")
ax.set_yticks([0])
ax.set_yticklabels(["Incremental AUROC"])
ax.set_xlabel("AUROC difference")
ax.set_title("Paired Bootstrap 95% Interval")

save(fig, "fig03_incremental_auroc")


# FIGURE 4: Risk-coverage curves

fig, ax = plt.subplots(figsize=(6.5, 4.5))

for label, risk in [
    ("Confidence only", base),
    ("Confidence + agreement", proposed)
]:

    order = np.argsort(risk, kind="stable")

    errors = y[order]

    n = np.arange(1, len(y) + 1)

    coverage = n / len(y)

    selective_risk = np.cumsum(errors) / n

    ax.plot(
        coverage,
        selective_risk,
        linewidth=2,
        label=label
    )

ax.axhline(
    y.mean(),
    linestyle="--",
    label="Unfiltered error rate"
)

ax.set_xlabel("Coverage")
ax.set_ylabel("Error rate among accepted queries")
ax.set_ylim(0, 1.05)
ax.set_title("Risk-Coverage Analysis")
ax.legend(fontsize=9)

save(fig, "fig04_risk_coverage")


# FIGURE 5: Controller performance

budgets = sorted(
    controller.verification_budget.unique()
)

confidence = []
agreement = []

for budget in budgets:

    data = controller[
        controller.verification_budget == budget
    ]

    confidence.append(
        data.loc[
            data.policy == "confidence_only",
            "controller_accuracy"
        ].iloc[0] * 100
    )

    agreement.append(
        data.loc[
            data.policy == "confidence_plus_agreement",
            "controller_accuracy"
        ].iloc[0] * 100
    )

x = np.arange(len(budgets))
width = 0.25

fig, ax = plt.subplots(figsize=(7, 4.5))

baseline = retrieval.semantic_correct.mean() * 100

ax.bar(
    x - width,
    [baseline] * len(x),
    width,
    label="Semantic baseline"
)

ax.bar(
    x, confidence,
    width,
    label="Confidence only"
)

ax.bar(
    x + width, agreement,
    width,
    label="Confidence + agreement"
)

ax.set_xticks(x)

ax.set_xticklabels([
    f"{b:.0%}" for b in budgets
])

ax.set_xlabel("Verification budget")
ax.set_ylabel("Top-1 accuracy (%)")
ax.set_ylim(0, 100)
ax.set_title("Offline Controller Evaluation")
ax.legend(fontsize=9)

save(fig, "fig05_controller_performance")


# FIGURE 6: Candidate-pool sensitivity

fig, ax = plt.subplots(figsize=(6.5, 4.5))

ax.plot(
    stability.pool_size,
    stability.mean_agreement,
    marker="o",
    linewidth=2
)

ax.set_xscale("log")
ax.set_xticks(stability.pool_size)

ax.set_xticklabels(
    stability.pool_size.astype(str)
)

ax.set_xlabel("Candidate-pool size (log scale)")
ax.set_ylabel("Mean agreement@3")
ax.set_ylim(0, 1)
ax.set_title("Candidate-Pool Sensitivity")

save(fig, "fig06_candidate_pool_sensitivity")


print("\nALL SIX FIGURES GENERATED SUCCESSFULLY")
print("Output directory:", OUT)
