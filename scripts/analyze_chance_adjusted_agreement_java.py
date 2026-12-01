
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("results")
OUT = ROOT / "chance_adjusted_agreement"
OUT.mkdir(parents=True, exist_ok=True)

FIG = ROOT / "publication_figures"
FIG.mkdir(parents=True, exist_ok=True)

K = 3
SEED = 42
N_BOOT = 10000

df = pd.read_csv(
    ROOT / "random_pool_stability/per_query_means.csv"
)

df["chance_agreement"] = K / df["pool_size"]

df["adjusted_agreement"] = (
    df["agreement_at_3"] - df["chance_agreement"]
) / (1 - df["chance_agreement"])

df.to_csv(
    OUT / "per_query_adjusted.csv",
    index=False
)

summary = (
    df.groupby("pool_size")
    .agg(
        observed_agreement=("agreement_at_3", "mean"),
        chance_agreement=("chance_agreement", "mean"),
        adjusted_agreement=("adjusted_agreement", "mean"),
        queries=("query_id", "nunique")
    )
    .reset_index()
)

wide = df.pivot(
    index="query_id",
    columns="pool_size",
    values="adjusted_agreement"
)

rng = np.random.default_rng(SEED)

indices = rng.integers(
    0, len(wide), size=(N_BOOT, len(wide))
)

values = wide.to_numpy()

boot = values[indices].mean(axis=1)

summary["ci_lower"] = np.percentile(
    boot, 2.5, axis=0
)

summary["ci_upper"] = np.percentile(
    boot, 97.5, axis=0
)

summary.to_csv(
    OUT / "summary.csv",
    index=False
)

difference = (
    wide[10] - wide[757]
).to_numpy()

difference_boot = difference[indices].mean(axis=1)

print("\nCHANCE-ADJUSTED AGREEMENT")
print(summary.round(6).to_string(index=False))

print("\nSmallest-minus-full adjusted difference:")
print(difference.mean())

print("95% paired bootstrap interval:")
print(np.percentile(difference_boot, [2.5, 97.5]))

fig, ax = plt.subplots(figsize=(7, 4.8))

ax.plot(
    summary.pool_size,
    summary.observed_agreement,
    marker="o",
    label="Observed agreement"
)

ax.plot(
    summary.pool_size,
    summary.chance_agreement,
    linestyle="--",
    label="Expected random agreement"
)

ax.plot(
    summary.pool_size,
    summary.adjusted_agreement,
    marker="s",
    label="Chance-adjusted agreement"
)

ax.fill_between(
    summary.pool_size,
    summary.ci_lower,
    summary.ci_upper,
    alpha=0.15,
    label="Adjusted agreement: 95% CI"
)

ax.axhline(0, linewidth=0.7, color="gray")

ax.set_xscale("log")
ax.set_xticks(summary.pool_size)

ax.set_xticklabels(
    summary.pool_size.astype(str)
)

ax.set_xlabel("Candidate-pool size (log scale)")
ax.set_ylabel("Agreement@3")
ax.legend(fontsize=9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()

for ext in ["png", "pdf"]:
    fig.savefig(
        FIG / f"fig07_chance_adjusted_agreement.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

print("\nAnalysis completed.")
