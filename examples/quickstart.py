#!/usr/bin/env python3
"""Minimal end-to-end example of EvolveRank: one-shot ranking and active learning.

Runs in a few seconds on CPU with synthetic protein-variant embeddings (no
external files required). Replace the synthetic DataFrames with your own PLM
embeddings (e.g. mean-pooled ESM-2 or SaProt CSVs) and experimental labels.

Usage:
    python examples/quickstart.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from evolverank import rank
from evolverank.config import RunConfig
from evolverank.simulation import run_simulation


def make_synthetic_landscape(
    n_variants: int = 120,
    dim: int = 16,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a small synthetic fitness landscape with embeddings and labels."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_variants, dim))
    weights = rng.normal(size=dim)
    # Smooth linear + mild nonlinear (epistatic) fitness landscape + assay noise
    y = X @ weights + 0.3 * (X[:, 0] * X[:, 1]) + rng.normal(scale=0.15, size=n_variants)
    y_scaled = (y - y.min()) / (y.max() - y.min())

    variants = [f"A{i + 1}G" for i in range(n_variants)]
    embeddings = pd.DataFrame(X, index=variants)
    embeddings.index.name = "variant"

    labels = pd.DataFrame(
        {
            "variant": variants,
            "activity": y,
            "activity_scaled": y_scaled,
            "activity_binary": (y >= np.percentile(y, 90)).astype(int),
        }
    )
    return embeddings, labels


def demo_one_shot_ranking(embeddings: pd.DataFrame, labels: pd.DataFrame) -> None:
    """Example 1: Rank a candidate pool from 24 measured variants."""
    print("=== 1. One-shot pairwise ranking (24 measured -> rank 96 candidates) ===")
    train_variants = labels["variant"].iloc[:24].tolist()
    test_variants = labels["variant"].iloc[24:].tolist()

    X_train = embeddings.loc[train_variants]
    y_train = labels.set_index("variant").loc[train_variants, "activity"].to_numpy()
    X_test = embeddings.loc[test_variants]
    y_test = labels.set_index("variant").loc[test_variants, "activity"]

    # Default canonical EvolveRank: Swiss tournament + Bradley-Terry aggregation
    ranking = rank(
        X_train,
        y_train,
        X_test,
        tournament="swiss",
        aggregator="bradley_terry",
        seed=42,
    )

    rho = spearmanr(ranking["score"], y_test.loc[ranking["variant"]]).correlation
    top10_cutoff = np.percentile(y_test, 90)
    top8 = ranking.head(8)["variant"].tolist()
    p_at_8 = np.mean(y_test.loc[top8] >= top10_cutoff) * 100.0

    print(ranking.head(5).to_string(index=False))
    print(f"Spearman on held-out pool : {rho:.3f}")
    print(f"Precision@8 (top 10%)     : {p_at_8:.1f}%\n")


def demo_active_learning_campaign(embeddings: pd.DataFrame, labels: pd.DataFrame) -> None:
    """Example 2: Run a 4-round closed-loop active-learning campaign."""
    print("=== 2. Active-learning campaign (8 initial + 3 rounds x 8 = 32 measured) ===")
    cfg = RunConfig(
        dataset="synthetic_demo",
        model_name="synthetic_16d",
        tournament="swiss",
        aggregator="bradley_terry",
        num_simulations=1,
        num_iterations=4,
        num_mutants_per_round=8,
        recall_k=8,
        final_round=7,  # logs top 8 variants
    )
    history = run_simulation(embeddings, labels, cfg, sim_id=1)
    cols = ["round_num", "spearman_corr", "max_activity_so_far", "recall@8", "found_top1"]
    print("\nCampaign summary:")
    print(history.loc[history["round_num"] > 0, cols].to_string(index=False))


def main() -> None:
    embeddings, labels = make_synthetic_landscape()
    demo_one_shot_ranking(embeddings, labels)
    demo_active_learning_campaign(embeddings, labels)


if __name__ == "__main__":
    main()
