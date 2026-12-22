"""Ranking and hit-recovery metrics for each round of an active-learning campaign."""

import numpy as np
from scipy.stats import spearmanr, kendalltau, rankdata

from .filters import extract_positions


def _order(scores):
    """Indices that sort scores high -> low."""
    return np.argsort(-np.asarray(scores, dtype=float))


def recall_at_k(scores, activity, k):
    """Fraction of the truly top-k variants that are in the predicted top-k."""
    scores = np.asarray(scores, dtype=float)
    activity = np.asarray(activity, dtype=float)
    k = min(k, len(scores))
    if k == 0:
        return float("nan")
    pred_top = set(_order(scores)[:k])
    true_top = set(np.argsort(-activity)[:k])
    return len(pred_top & true_top) / k


def ndcg_at_k(scores, activity, k):
    """NDCG@k using (shifted-positive) activity as the gain."""
    scores = np.asarray(scores, dtype=float)
    activity = np.asarray(activity, dtype=float)
    k = min(k, len(scores))
    if k == 0:
        return float("nan")
    gain = activity - activity.min()                 # keep gains non-negative
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = np.sum(gain[_order(scores)[:k]] * disc)
    idcg = np.sum(gain[np.argsort(-gain)[:k]] * disc)
    return float(dcg / idcg) if idcg > 0 else float("nan")


def auroc(scores, binary):
    """AUROC of scores vs a binary active/inactive label (rank-based, no sklearn)."""
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(binary, dtype=float)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores, method="average")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def precision_at_k_top_percent(scores, activity, k, pct):
    """Of the predicted top-k, the fraction that are in the truly top-``pct``%
    most active variants (precision@k where "relevant" = true top-pct%)."""
    scores = np.asarray(scores, dtype=float)
    activity = np.asarray(activity, dtype=float)
    n = len(scores)
    k = min(k, n)
    if k == 0:
        return float("nan")
    n_rel = max(1, int(np.ceil(pct / 100.0 * n)))
    relevant = set(np.argsort(-activity)[:n_rel])
    pred_top = _order(scores)[:k]
    return sum(int(i) in relevant for i in pred_top) / k


def found_top1(scores, activity, k):
    """1.0 if the single most active variant is within the predicted top-k."""
    k = min(k, len(scores))
    if k == 0:
        return float("nan")
    best = int(np.argmax(np.asarray(activity, dtype=float)))
    return float(best in set(_order(scores)[:k]))


def unique_positions(variants):
    """Number of distinct mutated positions across a set of variant names.
    e.g. ['S16A_T30A', 'S16C'] -> {16, 30, 16} -> 2."""
    pos = set()
    for v in variants:
        pos.update(extract_positions(v))
    return len(pos)


def spearman(scores, activity):
    r, _ = spearmanr(scores, activity)
    return float(r)


def kendall(scores, activity):
    r, _ = kendalltau(scores, activity)
    return float(r)


def round_metrics(scores, activity, activity_binary, variants, k, top_percents=(1, 5, 10)):
    """All ranking metrics for a round, as a flat dict.

    ``variants`` are the pool variant names aligned to ``scores`` (needed for
    ``uniqpos``). ``top_percents`` drives the precision@k columns.
    """
    scores = np.asarray(scores, dtype=float)
    variants = list(variants)
    out = {
        f"recall@{k}": recall_at_k(scores, activity, k),
        f"ndcg@{k}": ndcg_at_k(scores, activity, k),
        "auroc": auroc(scores, activity_binary),
        "spearman": spearman(scores, activity),
        "kendall_tau": kendall(scores, activity),
        "found_top1": found_top1(scores, activity, k),
    }
    for pct in top_percents:
        out[f"precision@{k}_top{pct}pct"] = precision_at_k_top_percent(scores, activity, k, pct)
    top_variants = [variants[int(i)] for i in _order(scores)[:min(k, len(variants))]]
    out["uniqpos"] = unique_positions(top_variants)
    return out
