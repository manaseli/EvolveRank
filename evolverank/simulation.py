"""Active-learning campaign (directed-evolution simulation).

Runs the directed-evolution campaign on top of EvolveRank's ``rank``:

  round 0 : measure ``num_mutants_per_round`` random variants (+ WT if present)
  round j : train the pairwise ranker on everything measured so far, rank the
            whole candidate pool, measure the top ``num_mutants_per_round``
            not-yet-measured variants, and log the round's metrics.

The per-round record keeps the standard campaign columns (so results stay
comparable across methods) and adds the benchmark metrics from
:mod:`evolverank.metrics`, plus the ranking-axis columns so each row is
self-describing.
"""

import os
import time

import numpy as np
import pandas as pd

from .ranker import rank_detailed
from .estimator import build_classifier
from . import metrics as M

_ORIG_COLUMNS = [
    "simulation_num", "round_num", "num_mutants_per_round", "first_round_strategy",
    "measured_var", "learning_strategy", "regression_type", "embedding_type",
    "train_error", "spearman_corr", "median_activity_scaled", "top_activity_scaled",
    "activity_binary_percentage", "top_variant", "top_final_round_variants",
    "this_round_variants", "next_round_variants",
]


def first_round(universe, num_mutants, strategy, seed, initial_variants=None,
                include_wt=None):
    """Draw the initial measured set of random variants (plus WT when present).

    Draws from the alphabetically-sorted non-WT ``universe`` using
    ``np.random.seed(seed)`` and ``np.random.choice(..., k, replace=False)`` so
    that the starting set depends only on the label universe and is identical
    across embeddings for paired comparisons.

    ``include_wt`` controls whether ``"WT"`` is appended as a reference token:
    when ``None`` (default), ``"WT"`` is appended iff ``"WT"`` is in ``universe``.
    """
    if initial_variants is not None:
        if not isinstance(initial_variants, (list, tuple)) or not initial_variants:
            raise ValueError("initial_variants must be a non-empty list of variant names")
        if any(not isinstance(v, str) or not v for v in initial_variants):
            raise ValueError("initial_variants must contain non-empty strings")
        unknown = sorted(set(initial_variants) - set(universe))
        if unknown:
            raise ValueError(f"initial_variants absent from candidate pool: {unknown[:10]}")
        np.random.seed(seed)
        return list(initial_variants)  # exact order, duplicates, and explicit WT only
    if strategy != "random":
        raise ValueError(f"first_round_strategy={strategy!r} not supported (only 'random')")
    pool = sorted(v for v in universe if v != "WT")
    np.random.seed(seed)
    k = min(num_mutants, len(pool))
    chosen = list(np.random.choice(np.asarray(pool, dtype=object), size=k, replace=False))
    add_wt = ("WT" in universe) if include_wt is None else bool(include_wt)
    if add_wt:
        chosen.append("WT")
    return chosen


def draw_universe(cfg, fallback_labels=None):
    """Return non-WT variants with measured activity from the labels file.

    Reads the full labels table when available so the initial draw is shared
    across embeddings; falls back to ``fallback_labels`` for in-memory runs.
    """
    full = None
    path = getattr(cfg, "labels_path", None)
    if path and os.path.exists(path):
        full = pd.read_csv(path)
    elif fallback_labels is not None:
        full = fallback_labels
    if full is None:
        raise ValueError("draw_universe: no labels_path and no fallback_labels")
    col = cfg.measured_var if cfg.measured_var in full.columns else "activity"
    if col in full.columns:
        full = full[full[col].notna()]
    return [v for v in full["variant"].tolist() if v != "WT"]


def _schedule_kwargs(cfg):
    # Sparse schedules use batch_size; round_robin uses chunk_size.
    kw = {} if cfg.tournament == "round_robin" else {"batch_size": cfg.batch_size}
    if cfg.tournament == "swiss" and cfg.num_rounds:
        kw["num_rounds"] = cfg.num_rounds
    if cfg.tournament == "sampling" and cfg.matches_per_item:
        kw["matches_per_item"] = cfg.matches_per_item
    if cfg.tournament in ("sampling", "sampling_two_stage"):
        kw["log_factor"] = cfg.sampling_factor
    if cfg.tournament == "sampling_two_stage":
        kw["top_percent"] = cfg.top_percent
    return kw


def run_simulation(embeddings, labels, cfg, sim_id, universe=None, on_round=None):
    """Run one campaign (one ``simulation_num``); return its per-round DataFrame.

    ``universe`` is the fixed, embedding-independent first-round candidate pool
    (see :func:`draw_universe`); when ``None`` it is derived from the labels.
    """
    if universe is None:
        universe = draw_universe(cfg, fallback_labels=labels)
    for col in ("activity_scaled", "activity_binary"):
        if col not in labels.columns:
            raise ValueError(f"labels is missing required column {col!r}")

    variants = list(embeddings.index)
    lab = labels.set_index("variant")
    activity_scaled = lab.loc[variants, "activity_scaled"].to_numpy(float)
    activity_binary = lab.loc[variants, "activity_binary"].to_numpy(float)
    pos = {v: i for i, v in enumerate(variants)}

    sched = _schedule_kwargs(cfg)
    estimator = build_classifier(cfg.estimator_type, **cfg.estimator_params)

    # Seed round 0 from sim_id over the embedding-independent label universe.
    explicit = getattr(cfg, "initial_variants", None)
    measured = first_round(variants if explicit is not None else universe,
                           cfg.num_mutants_per_round, cfg.first_round_strategy,
                           sim_id, initial_variants=explicit,
                           include_wt=("WT" in pos and "WT" in lab.index))
    if explicit is not None:
        missing_labels = set(measured) - set(lab.index)
        if missing_labels or lab.loc[measured, cfg.measured_var].isna().any():
            raise ValueError("initial_variants require measured labels for every entry")
    rows = [_row(cfg, sim_id, 0, train_error=None, spearman=None,
                 median_scaled=None, top_scaled=None, binary_pct=None, top_variant=None,
                 top_final="None", this_round="None", next_round=",".join(measured),
                 extra={})]
    if on_round is not None:
        on_round(pd.DataFrame(rows))
    print(f"[sim {sim_id}/{cfg.num_simulations}] {cfg.dataset}: {len(variants)} variants, "
          f"round 0 measured {len(measured)}; {cfg.num_iterations} rounds, "
          f"tournament={cfg.tournament}", flush=True)

    for j in range(1, cfg.num_iterations + 1):
        t_round = time.time()
        measured_list = list(measured)
        # Order training rows consistently with the candidate pool.
        if explicit is not None:
            train_variants = sorted(measured, key=pos.__getitem__)
            meas_emb = embeddings.loc[train_variants]
        else:
            meas_emb = embeddings[embeddings.index.isin(measured)]
        meas_act = lab.loc[meas_emb.index, cfg.measured_var].to_numpy(float)

        # Pairs draw from the campaign RNG stream; tournament is seeded by round index j.
        res = rank_detailed(
            meas_emb, meas_act, embeddings,
            pairs=cfg.pairs, comparison=cfg.comparison, score=cfg.score, tie_rule=cfg.tie_rule,
            tau=cfg.tau, tournament=cfg.tournament, aggregator=cfg.aggregator,
            vote_weight=cfg.vote_weight,
            estimator=estimator, seed=cfg.seed, pair_seed=None, tournament_seed=j,
            chunk_size=cfg.chunk_size, **sched)

        scores_pool = res.scores.loc[variants].to_numpy(float)
        ranked = res.ranking

        # --- per-round summary metrics over the top (final_round + 1) predictions ---
        top = ranked.head(cfg.final_round + 1)["variant"].tolist()
        y_top_scaled = lab.loc[top, "activity_scaled"].to_numpy(float)
        y_top_binary = lab.loc[top, "activity_binary"].to_numpy(float)
        top_scaled = float(np.max(y_top_scaled))
        top_variant = top[int(np.argmax(y_top_scaled))]

        # --- benchmark metrics over the whole pool ---
        extra = M.round_metrics(scores_pool, activity_scaled, activity_binary,
                                variants, cfg.recall_k, top_percents=cfg.top_percents)
        # Best scaled activity observed among measured variants so far.
        extra["max_activity_so_far"] = float(
            np.max(lab.loc[meas_emb.index, "activity_scaled"].to_numpy(float)))

        # --- acquisition: top not-yet-measured ---
        unmeasured = ranked[~ranked["variant"].isin(measured)]
        next_batch = unmeasured.head(cfg.num_mutants_per_round)["variant"].tolist()
        extra["mean_activity_selected"] = (
            float(np.mean(lab.loc[next_batch, "activity_scaled"].to_numpy(float)))
            if next_batch else float("nan"))

        rows.append(_row(
            cfg, sim_id, j,
            train_error=res.train_accuracy, spearman=extra["spearman"],
            median_scaled=float(np.median(y_top_scaled)), top_scaled=top_scaled,
            binary_pct=float(np.mean(y_top_binary)), top_variant=top_variant,
            top_final=",".join(top), this_round=",".join(measured_list),
            next_round=",".join(next_batch), extra=extra))

        if on_round is not None:
            on_round(pd.DataFrame(rows))

        rk = f"recall@{cfg.recall_k}"
        print(f"[sim {sim_id} round {j}/{cfg.num_iterations}] {cfg.dataset} "
              f"measured={len(measured_list)} train_acc={res.train_accuracy:.3f} "
              f"{rk}={extra[rk]:.3f} max_act={extra['max_activity_so_far']:.3f} "
              f"spearman={extra['spearman']:.3f} ({time.time() - t_round:.1f}s)", flush=True)

        # Prepend the new batch so this_round_variants is logged newest-batch-first,
        # with the initial round (+ WT if present) last.
        measured = next_batch + measured

    return pd.DataFrame(rows)


def run_simulations(embeddings, labels, cfg, sim_ids, on_simulation=None):
    """Run the given ``sim_ids`` and concatenate their records.

    ``on_simulation(df_sim, sim_id)`` is called as each simulation finishes
    (used to persist it). Running a subset of ``sim_ids`` is how simulations are
    parallelised as separate jobs; the full set reproduces one campaign.
    """
    universe = draw_universe(cfg, fallback_labels=labels)
    out = []
    for i in sim_ids:
        df_i = run_simulation(embeddings, labels, cfg, sim_id=i, universe=universe)
        if on_simulation is not None:
            on_simulation(df_i, i)
        out.append(df_i)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def directed_evolution(embeddings, labels, cfg, on_simulation=None):
    """Run all ``cfg.num_simulations`` campaigns (see :func:`run_simulations`)."""
    return run_simulations(embeddings, labels, cfg,
                           list(range(1, cfg.num_simulations + 1)), on_simulation)


def _row(cfg, sim_id, round_num, train_error, spearman, median_scaled, top_scaled,
         binary_pct, top_variant, top_final, this_round, next_round, extra):
    row = {
        "simulation_num": sim_id,
        "round_num": round_num,
        "num_mutants_per_round": cfg.num_mutants_per_round,
        "first_round_strategy": cfg.first_round_strategy,
        "measured_var": cfg.measured_var,
        "learning_strategy": cfg.learning_strategy,
        "regression_type": cfg.estimator_type,
        "embedding_type": cfg.model_name,
        "train_error": train_error,
        "spearman_corr": spearman,
        "median_activity_scaled": median_scaled,
        "top_activity_scaled": top_scaled,
        "activity_binary_percentage": binary_pct,
        "top_variant": top_variant,
        "top_final_round_variants": top_final,
        "this_round_variants": this_round,
        "next_round_variants": next_round,
    }
    row.update(extra)
    # self-describing axis columns
    for a in ("pairs", "comparison", "score", "tie_rule", "tournament", "aggregator",
              "vote_weight"):
        row[a] = getattr(cfg, a)
    row["dataset"] = cfg.dataset
    return row
