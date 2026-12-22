"""Min-rank ensemble active-learning campaign across two embedding views.

At each round, both embeddings rank the candidate pool from the shared measured
set via :func:`evolverank.ranker.rank_detailed`, and the minimum-rank merge of
the two rankings drives batch acquisition:

    merged key = (min(rank_A[v], rank_B[v]), rank_A[v] + rank_B[v], v)

sorted ascending. Round metrics are evaluated on ``score = -merged_rank`` (higher
is better). The initial measured set uses the embedding-independent draw from
:func:`evolverank.simulation.first_round` over :func:`evolverank.simulation.draw_universe`.
"""

import time

import numpy as np
import pandas as pd

from .ranker import rank_detailed
from .estimator import build_classifier
from .simulation import first_round, draw_universe, _schedule_kwargs, _row
from . import metrics as M


def _rank_series(res, variants):
    """1-based rank of each pool variant in a RankResult's ranking, aligned to
    ``variants`` order (float array)."""
    r = res.ranking.set_index("variant")["rank"]
    return r.reindex(variants).to_numpy(float)


def min_rank_merge(rank_a, rank_b, variants):
    """Return (merged_order, merged_rank_of_variants).

    merged_order : pool variant names best-first by (min, sum, name).
    merged_rank  : float array aligned to ``variants`` (1 = best).
    """
    n = len(variants)
    min_r = np.minimum(rank_a, rank_b)
    sum_r = rank_a + rank_b
    order = sorted(range(n), key=lambda i: (min_r[i], sum_r[i], variants[i]))
    merged_order = [variants[i] for i in order]
    pos = {v: k + 1 for k, v in enumerate(merged_order)}
    merged_rank = np.array([pos[v] for v in variants], dtype=float)
    return merged_order, merged_rank


def run_ensemble_simulation(emb_a, emb_b, labels, cfg, sim_id, universe=None):
    """Run one min-rank ensemble campaign; return its per-round DataFrame.

    ``emb_a`` and ``emb_b`` must share the same identically ordered variant index
    (intersection of both embeddings and labels). ``labels`` must carry
    ``activity_scaled`` and ``activity_binary`` (plus ``cfg.measured_var``).
    """
    if universe is None:
        universe = draw_universe(cfg, fallback_labels=labels)
    for col in ("activity_scaled", "activity_binary"):
        if col not in labels.columns:
            raise ValueError(f"labels is missing required column {col!r}")

    variants = list(emb_a.index)
    if list(emb_b.index) != variants:
        raise ValueError("emb_a and emb_b must share the same, identically-ordered index")

    lab = labels.set_index("variant")
    activity_scaled = lab.loc[variants, "activity_scaled"].to_numpy(float)
    activity_binary = lab.loc[variants, "activity_binary"].to_numpy(float)

    sched = _schedule_kwargs(cfg)
    est_a = build_classifier(cfg.estimator_type, **cfg.estimator_params)
    est_b = build_classifier(cfg.estimator_type, **cfg.estimator_params)

    # Embedding-independent first-round draw, identical to the single-embedding runs.
    explicit = getattr(cfg, "initial_variants", None)
    measured = first_round(variants if explicit is not None else universe,
                           cfg.num_mutants_per_round, cfg.first_round_strategy,
                           sim_id, initial_variants=explicit,
                           include_wt=("WT" in set(variants) and "WT" in lab.index))
    rows = [_row(cfg, sim_id, 0, train_error=None, spearman=None,
                 median_scaled=None, top_scaled=None, binary_pct=None, top_variant=None,
                 top_final="None", this_round="None", next_round=",".join(measured),
                 extra={})]
    print(f"[ens {sim_id}/{cfg.num_simulations}] {cfg.dataset}: {len(variants)} variants, "
          f"round 0 measured {len(measured)}; {cfg.num_iterations} rounds (min-rank ensemble)",
          flush=True)

    for j in range(1, cfg.num_iterations + 1):
        t_round = time.time()
        measured_list = list(measured)

        # Both heads train on the shared measured set in canonical pool order.
        if explicit is not None:
            pos = {v: i for i, v in enumerate(variants)}
            train_variants = sorted(measured, key=pos.__getitem__)
            meas_a = emb_a.loc[train_variants]
            meas_b = emb_b.loc[train_variants]
        else:
            meas_a = emb_a[emb_a.index.isin(measured)]
            meas_b = emb_b[emb_b.index.isin(measured)]
        act_a = lab.loc[meas_a.index, cfg.measured_var].to_numpy(float)
        res_a = rank_detailed(
            meas_a, act_a, emb_a,
            pairs=cfg.pairs, comparison=cfg.comparison, score=cfg.score, tie_rule=cfg.tie_rule,
            tau=cfg.tau, tournament=cfg.tournament, aggregator=cfg.aggregator,
            vote_weight=cfg.vote_weight, estimator=est_a, seed=cfg.seed,
            pair_seed=None, tournament_seed=j, chunk_size=cfg.chunk_size, **sched)

        act_b = lab.loc[meas_b.index, cfg.measured_var].to_numpy(float)
        res_b = rank_detailed(
            meas_b, act_b, emb_b,
            pairs=cfg.pairs, comparison=cfg.comparison, score=cfg.score, tie_rule=cfg.tie_rule,
            tau=cfg.tau, tournament=cfg.tournament, aggregator=cfg.aggregator,
            vote_weight=cfg.vote_weight, estimator=est_b, seed=cfg.seed,
            pair_seed=None, tournament_seed=j, chunk_size=cfg.chunk_size, **sched)

        rank_a = _rank_series(res_a, variants)
        rank_b = _rank_series(res_b, variants)
        merged_order, merged_rank = min_rank_merge(rank_a, rank_b, variants)

        # score = -merged_rank so lower merged rank = better (higher score).
        scores_pool = -merged_rank

        # per-round summary over the merged top-(final_round+1)
        top = merged_order[:cfg.final_round + 1]
        y_top_scaled = lab.loc[top, "activity_scaled"].to_numpy(float)
        y_top_binary = lab.loc[top, "activity_binary"].to_numpy(float)
        top_scaled = float(np.max(y_top_scaled))
        top_variant = top[int(np.argmax(y_top_scaled))]

        extra = M.round_metrics(scores_pool, activity_scaled, activity_binary,
                                variants, cfg.recall_k, top_percents=cfg.top_percents)
        extra["max_activity_so_far"] = float(
            np.max(lab.loc[meas_a.index, "activity_scaled"].to_numpy(float)))

        # Acquisition: top unmeasured variants by the merged ranking.
        measured_set = set(measured)
        next_batch = [v for v in merged_order if v not in measured_set][:cfg.num_mutants_per_round]
        extra["mean_activity_selected"] = (
            float(np.mean(lab.loc[next_batch, "activity_scaled"].to_numpy(float)))
            if next_batch else float("nan"))
        # diagnostic: how many of the chosen batch sit in each head's own top-16
        head_a_top = set(res_a.ranking.head(cfg.num_mutants_per_round)["variant"])
        head_b_top = set(res_b.ranking.head(cfg.num_mutants_per_round)["variant"])
        extra["batch_from_a_top16"] = len(set(next_batch) & head_a_top)
        extra["batch_from_b_top16"] = len(set(next_batch) & head_b_top)

        rows.append(_row(
            cfg, sim_id, j,
            train_error=0.5 * (res_a.train_accuracy + res_b.train_accuracy),
            spearman=extra["spearman"],
            median_scaled=float(np.median(y_top_scaled)), top_scaled=top_scaled,
            binary_pct=float(np.mean(y_top_binary)), top_variant=top_variant,
            top_final=",".join(top), this_round=",".join(measured_list),
            next_round=",".join(next_batch), extra=extra))

        rk = f"recall@{cfg.recall_k}"
        p1_key = f"precision@{cfg.recall_k}_top1pct"
        p1_str = f" P@{cfg.recall_k}@1%={extra[p1_key]:.3f}" if p1_key in extra else ""
        print(f"[ens {sim_id} round {j}/{cfg.num_iterations}] {cfg.dataset} "
              f"measured={len(measured_list)} accA={res_a.train_accuracy:.3f} "
              f"accB={res_b.train_accuracy:.3f} {rk}={extra[rk]:.3f}{p1_str} "
              f"found_top1={extra['found_top1']:.0f} ({time.time() - t_round:.1f}s)", flush=True)

        measured = next_batch + measured

    return pd.DataFrame(rows)


def run_ensemble_simulations(emb_a, emb_b, labels, cfg, sim_ids, on_simulation=None):
    """Run the given ``sim_ids`` and concatenate their records."""
    universe = draw_universe(cfg, fallback_labels=labels)
    out = []
    for i in sim_ids:
        df_i = run_ensemble_simulation(emb_a, emb_b, labels, cfg, sim_id=i, universe=universe)
        if on_simulation is not None:
            on_simulation(df_i, i)
        out.append(df_i)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
