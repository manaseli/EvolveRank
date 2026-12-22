"""CLI for the active-learning campaign: ``evolverank-simulate``.

Run EvolveRank's directed-evolution simulation on a DMS dataset and collect the
per-round metrics under ``output/dms_results/<config>/``.

Simulations are independent, so they can be run together or split into separate
jobs for more parallelism::

    evolverank-simulate --dataset my_assay                 # all simulations, one job
    evolverank-simulate --dataset my_assay --sims 3        # only simulation 3
    evolverank-simulate --dataset my_assay --sims 1-5      # simulations 1..5
    evolverank-simulate --dataset my_assay --merge-only    # combine the per-sim files

Each simulation writes its own ``<dataset>.sim<N>.csv`` (race-free); ``merge``
combines them into ``<dataset>.csv``.
"""

import os
import argparse
import json

from . import io, collect
from .config import RunConfig
from .simulation import run_simulations
from .logs import log_path, tee_to_file, DEFAULT_OUT_ROOT
from .ranker import COMPARISONS, SCORES, TIE_RULES, AGGREGATORS
from .pairs import BUILDERS
from .tournaments import SCHEDULES
from .estimator import ESTIMATORS

_DEFAULT_DATA_ROOT = os.path.join("data", "dms")


def build_parser():
    p = argparse.ArgumentParser(
        prog="evolverank-simulate",
        description="Active-learning directed-evolution simulation on a DMS dataset.")
    p.add_argument("--dataset", required=True, help="dataset identifier (e.g. my_assay)")
    p.add_argument("--data-root", default=_DEFAULT_DATA_ROOT,
                   help="root with embeddings/ and labels/ (default: ./data/dms)")
    p.add_argument("--embeddings", default=None, help="override embeddings CSV path")
    p.add_argument("--labels", default=None, help="override labels CSV path")
    p.add_argument("--model-name", default="esm2_t48_15B_UR50D")

    p.add_argument("--pairs", default="without_repetition", choices=sorted(BUILDERS))
    p.add_argument("--comparison", default="two_sided", choices=COMPARISONS)
    p.add_argument("--score", default="proba", choices=SCORES)
    p.add_argument("--tie-rule", "--ties", dest="tie_rule", default="none",
                   choices=TIE_RULES,
                   help="tie handling: 'none' (decisive two_sided), "
                        "'disagreement' (one_sided+hard disagreement), or "
                        "'band' (winner below confidence threshold tau)")
    p.add_argument("--tau", type=float, default=0.6)
    p.add_argument("--tournament", default="swiss", choices=sorted(SCHEDULES))
    p.add_argument("--aggregator", default="bradley_terry", choices=AGGREGATORS)
    p.add_argument("--estimator", default="rf",
                   choices=ESTIMATORS,
                   help="pairwise classifier: rf (canonical), hist_gb, logreg, logreg_l2, mlp. The RF knobs below apply to rf only.")
    p.add_argument("--vote-weight", default="uniform", choices=("uniform", "margin"),
                   help="'uniform': every win counts 1 (the canonical setting). "
                        "'margin': a win counts |p_ij - p_ji|, so an undecided "
                        "comparison barely contributes.")
    p.add_argument("--sampling-factor", type=float, default=3.0,
                   help="sampling / two_stage: matches_per_item = int(factor*ln N) "
                        "(default 3; e.g. 4 for 4 ln N)")
    p.add_argument("--top-percent", type=float, default=10.0,
                   help="sampling_two_stage: stage-2 exhaustive play-off over the top %%")

    # --- estimator (random forest) regularisation; None = keep the canonical value ---
    p.add_argument("--n-estimators", type=int, default=None)
    p.add_argument("--max-depth", type=int, default=None,
                   help="RF max_depth (canonical: unlimited)")
    p.add_argument("--min-samples-leaf", type=int, default=None,
                   help="RF min_samples_leaf (canonical: 1)")
    p.add_argument("--max-features", default=None,
                   help="RF max_features: 'none' (all features, the canonical "
                        "setting), 'sqrt', 'log2', or a float fraction")

    p.add_argument("--num-simulations", type=int, default=10)
    p.add_argument("--num-iterations", type=int, default=10)
    p.add_argument("--num-mutants-per-round", type=int, default=16)
    p.add_argument("--initial-variants-file", default=None,
                   help="JSON list of exact initial variant IDs; preserves order and duplicates, "
                        "does not append WT. Use a separate file per replicate.")
    p.add_argument("--final-round", type=int, default=16)
    p.add_argument("--measured-var", default="activity")
    p.add_argument("--recall-k", type=int, default=16)
    p.add_argument("--seed", type=int, default=42,
                   help="run identifier seed (campaign replicates are seeded by simulation index)")
    p.add_argument("--chunk-size", type=int, default=100,
                   help="pairs-per-block for the tournament (pure batching, does not "
                        "change results); lower it to cap round_robin memory on big pools")

    p.add_argument("--sims", default="all",
                   help="which simulations to run: 'all' (default), or '3', '1-5', '1,3,5'. "
                        "Run single sims as separate jobs to parallelise.")
    p.add_argument("--merge-only", action="store_true",
                   help="do not run; just merge existing <dataset>.simN.csv into <dataset>.csv")
    p.add_argument("--no-merge", action="store_true",
                   help="after running, do not merge (combine later with --merge-only)")

    p.add_argument("--output-root", default=collect.DEFAULT_OUTPUT_ROOT)
    p.add_argument("--out-root", default=DEFAULT_OUT_ROOT,
                   help="root for per-run .log files (mirrors output/)")
    p.add_argument("--no-save", action="store_true", help="run but do not write files")
    return p


def parse_sims(spec, num_simulations):
    """'all' | '3' | '1-5' | '1,3,5' -> list of simulation ids."""
    if spec == "all":
        return list(range(1, num_simulations + 1))
    ids = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            ids += list(range(int(a), int(b) + 1))
        else:
            ids.append(int(part))
    return ids


# The RF hyper-parameter flags, and the estimator they belong to.
_RF_KNOBS = ("n_estimators", "max_depth", "min_samples_leaf", "max_features")


def _estimator_params(args):
    """Build random-forest parameter dict from explicit CLI overrides.

    Warns if RF-specific flags are passed alongside another estimator type.
    """
    from .estimator import _DEFAULTS
    given = [k for k in _RF_KNOBS if getattr(args, k, None) is not None]
    if given and args.estimator != "rf":
        print(f"[warn] {', '.join('--' + g.replace('_', '-') for g in given)} "
              f"only affect --estimator rf; --estimator {args.estimator} uses its "
              f"own defaults and will ignore them (they still enter the run hash).")
    p = dict(_DEFAULTS)
    if args.n_estimators is not None:
        p["n_estimators"] = args.n_estimators
    if args.max_depth is not None:
        p["max_depth"] = args.max_depth
    if args.min_samples_leaf is not None:
        p["min_samples_leaf"] = args.min_samples_leaf
    if args.max_features is not None:
        mf = args.max_features.strip()
        mf_low = mf.lower()
        if mf_low in ("none", "all"):
            mf = None
        elif mf_low in ("sqrt", "log2"):
            mf = mf_low
        else:
            mf = float(mf)
        p["max_features"] = mf
    return p


def _load_initial_variants(path):
    if path is None:
        return None
    with open(path) as handle:
        variants = json.load(handle)
    if (not isinstance(variants, list) or not variants
            or any(not isinstance(v, str) or not v for v in variants)):
        raise ValueError("initial variants file must contain a non-empty JSON list of variant IDs")
    return variants


def _make_cfg(args, emb_file, lab_file):
    return RunConfig(
        dataset=args.dataset, model_name=args.model_name,
        pairs=args.pairs, comparison=args.comparison, score=args.score,
        tau=args.tau, tournament=args.tournament, aggregator=args.aggregator,
        tie_rule=args.tie_rule, vote_weight=args.vote_weight,
        estimator_type=args.estimator,
        sampling_factor=args.sampling_factor, top_percent=args.top_percent,
        estimator_params=_estimator_params(args),
        num_simulations=args.num_simulations, num_iterations=args.num_iterations,
        num_mutants_per_round=args.num_mutants_per_round, final_round=args.final_round,
        measured_var=args.measured_var, recall_k=args.recall_k, seed=args.seed,
        initial_variants=_load_initial_variants(args.initial_variants_file),
        chunk_size=args.chunk_size,
        embeddings_path=emb_file, labels_path=lab_file,
    ).stamp()


def main(argv=None):
    args = build_parser().parse_args(argv)

    default_emb, default_lab = io.resolve_dms_paths(args.data_root, args.dataset, args.model_name)
    emb_file = args.embeddings if args.embeddings is not None else default_emb
    lab_file = args.labels if args.labels is not None else default_lab
    cfg = _make_cfg(args, emb_file, lab_file)

    # merge-only: combine the per-simulation files, no computation
    if args.merge_only:
        run_dir = os.path.join(args.output_root, "dms_results", cfg.dir_name())
        if not os.path.isdir(run_dir):
            raise SystemExit(f"No run directory found to merge: {run_dir}")
        merged = collect.merge_simulations(run_dir, cfg)
        if merged is None:
            raise SystemExit(f"No per-simulation CSVs found in {run_dir}")
        print("merged:", merged)
        return

    sim_ids = parse_sims(args.sims, cfg.num_simulations)
    if not sim_ids:
        raise SystemExit(f"No simulation IDs selected by --sims={args.sims!r}")
    all_mode = sorted(sim_ids) == list(range(1, cfg.num_simulations + 1))

    embeddings, labels = io.load_dms(emb_file, lab_file, activity_col=args.measured_var)

    def _run_and_summarize():
        print(f"=== simulate {cfg.dataset}  [{cfg.slug()}]  sims={sim_ids} "
              f"x {cfg.num_iterations} rounds ===")
        if args.no_save:
            df = run_simulations(embeddings, labels, cfg, sim_ids)
        else:
            run_dir = collect.init_run(cfg, output_root=args.output_root)
            print(f"writing per-simulation files in {run_dir}")

            def _on_sim(df_sim, i):
                p = collect.write_simulation(run_dir, cfg, df_sim, i)
                print(f"[saved] simulation {i} -> {os.path.basename(p)}", flush=True)

            df = run_simulations(embeddings, labels, cfg, sim_ids, on_simulation=_on_sim)
            # merge only when this job ran the whole set; for subset jobs merge later
            if all_mode and not args.no_merge:
                collect.merge_simulations(run_dir, cfg)

        if not df.empty and cfg.num_iterations > 0:
            last = df[df["round_num"] == df["round_num"].max()]
            rk = f"recall@{cfg.recall_k}"
            print(f"\nLast round (mean over {len(sim_ids)} sim(s)): "
                  f"{rk}={last[rk].mean():.3f}, "
                  f"ndcg@{cfg.recall_k}={last[f'ndcg@{cfg.recall_k}'].mean():.3f}, "
                  f"max_activity_so_far={last['max_activity_so_far'].mean():.3f}, "
                  f"spearman={last['spearman'].mean():.3f}")

    if args.no_save:
        _run_and_summarize()
    else:
        tag = "" if all_mode else ".sim" + str(args.sims).replace(",", "_")
        lp = log_path(cfg, out_root=args.out_root, tag=tag)
        with tee_to_file(lp):
            print(f"log -> {lp}")
            _run_and_summarize()
        print(f"log: {lp}")


if __name__ == "__main__":
    main()
