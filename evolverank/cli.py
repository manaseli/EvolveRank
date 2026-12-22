"""Command-line interface: ``python -m evolverank`` / ``evolverank``.

Takes embeddings and labels as file arguments:

    evolverank \\
        --train-embeddings train_emb.csv --train-labels labels.csv \\
        --test-embeddings  test_emb.csv  --out ranking.csv \\
        --tournament swiss --aggregator bradley_terry
"""

import argparse

from . import io, filters
from .ranker import rank, COMPARISONS, SCORES, TIE_RULES, AGGREGATORS
from .pairs import BUILDERS
from .tournaments import SCHEDULES


def build_parser():
    p = argparse.ArgumentParser(
        prog="evolverank",
        description="Pairwise learning-to-rank of protein variants from PLM embeddings.")
    p.add_argument("--train-embeddings", required=True, help="embeddings CSV (index = variant)")
    p.add_argument("--train-labels", required=True, help="labels CSV (variant + activity columns)")
    p.add_argument("--test-embeddings", required=True, help="embeddings CSV of variants to rank")
    p.add_argument("--variant-col", default="variant")
    p.add_argument("--activity-col", default="activity")

    p.add_argument("--pairs", default="without_repetition", choices=sorted(BUILDERS))
    p.add_argument("--comparison", default="two_sided", choices=COMPARISONS)
    p.add_argument("--score", default="proba", choices=SCORES)
    p.add_argument("--tie-rule", "--ties", dest="tie_rule", default="none",
                   choices=TIE_RULES, help="none | disagreement | band")
    p.add_argument("--tau", type=float, default=0.6, help="confidence band for tie_rule='band'")
    p.add_argument("--tournament", default="swiss", choices=sorted(SCHEDULES))
    p.add_argument("--aggregator", default="bradley_terry", choices=AGGREGATORS)

    p.add_argument("--positions", default=None,
                   help="optional file of integer positions; keep only variants whose "
                        "every mutated position is listed")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--chunk-size", type=int, default=100)
    p.add_argument("--top", type=int, default=30, help="how many top rows to print")
    p.add_argument("--out", default=None, help="output CSV path")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    train_emb = io.load_embeddings(args.train_embeddings)
    labels = io.load_labels(args.train_labels)
    X_train, activity = io.align_train(train_emb, labels, args.variant_col, args.activity_col)

    if len(X_train) < 2:
        raise SystemExit("fewer than 2 aligned training variants")
    test_emb = io.load_embeddings(args.test_embeddings)
    if args.positions:
        allowed = filters.load_positions(args.positions)
        n = len(test_emb)
        test_emb = filters.keep_positions(test_emb, allowed)
        print(f"[filter] {len(allowed)} allowed positions; kept {len(test_emb)}/{n} test variants")
    if len(test_emb) < 2:
        raise SystemExit("fewer than 2 test variants to rank")

    result = rank(X_train, activity, test_emb,
                  pairs=args.pairs, comparison=args.comparison, score=args.score,
                  tie_rule=args.tie_rule, tau=args.tau, tournament=args.tournament,
                  aggregator=args.aggregator, seed=args.seed, chunk_size=args.chunk_size)

    print(result.head(args.top).to_string(index=False))
    if args.out:
        import os
        parent = os.path.dirname(os.path.abspath(args.out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        result.to_csv(args.out, index=False)
        print(f"saved {len(result)} rows to {args.out}")


if __name__ == "__main__":
    main()
