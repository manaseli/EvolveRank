"""Tests for the active-learning campaign + metrics + persistence.

Run: python3 tests/test_simulation.py
Synthetic DMS-like data (so this is self-contained); checks the campaign's
structure, behaviour, determinism and saving, plus unit-tests the metrics
against hand-computed values.
"""
import os
import sys
import tempfile
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evolverank import RunConfig, directed_evolution, save_run        # noqa: E402
from evolverank.simulation import _ORIG_COLUMNS                        # noqa: E402
from evolverank import metrics as M                                    # noqa: E402

ok = True
def check(name, cond, extra=""):
    global ok
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")
    ok = ok and cond


def make_dms(n=55, d=10, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=d)
    X = rng.normal(size=(n, d))
    a = X @ w + rng.normal(scale=0.4, size=n)
    scaled = (a - a.min()) / (a.max() - a.min())
    binary = (scaled > 0.8).astype(int)
    idx = [f"V{i}" for i in range(n)]
    emb = pd.DataFrame(X, index=idx)
    labels = pd.DataFrame({"variant": idx, "activity": a,
                           "activity_scaled": scaled, "activity_binary": binary})
    return emb, labels


def cfg(**over):
    base = dict(dataset="synthetic", num_simulations=2, num_iterations=4,
                num_mutants_per_round=6, final_round=7, recall_k=16,
                tournament="round_robin", seed=42)
    base.update(over)
    return RunConfig(**base)


emb, labels = make_dms()

print("== campaign runs and has the expected shape ==")
df = directed_evolution(emb, labels, cfg())
expected_cols = set(_ORIG_COLUMNS) | {
    "recall@16", "ndcg@16", "auroc", "spearman", "kendall_tau",
    "found_top1", "uniqpos",
    "precision@16_top1pct", "precision@16_top5pct", "precision@16_top10pct",
    "max_activity_so_far", "mean_activity_selected",
    "pairs", "comparison", "score", "tie_rule", "tournament", "aggregator", "dataset"}
check("all expected columns present", expected_cols <= set(df.columns),
      extra=str(sorted(expected_cols - set(df.columns))))
check("row count = sims*(rounds+1)", len(df) == 2 * (4 + 1))
check("round 0 has no train_error", df[df.round_num == 0]["train_error"].isna().all())
check("rounds>=1 have finite train_error",
      np.all(np.isfinite(df[df.round_num >= 1]["train_error"].astype(float))))

print("\n== campaign behaves sensibly ==")
for sim in df.simulation_num.unique():
    s = df[(df.simulation_num == sim) & (df.round_num >= 1)]
    msf = s["max_activity_so_far"].astype(float).values
    check(f"sim {sim}: max_activity_so_far non-decreasing", np.all(np.diff(msf) >= -1e-9))
last = df[df.round_num == df.round_num.max()]
check("recall@16 in [0,1]", last["recall@16"].between(0, 1).all())
check("campaign finds high activity by the end (mean max_activity_so_far>0.8)",
      last["max_activity_so_far"].astype(float).mean() > 0.8,
      extra=f"{last['max_activity_so_far'].astype(float).mean():.3f}")

print("\n== determinism ==")
df2 = directed_evolution(emb, labels, cfg())
check("same seed -> identical campaign", df.equals(df2))

print("\n== default (swiss) tournament also runs ==")
dsw = directed_evolution(emb, labels, cfg(tournament="swiss", num_simulations=1))
check("swiss campaign runs", len(dsw) == 1 * (4 + 1) and dsw["recall@16"].iloc[-1] >= 0)

print("\n== persistence (per-dataset csv/config + rebuildable index) ==")
from evolverank.collect import rebuild_index                           # noqa: E402
with tempfile.TemporaryDirectory() as tmp:
    c = cfg()
    run_dir = save_run(df, c, output_root=tmp)
    check("result csv written", os.path.exists(os.path.join(run_dir, "synthetic.csv")))
    check("per-dataset config written",
          os.path.exists(os.path.join(run_dir, "synthetic.config.json")))
    check("per-run index row written",
          os.path.exists(os.path.join(tmp, "runs_index.d", f"{c.hash()}__synthetic.csv")))
    rebuild_index(tmp)
    check("runs_index.csv rebuilt", os.path.exists(os.path.join(tmp, "runs_index.csv")))
    reloaded = RunConfig.from_json(os.path.join(run_dir, "synthetic.config.json"))
    check("config round-trips", reloaded.dir_name() == c.dir_name())
    check("dir name = slug__hash", run_dir.endswith(c.slug() + "__" + c.hash()))
    # a second dataset shares the same config folder (dataset not in the hash)
    c2 = cfg(dataset="synthetic2")
    check("different dataset -> same config dir", c2.dir_name() == c.dir_name())

print("\n== metric unit tests (hand-computed) ==")
# perfect ranking: scores == activity
act = np.array([0.1, 0.9, 0.5, 0.7, 0.3])
check("recall@2 perfect = 1.0", M.recall_at_k(act, act, 2) == 1.0)
check("ndcg@5 perfect = 1.0", abs(M.ndcg_at_k(act, act, 5) - 1.0) < 1e-9)
# reversed ranking: worst possible
check("recall@2 reversed = 0.0", M.recall_at_k(-act, act, 2) == 0.0)
# known overlap 0.5: true top-2 = {1,3}; predicted top-2 = {1,4} -> overlap {1} -> 0.5
sc = np.array([0, 10, 0, 1, 9])
check("recall@2 overlap = 0.5", M.recall_at_k(sc, act, 2) == 0.5,
      extra=f"{M.recall_at_k(sc, act, 2)}")
# auroc: perfect separation
yb = np.array([0, 1, 0, 1, 0])
check("auroc perfect = 1.0", M.auroc(act, yb) == 1.0)
check("auroc reversed = 0.0", M.auroc(-act, yb) == 0.0)
# precision@2 vs true top-40% ({1,3}); predicted top-2 = {1,4} -> 0.5
check("precision@2 top40pct = 0.5", M.precision_at_k_top_percent(sc, act, 2, 40) == 0.5,
      extra=f"{M.precision_at_k_top_percent(sc, act, 2, 40)}")
# found_top1: best is idx1; in predicted top-2?
check("found_top1 present = 1.0", M.found_top1(act, act, 2) == 1.0)
check("found_top1 absent = 0.0", M.found_top1(-act, act, 2) == 0.0)
# unique positions
check("uniqpos counts distinct positions",
      M.unique_positions(["S16A_T30A", "S16C", "WT"]) == 2,
      extra=f"{M.unique_positions(['S16A_T30A', 'S16C', 'WT'])}")

print("\n== first_round: benchmark rule over the sorted universe ==")
import random as _random                                             # noqa: E402
from evolverank.simulation import first_round                         # noqa: E402
vs = [f"V{i}" for i in range(60)]
# the draw is np.random.seed(sim)+choice over the ALPHABETICALLY-SORTED non-WT
# universe (equals the benchmark's RandomState(sim).choice(N,96)[:k]).
pool = sorted(v for v in vs if v != "WT")
np.random.seed(3)
expect = list(np.random.choice(np.asarray(pool, dtype=object), size=6, replace=False))
got_no_wt = first_round(vs, 6, "random", 3)
check("first_round omits WT when absent from pool", got_no_wt == expect)
got_with_wt = first_round(["WT"] + vs, 6, "random", 3)
check("first_round with WT picks same variants and appends WT last",
      got_with_wt[:-1] == expect and got_with_wt[-1] == "WT")
check("different sim_id -> different first-round pick",
      first_round(vs, 6, "random", 1) != first_round(vs, 6, "random", 2))
# First-round draw depends only on the variant set, not input ordering.
shuffled = vs[:]; _random.Random(0).shuffle(shuffled)
check("first_round is order-independent (same set -> same draw)",
      first_round(vs, 6, "random", 3) == first_round(shuffled, 6, "random", 3))

# Unit checks for tied AUROC, isolated sparse BT items, string estimator lookup, and RunConfig.stamp()
check("auroc on constant tied scores == 0.5", M.auroc(np.ones(6), np.array([1, 1, 1, 0, 0, 0])) == 0.5)
from evolverank import rank as _rank, aggregators as _agg              # noqa: E402
import scipy.sparse as _sp                                             # noqa: E402
W_iso = _sp.coo_matrix(([1., 1., 1.], ([0, 0, 1], [1, 2, 2])), shape=(4, 4)).tocsr()
s_iso = _agg.bradley_terry_sparse(W_iso)
check("bradley_terry_sparse assigns 0.0 to isolated item", s_iso[3] == 0.0 and s_iso[0] > s_iso[1] > 0.0)
rk_str = _rank(emb.iloc[:15], labels["activity"].iloc[:15].to_numpy(), emb.iloc[15:30],
               estimator="logreg", seed=42)
check("rank() accepts string estimator name ('logreg')", len(rk_str) == 15)
c_unstamped = RunConfig(dataset="d")
c_stamped = RunConfig(dataset="d").stamp()
check("RunConfig.stamp() preserves hash()", c_unstamped.hash() == c_stamped.hash())

print("\n== per-simulation files + merge (parallelisable, partial survives) ==")
from evolverank.collect import init_run, write_simulation, merge_simulations   # noqa: E402
from evolverank import run_simulations                                          # noqa: E402
with tempfile.TemporaryDirectory() as tmp:
    c = cfg()
    run_dir = init_run(c, output_root=tmp)
    seen, partial = [], []
    def _cb(dfi, i):
        write_simulation(run_dir, c, dfi, i)
        seen.append(i)
        partial.append(len(pd.read_csv(os.path.join(run_dir, f"{c.dataset}.sim{i}.csv"))))
    full = run_simulations(emb, labels, c, list(range(1, c.num_simulations + 1)),
                           on_simulation=_cb)
    check("callback fires once per simulation", seen == list(range(1, c.num_simulations + 1)))
    check("each sim's own file holds its rows (partial survives)",
          all(p == c.num_iterations + 1 for p in partial))
    merged = merge_simulations(run_dir, c)
    mdf = pd.read_csv(merged)
    check("merged CSV has all simulations",
          len(mdf) == c.num_simulations * (c.num_iterations + 1))
    check("merged == batch df rows", len(mdf) == len(full))
    # a subset run executes only the requested simulations
    sub = run_simulations(emb, labels, c, [2, 4])
    check("subset run executes only requested sims",
          sorted(sub.simulation_num.unique().tolist()) == [2, 4])

print("\n" + ("ALL SIMULATION TESTS PASSED" if ok else "SOME TESTS FAILED"))
sys.exit(0 if ok else 1)
