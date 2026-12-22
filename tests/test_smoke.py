"""Self-contained smoke tests for EvolveRank on synthetic data.

Run: python3 tests/test_smoke.py
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evolverank import rank, validate_config   # noqa: E402

ok = True
def check(name, cond, extra=""):
    global ok
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")
    ok = ok and cond


def make_pool(n=60, d=12, noise=0.6, seed=0):
    """A pool of variants with ONE latent linear activity direction.

    The ranked pool is the full candidate pool, which is how the method
    is actually used; this keeps the discrimination check below unambiguous.
    """
    rng = np.random.default_rng(seed)
    w = rng.normal(size=d)
    X = rng.normal(size=(n, d))
    a = X @ w + rng.normal(scale=noise, size=n)
    idx = [f"V{i}" for i in range(n)]
    return pd.DataFrame(X, index=idx), pd.Series(a, index=idx)


def rank_pool(cfg, emb, act, seed=42):
    res = rank(emb, act.values, emb, seed=seed, **cfg)
    return res.set_index("variant")["score"].reindex(emb.index).values


emb, act = make_pool()

print("== every configuration runs end-to-end (finite, correctly shaped) ==")
configs = {
    "default (swiss + bradley_terry)": dict(),
    "round_robin + bradley_terry": dict(tournament="round_robin", aggregator="bradley_terry"),
    "round_robin + wins": dict(tournament="round_robin", aggregator="wins"),
    "swiss + wins": dict(tournament="swiss", aggregator="wins"),
    "sampling + bradley_terry": dict(tournament="sampling", aggregator="bradley_terry"),
    "sampling_two_stage + bradley_terry": dict(tournament="sampling_two_stage"),
    "one_sided+hard + davidson": dict(tournament="round_robin", aggregator="davidson",
                                      comparison="one_sided", score="hard"),
    "two_sided+band + davidson": dict(tournament="round_robin", aggregator="davidson",
                                      tie_rule="band", tau=0.6),
    "with_repetition pairs": dict(pairs="with_repetition", tournament="round_robin"),
    "with_difference pairs": dict(pairs="with_difference", tournament="round_robin"),
}
for name, cfg in configs.items():
    s = rank_pool(cfg, emb, act)
    rho, _ = spearmanr(s, act.values)             # printed for information only
    print(f"      rho={rho:+.3f}  <- {name}")
    check(name + " runs (finite, full length)",
          len(s) == len(emb) and np.all(np.isfinite(s)))

print("\n== DISCRIMINATION: real labels rank the signal, shuffled labels do not ==")
s_real = rank_pool(dict(), emb, act)
rho_real, _ = spearmanr(s_real, act.values)
act_shuf = act.copy()
act_shuf[:] = np.random.default_rng(5).permutation(act.values)   # break variant<->activity
s_bad = rank_pool(dict(), emb, act_shuf)
rho_bad, _ = spearmanr(s_bad, act.values)
print(f"      rho_real={rho_real:.3f}  rho_shuffled={rho_bad:.3f}")
check("real-label model ranks the signal (rho>0.8)", rho_real > 0.8, f"rho={rho_real:.3f}")
check("shuffled-label model does not (|rho|<0.4)", abs(rho_bad) < 0.4, f"rho={rho_bad:.3f}")
check("clear margin real vs shuffled (>0.5)", rho_real - abs(rho_bad) > 0.5)
rho_rand, _ = spearmanr(np.random.default_rng(1).normal(size=len(act)), act.values)
check("random scores do not discriminate (|rho|<0.4)", abs(rho_rand) < 0.4, f"rho={rho_rand:.3f}")

print("\n== cross-config agreement (same data, different schedule) ==")
s_swiss = rank_pool(dict(tournament="swiss"), emb, act)
s_rr = rank_pool(dict(tournament="round_robin"), emb, act)
rho_cc, _ = spearmanr(s_swiss, s_rr)
check("swiss and round_robin broadly agree (>0.7)", rho_cc > 0.7, f"rho={rho_cc:.3f}")

print("\n== determinism (same seed -> identical ranking) ==")
check("default reproducible",
      rank(emb, act.values, emb, seed=7).equals(rank(emb, act.values, emb, seed=7)))

print("\n== output shape ==")
r = rank(emb, act.values, emb)
check("columns are rank/variant/score", list(r.columns) == ["rank", "variant", "score"])
check("one row per variant", len(r) == len(emb))
check("rank is 1..N contiguous", list(r["rank"]) == list(range(1, len(r) + 1)))

print("\n== invalid configurations are rejected ==")
def rejects(**kw):
    try:
        validate_config(**kw)
        return False
    except ValueError:
        return True

base = dict(pairs="without_repetition", comparison="two_sided", score="proba",
            tie_rule="none", tournament="swiss", aggregator="bradley_terry")
def cfg(**over):
    c = dict(base); c.update(over); return c

check("two_sided + hard rejected", rejects(**cfg(score="hard")))
check("tie_rule=band + one_sided rejected", rejects(**cfg(comparison="one_sided", tie_rule="band")))
check("swiss + davidson rejected", rejects(**cfg(aggregator="davidson")))
check("swiss + one_sided rejected", rejects(**cfg(comparison="one_sided")))
check("davidson + round_robin allowed (warns, no raise)",
      not rejects(**cfg(tournament="round_robin", aggregator="davidson")))
check("unknown tournament rejected", rejects(**cfg(tournament="nope")))

print("\n" + ("ALL TESTS PASSED" if ok else "SOME TESTS FAILED"))
sys.exit(0 if ok else 1)
