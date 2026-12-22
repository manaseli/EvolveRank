"""Tests for margin-weighted votes.

Run: python3 tests/test_vote_weight.py

`vote_weight='margin'` makes a win count |p_ij - p_ji| instead of 1, so a
comparison the model is unsure about barely contributes. Checks that the weights
really are the margins, that the uniform path is untouched, and that the
validation rejects combinations where there is no margin to weight by.
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evolverank import tournaments as T                     # noqa: E402
from evolverank import pairs as PM                          # noqa: E402
from evolverank.estimator import build_classifier           # noqa: E402
from evolverank.ranker import rank, validate_config         # noqa: E402

ok = True
def check(name, cond, extra=""):
    global ok
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")
    ok = ok and cond


rng = np.random.default_rng(0)
n, d = 70, 8
w = rng.normal(size=d)
X = rng.normal(size=(n, d))
act = X @ w + rng.normal(scale=0.4, size=n)
emb = pd.DataFrame(X, index=[f"V{i}" for i in range(n)])
Xp, yp = PM.without_repetition(X, act, seed=0)
mdl = build_classifier(); mdl.fit(Xp, yp)

print("== _coo honours weights ==")
W = T._coo(np.array([0, 1]), np.array([1, 0]), 3, weights=np.array([0.25, 0.75]))
check("weighted entries written", W[0, 1] == 0.25 and W[1, 0] == 0.75)
Wu = T._coo(np.array([0, 1]), np.array([1, 0]), 3)
check("default is still 1.0 per vote", Wu[0, 1] == 1.0 and Wu[1, 0] == 1.0)

print("\n== _judge_two_sided returns the margin ==")
I, J = np.array([0, 1, 2]), np.array([3, 4, 5])
won, marg = T._judge_two_sided(mdl, X, I, J, "concat", with_margin=True)
from evolverank import comparison as C                       # noqa: E402
r_ij = C.directed_raw(mdl, X, I, J, "concat", "proba")
r_ji = C.directed_raw(mdl, X, J, I, "concat", "proba")
check("margin == |r_ij - r_ji|", np.allclose(marg, np.abs(r_ij - r_ji)),
      extra=f"max|Δ|={np.max(np.abs(marg - np.abs(r_ij - r_ji))):.2e}")
check("winner unchanged by with_margin",
      np.array_equal(won, T._judge_two_sided(mdl, X, I, J, "concat")))

print("\n== swiss: uniform path is untouched, margin path differs ==")
Wu = T.swiss(mdl, X, feature_kind="concat", seed=3)
Wu2 = T.swiss(mdl, X, feature_kind="concat", seed=3, vote_weight="uniform")
check("uniform == default (unchanged)", (Wu != Wu2).nnz == 0)
Wm = T.swiss(mdl, X, feature_kind="concat", seed=3, vote_weight="margin")
# Every nonzero margin cell must be a subset of the uniform win cells
# (an exact probability tie r_ij == r_ji yields margin 0.0 and is omitted from Wm.nonzero()).
u_pairs = set(zip(Wu.nonzero()[0].tolist(), Wu.nonzero()[1].tolist()))
m_pairs = set(zip(Wm.nonzero()[0].tolist(), Wm.nonzero()[1].tolist()))
check("margin win pairs subset of uniform win pairs", m_pairs <= u_pairs and len(m_pairs) > 0)
# Check per-vote margin weights before sparse summation across rematches.
log = []
T.swiss(mdl, X, feature_kind="concat", seed=3, pair_log=log)
bi = np.concatenate([p[0] for p in log]); bj = np.concatenate([p[1] for p in log])
_, per_vote = T._judge_two_sided(mdl, X, bi, bj, "concat", with_margin=True)
check("per-vote margins lie in [0, 1]",
      per_vote.min() >= 0.0 and per_vote.max() <= 1.0,
      extra=f"min={per_vote.min():.3f} max={per_vote.max():.3f} mean={per_vote.mean():.3f}")
check("per-vote margins are not all 1 (weighting actually varies)",
      not np.allclose(per_vote, 1.0))
check("uniform cells are whole numbers (1 per play)",
      np.allclose(Wu.data, np.round(Wu.data)))
check("margin cell total == sum of per-vote margins",
      abs(Wm.sum() - per_vote.sum()) < 1e-4,
      extra=f"{Wm.sum():.3f} vs {per_vote.sum():.3f}")
check("weighted total < unweighted total (undecided votes shrink)",
      Wm.sum() < Wu.sum(), extra=f"{Wm.sum():.1f} vs {Wu.sum():.1f}")

print("\n== end-to-end rank() ==")
ru = rank(emb, act, emb, estimator=build_classifier(), seed=42)
rm = rank(emb, act, emb, estimator=build_classifier(), seed=42, vote_weight="margin")
check("both rank every variant", len(ru) == n and len(rm) == n)
check("weighting changes the ranking", not ru["variant"].equals(rm["variant"]))
rm2 = rank(emb, act, emb, estimator=build_classifier(), seed=42, vote_weight="margin")
check("margin run is deterministic", rm.equals(rm2))

print("\n== validation ==")
def acc(**kw):
    base = dict(pairs="without_repetition", comparison="two_sided", score="proba",
                tie_rule="none", tournament="swiss", aggregator="bradley_terry",
                vote_weight="margin")
    base.update(kw)
    try:
        validate_config(**base); return True
    except ValueError:
        return False
check("swiss + margin allowed", acc())
check("sampling + margin allowed", acc(tournament="sampling"))
check("round_robin + margin rejected", not acc(tournament="round_robin"))
check("one_sided + margin rejected", not acc(comparison="one_sided", score="hard"))
check("unknown vote_weight rejected", not acc(vote_weight="nonsense"))
check("uniform default allowed", acc(vote_weight="uniform"))

print("\n" + ("ALL VOTE-WEIGHT TESTS PASSED" if ok else "SOME TESTS FAILED"))
sys.exit(0 if ok else 1)
