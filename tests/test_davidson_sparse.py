"""Tests for tie-aware swiss + sparse Davidson.

Run: python3 tests/test_davidson_sparse.py

Key correctness check: on a FULL round-robin, davidson_sparse (reading an explicit
tie matrix) must give the SAME scores as the dense davidson (reading ties from
matrix zeros). Plus end-to-end swiss+one_sided+davidson, and a guard that the
canonical two_sided swiss path is unchanged (still returns a single matrix).
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evolverank import aggregators as A            # noqa: E402
from evolverank import tournaments as T            # noqa: E402
from evolverank.ranker import rank, validate_config   # noqa: E402

ok = True
def check(name, cond, extra=""):
    global ok
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")
    ok = ok and cond


print("== davidson_sparse reduces to dense davidson on a full round-robin ==")
rng = np.random.default_rng(0)
N = 40
# outcomes from a latent strength (well-separated scores, plus genuine ties when
# strengths are close) -- a single source of truth for every unordered pair.
strength = np.sort(rng.normal(size=N))[::-1]
dense = np.zeros((N, N), dtype=float)
Wi, Wj, Ti, Tj = [], [], [], []
for i in range(N):
    for j in range(i + 1, N):
        gap = strength[i] - strength[j]
        if abs(gap) < 0.15:            # close -> tie: dense (0,0), sparse in T
            Ti.append(i); Tj.append(j)
        elif gap > 0:                  # i stronger -> i wins
            dense[i, j] = 1.0
            Wi.append(i); Wj.append(j)
        else:                          # j stronger -> j wins
            dense[j, i] = 1.0
            Wi.append(j); Wj.append(i)
W = sp.coo_matrix((np.ones(len(Wi)), (Wi, Wj)), shape=(N, N)).tocsr()
Tm = sp.coo_matrix((np.ones(len(Ti)), (Ti, Tj)), shape=(N, N)).tocsr()

s_dense = A.davidson(dense)
s_sparse = A.davidson_sparse(W, Tm)
# both are normalised to mean 1; compare directly
md = np.max(np.abs(s_dense - s_sparse))
check("sparse == dense scores (full round-robin)", md < 1e-5, extra=f"max|Δ|={md:.2e}")
# Verify every pair separated beyond numerical tolerance preserves ordering.
TOL = 1e-5
diff = s_dense[:, None] - s_dense[None, :]
sep = np.abs(diff) > TOL
same_order = (np.sign(s_dense[:, None] - s_dense[None, :])
              == np.sign(s_sparse[:, None] - s_sparse[None, :]))
viol = int(np.sum(sep & ~same_order))
check("sparse preserves order of all well-separated pairs", viol == 0,
      extra=f"violations={viol}")

print("\n== one-sided outcome mapping: (1,0)->i, (0,1)->j, (0,0)&(1,1)->tie ==")
class _StubModel:
    """Returns queued predict() outputs so the directed outcome is controlled."""
    def __init__(self, seq):
        self.seq = [np.asarray(s, dtype=float) for s in seq]; self.k = 0
    def predict(self, X):
        v = self.seq[self.k]; self.k += 1; return v
# directed_raw is called I-beats-J first, then J-beats-I:
#   r_ij = [1,0,0,1], r_ji = [0,1,0,1]  -> outcomes [+1, -1, 0, 0]
stub = _StubModel([[1, 0, 0, 1], [0, 1, 0, 1]])
emb2 = np.zeros((2, 3))
out = T._judge_one_sided(stub, emb2, np.array([0, 0, 0, 0]), np.array([1, 1, 1, 1]),
                         "concat", "hard")
check("outcome mapping correct (incl. (1,1) and (0,0) -> tie)",
      list(out) == [1, -1, 0, 0], extra=f"{list(out)}")

print("\n== davidson_sparse with no ties == bradley_terry_sparse-like (sanity) ==")
# with zero ties it should still produce a sensible, finite, positive score vector
s2 = A.davidson_sparse(W, None)
check("no-tie davidson_sparse finite & positive", np.all(np.isfinite(s2)) and np.all(s2 > 0))


def make_dms(n=60, d=8, seed=1):
    r = np.random.default_rng(seed)
    w = r.normal(size=d)
    X = r.normal(size=(n, d))
    a = X @ w + r.normal(scale=0.3, size=n)
    idx = [f"V{i}" for i in range(n)]
    emb = pd.DataFrame(X, index=idx)
    return emb, a, idx


print("\n== swiss tie-aware returns (W, T); two_sided swiss returns one matrix ==")
emb, act, idx = make_dms()
from evolverank.estimator import build_classifier      # noqa: E402
from evolverank import pairs as PM                      # noqa: E402
Xp, yp = PM.BUILDERS["with_repetition"](emb.to_numpy(), act, seed=0)
mdl = build_classifier(); mdl.fit(Xp, yp)

out_two = T.swiss(mdl, emb.to_numpy(), feature_kind="concat", comparison_mode="two_sided",
                  score="proba", seed=3)
check("two_sided swiss returns a single sparse matrix", sp.issparse(out_two))
out_one = T.swiss(mdl, emb.to_numpy(), feature_kind="concat", comparison_mode="one_sided",
                  score="hard", seed=3)
check("one_sided swiss returns a (W, T) tuple",
      isinstance(out_one, tuple) and len(out_one) == 2
      and sp.issparse(out_one[0]) and sp.issparse(out_one[1]))
Wn, Tn = out_one
check("one_sided swiss returns non-negative tie counts", Wn.nnz > 0 and Tn.nnz >= 0)
print(f"    (recorded wins nnz={Wn.nnz}, ties nnz={Tn.nnz})")
# Also verify a tie-producing confidence-band Swiss run produces non-zero ties
out_band = T.swiss(mdl, emb.to_numpy(), feature_kind="concat", comparison_mode="two_sided",
                   score="proba", ties="band", tau=0.95, seed=3)
check("band swiss records non-zero ties at tau=0.95",
      isinstance(out_band, tuple) and out_band[1].nnz > 0,
      extra=f"ties nnz={out_band[1].nnz}")


print("\n== end-to-end rank(): swiss + one_sided + hard + davidson ==")
rk = rank(emb, act, emb, pairs="with_repetition", comparison="one_sided",
          score="hard", tie_rule="disagreement", tournament="swiss", aggregator="davidson",
          estimator=build_classifier(), seed=42)
check("ranking has all variants, sorted, unique ranks",
      len(rk) == len(idx) and list(rk["rank"]) == list(range(1, len(idx) + 1)))
check("scores are finite", np.all(np.isfinite(rk["score"].to_numpy())))
# determinism
rk2 = rank(emb, act, emb, pairs="with_repetition", comparison="one_sided",
           score="hard", tie_rule="disagreement", tournament="swiss", aggregator="davidson",
           estimator=build_classifier(), seed=42)
check("same seed -> identical ranking", rk.equals(rk2))


print("\n== validate_config checks ==")
def accepts(**kw):
    base = dict(pairs="with_repetition", comparison="one_sided", score="hard",
                tie_rule="disagreement", tournament="swiss", aggregator="davidson")
    base.update(kw)
    try:
        validate_config(**base); return True
    except ValueError:
        return False
check("swiss+one_sided+hard+davidson allowed", accepts())
check("swiss+one_sided+proba rejected", not accepts(score="proba", tie_rule="none", aggregator="bradley_terry"))
check("sampling+one_sided+hard+davidson allowed",
      accepts(tournament="sampling"))
check("two_stage+band+davidson allowed", accepts(
    tournament="sampling_two_stage", comparison="two_sided", score="proba",
    tie_rule="band"))
check("swiss+two_sided+proba+bradley allowed",
      accepts(comparison="two_sided", score="proba", tie_rule="none",
              aggregator="bradley_terry"))
check("round_robin+one_sided+hard+davidson allowed",
      accepts(tournament="round_robin"))

print("\n" + ("ALL DAVIDSON TESTS PASSED" if ok else "SOME TESTS FAILED"))
sys.exit(0 if ok else 1)
