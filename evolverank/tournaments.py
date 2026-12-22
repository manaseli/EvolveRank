"""Tournament schedules: which pairs are actually compared.

Every schedule returns a *vote matrix* that the aggregators turn into scores:

- ``round_robin``        : all N(N-1)/2 pairs; returns a dense ``numpy`` matrix and
                           is the only schedule that supports every comparator /
                           aggregator (including Davidson). Cost is O(N^2).
- ``swiss``              : adaptive Swiss-system pairing, ~3*ln(N) rounds.
- ``sampling``           : ~3*ln(N) random matches per item.
- ``sampling_two_stage`` : sampling, then an exhaustive play-off among the top
                           items by the first-stage score.

The sparse schedules (swiss / sampling / sampling_two_stage) judge each pair
with whichever comparator the configuration selects, and return sparse ``scipy``
matrices. When the comparator can call a pair a tie they return a ``(wins, ties)``
tuple rather than a single win matrix, so Davidson can read the ties explicitly;
otherwise they return the win matrix alone. Callers must handle both.
"""

import time
import math
import numpy as np
import scipy.sparse as sp

from . import comparison
from .aggregators import bradley_terry_sparse


# ---------------------------------------------------------------------------
# Dense full round-robin
# ---------------------------------------------------------------------------
def round_robin(model, embeddings, feature_kind="concat", comparison_mode="two_sided",
                score="proba", ties="none", tau=0.6, chunk_size=100, **_):
    """Compare every pair and return a dense N x N vote matrix (float32)."""
    t0 = time.time()
    emb = np.asarray(embeddings, dtype=float)
    N = emb.shape[0]
    M = np.zeros((N, N), dtype=np.float32)

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        I, J = [], []
        for i in range(start, end):
            j = np.arange(i + 1, N)
            I.extend([i] * len(j))
            J.extend(j.tolist())
        if not I:
            continue
        I = np.asarray(I)
        J = np.asarray(J)
        r_ij = comparison.directed_raw(model, emb, I, J, feature_kind, score)
        r_ji = comparison.directed_raw(model, emb, J, I, feature_kind, score)
        v_ij, v_ji = comparison.resolve_votes(r_ij, r_ji, comparison_mode, ties, tau)
        M[I, J] = v_ij
        M[J, I] = v_ji
    print(f"[round_robin] N={N}, {time.time() - t0:.2f}s")
    return M


# ---------------------------------------------------------------------------
# Sparse schedules (two-sided proba, winner only)
# ---------------------------------------------------------------------------
def _judge_two_sided(model, emb, I, J, feature_kind, with_margin=False):
    """Winner of each directed pair batch: True where i beats j.

    With ``with_margin`` it also returns ``|r_ij - r_ji|``, how decisively the
    winner won. That margin is twice the symmetrised confidence
    ``|P - 0.5|`` (with ``P = (r_ij + 1 - r_ji)/2``), so it is the natural
    weight for a vote: 0 when the model is undecided, 1 when it is certain.
    """
    r_ij = comparison.directed_raw(model, emb, I, J, feature_kind, "proba")
    r_ji = comparison.directed_raw(model, emb, J, I, feature_kind, "proba")
    won = comparison.two_sided_winner(r_ij, r_ji)
    return (won, np.abs(r_ij - r_ji)) if with_margin else won


def _judge_one_sided(model, emb, I, J, feature_kind, score):
    """Directed one-sided outcome per pair: +1 i wins, -1 j wins, 0 tie.

    A decisive result needs the two directed votes to agree on a winner
    (``[i|j]`` says i>j AND ``[j|i]`` does not say j>i, or vice versa). When they
    disagree -- both call a win (contradiction) or neither does -- it is a tie,
    which is what the Davidson aggregator reads. Intended for ``score='hard'``.
    """
    r_ij = comparison.directed_raw(model, emb, I, J, feature_kind, score)
    r_ji = comparison.directed_raw(model, emb, J, I, feature_kind, score)
    i_wins = (r_ij > 0.5) & (r_ji <= 0.5)
    j_wins = (r_ji > 0.5) & (r_ij <= 0.5)
    out = np.zeros(len(I), dtype=np.int8)
    out[i_wins] = 1
    out[j_wins] = -1
    return out


def _judge_single_direction(model, emb, I, J, feature_kind):
    """One probability evaluation per already-oriented match; 0.5 loses."""
    return comparison.directed_raw(model, emb, I, J, feature_kind, "proba") > 0.5


def _judge_pairs(model, emb, I, J, feature_kind, comparison_mode, score, ties, tau,
                 batch_size, vote_weight):
    """Judge every (I, J) pair in batches; used by the random schedules.

    Returns ``(win_rows, win_cols, weights, tie_i, tie_j, tie_aware)``:
    winner->loser index arrays, optional per-win margin weights, the recorded
    ties (empty unless tie-aware), and whether this was a tie-aware judging.
    Mirrors the swiss tie logic so sampling / two_stage behave identically.
    """
    band_mode = (ties == "band")
    tie_aware = (comparison_mode == "one_sided") or band_mode
    weighted = (vote_weight == "margin")
    wi, wj, wt, ti, tj = [], [], [], [], []
    for s in range(0, len(I), batch_size):
        e = min(s + batch_size, len(I))
        bi, bj = I[s:e], J[s:e]
        if tie_aware:
            out = (_judge_band(model, emb, bi, bj, feature_kind, tau) if band_mode
                   else _judge_one_sided(model, emb, bi, bj, feature_kind, score))
            iw, jw, tm = out > 0, out < 0, out == 0
            wi.append(np.concatenate([bi[iw], bj[jw]]))
            wj.append(np.concatenate([bj[iw], bi[jw]]))
            ti.append(bi[tm]); tj.append(bj[tm])
        elif weighted:
            won, m = _judge_two_sided(model, emb, bi, bj, feature_kind, with_margin=True)
            wi.append(np.where(won, bi, bj)); wj.append(np.where(won, bj, bi)); wt.append(m)
        else:
            won = _judge_two_sided(model, emb, bi, bj, feature_kind)
            wi.append(np.where(won, bi, bj)); wj.append(np.where(won, bj, bi))
    cat = lambda xs: (np.concatenate(xs) if xs else np.array([], dtype=np.int64))
    rows, cols = cat(wi), cat(wj)
    weights = cat(wt) if weighted else None
    return rows, cols, weights, (cat(ti) if tie_aware else None), \
        (cat(tj) if tie_aware else None), tie_aware


def _judge_band(model, emb, I, J, feature_kind, tau):
    """Two-sided confidence-band outcome: +1 i wins, -1 j wins, 0 tie.

    Decisive only if the winning direction's probability clears ``tau``; otherwise
    the pair falls inside the band around 0.5 and is a tie -- the Davidson-readable
    "two-sided tie". Uses ``predict_proba`` (band is undefined on hard 0/1).
    """
    r_ij = comparison.directed_raw(model, emb, I, J, feature_kind, "proba")
    r_ji = comparison.directed_raw(model, emb, J, I, feature_kind, "proba")
    i_wins = (r_ij > r_ji) & (r_ij > tau)
    j_wins = (r_ji > r_ij) & (r_ji > tau)
    out = np.zeros(len(I), dtype=np.int8)
    out[i_wins] = 1
    out[j_wins] = -1
    return out


def _coo(rows, cols, N, weights=None):
    """Sparse matrix of votes; each vote counts 1 unless ``weights`` says otherwise."""
    data = (np.ones(len(rows), dtype=np.float32) if weights is None
            else np.asarray(weights, dtype=np.float32))
    return sp.coo_matrix((data, (rows, cols)), shape=(N, N)).tocsr()


def swiss(model, embeddings, feature_kind="concat", comparison_mode="two_sided",
          score="proba", ties="none", tau=0.6, num_rounds=None, batch_size=50000,
          seed=42, pair_log=None, vote_weight="uniform", **_):
    """Swiss-system tournament; returns a sparse win matrix.

    With ``comparison_mode='two_sided'`` it judges each pairing two-sided with
    ``predict_proba`` and returns a single sparse win matrix. With
    ``comparison_mode='one_sided'`` it judges each pairing one-sided
    (``score='hard'``), records decisive wins and ties, and returns ``(W, T)``
    for Davidson aggregation; ties award 0.5 points to each side for pairing.

    ``single_direction`` instead randomly orients each match and uses just one
    probability evaluation (>0.5 wins, otherwise the second variant wins).
    Its separate RNG leaves the pairing RNG and global training RNG untouched.
    Orientations are drawn for the whole pass before batching, so batch size
    cannot change the result. ``pair_log`` records the evaluated orientations.
    """
    t0 = time.time()
    emb = np.asarray(embeddings, dtype=float)
    N = emb.shape[0]
    single_direction = (comparison_mode == "single_direction")
    if single_direction and (score != "proba" or ties != "none"
                             or vote_weight != "uniform"):
        raise ValueError(
            "single_direction requires score='proba', ties='none', "
            "vote_weight='uniform'.")
    band_mode = (ties == "band")                 # two-sided confidence-band ties
    tie_aware = (comparison_mode == "one_sided") or band_mode
    if N < 2:
        empty = sp.csr_matrix((N, N), dtype=np.float32)
        return (empty, empty) if tie_aware else empty

    # 3*ln(N) rounds: enough for the Swiss standings to separate the field,
    # while staying O(N log N) comparisons instead of round_robin's O(N^2).
    # Capped at N-1, the point beyond which every pair has already met.
    if num_rounds is None:
        num_rounds = int(3 * math.log(N))
    num_rounds = max(1, min(N - 1, num_rounds))
    rng = np.random.default_rng(seed)
    orientation_rng = (np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
                       if single_direction else None)

    points = np.zeros(N, dtype=float)
    played = set()                               # pairs already compared
    byes = set()                                 # items that have had a bye

    def pack(a, b):
        # One int per unordered pair, order-normalised, so membership tests in
        # `played` are O(1) without allocating a tuple per comparison.
        lo, hi = (a, b) if a < b else (b, a)
        return (int(lo) << 32) | int(hi)

    all_winners, all_losers, all_weights = [], [], []
    all_tie_i, all_tie_j = [], []
    weighted = (vote_weight == "margin")
    for r in range(num_rounds):
        if r == 0:
            order = list(rng.permutation(N))     # no standings yet
        else:
            # Sort by points descending, so items meet opponents of similar
            # strength -- that is what makes Swiss informative. `noise` breaks
            # ties randomly; without it, equal-point items would pair in index
            # order every round and keep meeting the same opponents.
            noise = rng.random(N)
            order = list(np.lexsort((noise, -points)))

        if len(order) % 2 == 1:                      # odd N -> one item sits out
            # Give the bye to the weakest item that has not had one yet, scanning
            # from the bottom of the standings. Spreading byes keeps any single
            # item from collecting free points. If everyone has had one, the
            # weakest takes another.
            bye_item = None
            for k in range(len(order) - 1, -1, -1):
                if order[k] not in byes:
                    bye_item = order.pop(k)
                    break
            if bye_item is None:
                bye_item = order.pop()
            byes.add(bye_item)
            points[bye_item] += 1                    # a bye scores as a win

        # Pair adjacent items in the standings: 1st vs 2nd, 3rd vs 4th, ...
        round_i, round_j = [], []
        m = len(order)                               # after any bye was popped
        k = 0
        while k + 1 < m:
            a, b = order[k], order[k + 1]
            if pack(a, b) in played and k + 2 < m:
                # Local O(1) rematch avoidance: swap with the adjacent neighbor in standings.
                order[k + 1], order[k + 2] = order[k + 2], order[k + 1]
                b = order[k + 1]
            round_i.append(a)
            round_j.append(b)
            played.add(pack(a, b))
            k += 2
        if not round_i:
            continue

        ri = np.asarray(round_i)
        rj = np.asarray(round_j)
        if single_direction:
            flip = orientation_rng.random(len(ri)) < 0.5
            ri, rj = np.where(flip, rj, ri), np.where(flip, ri, rj)
        for s in range(0, len(ri), batch_size):
            e = min(s + batch_size, len(ri))
            bi, bj = ri[s:e], rj[s:e]
            if pair_log is not None:
                pair_log.append((bi.copy(), bj.copy()))
            if tie_aware:
                out = (_judge_band(model, emb, bi, bj, feature_kind, tau) if band_mode
                       else _judge_one_sided(model, emb, bi, bj, feature_kind, score))
                iw, jw, tm = out > 0, out < 0, out == 0
                winners = np.concatenate([bi[iw], bj[jw]])
                losers = np.concatenate([bj[iw], bi[jw]])
                np.add.at(points, winners, 1.0)
                np.add.at(points, bi[tm], 0.5)
                np.add.at(points, bj[tm], 0.5)
                all_winners.append(winners)
                all_losers.append(losers)
                all_tie_i.append(bi[tm])
                all_tie_j.append(bj[tm])
            else:
                if single_direction:
                    i_wins = _judge_single_direction(model, emb, bi, bj, feature_kind)
                    margin = None
                elif weighted:
                    i_wins, margin = _judge_two_sided(model, emb, bi, bj,
                                                      feature_kind, with_margin=True)
                else:
                    i_wins = _judge_two_sided(model, emb, bi, bj, feature_kind)
                    margin = None
                winners = np.where(i_wins, bi, bj)
                losers = np.where(i_wins, bj, bi)
                # Keep Swiss pairing points unweighted so aggregation weights do not alter pairings.
                np.add.at(points, winners, 1.0)
                all_winners.append(winners)
                all_losers.append(losers)
                if weighted:
                    all_weights.append(margin)

    wins_i = np.concatenate(all_winners) if all_winners else np.array([], dtype=int)
    wins_j = np.concatenate(all_losers) if all_losers else np.array([], dtype=int)
    wts = np.concatenate(all_weights) if all_weights else None
    W = _coo(wins_i, wins_j, N, weights=wts)
    print(f"[swiss] N={N}, rounds={num_rounds}, mode={comparison_mode}, "
          f"{time.time() - t0:.2f}s")
    if tie_aware:
        tie_i = np.concatenate(all_tie_i) if all_tie_i else np.array([], dtype=int)
        tie_j = np.concatenate(all_tie_j) if all_tie_j else np.array([], dtype=int)
        T = _coo(tie_i, tie_j, N)
        return W, T
    return W


def sampling(model, embeddings, feature_kind="concat", matches_per_item=None,
             log_factor=3.0, batch_size=50000, seed=42, vote_weight="uniform",
             comparison_mode="two_sided", score="proba", ties="none", tau=0.6, **_):
    """Random round-robin: ~``log_factor``*ln(N) matches per item; sparse win matrix."""
    t0 = time.time()
    emb = np.asarray(embeddings, dtype=float)
    N = emb.shape[0]
    tie_aware = (comparison_mode == "one_sided") or (ties == "band")
    if N < 2:
        empty = sp.csr_matrix((N, N), dtype=np.float32)
        return (empty, empty) if tie_aware else empty

    if matches_per_item is None:
        matches_per_item = int(log_factor * math.log(N))
    matches_per_item = max(1, min(N - 1, matches_per_item))

    rng = np.random.default_rng(seed)
    mid = N // 2
    idx_i, idx_j = [], []
    for _r in range(matches_per_item):
        perm = rng.permutation(N)
        idx_i.append(perm[:mid])
        idx_j.append(perm[mid:2 * mid])
        if N % 2 == 1:                               # pair the lone item with a partner
            lonely = perm[-1]
            partner = perm[int(rng.integers(0, 2 * mid))]
            idx_i.append(np.array([lonely], dtype=perm.dtype))
            idx_j.append(np.array([partner], dtype=perm.dtype))
    idx_i = np.concatenate(idx_i)
    idx_j = np.concatenate(idx_j)

    rows, cols, wts, ti, tj, tie_aware = _judge_pairs(
        model, emb, idx_i, idx_j, feature_kind, comparison_mode, score, ties, tau,
        batch_size, vote_weight)
    W = _coo(rows, cols, N, weights=wts)
    print(f"[sampling] N={N}, matches_per_item={matches_per_item}, "
          f"mode={comparison_mode}/{ties}, {time.time() - t0:.2f}s")
    if tie_aware:
        return W, _coo(ti, tj, N)
    return W


def sampling_two_stage(model, embeddings, feature_kind="concat", top_percent=10,
                       log_factor=3.0, batch_size=50000, seed=42,
                       vote_weight="uniform", comparison_mode="two_sided",
                       score="proba", ties="none", tau=0.6, **_):
    """Sampling, then an exhaustive play-off among the top ``top_percent`` items.

    The first-stage ranking (used only to pick the top items) is a sparse
    Bradley-Terry fit over ``log_factor``*ln(N) matches per item; the returned
    matrix combines both stages for the final aggregation.
    """
    t0 = time.time()
    emb = np.asarray(embeddings, dtype=float)
    N = emb.shape[0]
    tie_aware = (comparison_mode == "one_sided") or (ties == "band")
    if N < 2:
        empty = sp.csr_matrix((N, N), dtype=np.float32)
        return (empty, empty) if tie_aware else empty

    res1 = sampling(model, emb, feature_kind, log_factor=log_factor,
                    batch_size=batch_size, seed=seed, vote_weight=vote_weight,
                    comparison_mode=comparison_mode, score=score, ties=ties, tau=tau)
    W1, T1 = res1 if tie_aware else (res1, None)
    # stage-1 ranking (item selection only) ignores ties -> plain BT on the wins
    stage1_scores = bradley_terry_sparse(W1)

    top_k = min(N, max(1, int(N * top_percent / 100)))
    top = np.argsort(stage1_scores)[-top_k:][::-1]
    ti, tj = np.triu_indices(top_k, k=1)
    cand_i, cand_j = top[ti], top[tj]

    # Exclude pairs already played in stage 1 -- wins AND (tie-aware) ties.
    def _keys(coo):
        return (np.minimum(coo.row, coo.col).astype(np.int64) << 32) | \
               np.maximum(coo.row, coo.col).astype(np.int64)
    played = [_keys(W1.tocoo())]
    if T1 is not None and T1.nnz:
        played.append(_keys(T1.tocoo()))
    s1_keys = np.concatenate(played) if played else np.array([], dtype=np.int64)
    cand_keys = (np.minimum(cand_i, cand_j).astype(np.int64) << 32) | \
                np.maximum(cand_i, cand_j).astype(np.int64)
    keep = ~np.isin(cand_keys, s1_keys)
    pi, pj = cand_i[keep], cand_j[keep]

    rows, cols, wts, ti, tj, _ = _judge_pairs(
        model, emb, pi, pj, feature_kind, comparison_mode, score, ties, tau,
        batch_size, vote_weight)
    W2 = _coo(rows, cols, N, weights=wts)
    W = (W1 + W2).tocsr()
    print(f"[sampling_two_stage] N={N}, top_k={top_k}, "
          f"mode={comparison_mode}/{ties}, {time.time() - t0:.2f}s")
    if tie_aware:
        T2 = _coo(ti, tj, N)
        return W, (T1 + T2).tocsr()
    return W


DENSE = {"round_robin"}
SPARSE = {"swiss", "sampling", "sampling_two_stage"}
SCHEDULES = {
    "round_robin": round_robin,
    "swiss": swiss,
    "sampling": sampling,
    "sampling_two_stage": sampling_two_stage,
}
