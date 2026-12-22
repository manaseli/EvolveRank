"""Score aggregation: turn a matrix of pairwise outcomes into one score per item.

A tournament produces a *vote matrix* ``V`` where ``V[i, j]`` counts wins of ``i``
over ``j`` (dense ``numpy`` for round-robin, sparse ``scipy`` for swiss/sampling).
An aggregator maps ``V`` to a 1-D score vector; higher = stronger / more active.

- ``wins``           : plain win count (row sums).
- ``bradley_terry``  : maximum-likelihood strength under the Bradley-Terry model.
- ``davidson``       : Davidson-style Bradley-Terry extension with an explicit
                       tie term (fixed tie weight ``nu=1.0``). A pair is a tie
                       when the two directed hard votes do not yield a unique
                       winner (``V[i,j]==V[j,i]``: both 0 or both 1); each tie
                       contributes half a win to both sides. ``davidson``
                       operates on a dense full round-robin matrix, whereas
                       ``davidson_sparse`` accepts an explicit tie matrix for
                       sparse schedules (swiss / sampling).
"""

import numpy as np
import scipy.sparse as sp


# ---------------------------------------------------------------------------
# Plain win count
# ---------------------------------------------------------------------------
def wins(vote_matrix):
    if sp.issparse(vote_matrix):
        return np.asarray(vote_matrix.sum(axis=1)).ravel().astype(float)
    return np.asarray(vote_matrix).sum(axis=1).astype(float)


# ---------------------------------------------------------------------------
# Bradley-Terry (dense) -- for the full round-robin vote matrix
# ---------------------------------------------------------------------------
def bradley_terry(vote_matrix, iterations=100, smoothing=1e-4, tol=1e-9):
    """Bradley-Terry strength scores from a dense win matrix (higher = stronger).

    Runs up to ``iterations`` (default 100) fixed-point updates until ``tol``
    is reached.
    """
    P = np.asarray(vote_matrix, dtype=float)
    P = P * (1 - 2 * smoothing) + smoothing
    np.fill_diagonal(P, 0)

    n = P.shape[0]
    wins_ = np.sum(P, axis=1)
    lambdas = np.ones(n)
    converged = False
    for _ in range(iterations):
        old = lambdas.copy()
        m = 1.0 / (lambdas[:, None] + lambdas[None, :])
        np.fill_diagonal(m, 0)
        lambdas = wins_ / np.sum(m, axis=1)
        lambdas /= np.mean(lambdas)
        if np.linalg.norm(lambdas - old) < tol:
            converged = True
            break
    if not converged:
        print(f"[bradley_terry] reached max iterations={iterations} (tol={tol:g})")
    return lambdas


# ---------------------------------------------------------------------------
# Bradley-Terry (sparse) -- for swiss / sampling vote matrices
# ---------------------------------------------------------------------------
def bradley_terry_sparse(vote_matrix, iterations=100, tol=1e-8):
    """Bradley-Terry from a sparse win matrix (entry (i,j) = #wins of i over j)."""
    N = vote_matrix.shape[0]
    adj = (vote_matrix + vote_matrix.transpose()).tocoo()   # games played i<->j
    win_counts = np.asarray(vote_matrix.sum(axis=1)).ravel()

    lambdas = np.ones(N, dtype=float)
    rows, cols, games = adj.row, adj.col, adj.data
    played = np.bincount(rows, minlength=N) > 0
    for _ in range(iterations):
        old = lambdas.copy()
        contrib = games / (lambdas[rows] + lambdas[cols] + 1e-12)
        denom = np.zeros(N)
        np.add.at(denom, rows, contrib)
        active = denom > 0
        lambdas[active] = win_counts[active] / denom[active]
        lambdas[~active] = 0.0
        mean_l = np.mean(lambdas)
        if mean_l > 0:
            lambdas /= mean_l
        if np.linalg.norm(lambdas - old) < tol:
            break
    if not np.all(played):
        lambdas[~played] = 0.0
    return lambdas


# ---------------------------------------------------------------------------
# Davidson (dense, explicit ties)
# ---------------------------------------------------------------------------
def davidson(vote_matrix, iterations=100, nu=1.0, tol=1e-9, lambda_min=1e-6):
    """Davidson-style ranking with explicit ties on a dense vote matrix.

    Pairs where ``V[i,j] == V[j,i]`` (both 0 or both 1) are treated as ties and
    contribute half a win to each side, with fixed tie weight ``nu`` (default
    ``1.0``). Requires a fully played dense matrix; for sparse schedules use
    :func:`davidson_sparse`.
    """
    P = np.asarray(vote_matrix, dtype=float).copy()
    np.fill_diagonal(P, 0)

    tie_mask = (P == P.T)                       # directions agree -> tie
    np.fill_diagonal(tie_mask, False)
    P[tie_mask] = 0.5                           # symmetric mask sets both (i,j)&(j,i)
    np.fill_diagonal(P, 0)

    n = P.shape[0]
    win_counts = np.maximum(np.sum(P, axis=1), lambda_min)
    lambdas = np.ones(n)
    converged = False
    for _ in range(iterations):
        old = lambdas.copy()
        sqrt_prod = np.sqrt(lambdas[:, None] * lambdas[None, :])
        denom_matrix = lambdas[:, None] + lambdas[None, :] + nu * sqrt_prod
        np.fill_diagonal(denom_matrix, np.inf)
        lambdas = win_counts / np.sum(1.0 / denom_matrix, axis=1)
        lambdas /= np.mean(lambdas)
        lambdas = np.clip(lambdas, lambda_min, None)
        if np.linalg.norm(lambdas - old) < tol:
            converged = True
            break
    if not converged:
        print(f"[davidson] reached max iterations={iterations} (tol={tol:g})")
    return lambdas


# ---------------------------------------------------------------------------
# Davidson (sparse, explicit ties) -- for swiss / sampling with recorded ties
# ---------------------------------------------------------------------------
def davidson_sparse(win_matrix, tie_matrix=None, iterations=100, nu=1.0,
                    tol=1e-8, lambda_min=1e-6):
    """Davidson-style strength scores from a sparse win matrix and explicit tie matrix.

    ``win_matrix[i, j]`` counts decisive wins of ``i`` over ``j`` (directed).
    ``tie_matrix[i, j]`` counts ties for each pair and is symmetrised internally
    when stored once per unordered pair. Uses the same fixed-point update with
    tie weight ``nu`` as :func:`davidson`, operating only over played pairs.
    On a full single round-robin this reduces to :func:`davidson`.
    """
    N = win_matrix.shape[0]
    W = win_matrix.tocsr()
    if tie_matrix is None:
        T_sym = sp.csr_matrix((N, N), dtype=np.float64)
    else:
        T = tie_matrix.tocsr()
        is_sym = (T != T.transpose()).nnz == 0
        T_sym = T.astype(np.float64) if is_sym else (T + T.transpose()).tocsr()

    win_counts = np.asarray(W.sum(axis=1)).ravel().astype(float)
    tie_counts = np.asarray(T_sym.sum(axis=1)).ravel().astype(float)
    eff_wins = np.maximum(win_counts + 0.5 * tie_counts, lambda_min)

    # one entry per played game, symmetric: decisive games (W + W.T) + tie games
    adj = (W + W.transpose() + T_sym).tocoo()
    rows, cols, games = adj.row, adj.col, adj.data.astype(float)

    lambdas = np.ones(N, dtype=float)
    for _ in range(iterations):
        old = lambdas.copy()
        sqrt_prod = np.sqrt(lambdas[rows] * lambdas[cols])
        contrib = games / (lambdas[rows] + lambdas[cols] + nu * sqrt_prod + 1e-12)
        denom = np.zeros(N)
        np.add.at(denom, rows, contrib)
        active = denom > 0
        lambdas[active] = eff_wins[active] / denom[active]
        lambdas /= np.mean(lambdas)
        lambdas = np.clip(lambdas, lambda_min, None)
        if np.linalg.norm(lambdas - old) < tol:
            break
    return lambdas


# Dispatch by name + which vote representation each one accepts.
DENSE = {"wins": wins, "bradley_terry": bradley_terry, "davidson": davidson}
SPARSE = {"wins": wins, "bradley_terry": bradley_terry_sparse,
          "davidson": davidson_sparse}
