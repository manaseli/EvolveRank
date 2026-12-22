"""Training-pair construction.

A pairwise ranker is trained on *pairs* of measured variants. Each pair becomes
one training example whose label says which variant is more active. Three
strategies are available; they differ in how the two embeddings are combined
into a feature vector and in how many ordered pairs are produced.

Every builder returns ``(X_pairs, y_pairs)`` plus exposes, through
``FEATURE_KIND``, whether its features are a concatenation ``[emb_i | emb_j]``
(dimension ``2D``) or a difference ``emb_i - emb_j`` (dimension ``D``). The
ranker uses that to build matching features at inference time.
"""

import time
import numpy as np

# Which feature representation each strategy produces. The inference comparator
# must use the same one, so the ranker reads this to stay consistent.
FEATURE_KIND = {
    "without_repetition": "concat",
    "with_repetition": "concat",
    "with_difference": "difference",
}


def without_repetition(embeddings, labels, seed=None):
    """Each unordered pair ``i<j`` once, as ``[emb_i | emb_j]``.

    The order inside the pair is flipped with probability 0.5 so the classifier
    cannot exploit input position. Label is 1 if the first variant is more
    active. This is the canonical strategy used in every EvolveRank run.
    """
    start = time.time()
    if seed is not None:
        np.random.seed(seed)
    embeddings = np.asarray(embeddings)
    labels = np.asarray(labels)
    n = len(labels)

    idx_i, idx_j = np.triu_indices(n, k=1)
    order_mask = np.random.rand(len(idx_i)) < 0.5
    first = np.where(order_mask, idx_i, idx_j)
    second = np.where(order_mask, idx_j, idx_i)

    pairs_X = np.concatenate([embeddings[first], embeddings[second]], axis=1)
    pairs_y = (labels[first] > labels[second]).astype(int)
    print(f"[pairs:without_repetition] {len(pairs_y)} pairs, "
          f"X {pairs_X.shape}, {time.time() - start:.2f}s")
    return pairs_X, pairs_y


def with_repetition(embeddings, labels, seed=None):
    """Both ordered pairs ``(i, j)`` and ``(j, i)``, as ``[emb_i | emb_j]``.

    Twice as many examples as :func:`without_repetition`; no random flip needed
    because both orders are present explicitly.
    """
    start = time.time()
    embeddings = np.asarray(embeddings)
    labels = np.asarray(labels)
    n, dim = embeddings.shape

    total = n * (n - 1)
    pairs_X = np.empty((total, 2 * dim), dtype=embeddings.dtype)
    pairs_y = np.empty(total, dtype=int)
    idx = 0
    for i in range(n):
        j = np.concatenate([np.arange(i), np.arange(i + 1, n)])
        pairs_X[idx:idx + n - 1, :dim] = embeddings[i]
        pairs_X[idx:idx + n - 1, dim:] = embeddings[j]
        pairs_y[idx:idx + n - 1] = (labels[i] > labels[j]).astype(int)
        idx += n - 1
    print(f"[pairs:with_repetition] {len(pairs_y)} pairs, "
          f"X {pairs_X.shape}, {time.time() - start:.2f}s")
    return pairs_X, pairs_y


def with_difference(embeddings, labels, seed=None):
    """Both ordered pairs, as the difference ``emb_i - emb_j`` (dimension ``D``).

    A more compact representation: the feature vector has the same dimension as
    a single embedding instead of twice it.
    """
    start = time.time()
    embeddings = np.asarray(embeddings)
    labels = np.asarray(labels)
    n, dim = embeddings.shape

    total = n * (n - 1)
    pairs_X = np.empty((total, dim), dtype=embeddings.dtype)
    pairs_y = np.empty(total, dtype=int)
    idx = 0
    for i in range(n):
        j = np.concatenate([np.arange(i), np.arange(i + 1, n)])
        pairs_X[idx:idx + n - 1, :] = embeddings[i] - embeddings[j]
        pairs_y[idx:idx + n - 1] = (labels[i] > labels[j]).astype(int)
        idx += n - 1
    print(f"[pairs:with_difference] {len(pairs_y)} pairs, "
          f"X {pairs_X.shape}, {time.time() - start:.2f}s")
    return pairs_X, pairs_y


BUILDERS = {
    "without_repetition": without_repetition,
    "with_repetition": with_repetition,
    "with_difference": with_difference,
}
