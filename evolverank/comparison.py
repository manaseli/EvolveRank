"""Pairwise comparison: how the trained model judges one pair of variants.

Given two variants ``i`` and ``j`` the model is asked which is more active. Two
independent knobs control this:

``comparison``
    ``two_sided``  -- evaluate the pair in *both* orderings ``[i|j]`` and ``[j|i]``
                      and decide by ``P(i>j) > P(j>i)``. This removes the
                      classifier's input-order (position) bias and makes the
                      signed outcome antisymmetric. It is the canonical setting.
    ``one_sided``  -- score each ordered direction on its own. A pair where
                      neither direction is called a win (``0`` and ``0``) is left
                      as a genuine tie, which is what the Davidson aggregator reads.
    ``single_direction`` -- Swiss ablation: randomly orient each match using a
                      seeded stream, evaluate that ordering only, and let the
                      first variant win iff its probability exceeds 0.5. Unlike
                      ``one_sided``, there is no reverse evaluation and no tie.

``score``
    ``proba`` -- use ``predict_proba`` (probability of "first beats second").
    ``hard``  -- use ``predict`` (the 0/1 class).

``ties`` (+ ``tau``)
    ``none`` -- no confidence band.
    ``band`` -- (two_sided only) call a pair a tie unless the winning direction's
                probability exceeds ``tau``. Requires ``score="proba"``.

Only the combinations that correspond to a well-defined evaluation are allowed;
:func:`evolverank.ranker.validate_config` rejects the rest with a clear message.
"""

import numpy as np


def build_features(embeddings, I, J, feature_kind):
    """Feature matrix for the directed comparison "does I beat J?"."""
    if feature_kind == "concat":
        return np.concatenate([embeddings[I], embeddings[J]], axis=1)
    if feature_kind == "difference":
        return embeddings[I] - embeddings[J]
    raise ValueError(f"unknown feature_kind {feature_kind!r}")


def directed_raw(model, embeddings, I, J, feature_kind, score):
    """Raw per-pair model output for the direction "I beats J"."""
    X = build_features(embeddings, I, J, feature_kind)
    if score == "proba":
        proba = model.predict_proba(X)
        if proba.shape[1] == 1:
            cls = int(model.classes_[0])
            return np.ones(len(X), dtype=float) if cls == 1 else np.zeros(len(X), dtype=float)
        return proba[:, 1]
    if score == "hard":
        return model.predict(X).astype(float)
    raise ValueError(f"unknown score {score!r}")


def two_sided_winner(r_ij, r_ji):
    """Decisive two-sided outcome: boolean array, True where i beats j."""
    return r_ij > r_ji


def resolve_votes(r_ij, r_ji, comparison, ties, tau):
    """Turn raw directional scores into the vote pair ``(v_ij, v_ji)``.

    ``v_ij`` goes into vote_matrix[i, j] and ``v_ji`` into vote_matrix[j, i].

    Under ``band`` a tie is ``v_ij == v_ji == 0`` (neither side cleared ``tau``).
    Under ``one_sided`` the raw directed votes are passed through unchanged and
    :func:`aggregators.davidson` treats ``v_ij == v_ji`` as a tie (both ``(0, 0)``
    and ``(1, 1)`` under ``score='hard'``). Used by the dense round-robin
    schedule; sparse schedules classify outcomes directly.
    """
    if comparison == "two_sided":
        if ties == "none":
            v_ij = (r_ij > r_ji).astype(float)
            v_ji = 1.0 - v_ij                       # exactly one side wins
            return v_ij, v_ji
        if ties == "band":                          # confidence band -> ties
            i_wins = (r_ij > r_ji) & (r_ij > tau)
            j_wins = (r_ji > r_ij) & (r_ji > tau)
            return i_wins.astype(float), j_wins.astype(float)
    elif comparison == "one_sided":
        # Independent directed votes, passed through as-is; the aggregator
        # decides what counts as a tie (see the docstring above).
        return np.asarray(r_ij, dtype=float), np.asarray(r_ji, dtype=float)
    raise ValueError(f"unsupported comparison/ties combination: "
                     f"comparison={comparison!r}, ties={ties!r}")
