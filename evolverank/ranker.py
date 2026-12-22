"""The ``rank`` entry point and configuration validation.

``rank`` wires the eight ablation axes together:

    pairs -> estimator.fit -> tournament -> aggregator -> sorted ranking

Every axis is chosen from a small registry, so an ablation is a change of one
argument and a sweep is a loop over the registries. Incompatible combinations
are rejected up front by :func:`validate_config` with a message that says what
to change.

Default configuration = the canonical EvolveRank method used over the
benchmarks: ``without_repetition`` + ``two_sided`` + ``proba`` + ``none`` +
``swiss`` + ``bradley_terry`` + ``uniform`` + ``rf``.
"""

import inspect
from collections import namedtuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from . import pairs as pairs_mod
from . import tournaments as tour_mod
from . import aggregators as agg_mod
from .estimator import build_classifier

# ranking: the sorted DataFrame; scores: a Series indexed by test variant (unsorted);
# model: the fitted pairwise classifier; train_accuracy: its accuracy on the pairs.
RankResult = namedtuple("RankResult", ["ranking", "scores", "model", "train_accuracy"])

# sentinel: a per-stage seed that falls back to the single `seed` argument.
_INHERIT = object()

COMPARISONS = ("two_sided", "one_sided", "single_direction")
SCORES = ("proba", "hard")
TIE_RULES = ("none", "disagreement", "band")
AGGREGATORS = ("wins", "bradley_terry", "davidson")
VOTE_WEIGHTS = ("uniform", "margin")


def _canon_tie_rule(comparison, score, tie_rule="none", ties=None):
    """Normalize ``tie_rule`` (accepting the ``ties`` alias) for ``one_sided`` + ``hard``."""
    if ties is not None and tie_rule == "none":
        if ties not in ("none", "band"):
            raise ValueError(f"ties={ties!r} must be 'none' or 'band' (use tie_rule instead)")
        tie_rule = ties
    if comparison == "one_sided" and score == "hard" and tie_rule == "none":
        tie_rule = "disagreement"
    return tie_rule


def internal_ties(tie_rule):
    """Map ``tie_rule`` to the tournament band flag ('band' or 'none')."""
    return "band" if tie_rule == "band" else "none"


def validate_config(pairs, comparison, score, tournament, aggregator,
                    tie_rule="none", vote_weight="uniform", ties=None):
    """Validate a ranking configuration; raise ``ValueError`` on unsupported combinations."""
    tie_rule = _canon_tie_rule(comparison, score, tie_rule, ties)
    if pairs not in pairs_mod.BUILDERS:
        raise ValueError(f"pairs={pairs!r} not in {sorted(pairs_mod.BUILDERS)}")
    if comparison not in COMPARISONS:
        raise ValueError(f"comparison={comparison!r} not in {COMPARISONS}")
    if score not in SCORES:
        raise ValueError(f"score={score!r} not in {SCORES}")
    if tie_rule not in TIE_RULES:
        raise ValueError(f"tie_rule={tie_rule!r} not in {TIE_RULES}")
    if tournament not in tour_mod.SCHEDULES:
        raise ValueError(f"tournament={tournament!r} not in {sorted(tour_mod.SCHEDULES)}")
    if aggregator not in AGGREGATORS:
        raise ValueError(f"aggregator={aggregator!r} not in {AGGREGATORS}")
    if vote_weight not in VOTE_WEIGHTS:
        raise ValueError(f"vote_weight={vote_weight!r} not in {VOTE_WEIGHTS}")

    # Unsymmetrised comparator ablation: one randomly oriented probability
    # evaluation per Swiss match, with exactly one winner and unit vote weight.
    if comparison == "single_direction" and not (
            tournament == "swiss" and score == "proba"
            and tie_rule == "none" and vote_weight == "uniform"):
        raise ValueError(
            "comparison='single_direction' requires tournament='swiss', "
            "score='proba', tie_rule='none', vote_weight='uniform'.")

    # --- weighted votes need a decisive two-sided probability to weight by ---
    if vote_weight == "margin":
        if tournament == "round_robin":
            raise ValueError(
                "vote_weight='margin' is implemented for the sparse schedules "
                "(swiss / sampling / sampling_two_stage), not round_robin.")
        if not (comparison == "two_sided" and score == "proba"):
            raise ValueError(
                "vote_weight='margin' needs comparison='two_sided', score='proba' "
                "-- the weight is |p_ij - p_ji|, which requires both probabilities.")
        if tie_rule == "band":
            raise ValueError(
                "vote_weight='margin' and tie_rule='band' both act on the same "
                "margin -- combine at most one; use tie_rule='none' with margin.")

    # --- comparator-level rules ---
    if comparison == "two_sided" and score == "hard":
        raise ValueError(
            "comparison='two_sided' needs score='proba' (a hard 0/1 output "
            "cannot be compared across the two orderings); use score='proba'.")
    if tie_rule == "band" and not (comparison == "two_sided" and score == "proba"):
        raise ValueError(
            "tie_rule='band' is only defined for comparison='two_sided', "
            "score='proba' (the confidence band is applied to predict_proba).")
    if tie_rule == "disagreement" and not (comparison == "one_sided"
                                           and score == "hard"):
        raise ValueError(
            "tie_rule='disagreement' is only defined for comparison='one_sided', "
            "score='hard' (ties come from the two directed hard votes disagreeing).")

    # --- sparse schedules: canonical two-sided proba, single-direction Swiss,
    #     or tie-aware (one_sided+hard or two_sided+band) across all sparse schedules ---
    if tournament in tour_mod.SPARSE:
        disagree = (comparison == "one_sided" and score == "hard"
                    and tie_rule == "disagreement")
        band = (comparison == "two_sided" and score == "proba"
                and tie_rule == "band")
        canonical = (comparison == "two_sided" and score == "proba"
                     and tie_rule == "none")
        single = (comparison == "single_direction" and tournament == "swiss"
                  and score == "proba" and tie_rule == "none")
        if not (canonical or disagree or band or single):
            raise ValueError(
                f"tournament={tournament!r} (sparse) supports the canonical "
                "comparison='two_sided', score='proba', tie_rule='none', or a "
                "tie-aware pairing: one_sided+hard+tie_rule='disagreement', or "
                "two_sided+proba+tie_rule='band'.")

    # --- Davidson: needs a schedule that records ties ---
    if aggregator == "davidson":
        sparse_tie_aware = (tournament in tour_mod.SPARSE and (
            (comparison == "one_sided" and score == "hard") or
            (comparison == "two_sided" and score == "proba" and tie_rule == "band")))
        if tournament != "round_robin" and not sparse_tie_aware:
            raise ValueError(
                "aggregator='davidson' needs ties: use tournament='round_robin', "
                "or any sparse schedule (swiss / sampling / sampling_two_stage) "
                "with tie_rule='disagreement' (one_sided+hard) or tie_rule='band' "
                "(two_sided+proba).")
        produces_ties = tie_rule in ("disagreement", "band")
        if not produces_ties:
            print("[warn] Davidson with tie_rule='none' produces no ties "
                  "(use tie_rule='disagreement' or 'band') "
                  "-> it reduces to Bradley-Terry.")


def _reject_unknown_schedule_kwargs(tournament, schedule_kwargs):
    """Raise ``TypeError`` if ``schedule_kwargs`` contains arguments unsupported by ``tournament``."""
    if not schedule_kwargs:
        return
    fn = tour_mod.SCHEDULES[tournament]
    _INTERNAL = {"model", "embeddings", "feature_kind", "comparison_mode",
                 "score", "ties", "tau", "chunk_size", "seed", "vote_weight"}
    accepted = {
        name for name, prm in inspect.signature(fn).parameters.items()
        if prm.kind not in (prm.VAR_KEYWORD, prm.VAR_POSITIONAL)
    } - _INTERNAL
    unknown = sorted(set(schedule_kwargs) - accepted)
    if unknown:
        raise TypeError(
            f"tournament={tournament!r} does not take {', '.join(repr(u) for u in unknown)}. "
            f"It accepts: {', '.join(sorted(accepted))}."
        )


def rank(train_embeddings, train_activity, test_embeddings,
         pairs="without_repetition", comparison="two_sided", score="proba",
         tie_rule="none", tau=0.6, tournament="swiss", aggregator="bradley_terry",
         vote_weight="uniform", estimator=None, seed=42, chunk_size=100, ties=None,
         **schedule_kwargs):
    """Train a pairwise ranker and rank ``test_embeddings``.

    Parameters
    ----------
    train_embeddings : DataFrame (index = variant, columns = embedding dims)
    train_activity   : array-like of activities aligned to ``train_embeddings`` rows
    test_embeddings  : DataFrame (index = variant) to rank

    The eight axes (``pairs``, ``comparison``, ``score``, ``tie_rule``,
    ``tournament``, ``aggregator``, ``vote_weight``, ``estimator``) are
    documented in the respective modules. ``estimator`` accepts either a
    registry name (``'rf'``, ``'hist_gb'``, ``'logreg'``, ``'logreg_l2'``,
    ``'mlp'``) or an instantiated scikit-learn classifier. Extra keyword
    arguments are forwarded to the tournament (e.g. ``num_rounds``,
    ``matches_per_item``, ``top_percent``).

    Returns
    -------
    DataFrame with columns ``rank`` (1 = best), ``variant`` and ``score``.
    """
    return rank_detailed(
        train_embeddings, train_activity, test_embeddings, pairs=pairs,
        comparison=comparison, score=score, tie_rule=tie_rule, ties=ties, tau=tau,
        tournament=tournament, aggregator=aggregator, vote_weight=vote_weight,
        estimator=estimator, seed=seed, chunk_size=chunk_size, **schedule_kwargs).ranking


def rank_detailed(train_embeddings, train_activity, test_embeddings,
                  pairs="without_repetition", comparison="two_sided", score="proba",
                  tie_rule="none", tau=0.6, tournament="swiss", aggregator="bradley_terry",
                  vote_weight="uniform", ties=None,
                  estimator=None, seed=42, pair_seed=_INHERIT, tournament_seed=_INHERIT,
                  chunk_size=100, **schedule_kwargs):
    """Like :func:`rank` but also returns the fitted model, its training accuracy
    and the raw scores (as a :class:`RankResult`). Used by the AL simulation.

    ``pair_seed`` / ``tournament_seed`` override ``seed`` for pair generation and
    the tournament separately (default: both inherit ``seed``). Active-learning
    campaigns set ``pair_seed=None`` and ``tournament_seed=<round>``.
    """
    if pair_seed is _INHERIT:
        pair_seed = seed
    if tournament_seed is _INHERIT:
        tournament_seed = seed
    tie_rule = _canon_tie_rule(comparison, score, tie_rule, ties)
    validate_config(pairs, comparison, score, tournament, aggregator,
                    tie_rule=tie_rule, vote_weight=vote_weight)
    feature_kind = pairs_mod.FEATURE_KIND[pairs]

    X_train = np.asarray(train_embeddings, dtype=float)
    y_train = np.asarray(train_activity)
    Xp, yp = pairs_mod.BUILDERS[pairs](X_train, y_train, seed=pair_seed)

    if estimator is None:
        model = build_classifier()
    elif isinstance(estimator, str):
        model = build_classifier(estimator)
    else:
        model = estimator
    model.fit(Xp, yp)
    train_accuracy = float(accuracy_score(yp, model.predict(Xp)))

    test_emb = np.asarray(test_embeddings, dtype=float)
    _reject_unknown_schedule_kwargs(tournament, schedule_kwargs)
    vote = tour_mod.SCHEDULES[tournament](
        model, test_emb, feature_kind=feature_kind, comparison_mode=comparison,
        score=score, ties=internal_ties(tie_rule), tau=tau, chunk_size=chunk_size,
        seed=tournament_seed, vote_weight=vote_weight, **schedule_kwargs)

    # A tie-aware sparse schedule returns (win_matrix, tie_matrix); otherwise a
    # single matrix. Davidson on a sparse schedule reads the explicit tie matrix.
    tie_matrix = None
    if isinstance(vote, tuple):
        vote, tie_matrix = vote

    if tournament in tour_mod.DENSE:
        scores = agg_mod.DENSE[aggregator](vote)
    elif aggregator == "davidson":
        scores = agg_mod.davidson_sparse(vote, tie_matrix)
    else:
        scores = agg_mod.SPARSE[aggregator](vote)

    scores_s = pd.Series(scores, index=list(test_embeddings.index), name="score")
    out = scores_s.rename_axis("variant").reset_index()
    out = out.sort_values("score", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return RankResult(ranking=out, scores=scores_s, model=model,
                      train_accuracy=train_accuracy)
