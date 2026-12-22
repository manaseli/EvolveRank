"""Base pairwise estimator.

EvolveRank ranks protein variants with a *pairwise* classifier: given the
embeddings of two variants it predicts which one is more active. The default
estimator is the random forest used throughout the EvolveRank experiments.
"""

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

# Default RandomForestClassifier hyper-parameters used across benchmarks.
_DEFAULTS = dict(
    n_estimators=100,
    criterion="gini",
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features=None,
    bootstrap=True,
    n_jobs=-1,
    random_state=1,
    class_weight=None,
)


# Supported pairwise classifiers (each implements predict and predict_proba).
ESTIMATORS = ("rf", "hist_gb", "logreg", "logreg_l2", "mlp")


def build_classifier(estimator_type="rf", **overrides):
    """Return the pairwise classifier for ``estimator_type``.

    ``rf`` (default) is the canonical ``RandomForestClassifier``; ``overrides``
    tune its hyper-parameters, e.g. ``build_classifier(max_features='sqrt')``.
    The others ignore ``overrides`` and use their own sensible defaults:
    ``hist_gb`` (histogram gradient boosting), ``logreg`` (L2, C=1) and
    ``logreg_l2`` (stronger L2, C=0.1 -- for the high-dim, few-sample regime).
    """
    if estimator_type == "rf":
        params = dict(_DEFAULTS)
        params.update(overrides)
        return RandomForestClassifier(**params)
    if estimator_type == "hist_gb":
        return HistGradientBoostingClassifier(random_state=1)
    if estimator_type == "logreg":
        return LogisticRegression(max_iter=2000, C=1.0)
    if estimator_type == "logreg_l2":
        return LogisticRegression(max_iter=2000, C=0.1)
    if estimator_type == "mlp":
        # Single hidden layer with L2 regularization and early stopping.
        return MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-3,
                             early_stopping=True, max_iter=300, random_state=1)
    raise ValueError(f"unknown estimator_type={estimator_type!r} (not in {ESTIMATORS})")
