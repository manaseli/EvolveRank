"""Run configuration + its exact, recoverable metadata.

A run is identified by a short readable ``slug`` (the ranking axes) for
inspection, disambiguated by a short content ``hash``. The *authoritative*
record is the full :class:`RunConfig` serialised to ``<dataset>.config.json``
next to the results, plus one per-run row written under ``runs_index.d/`` (and
aggregated on demand into ``runs_index.csv``) -- so any run can be traced back
exactly from its folder name, never relying on the name alone to carry every
parameter.
"""

import os
import json
import hashlib
import subprocess
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone

from .estimator import _DEFAULTS as RF_DEFAULTS


@dataclass
class RunConfig:
    # --- what is being ranked ---
    dataset: str = "unknown"
    model_name: str = "esm2_t48_15B_UR50D"

    # --- the ranking axes (see ranker.py) ---
    pairs: str = "without_repetition"
    comparison: str = "two_sided"
    score: str = "proba"
    tie_rule: str = "none"   # 'none' | 'disagreement' (one_sided+hard) | 'band' (confidence band)
    tau: float = 0.6
    tournament: str = "swiss"
    aggregator: str = "bradley_terry"
    vote_weight: str = "uniform"    # 'uniform' = 1 per win; 'margin' = |p_ij - p_ji|

    # --- tournament / schedule parameters ---
    num_rounds: int = None          # swiss (None -> 3*ln N)
    matches_per_item: int = None    # sampling (None -> sampling_factor*ln N)
    sampling_factor: float = 3.0    # sampling / two_stage: matches_per_item = int(factor*ln N)
    top_percent: float = 10.0       # sampling_two_stage
    chunk_size: int = 100
    batch_size: int = 50000

    # --- active-learning campaign parameters ---
    num_simulations: int = 10
    num_iterations: int = 10
    num_mutants_per_round: int = 16
    first_round_strategy: str = "random"
    initial_variants: list = None  # exact ordered initial measurements; duplicates preserved
    measured_var: str = "activity"
    learning_strategy: str = "topn"
    final_round: int = 16           # top-(final_round+1)=17 reported per round

    # --- metrics ---
    recall_k: int = 16
    top_percents: list = field(default_factory=lambda: [1, 5, 10])

    # --- estimator ---
    estimator_type: str = "rf"      # see estimator.ESTIMATORS for the full list
    estimator_params: dict = field(default_factory=lambda: dict(RF_DEFAULTS))

    # --- reproducibility / provenance ---
    # Run-level seed (drives one-shot rank(); campaigns seed replicates by sim_id).
    seed: int = 42
    embeddings_path: str = None
    labels_path: str = None
    evolverank_version: str = None
    created_at: str = None
    git_commit: str = None

    def __post_init__(self):
        # Normalize tie_rule for one_sided + hard comparisons.
        if (self.comparison == "one_sided" and self.score == "hard"
                and self.tie_rule == "none"):
            self.tie_rule = "disagreement"

    # ----- axes used to form the human-readable slug -----
    _SLUG_AXES = ("pairs", "comparison", "score", "tie_rule", "tournament", "aggregator")

    def slug(self):
        parts = [getattr(self, a) for a in self._SLUG_AXES]
        if self.model_name != "esm2_t48_15B_UR50D":
            parts.append(f"emb_{self.model_name}")
        if self.tie_rule == "band":
            parts.append(f"tau{self.tau:g}")
        if self.tournament == "swiss" and self.num_rounds:
            parts.append(f"rounds{self.num_rounds}")
        if self.tournament == "sampling" and self.matches_per_item:
            parts.append(f"m{self.matches_per_item}")
        if (self.tournament in ("sampling", "sampling_two_stage")
                and self.sampling_factor != 3.0):
            parts.append(f"f{self.sampling_factor:g}logn")
        if self.vote_weight != "uniform":
            parts.append(f"w{self.vote_weight}")
        if self.estimator_type != "rf":
            parts.append(f"est_{self.estimator_type}")
        else:
            rf = self._estimator_tag()
            if rf:
                parts.append(rf)
        return "__".join(str(p) for p in parts)

    # short abbreviations so a regularised estimator is visible in the folder name
    _RF_ABBR = {"max_features": "mf", "max_depth": "md",
                "min_samples_leaf": "msl", "n_estimators": "ne"}

    def _estimator_tag(self):
        """e.g. 'rf_mfsqrt' -- empty when the estimator is the canonical one."""
        diffs = []
        for k, v in sorted((self.estimator_params or {}).items()):
            if RF_DEFAULTS.get(k, object()) != v:
                diffs.append(f"{self._RF_ABBR.get(k, k)}{v}")
        return ("rf_" + "_".join(diffs)) if diffs else ""

    # Fields that identify a *configuration* (not a dataset or a run instant):
    # dataset, file paths and run stamps are excluded so one config shares one
    # folder across all datasets (matching the ``dms_results`` folder layout).
    _HASH_EXCLUDE = ("created_at", "git_commit", "evolverank_version",
                     "dataset", "embeddings_path", "labels_path")

    def hash(self):
        payload = {k: v for k, v in self.to_dict().items() if k not in self._HASH_EXCLUDE}
        # Omit default optional fields for compact, stable configuration hashes.
        if payload.get("sampling_factor") == 3.0:
            payload.pop("sampling_factor", None)
        if payload.get("vote_weight") == "uniform":
            payload.pop("vote_weight", None)
        if payload.get("estimator_type") == "rf":
            payload.pop("estimator_type", None)
        tr = payload.pop("tie_rule", "none")
        payload["ties"] = "band" if tr == "band" else "none"
        blob = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha1(blob.encode()).hexdigest()[:8]

    def dir_name(self):
        return f"{self.slug()}__{self.hash()}"

    def to_dict(self):
        return asdict(self)

    def to_json(self, path):
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2, default=str)

    @classmethod
    def from_json(cls, path):
        with open(path) as fh:
            d = json.load(fh)
        if "ties" in d and "tie_rule" not in d:          # legacy 'ties' key
            t = d.pop("ties")
            if t == "band":
                d["tie_rule"] = "band"
            elif d.get("comparison") == "one_sided" and d.get("score") == "hard":
                d["tie_rule"] = "disagreement"
            else:
                d["tie_rule"] = "none"
        return cls(**d)

    def stamp(self):
        """Fill in version / timestamp / git commit just before a run."""
        from . import __version__
        self.evolverank_version = __version__
        self.created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.git_commit = _git_commit()
        return self


def _git_commit():
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             cwd=here, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None
