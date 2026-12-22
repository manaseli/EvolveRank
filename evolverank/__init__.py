"""EvolveRank -- pairwise learning-to-rank of protein variants from PLM embeddings.

Train a pairwise classifier on measured variants, play a tournament over the
candidates, and aggregate the outcomes into a ranking. Every stage is a
switchable option so ablations are one-argument changes.

    from evolverank import rank
    result = rank(train_embeddings, train_activity, test_embeddings,
                  tournament="swiss", aggregator="bradley_terry")
"""

from .ranker import rank, rank_detailed, validate_config
from .estimator import build_classifier
from .config import RunConfig
from .simulation import directed_evolution, run_simulation, run_simulations
from .collect import (save_run, init_run, write_simulation,
                      merge_simulations, rebuild_index)

__version__ = "0.1.0"
__all__ = [
    "rank", "rank_detailed", "validate_config", "build_classifier",
    "RunConfig", "directed_evolution", "run_simulation", "run_simulations",
    "save_run", "init_run", "write_simulation", "merge_simulations",
    "rebuild_index",
]
