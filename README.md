# EvolveRank

Pairwise **learning-to-rank** of protein variants from protein language model
(PLM) embeddings. Instead of regressing an absolute activity value, EvolveRank
learns, from pairs of measured variants, *which of two variants is more active*,
then plays a tournament over the candidate pool and aggregates the pairwise
outcomes into a ranking.

Every stage of the pipeline is a **switchable option** — ablations are a
one-argument change.

## Method

```
measured variants ──► training pairs ──► pairwise classifier (random forest)
                                              │
candidate variants ──────────────────────────┼──► tournament ──► aggregation ──► ranking
```

1. **Pairs** — turn the measured variants into pairs `[emb_i | emb_j]` labelled by
   which is more active.
2. **Classifier** — a random forest predicts, for a pair, the more active variant.
3. **Tournament** — compare candidates (all pairs, or an adaptive/sampled subset).
4. **Aggregation** — convert the wins into one score per variant (higher = better).

## Install

```bash
pip install -e .
```

Requires Python ≥ 3.9, `numpy`, `pandas`, `scikit-learn`, `scipy`.

For pinned reference package versions (requires Python 3.11 or 3.12):

```bash
pip install -r requirements-repro.txt && pip install -e .
# or via conda:
conda env create -f environment.yml && conda activate evolverank
```

## Quickstart example

Run the self-contained synthetic example (one-shot ranking + 4-round active
learning campaign, ~5 seconds on CPU, no external files needed):

```bash
python examples/quickstart.py
```

## Usage

### Python

```python
import pandas as pd
from evolverank import rank

train_emb = pd.read_csv("train_emb.csv", index_col=0)   # index = variant
test_emb  = pd.read_csv("test_emb.csv",  index_col=0)
activity  = pd.read_csv("labels.csv")                   # columns: variant, activity

# align activity to the training embeddings
from evolverank import io
X_train, y_train = io.align_train(train_emb, activity)

result = rank(X_train, y_train, test_emb,
              tournament="swiss", aggregator="bradley_terry")
print(result.head())        # columns: rank, variant, score
```

### Command line

```bash
evolverank \
    --train-embeddings train_emb.csv --train-labels labels.csv \
    --test-embeddings  test_emb.csv  --out ranking.csv \
    --tournament swiss --aggregator bradley_terry
```

Embeddings CSV: first column = variant name, the rest = embedding dimensions
(e.g. one ESM2 row per variant). Labels CSV: a `variant` and an `activity` column.

## The ablation axes

| Argument | Options | Meaning |
|---|---|---|
| `pairs` | `without_repetition` (default), `with_repetition`, `with_difference` | how training pairs are built; `with_difference` uses `emb_i − emb_j` |
| `comparison` | `two_sided` (default), `one_sided`, `single_direction` | compare probabilities in both orderings, score both directions independently, or evaluate only one randomly oriented ordering (Swiss ablation) |
| `score` | `proba` (default), `hard` | use `predict_proba` or the hard 0/1 class |
| `tie_rule` (`tau`) | `none` (default), `band`, `disagreement` | `band`: call a pair a tie unless the winner's probability exceeds `tau` (default `0.6`, "low confidence → tie"); `disagreement`: the two directed hard votes disagree |
| `tournament` | `swiss` (default), `round_robin`, `sampling`, `sampling_two_stage` | which pairs are actually compared |
| `aggregator` | `bradley_terry` (default), `wins`, `davidson` | wins → scores |
| `vote_weight` | `uniform` (default), `margin` | `uniform`: every win counts 1; `margin`: a win counts \|p_ij − p_ji\|, so an undecided comparison contributes little |
| `estimator` | `rf` (default), `hist_gb`, `logreg`, `logreg_l2`, `mlp` | the pairwise classifier itself (name or sklearn classifier instance in Python) |

**Default = the canonical method** used over the benchmarks:
`without_repetition` + `two_sided` + `proba` + `none` + `swiss` + `bradley_terry` + `uniform` + `rf`.

All eight axes are available from Python (`rank(...)`) and from
`evolverank-simulate`. The one-shot `evolverank` command exposes the first six;
`vote_weight` and `estimator` are reachable there only through Python.

### Compatibility

Not every combination is well defined; `rank` rejects the invalid ones with a
clear message:

- `comparison="two_sided"` requires `score="proba"` (`two_sided` + `hard` is rejected).
- Sparse schedules (`swiss`, `sampling`, `sampling_two_stage`) support the
  decisive two-sided proba comparator and tie-aware `one_sided` + `hard` or
  `two_sided` + `band` comparisons. Swiss also supports `single_direction`.
- `davidson` on sparse schedules requires a tie-producing comparator (`one_sided`
  + `hard`, or `tie_rule="band"`); on `round_robin` with `tie_rule="none"` it
  warns and reduces to Bradley–Terry.
- `tie_rule="band"` requires `comparison="two_sided"`, `score="proba"`.
- `vote_weight="margin"` requires a sparse schedule (`swiss`, `sampling`, or
  `sampling_two_stage`) with `comparison="two_sided"`, `score="proba"`, and
  `tie_rule="none"`.
- `single_direction` requires `swiss`, `proba`, `tie_rule="none"` and uniform
  vote weights; use `bradley_terry` or `wins` aggregation.

### Ablating bidirectional evaluation

`single_direction` randomly swaps the inputs of each Swiss match, evaluates only
that ordering, and awards the win to the first variant iff `P(first > second) >
0.5`; an exact 0.5 awards the win to the second variant. It does not evaluate the
reverse ordering. This differs from `one_sided`, which still evaluates both
directions and can record disagreement ties.

```bash
evolverank-simulate --dataset my_assay --num-simulations 1 \
    --comparison single_direction --tournament swiss \
    --aggregator bradley_terry --num-iterations 5
```

In this campaign implementation, round 5 scores a model trained on 80 variants
(16 initial + four acquisitions of 16; WT is an additional reference if present).
The final row also logs the next proposed batch; that batch is not part of the
model's 80 training measurements. Input orientations use a separate seeded RNG,
independent of the pairing RNG and training RNG, and are invariant to prediction
batch size. Swiss pairing remains adaptive: different winners can change later
pairings. The comparison option is stored in configs, CSVs and run directory names.

## Active-learning campaign (benchmark)

The one-shot `rank()` is the inner step of a directed-evolution campaign, which
is:

- **round 0** — measure `num_mutants_per_round` random variants (+ WT if present);
- **round j** — train the pairwise ranker on everything measured so far, rank the
  whole pool, measure the top `num_mutants_per_round` not-yet-measured variants,
  and log the round's metrics.

Run it on a DMS dataset (by default looks under `./data/dms/` for
`embeddings/<dataset>_<model_name>.csv` with default
`model_name=esm2_t48_15B_UR50D` and `labels/<dataset>_labels.csv`, or pass
`--embeddings` and `--labels` explicitly). For `evolverank-simulate`, the labels
CSV must include `variant`, `activity`, `activity_scaled` (min-max scaled to
`[0, 1]`), and `activity_binary` (`0`/`1`):

```bash
evolverank-simulate --dataset my_assay
evolverank-simulate --dataset my_assay --tournament sampling --aggregator davidson \
    --comparison one_sided --score hard --num-iterations 8
```

To supply an exact initialization, use `--initial-variants-file init.json`, where
`init.json` is a JSON list such as `["variant_B", "variant_A", "variant_B"]`.
The list overrides random initialization; its length sets the initial observation
count independently of `--num-mutants-per-round`. Order and repeated observations
are preserved, including repeated training rows. WT is included only when explicitly
listed. Every entry must have an embedding and a measured label. Use a separate
file for each replicate (`--sims N`). The full list is saved in `<dataset>.config.json` and
in the round-0 record. In Python, set `RunConfig(initial_variants=[...])`.

**Metrics logged per round** (against the ground-truth activities): the standard
campaign columns (`train_error` — pairwise training *accuracy*, `spearman_corr`,
`median_activity_scaled`, `top_activity_scaled`, `activity_binary_percentage`,
`top_final_round_variants`, …) plus `recall@k`, `ndcg@k`, `auroc`,
`kendall_tau`, `found_top1`, `precision@k_top{1,5,10}pct`, `uniqpos`,
`max_activity_so_far`, and `mean_activity_selected`.

**Output + exact metadata.** Results are collected under `./output/` (with
mirrored console logs under `./out/`, unless `--no-save` is passed) so runs are
comparable and fully traceable:

```
output/dms_results/<slug>__<hash>/
    <dataset>.csv            # per-round metrics (+ the ranking axes as columns)
    <dataset>.simN.csv       # one file per simulation, written as it finishes
    <dataset>.config.json    # the complete, exact RunConfig
output/runs_index.d/         # one row per run, one file each -- safe under parallel jobs
output/runs_index.csv        # flat index, built on demand (see below)
```

Each simulation writes its own file, so parallel jobs never contend for one path. The flat `runs_index.csv` is not written automatically; build or
refresh it from the per-run rows with:

```python
from evolverank import rebuild_index
rebuild_index("output")
```

The folder name is a readable handle; the `.config.json` files and the index
carry the precise settings, so a run is recoverable from its name without the
name having to encode everything.

### Optional position filter

Restrict the ranked pool to variants whose mutated positions all lie within a
user-supplied set:

```bash
evolverank ... --positions my_positions.txt
```

## Tests

```bash
pip install -e ".[dev]"
pytest tests/
```

The standalone test scripts can also be executed directly with `python tests/test_smoke.py`.

## Reproducibility

One-shot `rank()` is deterministic given `seed`. Active-learning campaigns
(`evolverank-simulate`) seed each replicate by its simulation index
(`1..num_simulations`), while `--seed` serves as a run identifier. Pinned
reference dependencies are provided in `requirements-repro.txt` (Python 3.11–3.12).

Implementation details relevant to exact reproduction:

- `pairs="without_repetition"` seeds NumPy's global RNG (`np.random.seed`) so
  each campaign round draws from a deterministic stream.
- The iterative aggregators (`bradley_terry`, `davidson`) default to
  `iterations=100`.

## Companion Benchmark

The fixed-budget directed-evolution benchmark (**EvolveGym** — Ladder A, Ladder B,
and Lattice rosters, splits, metrics, and evaluation scripts) is distributed in
the companion [EvolveGym](https://github.com/manaseli/EvolveGym) repository.

## Citation

Citation details will be added upon publication.

## License

MIT License — see [LICENSE](LICENSE).
