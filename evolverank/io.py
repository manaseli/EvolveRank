"""Loading and aligning embeddings / activity CSVs.

Embeddings CSV : first column = variant name (the index), remaining columns =
                 the embedding dimensions (e.g. an ESM2 row per variant).
Labels CSV     : a ``variant`` column and an ``activity`` column (names
                 configurable).
"""

import os
import pandas as pd


def load_embeddings(path):
    """Embeddings DataFrame indexed by variant name."""
    return pd.read_csv(path, index_col=0)


def load_labels(path):
    """Raw labels DataFrame (expects a variant and an activity column)."""
    return pd.read_csv(path)


def align_train(embeddings, labels, variant_col="variant", activity_col="activity"):
    """Return ``(X_df, activity)`` aligned and ready for ``rank``.

    Drops rows with missing activity or missing embeddings, then reorders the
    embeddings to match the label order.
    """
    n0 = len(labels)
    labels = labels[labels[activity_col].notna()].copy()
    n_nan = n0 - len(labels)
    n_pre = len(labels)
    labels = labels[labels[variant_col].isin(embeddings.index)].reset_index(drop=True)
    n_no_emb = n_pre - len(labels)
    X = embeddings.reindex(labels[variant_col])

    print(f"[align] dropped {n_nan} NaN-activity, {n_no_emb} without embedding; "
          f"kept {len(labels)} training variants")
    if list(labels[variant_col]) != list(X.index):
        print("[align] WARNING: embeddings and labels are NOT aligned")
    return X, labels[activity_col]


def resolve_dms_paths(data_root, dataset, model_name="esm2_t48_15B_UR50D"):
    """Default on-disk layout: data_root/{embeddings,labels}/<dataset>...csv."""
    emb = os.path.join(data_root, "embeddings", f"{dataset}_{model_name}.csv")
    lab = os.path.join(data_root, "labels", f"{dataset}_labels.csv")
    return emb, lab


def load_dms(embeddings_file, labels_file, activity_col="activity"):
    """Load a DMS dataset: aligned (embeddings, labels) for the simulation.

    labels keeps every column (``activity``, ``activity_scaled``,
    ``activity_binary``, ...); embeddings are intersected with labels, sorted by
    variant, and returned in matching order.
    """
    labels = pd.read_csv(labels_file)
    embeddings = pd.read_csv(embeddings_file, index_col=0)

    labels = labels[labels[activity_col].notna()]
    labels = labels[labels["variant"].isin(embeddings.index)]
    labels = labels.sort_values("variant").reset_index(drop=True)
    embeddings = embeddings.loc[labels["variant"]]

    aligned = labels["variant"].tolist() == embeddings.index.tolist()
    print(f"[load_dms] {len(labels)} variants, dim {embeddings.shape[1]}, "
          f"aligned={aligned}")
    if not aligned:
        raise ValueError("embeddings and labels could not be aligned")
    return embeddings, labels

