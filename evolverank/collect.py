"""Persist campaign results in a structured, traceable layout.

    <output_root>/dms_results/<slug>__<hash>/      # one folder per configuration
        <dataset>.csv                              # per-round metrics
        <dataset>.config.json                      # the exact, full RunConfig
    <output_root>/runs_index.d/<hash>__<dataset>.csv   # one row per run
    <output_root>/runs_index.csv                       # rebuilt from runs_index.d/

Each dataset writes its own files, so parallel jobs never collide. The flat
``runs_index.csv`` is rebuilt from the per-run rows with :func:`rebuild_index`.
The folder name is a convenience handle; the ``.config.json`` files and the
index carry the exact settings.
"""

import os
import re
import glob
import json
import pandas as pd

DEFAULT_OUTPUT_ROOT = "output"


def save_run(df_metrics, cfg, output_root=DEFAULT_OUTPUT_ROOT):
    """Write this dataset's metrics + config + index row. Returns the run dir."""
    run_dir = os.path.join(output_root, "dms_results", cfg.dir_name())
    os.makedirs(run_dir, exist_ok=True)

    csv_path = os.path.join(run_dir, f"{cfg.dataset}.csv")
    df_metrics.to_csv(csv_path, index=False)
    cfg.to_json(os.path.join(run_dir, f"{cfg.dataset}.config.json"))

    _write_index_row(cfg, csv_path, output_root)
    print(f"[save] {csv_path}")
    return run_dir


def init_run(cfg, output_root=DEFAULT_OUTPUT_ROOT):
    """Create the run dir and write ``<dataset>.config.json`` + the index row.

    Returns the run dir. Simulations are then written one file each by
    :func:`write_simulation` (race-free across parallel jobs) and combined by
    :func:`merge_simulations`.
    """
    run_dir = os.path.join(output_root, "dms_results", cfg.dir_name())
    os.makedirs(run_dir, exist_ok=True)
    cfg.to_json(os.path.join(run_dir, f"{cfg.dataset}.config.json"))
    _write_index_row(cfg, os.path.join(run_dir, f"{cfg.dataset}.csv"), output_root)
    return run_dir


def write_simulation(run_dir, cfg, df_sim, sim_id):
    """Write one simulation's rows to its own ``<dataset>.sim<N>.csv``.

    Each simulation has its own file, so running simulations as separate
    parallel jobs never collides, and a finished simulation survives on disk
    even if the rest time out.
    """
    path = os.path.join(run_dir, f"{cfg.dataset}.sim{sim_id}.csv")
    df_sim.to_csv(path, index=False)
    return path


def merge_simulations(run_dir, cfg):
    """Concatenate all ``<dataset>.sim*.csv`` into ``<dataset>.csv`` (sim order)."""
    files = glob.glob(os.path.join(run_dir, f"{cfg.dataset}.sim*.csv"))

    def _num(f):
        m = re.search(r"\.sim(\d+)\.csv$", f)
        return int(m.group(1)) if m else 0

    files = sorted(files, key=_num)
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    out = os.path.join(run_dir, f"{cfg.dataset}.csv")
    df.to_csv(out, index=False)
    print(f"[merge] {out} ({len(files)} simulations, {len(df)} rows)")
    return out


def _write_index_row(cfg, csv_path, output_root):
    d = os.path.join(output_root, "runs_index.d")
    os.makedirs(d, exist_ok=True)
    row = cfg.to_dict()
    row["estimator_params"] = json.dumps(row["estimator_params"], sort_keys=True)
    row["top_percents"] = json.dumps(row["top_percents"])
    if row.get("initial_variants") is not None:
        row["initial_variants"] = json.dumps(row["initial_variants"])
    row["slug"] = cfg.slug()
    row["hash"] = cfg.hash()
    row["dir_name"] = cfg.dir_name()
    row["result_csv"] = os.path.relpath(csv_path, output_root)
    pd.DataFrame([row]).to_csv(
        os.path.join(d, f"{cfg.hash()}__{cfg.dataset}.csv"), index=False)


def rebuild_index(output_root=DEFAULT_OUTPUT_ROOT):
    """Concatenate all per-run rows in runs_index.d/ into runs_index.csv."""
    d = os.path.join(output_root, "runs_index.d")
    if not os.path.isdir(d):
        return None
    parts = [pd.read_csv(os.path.join(d, f)) for f in sorted(os.listdir(d))
             if f.endswith(".csv")]
    if not parts:
        return None
    index = pd.concat(parts, ignore_index=True)
    out = os.path.join(output_root, "runs_index.csv")
    index.to_csv(out, index=False)
    print(f"[index] {out} ({len(index)} runs)")
    return out
