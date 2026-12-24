"""Per-transaction predictions, saved for every run (XGBoost and GNNs alike).

Aggregate F1 in results.csv cannot be re-sliced later (core vs tail days, per
pattern, past-only vs full graph, unseen accounts). Saved scores can.

Layout:
    outputs/predictions/<experiment>/<dataset>/<split>/<model>__seed<k>.parquet
    outputs/predictions/<experiment>/<dataset>/<split>/<model>__seed<k>.json

Parquet columns (same for XGBoost and the GNNs):
    edge_id   int64    row id from data/processed/ibm/<dataset>.parquet
    part      string   "val" or "test"
    score     float32  higher = more likely laundering
    y         int8     label, cross-checked against the dataset file
    day       int16    day number, cross-checked against the dataset file
    ibm_eval  bool     True if the row is in the set the model's own F1 was computed on.
                       Always True for XGBoost. GNNs: IBM's evaluation skips seed edges
                       the neighbour sampler left out; our patch scores those too
                       (patches/multignn-save-predictions.patch) and marks them False.

Every row of the part must be scored: evaluation refuses a file that misses rows.

JSON sidecar: threshold (chosen on val; 0.5 for IBM's argmax GNNs), seed, model,
dataset, split, git commit; GNN files add best_epoch and coverage.
Accounts, patterns, core/tail flags and labels are re-attached from the dataset
file at evaluation time (src/eval/segments.py), so every model is sliced the same way.
Files written before day/ibm_eval existed still load (those checks are skipped).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.results import git_commit

ROOT = Path(__file__).resolve().parents[2]
PRED_DIR = ROOT / "outputs" / "predictions"


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9+._-]", "_", name)


def pred_dir(experiment: str, dataset: str, split: str) -> Path:
    return PRED_DIR / experiment / dataset / split


def save_predictions(experiment: str, dataset: str, split: str, model: str, seed: int,
                     parts: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
                     threshold: float, extra: dict | None = None) -> Path:
    """parts: {"val": (edge_id, y, score, day), "test": (edge_id, y, score, day)}."""
    frames = [pd.DataFrame({"edge_id": np.asarray(e, dtype=np.int64), "part": p,
                            "score": np.asarray(s, dtype=np.float32), "y": np.asarray(y, dtype=np.int8),
                            "day": np.asarray(d, dtype=np.int16), "ibm_eval": True})
              for p, (e, y, s, d) in parts.items()]
    out = pred_dir(experiment, dataset, split)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{_safe(model)}__seed{seed}"
    pd.concat(frames, ignore_index=True).to_parquet(stem.with_suffix(".parquet"), index=False)
    meta = {"experiment": experiment, "dataset": dataset, "split": split, "model": model,
            "seed": seed, "threshold": float(threshold), "git_commit": git_commit(), **(extra or {})}
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return stem.with_suffix(".parquet")


def load_predictions(experiment: str, dataset: str, split: str, model: str | None = None):
    """Yield (meta, frame) for every saved run, optionally only one model."""
    for meta_path in sorted(pred_dir(experiment, dataset, split).glob("*.json")):
        meta = json.loads(meta_path.read_text())
        if model is None or meta["model"] == model:
            yield meta, pd.read_parquet(meta_path.with_suffix(".parquet"))
