"""Attach day number and evaluation segment to saved predictions.

Segments of the test period (IBM time split, src/splits/time_split.py):
    all   every test row (what published papers report)
    core  test days with normal volume (HI-Small: days 8-9)
    tail  the near-empty days after the simulation's main window
          (HI-Small: days 10-17, 1,108 rows, ~59% laundering)

Labels and days come from the dataset file, never from the prediction file,
so a model cannot be scored on a different slice by mistake.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.splits.time_split import core_days, day_index, ibm_time_split

ROOT = Path(__file__).resolve().parents[2]


def edge_table(dataset: str) -> pd.DataFrame:
    """One row per transaction: edge_id, day, label, part, core flag."""
    df = pd.read_parquet(ROOT / "data" / "processed" / "ibm" / f"{dataset}.parquet",
                         columns=["edge_id", "timestamp", "is_laundering"])
    day = day_index(df["timestamp"])
    split = ibm_time_split(df)
    part = np.select([split.train, split.val, split.test], ["train", "val", "test"])
    core = np.isin(day, core_days(np.bincount(day)))
    return pd.DataFrame({"edge_id": df["edge_id"].to_numpy(), "day": day.astype(np.int16),
                         "label": df["is_laundering"].to_numpy().astype(np.int8),
                         "part": part, "core_day": core})


def attach(pred: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """Join predictions to the edge table and check they line up with the dataset.

    Checks: every edge_id exists; label, day and part agree with the dataset; every
    row of each predicted part is scored (a model may not skip transactions).
    Day and label used downstream always come from the dataset, not the file.
    """
    pred = pred.rename(columns={"day": "day_pred"})
    m = pred.merge(edges, on="edge_id", how="left", suffixes=("", "_ds"), validate="one_to_one")
    if m["day"].isna().any():
        raise ValueError(f"{m['day'].isna().sum()} predicted edge_ids are not in the dataset")
    if "y" in m and (m["y"] != m["label"]).any():
        raise ValueError("labels in the prediction file differ from the dataset: edge ids misaligned")
    if "day_pred" in m and (m["day_pred"] != m["day"]).any():
        raise ValueError("days in the prediction file differ from the dataset: edge ids misaligned")
    if (m["part"] != m["part_ds"]).any():
        raise ValueError("prediction 'part' differs from the IBM time split")
    for part, n in m["part"].value_counts().items():
        expected = int((edges["part"] == part).sum())
        if n != expected:
            raise ValueError(f"{part}: {n:,} rows scored, the split has {expected:,}. "
                             "Every row must be scored (GNNs: run with the save-predictions patch)")
    if "ibm_eval" not in m:  # files saved before the column existed: XGBoost, all rows
        m["ibm_eval"] = True
    m["segment"] = np.where(m["core_day"], "core", "tail")
    return m.drop(columns=["part_ds", "day_pred"], errors="ignore")
