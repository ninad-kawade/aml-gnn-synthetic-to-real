"""IBM Multi-GNN's time split, re-implemented without torch.

IBM (external/Multi-GNN/data_loading.py) groups transactions by day, then picks
the two cut days whose train/val/test shares are closest to 60/20/20 (smallest
worst-case relative error). Whole days go to one split.

What each split may "see" (same as IBM's graphs):
    train rows: train edges only
    val rows:   train + val edges
    test rows:  all edges

On HI-Small this gives train = days 0-5, val = 6-7, test = 8-17, matching the
split IBM's code logs.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Split:
    train_days: list[int]
    val_days: list[int]
    test_days: list[int]
    train: np.ndarray  # boolean masks over rows of the input frame
    val: np.ndarray
    test: np.ndarray
    test_core: np.ndarray  # test rows on normal-volume days (see core_days)

    def visible(self, part: str) -> np.ndarray:
        """Rows whose edges are in the graph when scoring `part`."""
        return {"train": self.train, "val": self.train | self.val,
                "test": np.ones_like(self.train)}[part]


def day_index(ts: pd.Series) -> np.ndarray:
    """Day number counted from the first transaction (IBM: seconds since first ts // 86400)."""
    secs = (ts - ts.min()).dt.total_seconds().to_numpy()
    return (secs // 86400).astype(int)


def ibm_time_split(df: pd.DataFrame, shares=(0.6, 0.2, 0.2)) -> Split:
    day = day_index(df["timestamp"])
    n_days = day.max() + 1
    per_day = np.bincount(day, minlength=n_days)

    best, best_score = None, np.inf
    for i, j in itertools.combinations(range(n_days), 2):  # same search order as IBM
        totals = np.array([per_day[:i].sum(), per_day[i:j].sum(), per_day[j:].sum()])
        props = totals / totals.sum()
        score = max(abs(p - t) / t for p, t in zip(props, shares))
        if score < best_score:  # strict <, like min() over IBM's dict: first best wins
            best, best_score = (i, j), score

    i, j = best
    core = core_days(per_day)
    return Split(
        train_days=list(range(i)), val_days=list(range(i, j)), test_days=list(range(j, n_days)),
        train=day < i, val=(day >= i) & (day < j), test=day >= j,
        test_core=(day >= j) & np.isin(day, core),
    )


def core_days(per_day: np.ndarray, min_share_of_median: float = 0.05) -> np.ndarray:
    """Days with normal volume.

    IBM's Small datasets end with a tail of near-empty days (HI-Small: days 10-17,
    1,108 transactions, ~59% laundering) that hold ~40% of the test positives and
    are easy to score. Metrics on `test_core` leave them out.
    """
    return np.where(per_day >= min_share_of_median * np.median(per_day))[0]
