"""Pandas re-implementation of IBM Multi-GNN's `format_kaggle_files.py`.

IBM's script needs `datatable`, which has no wheels for newer Pythons (e.g.
Kaggle notebooks). This produces the same `formatted_transactions.csv`:
same ids (first-appearance order), same timestamps, same row order.

Usage:
    python -m src.data.format_multignn <HI-Small_Trans.csv> <out_dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _interleaved_codes(a: pd.Series, b: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Ids in order of first appearance, reading row by row: a[0], b[0], a[1], b[1], ..."""
    both = np.empty(2 * len(a), dtype=object)
    both[0::2], both[1::2] = a.to_numpy(), b.to_numpy()
    codes, _ = pd.factorize(both)
    return codes[0::2], codes[1::2]


def format_kaggle(in_path: str | Path, out_dir: str | Path) -> Path:
    raw = pd.read_csv(in_path, dtype=str)
    raw.columns = ["Timestamp", "From Bank", "From Account", "To Bank", "To Account",
                   "Amount Received", "Receiving Currency", "Amount Paid",
                   "Payment Currency", "Payment Format", "Is Laundering"]

    t = pd.to_datetime(raw["Timestamp"], format="%Y/%m/%d %H:%M")
    # IBM: seconds since (midnight of the first row's day) - 10 s, using local-time .timestamp()
    epoch = (t - pd.Timestamp("1970-01-01")).dt.total_seconds()
    first_midnight = (t.iloc[0].normalize() - pd.Timestamp("1970-01-01")).total_seconds()
    ts = (epoch - (first_midnight - 10)).astype("int64")

    recv_cur, pay_cur = _interleaved_codes(raw["Receiving Currency"], raw["Payment Currency"])
    fmt, _ = pd.factorize(raw["Payment Format"])
    from_id, to_id = _interleaved_codes(raw["From Bank"] + raw["From Account"],
                                        raw["To Bank"] + raw["To Account"])

    out = pd.DataFrame({
        "EdgeID": np.arange(len(raw)),
        "from_id": from_id,
        "to_id": to_id,
        "Timestamp": ts,
        "Amount Sent": raw["Amount Paid"].astype(float),
        "Sent Currency": pay_cur,
        "Amount Received": raw["Amount Received"].astype(float),
        "Received Currency": recv_cur,
        "Payment Format": fmt,
        "Is Laundering": raw["Is Laundering"].astype(int),
    }).sort_values("Timestamp", kind="stable")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "formatted_transactions.csv"
    out.to_csv(path, index=False, float_format="%.6f")
    return path


if __name__ == "__main__":
    print(format_kaggle(sys.argv[1], sys.argv[2]))
