"""Edge-level features for tree models (XGBoost) on IBM AML.

Each transaction gets three groups of features (group = name prefix, used for
ablations in Experiment 4):

    tx_*    the transaction itself: amounts, currencies, format, time of day
    acct_*  sender's and receiver's account: degrees, unique counterparties,
            amount stats, number of formats/currencies, active days
    local_* the transaction's neighbourhood: same-day fan-out/fan-in, how often
            this pair trades, whether money also flows back

Account and local features are computed on a *visible* graph: the edges a
model is allowed to see when scoring that split (Split.visible). That is the
same view IBM's GNNs get, so XGBoost is not given extra information.
Raw timestamps are left out on purpose: they would mostly encode which split a
row is in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _bincount(idx: np.ndarray, n: int, weights=None) -> np.ndarray:
    return np.bincount(idx, weights=weights, minlength=n).astype("float64")


def _group_max(idx: np.ndarray, values: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n)
    np.maximum.at(out, idx, values)
    return out


def _n_unique_per(idx: np.ndarray, other: np.ndarray, n: int) -> np.ndarray:
    """For each id in idx: number of distinct `other` values it appears with."""
    pairs = np.unique(idx.astype(np.int64) * (other.max() + 1) + other)
    return _bincount(pairs // (other.max() + 1), n)


def tx_features(df: pd.DataFrame) -> pd.DataFrame:
    paid, recv = df["amount_paid"].to_numpy(), df["amount_received"].to_numpy()
    return pd.DataFrame({
        "tx_log_paid": np.log1p(paid),
        "tx_log_received": np.log1p(recv),
        "tx_paid_received_ratio": np.log1p(paid) - np.log1p(recv),
        "tx_pay_currency": df["payment_currency"].cat.codes.to_numpy(),
        "tx_recv_currency": df["receiving_currency"].cat.codes.to_numpy(),
        "tx_format": df["payment_format"].cat.codes.to_numpy(),
        "tx_cross_currency": (df["payment_currency"].astype(str) != df["receiving_currency"].astype(str)).to_numpy(),
        "tx_cross_bank": (df["from_bank"] != df["to_bank"]).to_numpy(),
        "tx_self": (df["from_id"] == df["to_id"]).to_numpy(),
        "tx_round_amount": (np.mod(paid, 100) == 0),
        "tx_hour": df["timestamp"].dt.hour.to_numpy(),
    }, index=df.index).astype("float32")


def account_table(vis: pd.DataFrame, n_accounts: int) -> dict[str, np.ndarray]:
    """Per-account stats over the visible edges. Arrays indexed by account id."""
    src, dst = vis["from_id"].to_numpy(), vis["to_id"].to_numpy()
    amt = np.log1p(vis["amount_paid"].to_numpy())
    fmt = vis["payment_format"].cat.codes.to_numpy().astype(np.int64)
    cur = vis["payment_currency"].cat.codes.to_numpy().astype(np.int64)
    day = ((vis["timestamp"] - vis["timestamp"].min()).dt.total_seconds().to_numpy() // 86400).astype(np.int64)
    n = n_accounts

    out_deg, in_deg = _bincount(src, n), _bincount(dst, n)
    t = {
        "out_deg": out_deg,
        "in_deg": in_deg,
        "out_uniq": _n_unique_per(src, dst, n),
        "in_uniq": _n_unique_per(dst, src, n),
        "out_amt_mean": _bincount(src, n, amt) / np.maximum(out_deg, 1),
        "in_amt_mean": _bincount(dst, n, amt) / np.maximum(in_deg, 1),
        "out_amt_max": _group_max(src, amt, n),
        "in_amt_max": _group_max(dst, amt, n),
        "out_n_formats": _n_unique_per(src, fmt, n),
        "out_n_currencies": _n_unique_per(src, cur, n),
        "active_days": _n_unique_per(np.concatenate([src, dst]), np.concatenate([day, day]), n),
    }
    t["out_in_ratio"] = np.log1p(t["out_deg"]) - np.log1p(t["in_deg"])
    return t


def local_features(vis: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Neighbourhood counts for `rows`, counted over the visible edges."""
    def day_of(d):
        return (d["timestamp"].dt.normalize() - pd.Timestamp("1970-01-01")).dt.days.to_numpy().astype(np.int64)

    n = int(max(vis["from_id"].max(), vis["to_id"].max(), rows["from_id"].max(), rows["to_id"].max())) + 1
    vs, vd, vday = vis["from_id"].to_numpy(), vis["to_id"].to_numpy(), day_of(vis)
    rs, rd, rday = rows["from_id"].to_numpy(), rows["to_id"].to_numpy(), day_of(rows)

    def count_lookup(keys_vis: np.ndarray, keys_rows: np.ndarray) -> np.ndarray:
        u, c = np.unique(keys_vis, return_counts=True)
        pos = np.clip(np.searchsorted(u, keys_rows), 0, len(u) - 1)
        return np.where(u[pos] == keys_rows, c[pos], 0).astype("float32")

    pair = lambda a, b: a.astype(np.int64) * n + b
    return pd.DataFrame({
        "local_src_out_same_day": count_lookup(pair(vs, vday), pair(rs, rday)),
        "local_dst_in_same_day": count_lookup(pair(vd, vday), pair(rd, rday)),
        "local_pair_count": count_lookup(pair(vs, vd), pair(rs, rd)),
        "local_reverse_pair_count": count_lookup(pair(vd, vs), pair(rs, rd)),
    }, index=rows.index)


def build_features(df: pd.DataFrame, rows_mask: np.ndarray, visible_mask: np.ndarray) -> pd.DataFrame:
    """Features for df[rows_mask], computed on the graph df[visible_mask]."""
    vis, rows = df[visible_mask], df[rows_mask]
    n_accounts = int(df[["from_id", "to_id"]].to_numpy().max()) + 1
    acct = account_table(vis, n_accounts)
    s, d = rows["from_id"].to_numpy(), rows["to_id"].to_numpy()
    acct_cols = {}
    for name, arr in acct.items():
        acct_cols[f"acct_src_{name}"] = arr[s]
        acct_cols[f"acct_dst_{name}"] = arr[d]
    return pd.concat([
        tx_features(rows),
        pd.DataFrame(acct_cols, index=rows.index).astype("float32"),
        local_features(vis, rows),
    ], axis=1)
