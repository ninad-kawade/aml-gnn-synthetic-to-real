"""Load IBM AMLworld transaction CSVs into a clean Parquet file.

Output columns (one row per transaction, sorted by time):
    edge_id, timestamp, from_bank, from_account, to_bank, to_account,
    from_id, to_id, amount_received, receiving_currency, amount_paid,
    payment_currency, payment_format, is_laundering

`from_id` / `to_id` are integer account ids (bank + account string), shared
across the whole file. The raw CSV repeats the header "Account" twice, so we
rename columns by position.

Usage:
    python -m src.data.ibm HI-Small
    python -m src.data.ibm LI-Small
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "ibm"
OUT = ROOT / "data" / "processed" / "ibm"

COLUMNS = [
    "timestamp", "from_bank", "from_account", "to_bank", "to_account",
    "amount_received", "receiving_currency", "amount_paid",
    "payment_currency", "payment_format", "is_laundering",
]
DTYPES = {
    "from_bank": "string", "from_account": "string",
    "to_bank": "string", "to_account": "string",
    "amount_received": "float64", "amount_paid": "float64",
    "receiving_currency": "category", "payment_currency": "category",
    "payment_format": "category", "is_laundering": "int8",
}


def load_raw(name: str) -> pd.DataFrame:
    df = pd.read_csv(RAW / f"{name}_Trans.csv", header=0, names=COLUMNS, dtype=DTYPES)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y/%m/%d %H:%M")
    return df


def to_clean(df: pd.DataFrame) -> pd.DataFrame:
    # Stable sort keeps the original order for transactions in the same minute.
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    df.insert(0, "edge_id", range(len(df)))
    src = df["from_bank"] + "_" + df["from_account"]
    dst = df["to_bank"] + "_" + df["to_account"]
    codes, _ = pd.factorize(pd.concat([src, dst], ignore_index=True))
    n = len(df)
    df.insert(6, "from_id", codes[:n].astype("int64"))
    df.insert(7, "to_id", codes[n:].astype("int64"))
    return df


def build(name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{name}.parquet"
    df = to_clean(load_raw(name))
    df.to_parquet(out, index=False)
    print(f"{name}: {len(df):,} rows, {df[['from_id','to_id']].max().max()+1:,} accounts -> {out}")
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:] or ["HI-Small", "LI-Small"]:
        build(arg)
