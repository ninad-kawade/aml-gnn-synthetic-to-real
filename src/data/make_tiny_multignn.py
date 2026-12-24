"""Small HI-Small copy for fast CPU checks of IBM's Multi-GNN code.

Keeps every laundering transaction and 2% of the rest (seed 0), so it has about
106k transactions with ~4.9% laundering, re-indexes accounts, keeps time order.
IBM's split on it is the same as on HI-Small (days 0-5 / 6-7 / 8-17).
Results on it say "the code learns", never anything about real performance.

    .venv/bin/python -m src.data.make_tiny_multignn
    cd external/Multi-GNN && ../../.venv/bin/python main.py --data Tiny_HI --model gin --n_epochs 3 --testing
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "processed" / "multignn" / "Small_HI" / "formatted_transactions.csv"
OUT = ROOT / "data" / "processed" / "multignn" / "Tiny_HI" / "formatted_transactions.csv"


def main(share: float = 0.02, seed: int = 0) -> None:
    df = pd.read_csv(SRC)
    keep = (df["Is Laundering"] == 1) | (np.random.default_rng(seed).random(len(df)) < share)
    t = df[keep].copy()
    codes, _ = pd.factorize(np.ravel(t[["from_id", "to_id"]].to_numpy()))
    t["from_id"], t["to_id"] = codes[0::2], codes[1::2]
    t["EdgeID"] = np.arange(len(t))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT, index=False)
    print(f"{len(t):,} transactions, {t['Is Laundering'].sum():,} laundering -> {OUT}")


if __name__ == "__main__":
    main()
