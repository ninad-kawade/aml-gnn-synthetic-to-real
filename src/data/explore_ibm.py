"""First look at an IBM AML dataset. Prints a Markdown report.

Usage:
    python -m src.data.explore_ibm HI-Small > outputs/eda_HI-Small.md
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def pattern_counts(name: str) -> Counter:
    text = (ROOT / "data" / "raw" / "ibm" / f"{name}_Patterns.txt").read_text()
    return Counter(re.findall(r"BEGIN LAUNDERING ATTEMPT - ([A-Z\-]+)", text))


def time_split(df: pd.DataFrame, parts=(0.6, 0.2, 0.2)) -> pd.Series:
    """Label each row train/val/test by time order (60/20/20 of rows)."""
    n = len(df)
    a, b = int(n * parts[0]), int(n * (parts[0] + parts[1]))
    lab = pd.Series("test", index=df.index)
    lab.iloc[:a] = "train"
    lab.iloc[a:b] = "val"
    return lab


def report(name: str) -> str:
    df = pd.read_parquet(ROOT / "data" / "processed" / "ibm" / f"{name}.parquet")
    n, pos = len(df), int(df.is_laundering.sum())
    out = [f"# First look: IBM AML {name}\n"]

    out.append("## Size and label\n")
    out.append(f"- Transactions: **{n:,}**")
    out.append(f"- Accounts: **{max(df.from_id.max(), df.to_id.max()) + 1:,}**")
    out.append(f"- Laundering transactions: **{pos:,}** ({pos / n:.4%}, about 1 in {n // max(pos,1):,})")
    out.append(f"- Self-transfers (same account both sides): {(df.from_id == df.to_id).mean():.1%}")
    out.append(f"- Cross-currency transfers: {(df.receiving_currency.astype(str) != df.payment_currency.astype(str)).mean():.2%}\n")

    out.append("## Time\n")
    day = df.timestamp.dt.floor("D")
    daily = df.groupby(day).agg(tx=("is_laundering", "size"), laundering=("is_laundering", "sum"))
    daily["rate_%"] = (100 * daily.laundering / daily.tx).round(3)
    out.append(f"- From {df.timestamp.min()} to {df.timestamp.max()} ({len(daily)} days)\n")
    out.append(daily.to_markdown())
    out.append("")

    out.append("\n## Laundering rate by payment format\n")
    pf = df.groupby("payment_format", observed=True).is_laundering.agg(["size", "sum", "mean"])
    pf.columns = ["tx", "laundering", "rate"]
    pf["rate"] = (100 * pf.rate).round(3).astype(str) + "%"
    out.append(pf.sort_values("laundering", ascending=False).to_markdown())

    out.append("\n## Laundering rate by currency (paid)\n")
    cu = df.groupby("payment_currency", observed=True).is_laundering.agg(["size", "sum", "mean"])
    cu.columns = ["tx", "laundering", "rate"]
    cu["rate"] = (100 * cu.rate).round(3).astype(str) + "%"
    out.append(cu.sort_values("tx", ascending=False).to_markdown())

    out.append("\n## Amounts (amount paid)\n")
    q = df.groupby("is_laundering").amount_paid.describe(percentiles=[.1, .5, .9]).round(2)
    q.index = ["normal", "laundering"]
    out.append(q.to_markdown())

    out.append("\n## Laundering patterns (from Patterns file)\n")
    pc = pattern_counts(name)
    out.append(pd.Series(pc, name="attempts").sort_values(ascending=False).to_frame().to_markdown())
    out.append(f"\nPattern attempts listed: {sum(pc.values()):,}. "
               "Not every laundering transaction belongs to a listed pattern.")

    out.append("\n## Account overlap across a 60/20/20 time split (for Experiment 2)\n")
    df["split"] = time_split(df)
    senders = {s: set(g.from_id) for s, g in df.groupby("split")}
    test = df[df.split == "test"]
    seen = test.from_id.isin(senders["train"])
    out.append(f"- Test senders also seen as senders in train: {len(senders['test'] & senders['train']) / len(senders['test']):.1%}")
    out.append(f"- Test transactions whose sender appears in train: {seen.mean():.1%}")
    out.append(f"- Test **laundering** transactions whose sender appears in train: {seen[test.is_laundering == 1].mean():.1%}")
    bad_train = set(df[(df.split == 'train') & (df.is_laundering == 1)].from_id)
    tl = test[test.is_laundering == 1]
    out.append(f"- Test laundering transactions whose sender **already laundered** in train: {tl.from_id.isin(bad_train).mean():.1%}")
    out.append(f"- Laundering rate per split: " + ", ".join(
        f"{s} {df[df.split == s].is_laundering.mean():.4%}" for s in ["train", "val", "test"]))
    return "\n".join(out)


if __name__ == "__main__":
    print(report(sys.argv[1] if len(sys.argv) > 1 else "HI-Small"))
