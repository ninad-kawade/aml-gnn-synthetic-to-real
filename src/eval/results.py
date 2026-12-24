"""One results table for the whole project: outputs/results.csv.

Every run appends one row (experiment, dataset, model, split, seed, metrics,
git commit). XGBoost and GNN scripts both write here, so comparisons live in
one place even though they run in separate processes (see src/runtime.py).

    python -m src.eval.results            # mean ± std per setting
"""
from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "outputs" / "results.csv"
KEYS = ["experiment", "dataset", "model", "split"]


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True)
        return sha + ("-dirty" if dirty.strip() else "")
    except Exception:
        return "unknown"


def log_result(experiment: str, dataset: str, model: str, split: str, seed: int,
               metrics: dict, notes: str = "") -> None:
    row = {"time": datetime.now().isoformat(timespec="seconds"), "experiment": experiment,
           "dataset": dataset, "model": model, "split": split, "seed": seed,
           **{k: round(float(v), 6) for k, v in metrics.items()},
           "git_commit": git_commit(), "notes": notes}
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(RESULTS, index=False)


def summary(df: pd.DataFrame | None = None, metrics=("test_f1", "test_pr_auc", "test_core_f1", "test_core_pr_auc")) -> pd.DataFrame:
    """Mean ± std over seeds, in percent.

    Quick smoke tests are left out, and a seed that was rerun counts once (latest row).
    """
    df = pd.read_csv(RESULTS) if df is None else df
    df = df[df["notes"].fillna("").ne("quick")].drop_duplicates(KEYS + ["seed"], keep="last")
    metrics = [m for m in metrics if m in df]
    g = df.groupby(KEYS)[metrics]
    out = (100 * g.mean()).round(2).astype(str) + " ± " + (100 * g.std().fillna(0)).round(2).astype(str)
    out["seeds"] = g.size()
    return out.reset_index()


if __name__ == "__main__":
    print(summary().to_string(index=False))
