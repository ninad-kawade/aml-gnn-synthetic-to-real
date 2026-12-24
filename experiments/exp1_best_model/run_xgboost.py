"""Experiment 1: XGBoost + graph features on IBM AML (laptop CPU).

Same time split and same visible graphs as IBM's GNNs, so rows in
outputs/results.csv are comparable with the Multi-GNN runs.

    .venv/bin/python -m experiments.exp1_best_model.run_xgboost --dataset HI-Small
    .venv/bin/python -m experiments.exp1_best_model.run_xgboost --dataset HI-Small --groups tx       # ablation
    .venv/bin/python -m experiments.exp1_best_model.run_xgboost --dataset HI-Small --seeds 0 --quick  # fast check

Features are cached in data/processed/features/ after the first run.
Per-transaction val/test scores are saved to outputs/predictions/ (src/eval/predictions.py);
slice them with experiments/exp1_best_model/eval_core_tail.py.
"""
from __future__ import annotations

from src.runtime import xgboost_only

xgboost_only()

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from src.eval.metrics import best_f1_threshold, scores
from src.eval.predictions import save_predictions
from src.eval.results import log_result
from src.features.graph_features import build_features
from src.splits.time_split import day_index, ibm_time_split

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "processed" / "features"
GROUPS = ("tx", "acct", "local")


def load_features(dataset: str) -> tuple[dict, np.ndarray, dict[str, np.ndarray]]:
    """Features per split, a mask over test rows marking the core (normal-volume) days,
    and the (edge_id, day) of every row per split (row order = feature cache order)."""
    df = pd.read_parquet(ROOT / "data" / "processed" / "ibm" / f"{dataset}.parquet")
    split = ibm_time_split(df)
    print(f"split days  train {split.train_days}  val {split.val_days}  test {split.test_days}")
    out, edge_ids = {}, {}
    day = day_index(df["timestamp"])
    for part in ("train", "val", "test"):
        path = CACHE / f"{dataset}_ibmtime_{part}.parquet"
        mask = getattr(split, part)
        y = df.loc[mask, "is_laundering"].to_numpy().astype(int)
        edge_ids[part] = (df.loc[mask, "edge_id"].to_numpy(), day[mask])
        if path.exists():
            X = pd.read_parquet(path)
        else:
            t0 = time.time()
            X = build_features(df, mask, split.visible(part)).reset_index(drop=True)
            CACHE.mkdir(parents=True, exist_ok=True)
            X.to_parquet(path, index=False)
            print(f"  built {part} features {X.shape} in {time.time() - t0:.0f}s")
        print(f"  {part:5s} rows {len(y):>9,}  laundering {y.sum():>5,} ({100 * y.mean():.3f}%)")
        if len(X) != len(y):
            raise ValueError(f"cached {part} features have {len(X)} rows, split has {len(y)}: delete {path}")
        out[part] = (X, y)
    core = split.test_core[split.test]
    print(f"  test core rows {core.sum():,}  laundering {out['test'][1][core].sum():,} "
          f"(normal-volume days only, see src/splits/time_split.core_days)")
    return out, core, edge_ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="HI-Small")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--groups", default=",".join(GROUPS), help="feature groups, e.g. tx,acct")
    ap.add_argument("--quick", action="store_true", help="fewer trees, for a smoke test")
    args = ap.parse_args()

    groups = args.groups.split(",")
    data, core, edge_ids = load_features(args.dataset)
    cols = [c for c in data["train"][0].columns if c.split("_")[0] in groups]
    (Xtr, ytr), (Xva, yva), (Xte, yte) = (data[p] for p in ("train", "val", "test"))
    Xtr, Xva, Xte = Xtr[cols], Xva[cols], Xte[cols]
    print(f"{len(cols)} features, groups {groups}")

    model_name = "XGBoost+GF" if groups == list(GROUPS) else f"XGBoost[{'+'.join(groups)}]"
    for seed in args.seeds:
        t0 = time.time()
        clf = xgb.XGBClassifier(
            n_estimators=100 if args.quick else 2000, learning_rate=0.05, max_depth=8,
            min_child_weight=1, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            scale_pos_weight=5.0, tree_method="hist", eval_metric="aucpr",
            early_stopping_rounds=100, n_jobs=-1, random_state=seed,
        )
        clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        p_va, p_te = clf.predict_proba(Xva)[:, 1], clf.predict_proba(Xte)[:, 1]
        thr = best_f1_threshold(yva, p_va)
        val, test = scores(yva, p_va, thr), scores(yte, p_te, thr)
        test_core = scores(yte[core], p_te[core], thr)
        test_tail = scores(yte[~core], p_te[~core], thr)
        metrics = {**{f"val_{k}": v for k, v in val.items() if k != "threshold"},
                   **{f"test_{k}": v for k, v in test.items()},
                   **{f"test_core_{k}": v for k, v in test_core.items() if k != "threshold"},
                   **{f"test_tail_{k}": v for k, v in test_tail.items() if k != "threshold"},
                   "best_iteration": clf.best_iteration}
        log_result("exp1_best_model", args.dataset, model_name, "ibm_time", seed, metrics,
                   notes="quick" if args.quick else "")
        save_predictions("exp1_best_model" + ("_quick" if args.quick else ""), args.dataset,
                         "ibm_time", model_name, seed,
                         {"val": (edge_ids["val"][0], yva, p_va, edge_ids["val"][1]),
                          "test": (edge_ids["test"][0], yte, p_te, edge_ids["test"][1])},
                         threshold=thr, extra={"best_iteration": int(clf.best_iteration),
                                               "features": cols, "quick": args.quick})
        print(f"seed {seed}: test F1 {100 * test['f1']:.2f}  PR-AUC {100 * test['pr_auc']:.2f}  "
              f"| core F1 {100 * test_core['f1']:.2f}  PR-AUC {100 * test_core['pr_auc']:.2f}  "
              f"(val F1 {100 * val['f1']:.2f}, thr {thr:.3f}, trees {clf.best_iteration}, "
              f"{time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
