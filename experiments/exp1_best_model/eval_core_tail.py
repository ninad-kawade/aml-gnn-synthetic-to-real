"""Step 1: core-day vs tail-day evaluation, from saved per-transaction predictions.

Question: how much of a model's published-style test score comes from the
near-empty tail days at the end of IBM's Small datasets?

For every saved run (model x seed) this reports, at the threshold chosen on
validation:
    segments  all / core / tail test rows: F1, precision, recall, PR-AUC,
              PR-AUC / prevalence, precision@recall, rows, positives
    per day   the same, one row per test day
    shares    what part of the model's true positives sit in the tail
plus a no-learning reference, "TailFlag": flag every transaction on a
near-empty day, flag nothing else. It uses only daily transaction counts,
which a bank knows without labels. If it scores well on "all test", the
standard protocol rewards something that is not laundering detection.

    .venv/bin/python -m experiments.exp1_best_model.eval_core_tail --dataset HI-Small
    .venv/bin/python -m experiments.exp1_best_model.eval_core_tail --experiment exp1_best_model_quick

Writes outputs/core_tail/<experiment>/<dataset>/{segments,per_day}.csv and summary.md.
Runs in any environment (no xgboost, no torch).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.metrics import scores
from src.eval.predictions import load_predictions
from src.eval.segments import attach, edge_table

ROOT = Path(__file__).resolve().parents[2]
SHOW = ["f1", "precision", "recall", "pr_auc", "pr_auc_lift", "p_at_r10", "p_at_r50"]
PCT = {"f1", "precision", "recall", "pr_auc", "p_at_r10", "p_at_r50", "prevalence",
       "tail_share_of_tp", "tail_share_of_pos", "tail_share_of_rows"}


def segment_rows(test: pd.DataFrame, thr: float, model: str, seed) -> list[dict]:
    rows = []
    for seg, mask in (("all", np.ones(len(test), bool)), ("core", test["segment"].eq("core").to_numpy()),
                      ("tail", test["segment"].eq("tail").to_numpy())):
        sub = test[mask]
        rows.append({"model": model, "seed": seed, "segment": seg,
                     **scores(sub["label"].to_numpy(), sub["score"].to_numpy(), thr)})
    return rows


def tp_shares(test: pd.DataFrame, thr: float) -> dict:
    tp = (test["score"] >= thr) & (test["label"] == 1)
    tail = test["segment"].eq("tail")
    return {"tail_share_of_tp": float(tp[tail].sum() / max(tp.sum(), 1)),
            "tail_share_of_pos": float(test.loc[tail, "label"].sum() / test["label"].sum()),
            "tail_share_of_rows": float(tail.mean())}


def mean_std(df: pd.DataFrame, by: list[str], cols: list[str]) -> pd.DataFrame:
    g = df.groupby(by, sort=False)[cols]
    m, s = g.mean(), g.std().fillna(0)
    out = pd.DataFrame(index=m.index)
    for c in cols:
        k = 100 if c in PCT else 1
        d = 3 if c == "tail_share_of_rows" else 2
        out[c] = [f"{k * a:.{d}f} ± {k * b:.{d}f}" if b else f"{k * a:.{d}f}" for a, b in zip(m[c], s[c])]
    out["seeds"] = g.size()
    return out.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="HI-Small")
    ap.add_argument("--experiment", default="exp1_best_model")
    ap.add_argument("--split", default="ibm_time")
    ap.add_argument("--ibm_eval_only", action="store_true",
                    help="GNNs: score only the edges IBM's own evaluation scored (reproduces its logged F1). "
                         "Default: every test row, the same rows as XGBoost.")
    args = ap.parse_args()

    edges = edge_table(args.dataset)
    seg_rows, day_rows, share_rows = [], [], []
    for meta, pred in load_predictions(args.experiment, args.dataset, args.split):
        test = attach(pred, edges).query("part == 'test'")
        if args.ibm_eval_only:
            test = test[test["ibm_eval"]]
        model, seed, thr = meta["model"], meta["seed"], meta["threshold"]
        seg_rows += segment_rows(test, thr, model, seed)
        share_rows.append({"model": model, "seed": seed, **tp_shares(test, thr)})
        for day, sub in test.groupby("day"):
            day_rows.append({"model": model, "seed": seed, "day": day, "segment": sub["segment"].iat[0],
                             **scores(sub["label"].to_numpy(), sub["score"].to_numpy(), thr)})
    if not seg_rows:
        raise SystemExit(f"no predictions under outputs/predictions/{args.experiment}/{args.dataset}/{args.split}")

    # No-learning reference: flag every tail-day transaction.
    test_edges = edges[edges["part"] == "test"].assign(segment=lambda d: np.where(d["core_day"], "core", "tail"))
    test_edges["score"] = (test_edges["segment"] == "tail").astype(float)
    seg_rows += segment_rows(test_edges, 0.5, "TailFlag (no learning)", "-")

    seg, per_day, shares = pd.DataFrame(seg_rows), pd.DataFrame(day_rows), pd.DataFrame(share_rows)
    out = ROOT / "outputs" / "core_tail" / args.experiment / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    seg.to_csv(out / "segments.csv", index=False)
    per_day.to_csv(out / "per_day.csv", index=False)

    t_seg = mean_std(seg, ["model", "segment"], SHOW + ["prevalence"])
    t_seg.insert(2, "rows", seg.groupby(["model", "segment"], sort=False)["n_rows"].first().to_numpy())
    t_seg.insert(3, "positives", seg.groupby(["model", "segment"], sort=False)["n_pos"].first().to_numpy())
    t_day = mean_std(per_day, ["model", "day", "segment"], ["f1", "precision", "recall", "prevalence"])
    t_day.insert(3, "rows", per_day.groupby(["model", "day"], sort=False)["n_rows"].first().to_numpy())
    t_day.insert(4, "positives", per_day.groupby(["model", "day"], sort=False)["n_pos"].first().to_numpy())
    t_share = mean_std(shares, ["model"], ["tail_share_of_tp", "tail_share_of_pos", "tail_share_of_rows"])

    gap = seg.pivot_table(index=["model", "seed"], columns="segment", values=["f1", "pr_auc"])
    gap = pd.DataFrame({"f1_all_minus_core": 100 * (gap["f1"]["all"] - gap["f1"]["core"]),
                        "pr_auc_all_minus_core": 100 * (gap["pr_auc"]["all"] - gap["pr_auc"]["core"])})
    t_gap = mean_std(gap.reset_index(), ["model"], list(gap.columns))

    md = [f"# Core vs tail days: {args.dataset} ({args.experiment}, {args.split})", "",
          ("Rows: only edges IBM's own evaluation scored (--ibm_eval_only)." if args.ibm_eval_only
           else "Rows: every test transaction, same rows for every model."), "",
          "Threshold chosen on validation for each run; mean ± std over seeds. Percent except pr_auc_lift (× chance).", "",
          "## By segment", "", t_seg.to_markdown(index=False), "",
          "## Inflation: all-test minus core-days (points)", "", t_gap.to_markdown(index=False), "",
          "## Where the true positives are", "", t_share.to_markdown(index=False), "",
          "## Per test day", "", t_day.to_markdown(index=False), ""]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"wrote {out}/summary.md, segments.csv, per_day.csv")


if __name__ == "__main__":
    main()
