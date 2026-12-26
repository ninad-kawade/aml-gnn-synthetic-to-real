# GNN for Anti-Money-Laundering: Does Synthetic Training Transfer to Real Data?

Portfolio research project, **work in progress**. Can graph neural networks catch money laundering
better than a tuned tree model, and does what they learn on synthetic data carry over to real data?
Full plan: [SETUP_PLAN.md](SETUP_PLAN.md) · literature review (14 sources): [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md).

## Results so far (IBM AML HI-Small, IBM's time split)

Dataset: 5.08M transactions, 515k accounts, 0.10% laundering. Test set: 863,900 transactions, 1,611 laundering.
Threshold picked on validation. "Core days" = the normal-volume test days (see the finding below).

| Model | Seeds | Test F1 (all days) | Test F1 (core days) | PR-AUC (all) | PR-AUC (core) |
|:--|--:|--:|--:|--:|--:|
| XGBoost + graph features | 5 | 76.8 ± 0.3 | 65.3 ± 0.8 | 77.5 | 62.3 |
| Multi-PNA (IBM Multi-GNN, all adaptations) | 1 | 64.6 | 51.5 | 61.7 | 47.3 |

Early numbers. Multi-PNA has one seed so far and is below the ~68 F1 reported in the Multi-GNN paper.
More seeds, plain GIN/PNA and LI-Small come next, so **no "trees beat GNNs" claim yet**.

**Finding: the standard time split inflates scores.** Test days 10–17 are almost empty (1,108 transactions,
0.13% of test rows) but hold **655 of the 1,611 test laundering cases (41%)**, at ~59% laundering rate.
Flagging *every* tail-day transaction with no model at all already scores 48 F1 on the full test set.
Multi-PNA loses 13 F1 points when measured only on normal days, and XGBoost loses 11.
Published HI-Small numbers use the same split, so they carry this inflation too. We report both views
(`test_*` comparable to papers, `test_core_*` on normal days): [eval_core_tail.py](experiments/exp1_best_model/eval_core_tail.py).

## Experiments
| # | Question | Status |
|:--|:--|:--|
| 1 | **Best model on IBM AML**: XGBoost + graph features vs GIN/PNA vs Multi-GNN (HI and LI) | in progress |
| 2 | **Unseen accounts**: account-disjoint and pattern-held-out splits on IBM AML, plus an account-lookup baseline | planned |
| 3 | **Synthetic → real**: train on IBM AML, test on Elliptic2 after aligning tasks and features | planned |
| 4 | **Why**: ablations inside each experiment (architecture parts, split type, feature groups) | planned |
| 5 | **Demo**: plain-language explanations + live scoring (Kafka + FastAPI) | planned |

Exp 2 moved from Elliptic2 to IBM AML because the Elliptic2 sender shortcut is already published
(Uddin 2026, see the literature review).

## Layout
- `src/data`: IBM loading, EDA, Multi-GNN formatting · `src/splits`: time split + core/tail days
- `src/features`: graph features for XGBoost · `src/eval`: metrics, per-transaction predictions, results log
- `experiments/exp1_best_model`: XGBoost runner, core/tail evaluation
- `patches/`: fixes and score saving for IBM's Multi-GNN · `notebooks/kaggle`: GPU reproduction notebook

## Environment (Intel Mac, macOS 12)

```bash
uv python install 3.10
uv venv --python 3.10 .venv && source .venv/bin/activate
export UV_LINK_MODE=copy
uv pip install "torch==2.2.2" "numpy<2"
uv pip install --only-binary :all: torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.2.0+cpu.html
uv pip install -r requirements.lock.txt -f https://data.pyg.org/whl/torch-2.2.0+cpu.html
```

Why these choices:
- **Python 3.10**: PyG's Intel-Mac builds of `torch-sparse`/`torch-scatter` only exist up to 3.10.
- **torch 2.2.2**: the last PyTorch release for Intel Macs; needs `numpy<2`.
- **No `pyg-lib`**: its Intel-Mac build is broken (it links to a Python 3.12 that isn't there). `torch-sparse` does the neighbour sampling instead.
- **XGBoost and PyTorch never run in the same script**: they crash together on this machine (OpenMP clash). See [src/runtime.py](src/runtime.py).

## Running XGBoost + graph features

```bash
.venv/bin/python -m experiments.exp1_best_model.run_xgboost --dataset HI-Small            # 5 seeds
.venv/bin/python -m experiments.exp1_best_model.run_xgboost --dataset HI-Small --groups tx  # feature ablation
.venv/bin/python -m experiments.exp1_best_model.eval_core_tail                            # core vs tail tables
```

Results go to `outputs/results.csv`, per-transaction scores go to `outputs/predictions/`.

## Running IBM's Multi-GNN (reproduction)

```bash
git clone https://github.com/IBM/Multi-GNN external/Multi-GNN   # then set data_config.json paths
cd external/Multi-GNN
../../.venv/bin/python format_kaggle_files.py ../../data/raw/ibm/HI-Small_Trans.csv
mkdir -p ../../data/processed/multignn/Small_HI
mv ../../data/raw/ibm/formatted_transactions.csv ../../data/processed/multignn/Small_HI/
../../.venv/bin/python main.py --data Small_HI --model gin --testing
../../.venv/bin/python main.py --data Small_HI --model pna --emlps --reverse_mp --ego --ports --testing
```

Apply our patch first (PyG >= 2.6 needs `AddEgoIds.forward`, else `--ego` crashes); the Kaggle notebook does the same edit itself:

```bash
git -C external/Multi-GNN apply ../../patches/multignn-addegoids-forward.patch
```

To also save per-transaction scores (needed for core/tail days, pattern types, unseen accounts),
apply the second patch and add `--save_preds <folder>`:

```bash
git -C external/Multi-GNN apply ../../patches/multignn-save-predictions.patch
../../.venv/bin/python main.py --data Small_HI --model gin --testing --save_preds ../../outputs/predictions
```

It writes `<folder>/exp1_best_model/HI-Small/ibm_time/<GIN|PNA|Multi-GIN|Multi-PNA>__seed<k>.parquet`
(+ `.json`) in the same format as XGBoost (`src/eval/predictions.py`), each time validation F1 reaches a
new best. IBM's evaluation skips seed edges the neighbour sampler left out; the patch scores those in a
second pass and marks them `ibm_eval = False`, so the logged F1 is unchanged and every row has a score.
Then: `python -m experiments.exp1_best_model.eval_core_tail` (add `--ibm_eval_only` for IBM's row set).
Checked on Tiny_HI (GIN and Multi-GIN, incl. `--num_neighs 2 2` to force skipped edges): F1 recomputed
from the file equals the logged F1 exactly; labels and days match the dataset.

Fast CPU check of all four models (about 6 minutes): `python -m src.data.make_tiny_multignn`, then `--data Tiny_HI --n_epochs 3`.

Known quirks:
- `--num_neighs` on the command line crashes IBM's code (read as text); the save-predictions patch fixes it (`type=int`). The default `[100, 100]` works either way.
- `--testing` turns off wandb logging (no account needed).
- Full runs are slow on this CPU; use a GPU (Kaggle/Colab or a university server). Multi-PNA on HI-Small: ~45 min of CPU port numbering, then ~8 min/epoch on an L40S.
- Plain GIN/PNA (no `--ego`) have all-zero node features after normalisation and start slowly: on Tiny_HI, PNA scores F1 0 for epochs 2-5 and only learns from epoch ~7. F1 0 after a few epochs on HI-Small is expected; judge them after the full 100 epochs.
- The same `--seed` does not give bit-identical runs (neighbour sampling), so we report mean ± std over seeds.
- IBM's own `best_test_f1` (wandb) never sets `best_val_f1` at epoch 0. Our notebook picks the best validation epoch itself from the log, so it is not affected.

## Data (not in git)
- IBM AML: Kaggle `ealtman2019/ibm-transactions-for-anti-money-laundering-aml` → `data/raw/ibm/`
- Elliptic2: elliptic.co/elliptic2 → `data/raw/elliptic2/`
