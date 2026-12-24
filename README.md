# GNN for Anti-Money-Laundering: Does Synthetic Training Transfer to Real Data?

Portfolio research project. Full plan: [SETUP_PLAN.md](SETUP_PLAN.md).

## Experiments
1. **Best model on IBM AML**: XGBoost + graph features vs GIN/PNA vs Multi-GNN (HI and LI)
2. **Unseen senders**: sender-disjoint splits + sender-lookup baseline (IBM and Elliptic2)
3. **Synthetic → real**: train on IBM AML, test on Elliptic2 after aligning tasks and features
4. **Why**: ablations inside each experiment (architecture parts, split type, feature groups)
5. **Demo**: plain-language explanations + live scoring (Kafka + FastAPI)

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
- Full runs are slow on this CPU; use a Kaggle/Colab GPU for them.
- Plain GIN/PNA (no `--ego`) have all-zero node features after normalisation and start slowly: on Tiny_HI, PNA scores F1 0 for epochs 2-5 and only learns from epoch ~7. F1 0 after a few epochs on HI-Small is expected; judge them after the full 100 epochs.
- The same `--seed` does not give bit-identical runs (neighbour sampling), so we report mean ± std over seeds.
- IBM's own `best_test_f1` (wandb) never sets `best_val_f1` at epoch 0. Our notebook picks the best validation epoch itself from the log, so it is not affected.

## Data (not in git)
- IBM AML: Kaggle `ealtman2019/ibm-transactions-for-anti-money-laundering-aml` → `data/raw/ibm/`
- Elliptic2: elliptic.co/elliptic2 → `data/raw/elliptic2/`
