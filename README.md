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

Fast CPU check of all four models (about 6 minutes): `python -m src.data.make_tiny_multignn`, then `--data Tiny_HI --n_epochs 3`.

Known quirks:
- Don't pass `--num_neighs` on the command line: IBM's parser reads it as text and the sampler crashes. The default `[100, 100]` works.
- `--testing` turns off wandb logging (no account needed).
- Full runs are slow on this CPU; use a Kaggle/Colab GPU for them.
- Plain GIN/PNA (no `--ego`) have all-zero node features after normalisation and start slowly: on Tiny_HI, PNA scores F1 0 for epochs 2-5 and only learns from epoch ~7. F1 0 after a few epochs on HI-Small is expected; judge them after the full 100 epochs.
- The same `--seed` does not give bit-identical runs (neighbour sampling), so we report mean ± std over seeds.
- IBM's own `best_test_f1` (wandb) never sets `best_val_f1` at epoch 0. Our notebook picks the best validation epoch itself from the log, so it is not affected.

## Data (not in git)
- IBM AML: Kaggle `ealtman2019/ibm-transactions-for-anti-money-laundering-aml` → `data/raw/ibm/`
- Elliptic2: elliptic.co/elliptic2 → `data/raw/elliptic2/`
