# Setup Plan: GNN for Anti-Money-Laundering

Goal of setup: one working environment, both datasets on disk, and one **reproduced published number** before any new experiment.

---

## 0. Machine facts (checked 2026-12-22)

| Item | Value | What it means |
|---|---|---|
| CPU | Intel i7-6820HQ (4 cores / 8 threads, 2016), x86_64 | Fine for data work and XGBoost; slow for GNN training |
| RAM | 16 GB | HI-Small/LI-Small OK. Medium/Large and full Elliptic2 graph: no |
| GPU | None usable (no NVIDIA) | Train GNNs on a free cloud GPU |
| OS | macOS 12.7 (Intel) | **Last PyTorch build for Intel Mac is 2.2.x**: pin it |
| Python | 3.14 system | Too new: use a separate Python 3.11 env |
| Tools | `uv`, `brew`, `git` present; no conda | Use `uv` for the env |
| Disk | 163 GB free on drive D | Enough for both datasets |

**Decision: two places to run code**
- **Laptop**: data cleaning, feature building, XGBoost, small GNN debug runs, API demo.
- **Cloud GPU (Kaggle Notebooks, free ~30 h/week, or Colab)**: full GNN training runs.
- Same code in both places, via git.

---

## 1. Environment (≈1 hour)

> **Status 2026-12-22: done.** Final setup differs from the draft below: **Python 3.10** (not 3.11), `torch-sparse`/`torch-scatter` installed, `pyg-lib` dropped, and XGBoost/PyTorch kept in separate scripts. Working commands are in [README.md](README.md). IBM's GIN and Multi-PNA both trained end-to-end on a fake smoke-test file.

```bash
cd "/Volumes/drive d/GNN"
git init
uv python install 3.11
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install "torch==2.2.2" "numpy<2"           # last Intel-Mac PyTorch; needs numpy 1.x
uv pip install torch_geometric==2.5.3
uv pip install pandas pyarrow scikit-learn xgboost networkx tqdm matplotlib jupyter munch
```

Optional speed-ups (`torch_scatter`, `torch_sparse`): try the PyG wheel index for torch 2.2 CPU. If they don't install on Intel Mac, skip them locally and use them only on the cloud GPU.

**Check:** `python -c "import torch, torch_geometric, xgboost; print(torch.__version__)"` runs with no error.

Save the exact versions: `uv pip freeze > requirements.lock.txt`.

---

## 2. Folder layout

```
GNN/
├── SETUP_PLAN.md
├── README.md
├── requirements.lock.txt
├── .gitignore              # data/, .venv/, *.pt, outputs/
├── data/
│   ├── raw/ibm/            # Kaggle CSVs (not in git)
│   ├── raw/elliptic2/      # Elliptic2 CSVs (not in git)
│   └── processed/          # parquet files we make
├── external/
│   └── Multi-GNN/          # IBM's code, cloned, untouched
├── src/
│   ├── data/               # loading + cleaning
│   ├── features/           # graph features for XGBoost
│   ├── splits/             # time split, sender-disjoint split
│   ├── models/             # xgboost, gnn, multignn wrappers
│   └── eval/               # PR-AUC, minority F1, seeds, CIs
├── experiments/
│   ├── exp1_best_model/
│   ├── exp2_unseen_senders/
│   ├── exp3_synth_to_real/
│   └── exp5_demo/          # explanations + Kafka/FastAPI
├── notebooks/              # exploration only
└── outputs/                # results tables, plots (not in git)
```

Experiment 4 (the "why" analysis) is not a folder of its own: each experiment folder gets its own ablation.

---

## 3. Data

### IBM AML (Kaggle)
- Page: kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
- Download **only** `HI-Small_Trans.csv`, `LI-Small_Trans.csv` and the matching `*_Patterns.txt` files for now.
- Needs a Kaggle account plus an API token (`~/.kaggle/kaggle.json`), or download by hand in the browser.
- Convert the CSVs to Parquet once (faster to load, smaller).

### Elliptic2
- Official link: elliptic.co/elliptic2 (from the MITIBMxGraph/Elliptic2 GitHub repo). It may ask you to fill in a form.
- Files: `nodes.csv`, `edges.csv`, `connected_components.csv`, `background_nodes.csv`, `background_edges.csv`.
- **Memory rule:** don't load `background_*` whole. Start with only the labelled subgraphs (`nodes`, `edges`, `connected_components`). Pull background neighbours later, in chunks, if needed.

### First look at the data (one notebook each)
- IBM: rows, laundering rate, date range, pattern types, how many accounts appear in both the train and test periods.
- Elliptic2: number of subgraphs, suspicious rate (expected ~2.3%), subgraph size, how often the same sender appears in many subgraphs.

---

## 4. Reproduce first (the "is my setup right?" check)

1. `git clone https://github.com/IBM/Multi-GNN external/Multi-GNN`
2. Its `env.yml` assumes CUDA + Python 3.9: **don't** use it on the laptop. Install its few extra needs (`munch`, `datatable` if available, `wandb` optional/off) into our env.
3. `python format_kaggle_files.py data/raw/ibm/HI-Small_Trans.csv`
4. Edit `data_config.json` paths.
5. Laptop: run a 1-epoch smoke test: `python main.py --data Small_HI --model gin`
6. Kaggle GPU: full runs
   - `--model gin` (standard GNN)
   - `--model pna --emlps --reverse_mp --ego --ports` (Multi-PNA)
7. **Pass if** the minority-class F1 is close to the paper's numbers (re-runs vary; papers report anywhere from ~57 to ~63 for PNA on HI-Small).

Do not start Experiment 1 until this passes.

---

## 5. Rules for every experiment (decide now, never change)

- **Metrics:** minority-class F1 and PR-AUC. AUC only as a side note.
- **Seeds:** 5 per setting; report mean ± std.
- **IBM split:** time-ordered, as in the IBM paper (no random split).
- **Elliptic2 split:** sender-disjoint plus a random split, to show the gap.
- **Baselines always included:** sender-lookup (no learning), XGBoost + graph features.
- **Logging:** every run writes one line to `outputs/results.csv` (experiment, dataset, model, split, seed, metrics, git commit).

---

## 6. Order of work

| Week | Work | Done when |
|---|---|---|
| 1 | Env, git, folders, download data, first-look notebooks | Both datasets load; stats written in README |
| 2 | Reproduce Multi-GNN on HI-Small | F1 close to paper |
| 3 | XGBoost + graph features; Exp 1 table (XGB vs GIN/PNA vs Multi-PNA, HI + LI) | Table with 5 seeds |
| 4 | Exp 2: sender-disjoint splits + sender-lookup baseline, on IBM and Elliptic2 | Gap between random and sender-disjoint shown |
| 5–6 | Exp 3: align tasks/features, synthetic→real, real→real, fine-tune, random | Transfer table + ranking comparison |
| 7 | Ablations (the "why" from Exp 4) collected into one write-up | Findings in plain words |
| 8 | Exp 5 demo: readable explanations + Kafka/FastAPI live scoring | Running demo + short video |

---

## 7. Risks and fallbacks

| Risk | Fallback |
|---|---|
| `torch_scatter`/`torch_sparse` won't install on Intel Mac | Plain PyG works without them for GIN/PNA; heavy runs on Kaggle GPU |
| Multi-GNN code needs packages that don't install on Intel Mac/Python 3.11 | Run it only on Kaggle (Linux + GPU) |
| Laptop runs out of memory | Parquet + load only needed columns; Small datasets only; Elliptic2 labelled subgraphs only |
| Elliptic2 download is gated or slow | Start with IBM (weeks 1–3 don't need Elliptic2) |
| Can't match the paper's number | Write down the gap, check the split and seeds, and ask on the repo's issues; don't build on an unverified setup |
