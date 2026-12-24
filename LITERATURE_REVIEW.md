# Literature Review: what the field has found, and what it means for this project

Written 2026-12-24. Covers 14 sources (papers, a thesis, a review pair, one industry blog).
Each paper section answers four questions: **What problem? What fix? Key numbers? What it means for us.**
Section 3 maps everything onto our experiments; Section 4 is the to-do list.

> Reading status: most papers were read in full (see Section 6). Numbers marked *(summary)* came from a
> partial read and should be checked in the PDF before quoting them in the write-up.

---

## 0. The short version (8 findings that change the plan)

1. **Our Exp 2 on Elliptic2 has already been done.** Uddin (Nov 2026) shows Elliptic2 is mostly a
   "who sent it" task: a no-learning sender lookup gets PR-AUC 0.954 vs 0.975 for the best model.
   Two other 2026 papers (Buu & Kim; Šafář et al.) found the same kind of problem. **Nobody has done this on
   IBM AML, or with multigraph GNNs.** That is where Exp 2 should move.
2. **Exp 3 (IBM → Elliptic2) has a low ceiling we must plan for.** On Elliptic2, the subgraph's own
   structure (the only thing an IBM-trained model can transfer) reaches only PR-AUC **0.186** when
   senders are held out (chance = 0.032). Transfer results must be compared to *that* number, not to 0.97.
3. **Still no synthetic → real GNN transfer study found.** DNB's bank paper says outright that it is
   "unknown" whether synthetic or Bitcoin results carry over to bank data. Altman et al. suggest
   "pretrain on synthetic, fine-tune on real" but never test it. Our Exp 3 novelty claim holds.
4. **Our tuned XGBoost is already at the published state of the art on HI-Small**: test F1 ≈ 76.7
   (core days ≈ 65), vs 63.2 for the published XGBoost+GFs, 68.2 for Multi-PNA, 76.1 for Multi-FraudGT.
   Splits differ, so this is not yet a fair comparison, but "a well-tuned tree is as good as the best GNN"
   is a real candidate headline (Weber 2019 and the DNB paper saw the same thing).
5. **Our tail-day finding is new.** None of the six IBM papers we read breaks results down by day.
   One paper (Shahbazi) has a test illicit rate 1.8× its train rate and doesn't notice. Altman's
   paper says HI-Small spans **10 days**, while our data has days up to 17. The tail is spill-over
   after the simulation's main window. Every published IBM number includes it.
6. **There is a second, bigger evaluation flaw in the standard IBM protocol: test-time future leakage.**
   The test graph contains *all* transactions, so a day-8 transaction is scored using neighbours from
   days 9–17. No paper evaluates "causal" scoring (only past edges visible), even though that is how a bank
   scores in real time. This fits Exp 5 (streaming demo) naturally.
7. **The cheapest big GNN gain is aggregating parallel edges (MEGA):** +9 F1 on HI-Small, +22 on LI-Small
   over plain PNA (TU Delft thesis, 5 seeds). FraudGT shows **port numbering + ego IDs** are the
   strongest single ingredients. Both are cheap to add.
8. **Explanations can be scored against ground truth on IBM data.** IBM's pattern files say which
   transactions form each laundering ring, so an explanation can be checked against the real ring
   (Shahbazi: GNNExplainer Jaccard 21.4% vs attention 10.5% vs random 1.0%). That is a strong Exp 5 story.
   Their conformal-prediction triage failed (see 2.10), and doing it properly is an open opportunity.

---

## 1. Common problems the field keeps running into

| Problem | Who shows it | Does it affect us? |
|---|---|---|
| **Shortcut learning: models learn *who*, not *how*** | Uddin 2026, Buu & Kim 2026, Šafář 2026 | Yes: Exp 2, Exp 3 |
| **Real labels are incomplete** (most laundering is never caught; "normal" may be undetected crime) | Altman 2023, DNB 2023, TransXion 2026 | Yes: Exp 3 write-up |
| **Synthetic data is template-based**: models may learn the generator's patterns, not laundering | TransXion 2026; Egressy admits GBT features "align perfectly" with simulator patterns | Yes: Exp 1 graph features, Exp 3 |
| **Weak baselines inflate GNN gains** (TransXion's LightGBM AUC 0.41–0.49 is at or below chance; Shahbazi's XGBoost F1 is 40 vs 63 elsewhere) | TransXion, Shahbazi, BlazingAML | Yes: Exp 1 (we must tune ours, which we do) |
| **Single seed / single split results** (Elliptic2 held-out PR-AUC ranges 3×–78× prevalence across seeds) | Uddin 2026, Shahbazi (GNN single run) | Yes: keep 5 seeds, more for Exp 2 |
| **Thresholds chosen on test ("best F1")** | Shahbazi; unclear in thesis and FraudGT | We pick on val. Keep it that way |
| **Concept drift / sudden shifts** (Elliptic dark-market shutdown at step 43 broke every model) | Weber 2019, Deprez 2025 | Exp 3 if Elliptic1/++ used |
| **Tail days / uneven time split** | Nobody reports it (our finding) | Yes: Exp 1 |
| **Test graph includes future edges** | Implicit in Altman/Egressy protocol, never discussed | Yes: Exp 1, Exp 5 |
| **Lone illicit transactions (outside patterns) are almost never caught** | Egressy App. I; Altman: 81% of LI-Large laundering is outside patterns | Yes: report recall by pattern type |
| **Different splits make numbers incomparable** (60/20/20, 64/19/17, 70/15/15, 80/20 all used on the same IBM data) | All IBM papers | Yes: rerun baselines under *our* split |

---

## 2. Paper by paper

### 2.1 Egressy et al. 2024: *Provably Powerful GNNs for Directed Multigraphs* (AAAI) (the Multi-GNN paper)
- **Problem:** Normal GNNs only listen to incoming edges, so a node can't count its out-edges. They can't
  tell parallel transactions apart and they miss cycles. Transaction graphs are directed multigraphs.
- **Fix:** three add-ons. (a) **Reverse message passing**: separate weights for in- and out-edges.
  (b) **Port numbers**: each edge gets IDs for "which neighbour is this", ordered by timestamp, given to both ends.
  (c) **Ego IDs**: flag the centre node. Together they can detect any directed pattern (Theorem 4.4).
  Plus edge updates (EU).
- **Setup:** IBM Small/Medium HI/LI; temporal 60/20/20; test graph = all transactions; minority F1;
  100+100 neighbours, 2 layers; 5 seeds; node IDs removed.
- **Key numbers (minority F1, HI-Small / LI-Small):** GIN 28.7 / 7.9 · PNA 56.8 / 14.9 ·
  XGBoost+GFs 63.2 / 27.3 · Multi-PNA 64.6 / 30.7 · **Multi-PNA+EU 68.2 / 33.1**.
- **Ablation:** reverse MP + ports do most of the work on AML. Ego IDs add little.
- **Admitted limits:** only 2 layers (long cycles missed), lone illicit tx have near-zero recall,
  GBT features match the simulator's patterns, reverse MP doubles memory.
- **Not in the paper:** tail days, causal scoring, real data, sender/account-disjoint split.
- **For us:** this is our reproduction target. Missing details we must fill ourselves: batch size, LR, epochs.

### 2.2 Altman et al. 2023: *Realistic Synthetic Financial Transactions for AML* (NeurIPS D&B) (the IBM data)
- **Problem:** real AML data can't be shared, and real labels miss most laundering.
- **Fix:** a multi-agent simulator (banks, people, companies; 5 currencies; 7 payment formats) with complete
  labels. 8 patterns (fan-in, fan-out, cycle, scatter-gather, gather-scatter, bipartite, stack, random)
  **plus laundering outside patterns** (e.g. a boss paying staff: 81,143 of 100,604 laundering tx in LI-Large).
  HI = more laundering, LI = less (harder).
- **Sizes:** Small = **10 days**, 5M (HI) / 7M (LI) tx; Medium 16 days; Large 97 days.
  Laundering counts for Small HI/LI look swapped in the table (HI-Small actually has ~5.1K illicit; Shahbazi counts 5,177).
- **Calibration:** salaries from IRS data, counts "roughly align" with Federal Reserve surveys. Admits
  results "might not translate one-to-one to real data".
- **Benchmark:** same 60/20/20 temporal protocol as Egressy. Also a per-bank experiment: sharing one graph
  across banks lifts F1 from 4.9% to 20.8% (LI-Medium) *(summary)*.
- **No mention of tail days or end-of-simulation effects.**
- **For us:** cite for the 10-day span (explains our tail). Use the pattern files for (a) recall by
  pattern type and (b) explanation ground truth. Their "pretrain synthetic, fine-tune real" idea is
  exactly Exp 3 and they never test it.

### 2.3 Bellei et al. 2024: *The Shape of Money Laundering* (Elliptic2)
- **Problem:** Bitcoin AML treated as *subgraph* classification. Older benchmarks are too small.
- **Data:** 49.3M nodes (address *clusters*), 196.2M edges, **121,810 labelled subgraphs, 2.27% suspicious**,
  median 3 nodes each. 43 node + 95 edge features, **anonymised and binned** (volume, fee, timestamp, size, etc.).
  Label: path from an illicit cluster to a licit one = suspicious. Labels come from Elliptic's private heuristics.
- **Split:** random 80/10/10, no leakage check.
- **Results (test PR-AUC):** GNN-Seg 0.026, Sub2Vec 0.022 (≈ chance), **GLASS 0.208**. Features weren't even used
  (only node degree). Micro-F1 (~0.93) hides how weak these are.
- **For us:** Exp 3 target. Only degree/structure and coarse binned volume/time can be matched with IBM.
  The task mismatch (edge vs subgraph) needs a bridge we design ourselves.

### 2.4 Uddin 2026: *Who Sent It or How It Moved? Sender Shortcuts…* (the most important paper for us)
- **Problem:** both Elliptic benchmarks define the label by **who sends the money**. In Elliptic2 the sender is an
  entity cluster that recurs across many subgraphs. The ten busiest senders touch 46% of all subgraphs.
- **Protocol (reusable):** (i) no-learning **sender lookup**; (ii) **sender-disjoint split** with a
  **leakage check** (share of suspicious test units whose sender fed a suspicious training unit);
  (iii) **novelty baseline** (share of a unit's senders never seen in training); (iv) **decomposition**
  into sender / degree / receiver / intrinsic signal. Report **PR-AUC ÷ prevalence** and
  **normalised lift = (PR-AUC − π)/(1 − π)**. Use many seeds.
- **Elliptic2 results (PR-AUC, random → entity-aware split):**

  | Model | Random | Entity-aware |
  |---|---|---|
  | chance | 0.023 | 0.032 |
  | sender lookup (no learning) | **0.954** | 0.413 |
  | novelty (no learning) | 0.084 | **0.462** |
  | gradient boosting, all 456 features | 0.975 | 0.746 |
  | GB, intrinsic (no sender info) | 0.619 | **0.186** |
  | GB, internal only | 0.559 | 0.136 |
  | RevClassify reimplemented | 0.966 | 0.623 |

  Leakage check: 0.907 of suspicious test subgraphs have a seen suspicious sender (random split) vs 0.065 (entity-aware).
- **Entity-aware split recipe:** group subgraphs sharing a sender, but exclude "hub" senders feeding ≥100 subgraphs
  (179 hubs), always keep senders with ≥50% suspicious rate grouped, balance groups to 80/10/10.
- **Elliptic++:** shortcut negligible (sender history 0.340 vs full 0.986; under a sender-disjoint split
  features keep 0.883), because senders are single addresses that rarely recur.
- **Limits they state:** GBT + DeepSets only (**no GNNs rerun**); **no temporal split on Elliptic2**;
  **"no claim about bank transaction networks"**; no IBM data.
- **For us:** Exp 2 on Elliptic2 = replication. **Open for us:** the same audit on IBM AML (account-level),
  with multigraph GNNs, plus a temporal Elliptic2 split. For Exp 3, the 0.186 "intrinsic" number is the real ceiling.

### 2.5 Weber et al. 2019: *AML in Bitcoin with GCNs* (original Elliptic)
- 203,769 tx nodes, 234,355 edges, 166 features (94 local + 72 one-hop aggregates), 2% illicit, 49 time steps.
  Label = the entity controlling the inputs. Temporal split: steps 1–34 train, 35–49 test.
- **Illicit F1:** Random Forest **0.788** (0.796 with GCN embeddings) > Skip-GCN 0.705 > GCN 0.628 > LR 0.481.
- **Dark-market shutdown at step 43**: all models fail afterwards, even an RF retrained each step.
- **For us:** an early "trees beat GNNs" result. If Elliptic1/++ is used, any temporal split crosses step 43.

### 2.6 FraudGT (Lin et al., ICAIF 2024; MIT + IBM)
- **Problem:** GNNs miss pattern combinations and under-use edge features. Multi-GNN is slow (huge sampled neighbourhoods).
- **Fix:** a local graph transformer. **Edge gate** (sigmoid of edge features, channel-wise on messages: without it
  F1 collapses to ~2), **edge attention bias**, edge update each layer. Variants add RMP / ports / ego IDs.
- **Setup:** all 6 IBM sets, temporal **64/19/17** (Small), 5 seeds, V100.
- **F1 HI-Small / LI-Small:** Multi-PNA 68.2 / 31.3 · FraudGT 69.7 / 28.7 · **PE-FraudGT 76.4 / 45.8** ·
  **Multi-FraudGT 76.1 / 47.0**. Ports alone: 74.9 / 44.2. About 2.4× the throughput of Multi-PNA.
- **Limits:** synthetic only, single F1, no precision/recall, no sender split, no tail analysis.
- **Code:** github.com/junhongmit/FraudGT.
- **For us:** stretch-goal baseline on Kaggle GPU. Cheap ideas: the edge gate (≈10 lines in PyG) as a
  GIN/PNA ablation; their throughput measure (batch size ÷ batch latency) for the demo.

### 2.7 BlazingAML (Ye et al., 2026; Michigan): fast pattern mining → XGBoost
- **Problem:** pattern-count features (GFP) are the best tree inputs, but mining them is slow. Patterns are
  "fuzzy" (variable size, partial time order).
- **Fix:** a small language of set operations (for_all, intersect, union, difference, time-window breaks)
  compiled to C++/CUDA. Features: fan, degree, cycle, scatter-gather (stack for speed only).
- **Feature ablation, HI-Small F1 (80/20 split):** XGB only 11.1 → +fan 23.2 → +degree 38.4 → +cycle 42.6 →
  +scatter-gather 46.6. Precision ≈ 95% but recall ≈ 31%.
- **Limits:** the features are literally the simulator's injected patterns (circular on synthetic data), no seeds,
  no real data, no code link. Their XGB (46.6) is far below GFP's 63.2, probably missing raw tx features.
- **For us:** our XGB lacks **cycle and scatter-gather counts**. Adding them is cheap, but ablate
  them: if they help on IBM and not under Exp 2/Exp 3, that is evidence of simulator overfitting.

### 2.8 TransXion (Chen et al., KDD 2026; Fudan): a newer synthetic benchmark
- **Problem:** existing benchmarks (AMLSim, IBM AMLWorld, SAML-D) are edge logs with no customer profiles,
  and laundering is injected from fixed templates, so models learn the templates.
- **Fix:** an agent simulator with customer profiles (age, job, rhythms…) over 365 days; laundering subgraphs are
  edited by an **LLM + RL policy trained to evade a detector**; 3.0M tx, 47.5K accounts, 0.153% illicit.
- **Graph stats vs other synthetics:** IBM's daily graph is fragmented (giant-component ratio 0.38 vs 0.89) and
  its amount tail is implausibly heavy (α 1.54). Compared only to literature facts, **not to real data**.
- **Results (AP):** Multi-PNA 0.351 on TransXion vs 0.631 on AMLWorld. XGBoost (edge features only) 0.172 vs 0.376.
  Evasion-hardening cuts Multi-GIN AP on AMLWorld 0.638 → 0.512.
- **Limits:** no real-data validation, trees have no graph features, LightGBM baselines look broken.
- **Code + data public:** github.com/chaos-max/TransXion.
- **For us:** an **IBM → TransXion** transfer is a cheap, clean "generator shift" experiment (same edge
  task, similar schema) before the harder IBM → Elliptic2 step. Doesn't do synthetic→real, so novelty is safe.

### 2.9 Johannessen & Jullum 2023: *Finding Money Launderers with Heterogeneous GNNs* (DNB, Norway's largest bank)
- **Problem:** rules give many false positives. Few GNN papers use real bank data. Heterogeneous GNNs ignore edge features.
- **Data:** ~5M nodes (people, companies, external accounts), 9–10M edges (yearly aggregated transactions + ownership roles).
  **Label = customer was an AML *case*** (investigated, not necessarily reported), <0.5% positive. Negatives are only
  "unlabelled" (positive-unlabelled data).
- **Model:** HMPNN, a separate message function per (source type, edge type, target type), concatenated.
- **Results:** PR-AUC 0.180 (HMPNN-ct) vs 0.108 for logistic regression with graph features. **Precision at
  recall 1/5/10%** reported (66.7 / 58.2 / 51.0 for the best model), which matches investigator capacity.
- **Limits:** random (not temporal) split, single bank, data not shareable.
- **Key quote for Exp 3:** it is unknown how far synthetic/Bitcoin results transfer to bank data.
- **For us:** add **precision@recall** to our metrics (this is how a bank reads results). Frame the demo as
  **alert prioritisation**: the law requires a human to file reports, so the model ranks alerts and doesn't decide.

### 2.10 Shahbazi et al. 2026: *Explainable & Trustworthy AI for AML* (IBM HI-Small, GATv2)
- **Problem:** the Multi-GNN line reports only F1, doesn't separate model size from design, doesn't check
  explanations against truth, and gives no uncertainty.
- **Fix:** three GATv2 models including a **capacity-matched control** (BASE-Large). **GNNExplainer scored by
  Jaccard overlap with the IBM laundering ring** the transaction belongs to. **Mondrian conformal prediction** for triage.
- **Results (test):** IMPROVED (bidirectional + edge updates + ports) AUPRC 64.9, F1 68.4 vs XGBoost AUPRC 38.5, F1 40.3.
  Design adds +30.7 AUPRC over the same-size control. Explanation Jaccard: **GNNExplainer 21.4% vs attention 10.5% vs random 1.0%**
  (35 samples; best on fan-in 34.8%, worst on stack 4.1%).
- **Problems we found in it:** GNNs run once (no seeds); XGBoost weak (no graph features, 50:1 negative subsampling);
  the reported F1 doesn't follow from its own P/R; conformal coverage misses the 90% target for normals;
  at α=0.1, **14.6% of test transactions are labelled "illicit" vs a 0.17% true rate**; calibration on an earlier
  window breaks the exchangeability assumption; test illicit rate is 1.8× train (the tail effect, unnoticed).
- **For us (Exp 5):** copy the typology-Jaccard recipe (k = ring size, reachable ring edges only, random baseline,
  report ring coverage). Do conformal *properly*: calibrate on the most recent window, report per-class coverage,
  compare flagged rate to the true base rate.

### 2.11 Enachioiu 2025: TU Delft thesis, *Graph Learning on Financial Tabular Data* (supervised by Atasu, a Multi-GNN author)
- **Problem:** PNA is local and suffers over-smoothing/over-squashing. Tries adding a global Transformer.
- **Fix:** Cascade (PNA → Transformer) and Interleaved (PNA → Transformer → PNA). **MEGA**: aggregate parallel edges
  between the same pair first, then across neighbours. PEARL: learnable positional encodings.
- **Results (F1, 5 seeds, 60/20/20), HI / LI:** PNA 63.5 / 21.7 → **PNA+MEGA 72.6 / 43.7** → Interleaved+MEGA
  **75.3** / 46.1. Transformer gain mostly disappears once MEGA is on. PEARL inconsistent.
- **Code:** github.com/hcagri/aml-sorin.
- **For us:** **MEGA is the best value-for-effort GNN add-on we found.** Add "Multi-PNA + MEGA" to Exp 1. Skip the Transformer.

### 2.12 Deprez et al. 2025: *Continual Graph Learning for AML: a review* (KU Leuven) *(partly summary)*
- **Problem:** retraining on new data makes models forget old laundering tactics, which criminals can reuse.
- **Experiments:** 2-layer GCN on IBM HI-Small (patterns introduced one at a time) and Elliptic (7/49 time tasks).
  GEM (gradient episodic memory) gives the best accuracy/forgetting trade-off. More epochs mean more forgetting on IBM.
- **For us:** optional extension only. One idea: "train on patterns A–D, test on unseen pattern E", a cheap
  pattern-held-out split that fits Exp 2's "does it generalise to new behaviour?" question.

### 2.13 Cheng et al. 2024: *GNNs for Financial Fraud Detection: a review* *(partly summary)*
- Lists problems: drift, scale, imbalance, explainability, real-time. Fixes: time-decay aggregation,
  cost-sensitive loss, GraphSMOTE, distributed training. **No experiments.** Background citation only.

### 2.14 Industry and older background
- **NVIDIA blog (2025):** GraphSAGE embeddings → XGBoost, served on Triton. **No metrics** (marketing).
  The idea worth taking: a "GNN embeddings + XGBoost" hybrid as one more Exp 1 row, and the clean split between
  the feature/embedding stage and the scorer (maps to Kafka → FastAPI).
- **Weber et al. 2018 (IBM, AMLSim):** only ~0.5% of alerts lead to action. Graph methods cut false positives 20–30%
  in private-bank work. Key systems idea: **recompute only the k-hop neighbourhood of a new edge**, not the whole
  graph. That is the design for our streaming demo.

---

## 3. What this means for each experiment

### Exp 1: best model on IBM AML
**Where we stand:** XGBoost+GF, 5 seeds, HI-Small: test F1 ≈ 76.7, PR-AUC ≈ 0.776; core-day F1 ≈ 65, PR-AUC ≈ 0.62.

Changes suggested by the literature:
1. **Rerun published baselines under our split** (numbers from 60/20/20, 64/19/17, 70/15/15, 80/20 can't be compared).
2. Add **cycle and scatter-gather counts** (BlazingAML/GFP) to `src/features/graph_features.py`, as a separate
   `pattern_*` group so it can be ablated. Follow BlazingAML's step-by-step ablation (tx → +fan → +degree → +cycle → +SG).
3. GNN rows: GIN, PNA, Multi-PNA(+EU), **Multi-PNA + MEGA**. Stretch goal: PE-/Multi-FraudGT (public code).
4. **Capacity-matched control** for any GNN design claim (Shahbazi's BASE-Large idea).
5. Metrics: keep F1 + PR-AUC (all and core days), threshold fixed on val. Add **precision at recall 1/5/10%** (DNB),
   **PR-AUC ÷ prevalence** (Uddin), and **recall by pattern type** incl. "outside any pattern" (Egressy App. I).
6. **Tail-day write-up:** link it to the 10-day simulation span (Altman Table 3). Show how much of each published
   model's F1 could come from the tail. Our XGBoost: all-test 76.7 vs core 65.
7. Possible headline: *"A tuned tree with graph features matches the best GNNs on IBM AML, and both are inflated by tail days."*

### Exp 2: unseen senders (biggest change)
- **Elliptic2 sender shortcut is published** (Uddin 2026; Buu & Kim 2026). Replicate it briefly with their exact protocol and cite it.
  Don't present it as our discovery.
- **New focus, still open:**
  1. **IBM AML account-disjoint split.** Do models generalise to *accounts never seen before*? Use Uddin's toolkit:
     account-history lookup, novelty baseline, leakage check, hub cut-off, many seeds, normalised lift.
  2. **Does the Multi-GNN advantage survive?** Uddin tested only trees and DeepSets. Nobody has tested
     multigraph GNNs under a sender-disjoint split.
  3. **Pattern-held-out split** (train on some typologies, test on an unseen one). This tests "how it moved" directly
     and IBM's pattern files make it possible.
  4. **Temporal split on Elliptic2**, which Uddin explicitly did not run.
- Quick first check (an afternoon): the account-history lookup on our *current* IBM time split. If it scores high,
  account memorisation is part of today's numbers too.

### Exp 3: synthetic → real transfer
- Novelty still holds (DNB calls it an open question; Altman suggests it untested; TransXion doesn't do it).
- **Plan for the low ceiling:** IBM-trained models can only transfer structure. On Elliptic2 the structure-only
  ("intrinsic") signal is 0.186 PR-AUC under an entity-aware split (0.619 random). Compare transfer to:
  random ranking (prevalence), Elliptic2-trained intrinsic-only model, and full model, all under the
  **entity-aware split** (a random split would let sender memorisation inflate the "real→real" reference).
- **Feature alignment:** Elliptic2 features are binned/anonymised. Match on degree, structure, and binned
  volume/time; bin IBM amounts the same way.
- **Add a stepping stone: IBM → TransXion** (synthetic→synthetic, same edge task, public). It separates
  "generator shift" from "synthetic→real shift" and is much easier to align.
- Optional second real target: **Elliptic++** (transaction-level, sender shortcut negligible, intrinsic features transfer well).
- Write-up framing: real labels are incomplete (DNB positive-unlabelled; Elliptic2 heuristic labels), so a
  "false positive" on real data may be undetected laundering.

### Exp 4: ablations (spread across experiments)
- Feature groups tx/acct/local/**pattern**; GNN add-ons RMP/ports/ego/EU/**MEGA**/**edge gate**; capacity control;
  core vs tail days; causal vs full test graph.

### Exp 5: explanations and live demo
- **Explanations, scored:** GNNExplainer on top alerts, scored by Jaccard against the IBM ring (Shahbazi recipe),
  with attention and random baselines. For XGBoost: SHAP + readable pattern counts ("this transfer is part of 3
  scatter-gather structures in 24 h").
- **Uncertainty done properly:** Mondrian conformal calibrated on the most recent window, per-class coverage,
  flagged-rate vs base-rate check. Fix the failure in Shahbazi.
- **Causal scoring:** score each transaction using only past edges, recomputing only the k-hop neighbourhood
  (Weber 2018). BlazingAML's incremental counts suit the XGBoost path. Report the gap vs the standard
  "full test graph" protocol. **No paper reports this.**
- **Bank framing:** alert prioritisation with precision@k (DNB), human-in-the-loop, throughput measured as
  batch size ÷ latency (FraudGT).

---

## 4. Priority action list

| # | Action | Exp | Effort | Why |
|---|---|---|---|---|
| 1 | Account-history lookup baseline on current IBM time split | 2 | Small | Tells us at once whether IBM has a memorisation shortcut |
| 2 | Add precision@recall(1/5/10%) + PR-AUC/prevalence to `src/eval/metrics.py` | all | Small | Bank-style metrics; comparable across splits |
| 3 | Recall by pattern type using `*_Patterns.txt` | 1 | Small | Shows lone-transaction blind spot; reuses pattern parsing for Exp 5 |
| 4 | Cycle + scatter-gather features (`pattern_*` group) | 1 | Medium | Closes gap to GFP; doubles as simulator-overfitting test |
| 5 | Multi-PNA + MEGA on Kaggle | 1 | Medium | Largest cheap GNN gain reported |
| 6 | Account-disjoint split for IBM, Uddin-style diagnostics | 2 | Medium | The open part of Exp 2 |
| 7 | Causal (past-only) test graph variant | 1/5 | Medium | New evaluation finding + demo realism |
| 8 | IBM → TransXion transfer | 3 | Medium | Clean stepping stone before Elliptic2 |
| 9 | Entity-aware Elliptic2 split + intrinsic-only reference | 3 | Large | Needed to read any transfer number honestly |
| 10 | GNNExplainer typology Jaccard + conformal triage | 5 | Medium | Strong, checkable explanation story |

---

## 5. What is already taken vs still open

| Idea | Status |
|---|---|
| Sender shortcut on Elliptic2 | **Taken** (Uddin 2026; Buu & Kim 2026) |
| Address leakage on Elliptic1 | **Taken** (Šafář et al. 2026) |
| Multigraph GNN add-ons (ports, ego, RMP) | Taken (Egressy 2024), our baseline |
| Graph transformer for IBM AML | Taken (FraudGT 2024; Delft thesis) |
| GNNExplainer vs typology ground truth | Taken, but weak (35 samples, single run). Room to do better |
| **Account-disjoint evaluation on IBM AML** | **Open** |
| **Do multigraph GNN gains survive unseen accounts/patterns?** | **Open** |
| **Tail-day inflation of IBM benchmark numbers** | **Open** (our finding) |
| **Causal (past-only) scoring on IBM AML** | **Open** (not found in any paper read) |
| **Synthetic → real GNN transfer** | **Open** (explicitly called unknown by DNB) |
| **IBM → TransXion generator-shift transfer** | **Open** |
| Properly calibrated conformal triage for AML | Open (Shahbazi's attempt has flaws) |

"Open" means not found in the 14 sources read. It is not a full literature search. Run a targeted search before
claiming novelty in the final write-up.

---

## 6. Reading status

| Source | How read |
|---|---|
| Egressy 2024 | Full text, verbatim (arXiv HTML v3) |
| Altman 2023 | v1 full; v3 first ~40% verbatim, rest summary (v3 GBT numbers *(summary)*) |
| Bellei 2024 (Elliptic2) | ~75% verbatim (through Sec 6.1); README full |
| Uddin 2026 | Full PDF text, read directly |
| Weber 2019 | Full (ar5iv) |
| FraudGT, BlazingAML, TransXion, DNB, Shahbazi, Delft thesis | Full PDF text extraction |
| Deprez 2025, Cheng 2024 | Partial; numbers *(summary)*, verify before citing |
| NVIDIA blog, Weber 2018 | Full |

## 7. Sources
- Egressy et al. 2024: https://arxiv.org/abs/2306.11586 · code https://github.com/IBM/Multi-GNN
- Altman et al. 2023: https://arxiv.org/abs/2306.16424 · data https://github.com/IBM/AML-Data
- Bellei et al. 2024 (Elliptic2): https://arxiv.org/abs/2404.19109 · https://github.com/mitibmxgraph/elliptic2
- Uddin 2026, Sender Shortcuts: https://arxiv.org/abs/2611.29744
- Weber et al. 2019 (Elliptic): https://arxiv.org/abs/1908.02591
- Lin et al. 2024, FraudGT: https://jshun.csail.mit.edu/FraudGT.pdf · https://github.com/junhongmit/FraudGT
- Ye et al. 2026, BlazingAML: https://arxiv.org/abs/2604.12241
- Chen et al. 2026, TransXion: https://arxiv.org/abs/2604.17420 · https://github.com/chaos-max/TransXion
- Johannessen & Jullum 2023 (DNB): https://arxiv.org/abs/2307.13499
- Shahbazi et al. 2026: https://arxiv.org/abs/2609.37155
- Enachioiu 2025 (TU Delft): https://repository.tudelft.nl/record/uuid:9e6a55e6-ab50-431d-bd52-b6ffb27b4a70 · https://github.com/hcagri/aml-sorin
- Deprez et al. 2025: https://arxiv.org/abs/2503.24259
- Cheng et al. 2024: https://arxiv.org/abs/2411.05815
- NVIDIA blog: https://developer.nvidia.com/blog/supercharging-fraud-detection-in-financial-services-with-graph-neural-networks/
- Weber et al. 2018 (AMLSim): https://arxiv.org/abs/1812.00076
- Cited inside Uddin 2026, not read: Buu & Kim 2026 (Mathematics 14(21):3924); Šafář et al. 2026 (FSI: Digital Investigation 57:302124); Song et al. 2024 RevTrack (ICAIF '24); Akter et al. 2026; Blanuša et al. GFP (arXiv 2402.08593)
