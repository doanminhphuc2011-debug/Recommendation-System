# H&M Fashion Recommendation System — NeuMF vs LightGCN vs KGAT

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)
![PyTorch Geometric](https://img.shields.io/badge/PyG-2.5%2B-3C2179)
![Optuna](https://img.shields.io/badge/Optuna-HPO-blue)
![License](https://img.shields.io/badge/License-MIT-green)

**Team:**
| Name | Student ID |
|---|---|
| Nguyễn Quốc Kỳ | SE191122 |
| Đoàn Minh Phúc | SE190072 |
| Trần Thành Phú | SE190117 |
| Lê Nhật Trường | SE190970 |

### My Contribution (Đoàn Minh Phúc)
Data engineering pipeline (`notebooks/01_data_processing.ipynb` — data cleaning, 5-core filtering, label encoding, time-based train/val/test split) and implementation + tuning of two of the three models: **NeuMF** and **LightGCN** (architecture, training loop, Optuna hyperparameter tuning, evaluation framework). The KGAT model was implemented by another team member.

📄 Full academic report (research questions, related work, detailed math): [`docs/Deep_Report.pdf`](docs/Deep_Report.pdf) — technical companion with final results: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

**Mục lục / Table of Contents**
1. [Dataset](#1-dataset)
2. [Repo structure](#2-repo-structure)
3. [Data analysis (EDA)](#3-data-analysis-eda)
4. [Train / Validation / Test Split](#4-train--validation--test-split)
5. [Results](#5-results-test-set-top-12)
6. [Setup & how to run](#6-setup--how-to-run)
7. [Large data & checkpoints](#7-large-data--checkpoints-not-in-this-repo)
8. [Next steps](#8-next-steps)
9. [Contact](#9-contact)

Comparison of 3 approaches to **fashion product recommendation** (implicit feedback, top-N recommendation) on the [H&M Personalized Fashion Recommendations (Kaggle)](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations) dataset:

| # | Model | Core idea | Library |
|---|-------|-----------|---------|
| 1 | **NeuMF** (Neural Collaborative Filtering) | Combines GMF (linear matrix factorization) + MLP (non-linear interaction) on user/item embeddings | PyTorch |
| 2 | **LightGCN** | Propagates embeddings over the user–item graph via weighted summation, dropping the transformation/activation of standard GCN | PyTorch (custom sparse ops) |
| 3 | **KGAT-style GAT** | Builds a **heterogeneous graph** (user, item + 6 item-attribute types: product_type, colour_group, department, index, section, garment_group), uses relation-aware attention + `LinkNeighborLoader` for minibatch sampling to avoid OOM on the full graph | PyTorch Geometric |

All 3 models were hyperparameter-tuned with **Optuna** (Bayesian/TPE search + Median Pruner) before the final full training run.

## 1. Dataset

- Source: [H&M Personalized Fashion Recommendations – Kaggle](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)
- Scale after preprocessing: **253,371 users**, **26,745 items**, ~2.76M interactions (train) + separate val/test sets, split by a **global time cutoff** (not a per-user leave-one-out — see section 4 for details).
- The preprocessing notebook (`notebooks/01_data_processing.ipynb`) handles: transaction cleaning, EDA, user/item ID encoding, and preparing 6 item-metadata types for the heterogeneous graph used by KGAT.

> Data files (`articles_processed.parquet`, `customers_processed.parquet`, `transactions_processed.parquet`) are **not committed to GitHub** (~120MB total, beyond the intended scope of version control). See [Large data & checkpoints](#7-large-data--checkpoints-not-in-this-repo) for how to regenerate them.

## 2. Repo structure

```
hm-recsys/
├── notebooks/
│   ├── 01_data_processing.ipynb      # Data cleaning + graph construction + train/val/test split
│   ├── 02_neumf_training.ipynb       # NeuMF + Optuna tuning
│   ├── 03_lightgcn_training.ipynb    # LightGCN + Optuna tuning
│   └── 04_kgat_training.ipynb        # KGAT-style GAT (PyG) + Optuna tuning
├── docs/
│   ├── Deep_Report.pdf               # Full academic report (research questions, related work...)
│   └── ARCHITECTURE.md               # Math formulas for all 3 models + final results, alongside the code
├── results/
│   ├── figures/                      # EDA (interaction/degree distribution, co-occurrence...),
│   │                                 # learning curves, results comparison, feature importance
│   ├── logs/                         # Full training logs for each model
│   └── optuna/                       # Optuna study DBs (tiny, ~120-135KB each)
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## 3. Data analysis (EDA)

The most relevant charts from `notebooks/01_data_processing.ipynb`, curated for their direct relevance to the design of the 3 models (the full set is in the notebook itself):

| Chart | Relevance to modeling |
|---|---|
| ![User interaction](results/figures/01_user_interaction_dist.png) | Clear long-tail distribution of interactions per user → motivates the 5-core filter applied before training, to reduce cold-start noise in the embeddings. |
| ![Item popularity](results/figures/02_item_popularity_dist.png) | Same long-tail pattern for items → reinforces the 5-core filtering decision and explains why absolute Recall@12 is low (large, skewed catalog). |
| ![User degree](results/figures/03_user_degree_dist.png) | User node degree in the user–item graph (log scale) — a direct input for LightGCN/KGAT, since both propagate embeddings weighted by node degree. |
| ![Item degree](results/figures/04_item_degree_dist.png) | Item node degree — affects the symmetric normalization in LightGCN (`D^-1/2 A D^-1/2`). |
| ![Monthly trend](results/figures/05_monthly_trend.png) | Monthly transaction trend — the basis for restricting the data to the last 90 days (the most stable period, avoiding seasonal noise). |
| ![Co-occurrence](results/figures/07_cooccurrence_matrix.png) | Co-occurrence matrix of the top-10 products — visualizes the "items that co-occur are close in the graph" idea that GAT/LightGCN exploit via attention/propagation. |
| ![Weekday](results/figures/12_weekday_transactions.png) | Transaction distribution by weekday — the `weekday` column is fed directly into `train/val/test_split.parquet` as a temporal feature. |

Other charts in the original notebook (age distribution, membership status, user segments by purchase frequency...) are useful for a general description of the dataset but are not directly used as inputs/features for the 3 models (KGAT's heterogeneous graph only uses 6 item-attribute types — no demographic nodes), so they are left out here to keep the focus tight.

## 4. Train / Validation / Test Split

Since this is a **predict-the-future-from-history** problem (not static classification), the split uses an **absolute time cutoff** instead of a random split, to avoid leaking future information into the past:

1. Take the **last 90 days** based on `max(t_dat)` of all transactions (done early in the pipeline, right after data cleaning).
2. Within that 90-day window, split further by time:
   - **Test**: the last 3 days of transactions
   - **Validation**: the 3 days immediately before Test
   - **Train**: everything else (~84 days)
3. **Cold-start filtering**: Val/Test only keep `user_idx`/`item_idx` that already appeared in Train — since all 3 models learn embeddings keyed by a fixed index and cannot generalize to a completely unseen user/item.

Resulting split (matches the training logs of all 3 models exactly):

| Split | Rows | Date range |
|-------|------|------------|
| Train | 2,760,981 | 2020-06-24 → 2020-09-16 |
| Validation | 69,912 | 2020-09-17 → 2020-09-19 |
| Test | 54,058 | 2020-09-20 → 2020-09-22 |

The split code lives at the end of `notebooks/01_data_processing.ipynb` (section "Train / Validation / Test Split"), producing `train_split.parquet` / `val_split.parquet` / `test_split.parquet`, read directly by all 3 training notebooks.

## 5. Results (Test set, Top-12)

| Model | Recall@12 | NDCG@12 | Notes |
|-------|-----------|---------|-------|
| NeuMF | 1.54% | 0.73% | Early stopping at epoch 36, embed_size=128 |
| LightGCN | 2.88% | 1.39% | Early stopping at epoch 47, Optuna-tuned |
| KGAT (Full-Catalog protocol) | 1.22% | 0.80% | Evaluated over the full 26,745-item catalog |
| KGAT (LOO-99 protocol) | 52.14% | 28.05% | Leave-one-out with 99 negative samples/user (common protocol in NCF/LightGCN literature) |

**Note on KGAT's two evaluation protocols**: `Full-Catalog` ranks the true item among *all* 26,745 items — the most production-realistic and hardest setting (low recall is expected with a large catalog). `LOO-99` only ranks within a 100-item pool (1 positive + 99 random negatives) — much easier and gives prettier numbers, but is less representative of reality. Both are reported for transparency, and this distinction is worth raising explicitly in interviews.

> These are the **final tuned numbers**. The academic report (`docs/Deep_Report.pdf`) reports an earlier checkpoint (NeuMF Recall@12=1.48%, LightGCN=2.28%, before Optuna tuning, GAT listed as future work). See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#5-final-results-best-tuned-models) for the full report-vs-final breakdown.

Detailed learning curves & charts: see `results/figures/`.

## 6. Setup & how to run

```bash
git clone <repo-url>
cd hm-recsys
pip install -r requirements.txt
```

Each notebook in `notebooks/` runs independently (written to run on a Kaggle Notebook with GPU). Update the `/kaggle/input/...` paths to your own local/Drive paths before re-running.

## 7. Large data & checkpoints (not in this repo)

The following files are **not** pushed to Git (some exceed GitHub's 100MB limit, others are simply unnecessary to version-control):

| File | Size | Where to get it |
|------|------|------------------|
| `best_NeuMF.pth` | 274MB | [Google Drive](https://drive.google.com/file/d/14hWU_TISOxK3hyfA0NCo56SAayUGgbkO/view?usp=sharing) |
| `best_LightGCN.pth` | 137MB | [Google Drive](https://drive.google.com/file/d/1326OA9X7JPrrcg5BWRKiGnK5asL6M18o/view?usp=sharing) |
| `kgat_ckpt_final_best.pt` | 141MB | [Google Drive](https://drive.google.com/file/d/1Q4_pe9PboOxxvUZbLhJGKZ_IxqsjYl2h/view?usp=sharing) |
| `*_processed.parquet` (articles/customers/transactions) | ~117MB total | Regenerated from section 2.9 of `notebooks/01_data_processing.ipynb`; raw data from the [Kaggle competition](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations) |
| `train_split.parquet` / `val_split.parquet` / `test_split.parquet` | 1.7–75MB | Regenerated from the "Train/Validation/Test Split" section at the end of `notebooks/01_data_processing.ipynb` — no need to commit, even though `train_split.parquet` (~75MB) is technically under GitHub's 100MB limit, since it's derived data, not source code |

> Optuna study files (`optuna_lightgcn.db`, `optuna_kgat.db`) are only ~120–135KB each, so unlike the checkpoints above **they're committed directly in the repo** at `results/optuna/` — no external hosting needed.

**What's worth uploading to Google Drive?**
- **Model checkpoints (`.pth` / `.pt`) — worth it.** These represent hours of GPU training (NeuMF ~1h37, LightGCN ~7h22, KGAT similar order); sharing them lets others run inference/evaluation immediately without retraining. If you upload these, add the links to the table above — this is the one recommendation worth acting on.
- **Processed/split `.parquet` files — skip.** These are cheap, fully-deterministic derived data (regenerated in minutes by running the notebook against the raw Kaggle data), so hosting them isn't necessary.

## 8. Next steps

- Add a simple baseline (ItemKNN / MostPopular) for a clearer comparison point.
- Try advanced negative sampling (hard negative mining) for NeuMF/LightGCN.
- Incorporate additional side-information (price, seasonality) into KGAT beyond categorical item attributes.
- Package inference behind an API (FastAPI) for a live demo.

## 9. Contact

This repo reflects my individual contribution to a group course project (see [My Contribution](#my-contribution-đoàn-minh-phúc) above), adapted for use in internship applications for Data Science / Machine Learning / Recommendation Systems roles.

- GitHub: *(add your GitHub link here)*
- LinkedIn: *(add your LinkedIn link here)*
- Email: *(add your contact email here)*

---
*Group coursework project — H&M Personalized Fashion Recommendation, for academic/research purposes.*
