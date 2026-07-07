# Model Architecture Details

This document summarizes the mathematical design of the three recommendation architectures implemented in this repo, as a technical companion to the code in `notebooks/`. It draws on the team's academic report ([`docs/Deep_Report.pdf`](Deep_Report.pdf)), extended here with the final tuned results and the KGAT model that was still a "future work" item at the time the report was written.

## 1. NeuMF (Neural Matrix Factorization)

The baseline architecture. It replaces the plain dot-product used in classic Matrix Factorization with a neural network capable of learning arbitrary interaction functions (He et al., 2017 — *Neural Collaborative Filtering*).

**Embeddings**: users/items are mapped into two separate embedding pairs, one per branch:
- GMF: `p_u^GMF`, `q_i^GMF`
- MLP: `p_u^MLP`, `q_i^MLP`

**GMF branch** (linear, mimics Matrix Factorization): element-wise (Hadamard) product of the two embeddings:
```
h_GMF = p_u^GMF ⊙ q_i^GMF
```

**MLP branch** (non-linear): the MLP embeddings are concatenated and passed through 3 fully-connected layers `[128, 64, 32]`, each with ReLU activation and Dropout (0.2) on the first two layers to reduce overfitting.

**Prediction**: outputs of both branches are concatenated, projected through a final linear layer, and passed through Sigmoid to bound the predicted interaction probability in [0, 1]. Optimized with Binary Cross-Entropy (BCE) loss and negative sampling (1:1 ratio — one random negative per positive interaction).

**Limitation**: treats each (user, item) pair independently, so it cannot exploit the global connectivity structure of the interaction graph.

## 2. LightGCN

Proposed by He et al. (2020) to fix the inefficiencies of standard Graph Convolutional Networks for recommendation — it drops feature transformation and non-linear activation entirely, since both were shown to be unnecessary (and even harmful, via over-smoothing) for collaborative filtering.

**Graph normalization**: the adjacency matrix `A` is symmetrically normalized to keep embedding scale stable across propagation layers:
```
Â = D^(-1/2) · A · D^(-1/2)
```
where `D` is the degree matrix.

**Light Graph Convolution** (message passing), with `L=3` layers:
```
e_u^(l+1) = Σ_{i∈N_u}  1/√(|N_u||N_i|) · e_i^(l)
e_i^(l+1) = Σ_{u∈N_i}  1/√(|N_i||N_u|) · e_u^(l)
```

**Layer combination**: the final embedding is the mean of the embeddings across all layers (including layer 0), preserving both low-order (direct) and high-order (multi-hop) collaborative signal:
```
e_u = 1/(L+1) · Σ_{l=0}^{L} e_u^(l)
e_i = 1/(L+1) · Σ_{l=0}^{L} e_i^(l)
```

**Prediction & optimization**: the match score is the inner product `ŷ_ui = e_u^T · e_i`, optimized with **BPR loss** (Bayesian Personalized Ranking) — assuming a user always prefers an observed item `i` over an unobserved item `j`:
```
L_BPR = -Σ_(u,i,j) ln σ(ŷ_ui − ŷ_uj) + λ‖E^(0)‖²
```

## 3. KGAT-style Graph Attention Network

Implemented on PyTorch Geometric, using `LinkNeighborLoader` to sample minibatches of edges + k-hop neighborhoods around each user/item, avoiding OOM from forwarding the whole Knowledge Graph at once. The heterogeneous graph consists of user, item, and 6 item-attribute node types (product_type, colour_group, department, index, section, garment_group).

**Feature initialization**: unlike NeuMF/LightGCN (randomly-initialized embeddings), GAT initializes nodes from real feature vectors (`x_u`, `x_i`), projected into a shared latent space with learnable matrices:
```
h_u^(0) = W_u · x_u
h_i^(0) = W_i · x_i
```

**Self-attention**: computes a raw correlation score between a user and a neighboring item:
```
e_ui = LeakyReLU(a^T [h_u^(0) ‖ h_i^(0)])
```

**Normalization (softmax) over the full neighborhood `N_u`**:
```
α_ui = exp(e_ui) / Σ_{j∈N_u} exp(e_uj)
```

**User representation update** — weighted aggregation over neighboring items, followed by a non-linearity:
```
h_u^(1) = σ(Σ_{i∈N_u} α_ui · h_i^(0))
```

**Multi-head attention**: `H` independent attention heads run in parallel and their outputs are concatenated, stabilizing training and capturing multiple "compatibility aspects" (e.g. matching by price vs. matching by style):
```
h_u^(final) = ‖_{h=1}^{H} σ(Σ_{i∈N_u} α_ui^h · h_i^(0))
```

**Prediction**: inner product of the final multi-head embeddings: `ŷ_ui = (h_u^(final))^T · h_i^(final)`.

## 4. Evaluation Protocol

Two evaluation strategies are reported side by side:

- **Global Ranking**: score every one of the 26,745 catalog items for each user, take the top-12 → `Recall@12`, `NDCG@12`. This is the **most production-realistic** setting (and the hardest — low absolute recall is expected with a large catalog).
- **Leave-One-Out (LOO)**: the held-out ground-truth item is mixed with 99 randomly sampled negatives and ranked within that 100-item pool → `HitRatio@12`. Much easier and common in the original NCF/LightGCN literature, but **less representative of catalogs with tens of thousands of items**.

Batching: to avoid OOM when scoring millions of user–item pairs, evaluation is run over sequential user batches instead of the whole user base at once.

## 5. Final Results (best tuned models)

The academic report (`docs/Deep_Report.pdf`, Table 5.1) only covers NeuMF and LightGCN, evaluated **before** the Optuna hyperparameter search — and lists GAT as future work, not yet implemented. Below are the actual final numbers from this repo, after Optuna tuning and with the KGAT model included:

| Model | Recall@12 | NDCG@12 | Protocol | Notes |
|---|---|---|---|---|
| NeuMF | 1.54% | 0.73% | Global Ranking | Early stopping at epoch 36, embed_size=128, Optuna-tuned |
| LightGCN | 2.88% | 1.39% | Global Ranking | Early stopping at epoch 47, Optuna-tuned |
| KGAT | 1.22% | 0.80% | Global Ranking (Full-Catalog) | Ranked against all 26,745 items — most production-realistic |
| KGAT | 52.14% | 28.05% | Leave-One-Out (99 negatives) | Same checkpoint, easier protocol — reported for literature comparability |

**Why the report's numbers differ**: the report captured an earlier checkpoint (NeuMF Recall@12=1.48%, LightGCN=2.28%, no Optuna search yet). The table above reflects the tuned, final models actually shipped in this repo (`best_NeuMF.pth`, `best_LightGCN.pth`, `kgat_ckpt_final_best.pt`) — Optuna tuning improved NeuMF Recall@12 by +0.06pp and LightGCN Recall@12 by +0.60pp over the report's baseline configuration.

**Takeaways carried over from the report's analysis** (still hold on the final models):
- **LightGCN dominates on Global Ranking** (graph propagation captures higher-order collaborative signal that NeuMF's pairwise MLP cannot).
- **LOO Hit Ratio is a much easier, less realistic metric** — a 100-item ranking pool is nowhere near the difficulty of a 26,745-item catalog, so KGAT's 52.14% LOO figure should not be read as "the model gets the right item half the time in production."
- **LightGCN's inference is far cheaper than NeuMF's** at serving time, since node embeddings are pre-computed after training and inference reduces to an inner product — no MLP forward pass needed per request.

## 6. Research Questions

From the team's original proposal (report R2):

1. How does replacing complex neural layers (NeuMF) with simple graph message passing (LightGCN) change the model's ability to memorize specific user habits versus predicting general global trends?
2. How do the architectural differences between NeuMF, LightGCN, and GAT affect prediction speed, and which model is most efficient for real-time recommendations at scale?
3. How effectively can a Graph Attention Network (GAT) use external features (user demographics, item attributes) to overcome the cold-start problem faced by traditional ID-based models?
4. Does assigning different importance weights to neighbors via attention (GAT) meaningfully outperform LightGCN's simple neighborhood averaging?

Questions 2–4 are directly addressed by the final results in Section 5 above and by the KGAT implementation in `notebooks/04_kgat_training.ipynb`.

## 7. Related Work (summary)

The report surveys five lines of prior work informing this project's design (full reference list in `docs/Deep_Report.pdf`):

1. **Early deep learning approaches** — CNN + Bayesian ranking, Siamese networks for pairwise compatibility, Bi-LSTM for sequential outfit modeling, and FashionNet's two-stage CNN + matching network.
2. **Transformer-based architectures** — Alibaba's POG (Personalized Outfit Generation, 1M outfits / 3.57M users) and Transformer-based GNNs (TGNN) for capturing non-sequential dependencies among outfit items.
3. **Web-scale GNNs** — Pinterest's PinSage (3B nodes, 18B edges, 67% hit-rate) and Zalando's bipartite user-content GNN for click-through prediction and cold-start mitigation.
4. **Hierarchical & multimodal fashion graphs** — HFGN's 3-level user-outfit-item graph, and FGAT's multi-tier attention combining visual (ResNet) and textual (BERT) embeddings.
5. **Explainability & aesthetics** — MAEG's latent semantic factorization for interpretable recommendations, and emerging LLM-GNN hybrid frameworks incorporating vision-language aesthetic attributes.

This project's own KGAT model sits closest to line 3–4 (a heterogeneous graph over items' categorical attributes, using attention-weighted message passing), while explicitly leaving multimodal (visual/textual) side-features and the RAG-based styling chatbot described in the report as future extensions beyond the current scope of this repo.
