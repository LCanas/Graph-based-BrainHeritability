# KCL Project 65 — NeuroSpectral-GNN  
## Supervisor Progress Update (Pre–Data Freeze)

**Author:** Uche Mudiuzoka · **King's College London (KCL)**  
**Repository:** [github.com/ucheuz/NeuroSpectral-GNN](https://github.com/ucheuz/NeuroSpectral-GNN)  
**Status:** Pre–TwinsUK data freeze; end-to-end pipeline validated on **synthetic twin cohorts** and **P65 quick-test** graphs (Apple Silicon / MPS). Official twin MRI not yet integrated (`PROJECT_TRACKER.md`).

---

## 1. Methodology & Current Stack

### 1.1 Imaging & cohort integrity (pre-training)

| Stage | Implementation | Notes |
| --- | --- | --- |
| Layout / QC | `src/preprocessing/bids_validator.py` → `scripts/validate_cohort_bids.py` | Cross-references **BIDS-like** `sub-*` trees with **tabular PRS** (ID column, numeric score columns); optional `nibabel` header checks. |
| Multi-modal alignment | `src/preprocessing/registration.py` | **SimpleITK** rigid/affine (Mattes MI) or **Nilearn** resample-to-fixed; outputs co-registered NIfTIs for SLIC / reverse-mapping in T1 space. |
| **Not in stack (yet)** | FreeSurfer, AAL, ComBat | Parcellation path uses **Schaefer 2018** (Nilearn); no site-harmonisation module committed. |

### 1.2 Preprocessing → graph tensors

**Functional connectome path (TwinsUK-ready):**

1. **Atlas:** Schaefer-2018 via `load_schaefer_atlas()` (`src/preprocessing/atlas.py`) — default **100 ROIs / 7 Yeo networks / 2 mm** (configurable 100–1000 ROIs).
2. **Timeseries:** `NiftiLabelsMasker` (`src/preprocessing/connectivity.py`) — detrend, band-pass (0.01–0.10 Hz), z-score; optional confounds.
3. **Connectivity:** Pearson **r** → **Fisher-z** (`arctanh`) symmetric matrix.
4. **Graph build:** `connectivity_to_pyg_data()` (`src/preprocessing/graph.py`):
   - **Sparsification:** proportional top **20%** of \|z\| edges (default); alternatives: top-k per node, absolute threshold.
   - **Node features:** **`profile`** mode = full Fisher-z row per node (default); ablations support `identity`, `degree_profile`.
   - **Persistence:** `subjects/{subject_id}.pt` + `pairs.csv` (family_id, subject_a/b, zygosity, label).

**Morphometry / multi-sequence P65 path (supervoxels):**

1. **SLIC:** 3D SLIC on stacked modalities (`src/preprocessing/slic_supervoxels.py`, scikit-image) — target ~**2000** supervoxels; multi-channel (FA, MD, T1, FLAIR, etc.).
2. **Midline constraint:** `run_slic_with_midline_masks()` — **hemisphere-separated** SLIC to reduce inter-hemispheric leakage (tested in `tests/test_slic_midline.py`).
3. **Node definition:** one graph node per supervoxel; `Data.x` = concatenated modality feature blocks; `modality_feature_dims` must sum to `in_channels`.

**Synthetic validation:** ACE-style generative twin connectomes + optional PRS (`src/preprocessing/synthetic.py`, `scripts/generate_synthetic_twins.py`) with tunable ground-truth **h²**.

### 1.3 Data loading & training loop

- **`TwinBrainDataset`** (`src/utils/brain_dataset.py`): loads twin pairs; `twin_collate` → PyG `Batch` for A and B.
- **Splits:** **family-stratified K-fold** (`src/analysis/splits.py`) — families never split across train/val.
- **Optimiser:** **AdamW** + **cosine annealing**; grad clip **1.0**; early stopping (patience **15**, default).
- **Hardware:** `get_device()` — **MPS** (Apple Silicon) with CUDA/CPU fallback.

### 1.4 Dual-stream Siamese GNN architecture

**Weight sharing:** single **`BrainGNNEncoder`** (and shared **`GeneticsEncoder`** in multimodal mode) applied to both twins — classic Siamese design (`src/models/siamese_gnn.py`).

```
Twin A: (X_a, A_a) ──┐
                     ├──► shared encoder θ ──► z_a ──► ProjectionHead ──► contrastive loss
Twin B: (X_b, A_b) ──┘
```

| Component | Detail |
| --- | --- |
| **Graph encoder** | **3× `GCNConv`** + BatchNorm + ReLU + dropout (**0.2**); optional **Fisher-z edge weights**; global **`mean+add` pooling** → graph vector. |
| **Cross-modal block** (optional) | **`ModalityCrossAttentionBlock`**: per-node **MultiheadAttention** over **M** modality tokens → FFN → **mean-pool** → feeds GCN. Enables **modality-dominance** atlases (`scripts/generate_dominance_atlas.py`). |
| **Genetics stream** | **`GeneticsEncoder`**: stacked Linear + **BatchNorm1d** + ReLU + **Dropout** (default **2** hidden blocks, `prs_hidden=64` → `prs_embed_dim=64`). |
| **Fusion mechanism** | **Late fusion** at **embedding level** (`MultimodalSiameseBrainNet`): GNN graph embedding **⊕** PRS embedding via **`concat`** (default) or **`gated`** sigmoid mixing. **Not** early fusion of PRS into node features. |
| **Projection head** | 2-layer MLP + BatchNorm (SimCLR-style); **inference / h² metrics use encoder output**, not projection. |
| **Ablation factory** | `graph` \| `multimodal` \| `genetics_only` \| `skip_graph_conv` (node MLP, no message passing). |

### 1.5 Loss functions (primary & auxiliary)

| Loss | Formula / role | When used |
| --- | --- | --- |
| **Contrastive (primary)** | Hadsell et al. 2006: **½(1−y)D² + ½y·max(0, m−D)²**; **y=0** MZ (pull), **y=1** DZ/UNREL (push); **D** = cosine (1−⟨z_a,z_b⟩) or Euclidean | All training (`ContrastiveLoss`, default **margin m=1.0**, metric **cosine**). |
| **Heritability auxiliary** | **MSE(ĥ²_batch, h²_target)** where **ĥ² = 2(r̄_MZ − r̄_DZ)** on batch cosine similarities | Synthetic cohorts only (`HeritabilityAuxLoss`, `λ` via `--heritability-aux-weight`). |
| **Not used** | Triplet loss, plain MSE on connectomes, ACE regression head | — |

**Evaluation metrics (embedding space):** Falconer **h²** from MZ/DZ similarities (`falconer_h2`), **ROC-AUC** (MZ vs DZ distance), **pair accuracy**, **distance gap** (`twin_separation_metrics`).

**Classical baseline (non-GNN):** per-node Falconer **h²** on raw connectomes (`scripts/baseline_heritability.py`) for dissertation comparison vs GNN saliency.

---

## 2. Parameter Changes & Architectural Pivots

| Change | From → To | Justification | Structural impact |
| --- | --- | --- | --- |
| **Contrastive margin** | 1.0 → **~0.50** (Optuna best) | Tighter margin improved val loss on synthetic HPO cohort; large margins (≈1.9) destabilised training (trials 1, 5). | Stronger pull/push balance in cosine space. |
| **Hidden width** | 64 → **128** (Optuna best) | More capacity for multi-block node features (64-dim quick-test graphs). | Wider GCN channels; linear growth in message-passing FLOPs. |
| **Learning rate** | 1e−3 default → **8.3×10⁻³** (best trial) *or* **1×10⁻⁵–5×10⁻⁵** (other good trials) | Log-uniform search [1e−5, 1e−2]; cohort-sensitive optimum. | Interacts with cosine schedule & early stopping. |
| **MHA heads** | 4 (default) → **4** retained in best trial | Search over {2, 4, 8}; d_model=64 divisible by all. | Attention granularity per supervoxel. |
| **Node features** | `identity` considered → **`profile`** adopted | Identity omits connectivity structure; profile = full z-row (Kawahara et al.–style brain GNN prior). | **N×N** feature dim per node (= in_channels). |
| **Graph density** | Dense N² → **20% proportional sparsify** | Full graphs collapse GCN to dense MLP; destroys locality inductive bias (`graph.py` docstring). | ~80% edge dropout; edge_attr retains sign of z. |
| **Pooling** | mean-only → **`mean+add`** | Captures both average activation and total mass on small graphs. | **2×** graph embedding width before fusion. |
| **Imaging fusion** | Concat-only blocks → **+ cross-modal MHA** | Per-node modality weighting for T1/FLAIR/DWI-like blocks. | MHA **before** GCN; optional `skip_graph_conv` ablation. |
| **Genetics fusion** | — → **late concat / gated** | PRS is subject-level; late fusion avoids repeating PRS at every node. | `fused_dim = graph_dim + prs_dim` (concat). |
| **Genetics MLP depth** | — → **2 hidden BN blocks** | Regularise high-dimensional, collinear PRS panels. | Deeper tabular encoder without graph coupling. |
| **SLIC** | Atlas-only → **data-adaptive supervoxels + midline masks** | Mesoscale morphology; prevent corpus-callosum bridging. | Node count ~O(10³); interpretability via NIfTI reverse-map. |
| **Training budget (ablation)** | 60 epochs (design) → **5 epochs / 2 folds** (quick ablation) | Fast P65 smoke on `data/p65_quicktest/cohort_graph_only`. | **Preliminary** metrics — not final hyper-converged runs. |

**Optuna search space** (`scripts/optimize.py`): `learning_rate` log [1e−5, 1e−2], `contrastive_margin` [0.5, 2.0], `hidden_channels` ∈ {32, 64, 96, 128}, `cross_modal_num_heads` ∈ {2, 4, 8}.

**Best HPO snapshot** (`runs/hpo1/best_config.json`, 20 trials, synthetic cohort): val loss **0.0235**, lr **0.00834**, margin **0.505**, hidden **128**, heads **4**.

---

## 3. Failed Iterations & Lessons Learned

| Iteration | Observation | Technical explanation |
| --- | --- | --- |
| **`full_mha_gcn`** (MHA + GCN) | **Higher val contrastive loss** (0.276 vs 0.206) and **lower recovered h²** (0.038 vs 0.165) vs `graph_only_concat` on same cohort | Extra per-node attention + GCN increases parameters and optimisation difficulty on **small N / few pairs**; attention may re-weight noise before message passing converges. **AUC can rise while h² falls** — ranking twins ≠ estimating additive genetic variance. |
| **`attention_node_mlp_no_gcn`** (`skip_graph_conv=True`) | **Best AUC (0.74)** and **pair accuracy (0.70)** but **lowest h² (0.009)** | Treating supervoxels as **IID** removes spatial/graph coupling; model learns batch-level separability without **mesoscale genetic coherence**. Biologically: heritability is organised on **structured** brain graphs, not bag-of-nodes. |
| **High contrastive margin (~1.9)** | Optuna trials 1, 5: val loss **>0.37** | Excessive margin prevents DZ pairs from contributing gradient (saturated hinge), slowing metric learning. |
| **Identity node features** | Documented inferior to **profile** in `graph.py` | Without connectivity profiles, GCN input lacks phenotype information tied to twin concordance. |
| **Fully connected graphs** | Avoided by design | Symmetric normalised Laplacian on dense graphs → **over-smoothing** / MLP-like behaviour; edges lose anatomical sparsity prior. |
| **Vanilla mean pooling only** | Superseded by **`mean+add`** | Mean alone dilutes magnitude cues on sparse supervoxel graphs. |
| **Gated PRS fusion (untested at scale)** | Requires `graph_dim == prs_embed_dim` | Implementation constraint; **concat** used for most runs — gated mixing deferred until real PRS dimensionality fixed. |
| **Site / scanner harmonisation (ComBat)** | **Not implemented** | Multi-site TwinsUK batches risk **confounding genetic signal with site effects**; flagged as **pre-data risk** in tracker. |
| **Real TwinsUK training** | **Blocked** | Awaiting official cohort drop; all quantitative tables below are **synthetic / quick-test**. |
| **Traditional ML / CNN baseline** | **Not in ablation table yet** | `PROJECT_TRACKER.md`: ACE / CNN comparison still open; Falconer-on-connectome script added for **statistical** baseline. |

---

## 4. Preliminary Predictive Performance & Ablation Results

### 4.1 Metric framing (not regression)

This is a **metric-learning** twin pipeline. We do **not** optimise MAE/RMSE/R² on a continuous phenotype in the primary objective. Reported quantities:

- **Validation contrastive loss** (early-stopping criterion)
- **Embedding Falconer h²** = 2(⟨sim⟩_MZ − ⟨sim⟩_DZ)
- **ROC-AUC** (MZ vs DZ embedding distance)
- **Pair accuracy** (threshold at midpoint of MZ/DZ mean distances)

### 4.2 P65 architecture ablation (committed run)

**Cohort:** `data/p65_quicktest/cohort_graph_only` · **in_channels=64** (4×16 modality blocks) · **prs_dim=0** · **2-fold CV** · **5 epochs/fold** · **MPS**  
**Source:** `runs/ablation_p65_test/` (`ABLATION_TABLE.md`, `cv_summary.json`)

| Variant | Cross-modal MHA | GCN | Mean val loss ↓ | Mean h² ↑ | Mean AUC | Mean pair acc. |
| --- | :---: | :---: | ---: | ---: | ---: | ---: |
| **`graph_only_concat`** | ✗ | ✓ | **0.206** | **0.165** | 0.685 | 0.625 |
| **`full_mha_gcn`** | ✓ | ✓ | 0.276 | 0.038 | 0.720 | 0.600 |
| **`attention_node_mlp_no_gcn`** | ✓ | ✗ | 0.288 | 0.009 | **0.740** | **0.700** |

**Interpretation:** For **heritability-aligned** objectives on this cohort, **simple graph-only concat** dominates. Attention and GCN add-ons improved **discrimination (AUC)** in some variants but **hurt h² recovery** — a key finding for thesis discussion.

**Cross-modal attention (MZ vs DZ)** — from the `full_mha_gcn` ablation run (`scripts/p65_modality_attention_batch.py`):

![Bar chart: pooled cross-modal attention mass for MZ versus DZ twin pairs](../runs/ablation_p65_test/full_mha_gcn/p65_modality_attention/modality_importance_mz_dz.png)

*Caption:* Average **multi-head attention mass** per imaging modality block, pooled over validation **MZ** and **DZ** pairs. Shows whether the model leans on different modality channels (e.g. T1-like vs FLAIR-like feature blocks) across zygosity strata — a sanity check for interpretable fusion before real multi-sequence TwinsUK data.

### 4.3 Extended ablation table (requested schema)

| Model class | Description | Status | Best available metrics |
| --- | --- | --- | --- |
| **(a) Classical / traditional baseline** | Per-node **Falconer h²** on raw Fisher-z connectomes; future: elastic-net / RF on flattened triangles | **Script ready** (`baseline_heritability.py`); **no full-cohort table committed** | Compare to GNN saliency scatter (planned) |
| **(b) Single-modality graph** | `graph_only_concat` — GCN on concatenated imaging blocks, no MHA, no PRS | **Complete** (table above) | val loss **0.206**, h² **0.165**, AUC **0.685** |
| **(c) Multi-view / multimodal integrated** | **Imaging:** `full_mha_gcn` (MHA+GCN). **Genetics:** `MultimodalSiameseBrainNet` (GNN+PRS) + optional aux h² loss — validated in `full_pipeline_test.py` / `run_h2_sweep.py` | **Imaging ablation complete**; **GNN+PRS sweep not committed** to `runs/` | MHA+GCN: val loss **0.276**, h² **0.038** (same quick cohort); multimodal+aux: see `scripts/run_h2_sweep.py` → `h2_recovery.png` when run locally |

### 4.4 Hyperparameter optimisation (synthetic cohort)

| Quantity | Value |
| --- | ---: |
| Trials | 20 |
| Best validation contrastive loss | **0.0235** |
| Best learning rate | 0.00834 |
| Best margin | 0.505 |
| Best `hidden_channels` | 128 |
| Best `cross_modal_num_heads` | 4 |

![Optuna optimisation history: validation contrastive loss vs trial number](../runs/hpo1/optuna_optimization_history.png)

*Caption:* **Bayesian hyperparameter search** (20 trials, `scripts/optimize.py`) on a synthetic twin cohort. Each point is one trial’s best **validation contrastive loss**; the downward trend shows the search found stronger settings (best trial **18**, loss **0.0235**). Useful for justifying final choices of learning rate (~0.0083), margin (~0.50), and hidden width (**128**).

### 4.5 Training convergence (logged metrics; no exported loss-curve PNG)

TensorBoard event files exist under `runs/*/fold_*/tb/` but **loss curves were not exported as PNGs** in the committed repo. From **`graph_only_concat` fold 0** (`fold_result.json`), training was **stable over five epochs** on the quick-test cohort:

| Epoch | Train contrastive loss | Val contrastive loss |
| ---: | ---: | ---: |
| 1 | 0.102 | 0.276 |
| 2 | 0.062 | 0.266 |
| 3 | 0.031 | 0.250 |
| 4 | 0.025 | 0.232 |
| **5 (best)** | **0.022** | **0.210** |

Train loss fell smoothly; validation loss improved each epoch without a late spike in this short run — early stopping had not yet triggered at epoch 5. For publication-style curves, open TensorBoard (`tensorboard --logdir runs/ablation_p65_test/graph_only_concat/fold_00/tb`) or re-export from a longer run.

### 4.6 Visual figures & charts (committed in repository)

*Paths below are relative to the **repository root** (parent of `docs/`). In OneNote, insert each image from the matching folder if previews do not render.*

#### Preprocessing & connectome QC

![Heatmap of an initial Schaefer-parcellation adjacency / connectivity matrix](../plots/initialadjacencymatrix.png)

*Caption:* Early **adjacency / connectivity matrix** visualisation from the Schaefer-based preprocessing path. Confirms symmetric structure, sparsification, and sensible off-diagonal coupling before graphs are passed to the GNN.

![Side-by-side comparison of twin connectome patterns](../figures/twin_connectivity_comparison.png)

*Caption:* **Twin pair connectome comparison** (illustrative figure from the analysis pipeline). Highlights shared versus divergent edges between co-twins — the biological signal the Siamese objective is trained to separate by zygosity.

#### Embedding space & twin separation

![Distribution of twin embedding similarities or distances by zygosity](../figures/twin_similarity_distribution.png)

*Caption:* **Latent-space separation** between MZ and DZ pairs after encoding (distribution of twin similarities or distances). MZ pairs should sit closer than DZ if the contrastive objective is working; supports the qualitative claim behind AUC and pair-accuracy metrics in the ablation table.

#### Hyperparameter optimisation

(See Optuna figure in §4.4 above.)

#### Heritability recovery sweep (script output — not yet committed as PNG)

The headline **`h2_recovery.png`** (ground-truth h² vs estimated ĥ², plus AUC across synthetic cohorts) is produced by `scripts/run_h2_sweep.py` and `scripts/full_pipeline_test.py` but is **not currently checked into the repo**. To regenerate:

```bash
python scripts/run_h2_sweep.py --output-dir data/h2_sweep
# → data/h2_sweep/h2_recovery.png
```

That figure compares **graph-only baseline** vs **multimodal + auxiliary h² loss** across synthetic ground-truth h² values — the main validation that the GNN can track tunable genetic variance.

#### Interpretability (XAI) mock gallery

![Three-panel mock saliency maps for illustrative twin scenarios](../runs/mock_gallery/mock_gallery_saliency.png)

*Caption:* **Dissertation-style mock gallery** (`scripts/generate_mock_gallery.py`): gradient **saliency** on twin A for three scenarios (high MZ concordance, low DZ concordance, unrelated). Demonstrates the reverse-mapping workflow from graph nodes to a 3D label grid before real TwinsUK SLIC volumes are available.

*Related NIfTIs in the same folder:* `mock_saliency_mz_high.nii.gz`, `mock_saliency_dz_low.nii.gz`, `mock_saliency_unrelated.nii.gz` (view in FSLeyes / ITK-SNAP).

#### Planned figures (pipelines implemented; PNG not in repo yet)

| Output | Script | Status |
| --- | --- | --- |
| `h2_recovery.png` | `run_h2_sweep.py` | Generate locally (see above) |
| `gnn_saliency_vs_falconer_h2.png` | `baseline_heritability.py` | After running with `--saliency-npy` |
| `dominance_atlas_preview.png` | `generate_dominance_atlas.py` | After a trained run + SLIC labels |
| `latent_multimodal.png` | `full_pipeline_test.py` | Under `figures/` when pipeline test is run |
| `optuna_parallel.html` | `optimize.py` | Interactive HTML in `runs/hpo1/` |

### 4.7 Successful end-to-end pipelines (code freeze checklist)

| Pipeline | Entry point | Output |
| --- | --- | --- |
| BIDS + PRS QC | `scripts/validate_cohort_bids.py` | Console + optional CSV report |
| fMRI → Schaefer graphs | `scripts/preprocess_twins.py` | `subjects/*.pt`, `pairs.csv` |
| Synthetic twins + PRS | `scripts/generate_synthetic_twins.py` | Tunable h² ground truth |
| CV training | `scripts/train.py` | `runs/*/fold_*/best.pt`, `cv_summary.json` |
| Optuna HPO | `scripts/optimize.py` | `best_config.json`, `optuna_trials.csv` |
| h² recovery sweep | `scripts/run_h2_sweep.py` | `h2_recovery.png`, `sweep_results.csv` |
| P65 ablations | `scripts/run_ablation.py` | `ABLATION_TABLE.md` |
| Modality dominance NIfTI | `scripts/generate_dominance_atlas.py` | `dominance_atlas.nii.gz` |
| Falconer baseline atlas | `scripts/baseline_heritability.py` | `baseline_falconer_atlas.nii.gz` |
| Full integration smoke | `scripts/full_pipeline_test.py` | Pass/fail + TensorBoard |

---

## 5. Next steps (post–data freeze)

1. Ingest **TwinsUK** MRI + PRS through BIDS validator; quantify missing modalities.
2. Run **ComBat** (or equivalent) for site harmonisation before trusting h² maps.
3. Execute **genetics-only** vs **multimodal+aux** ablation on real data with full epoch budget (≥60).
4. Populate **classical ML baseline** row and **GNN saliency vs Falconer** correlation on held-out families.
5. HPC / cloud GPU training for cohort scale beyond M1 unified memory.

---

*Document generated from repository state, `runs/ablation_p65_test/`, `runs/hpo1/`, `figures/`, `plots/`, and `PROJECT_TRACKER.md`. All ablation metrics are preliminary (short training); treat as architecture screening, not final dissertation effect sizes.*

**Figure inventory (PNG files in repo):** `plots/initialadjacencymatrix.png` · `figures/twin_connectivity_comparison.png` · `figures/twin_similarity_distribution.png` · `runs/hpo1/optuna_optimization_history.png` · `runs/ablation_p65_test/full_mha_gcn/p65_modality_attention/modality_importance_mz_dz.png` · `runs/mock_gallery/mock_gallery_saliency.png`
