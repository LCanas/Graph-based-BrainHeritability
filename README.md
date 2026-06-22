# Graph-Based Brain Heritability

A Siamese Graph Neural Network utilising image-domain multi-head cross-attention and Falconer twin optimization for structural brain heritability mapping.

---

## Project Overview

### Background

Narrow-sense heritability (h²) measures the proportion of phenotypic variance explained by additive genetic effects. In twin studies, Falconer's estimator relates h² to within-pair correlations in monozygotic (MZ) and dizygotic (DZ) twins:

**h² = 2 (r_MZ − r_DZ)**

This project applies that framework to **structural** brain phenotypes rather than functional connectivity. Structural measures change slowly and are less sensitive to cognitive state, scanner task, or session-specific BOLD fluctuations.

### Graph representation: Desikan–Killiany (68 nodes)

Each subject is represented as a graph with **68 nodes** corresponding to the Desikan–Killiany cortical parcellation (34 regions per hemisphere), registered via FreeSurfer surface annotations.

Functional fMRI parcellations group voxels by temporal co-activation. That approach:

- smooths individual gyral folding patterns;
- assigns morphology to clusters that are not fixed anatomical landmarks;
- introduces confounds from task and physiological state.

The Desikan–Killiany atlas instead anchors nodes to **surface gyral and sulcal landmarks**. Cortical thickness and surface area are computed on **biologically homologous regions** across subjects, preserving cortical topology for twin comparison.

### Input channels

Node features combine morphometric and diffusion measurements at the cortical–white-matter junction:

| Block | Source | Channels |
|-------|--------|----------|
| Morphology | FreeSurfer (`?h.thickness`, `?h.area`) | CT, SA |
| Diffusion | DWI tractography / junction maps | FA, MD, AD, RD |

Each subject graph therefore carries a **68 × 6** feature matrix plus an anatomical adjacency matrix.

### Model objectives

1. **Siamese encoder** — twin graphs (A, B) are mapped to embeddings **z_A**, **z_B** by a shared encoder.
2. **Triplet contrastive constraints** — MZ pairs are pulled together, DZ pairs are separated by a smaller margin, and unrelated subjects act as negatives.
3. **Cross-channel spatial attention** — MONAI 3D encoders and multi-head attention fuse morphology and diffusion volumes before region aggregation.
4. **Falconer genetic loss** — an auxiliary objective aligns embedding similarity with the expected MZ > DZ ordering implied by Falconer h² on the same phenotypes.

---

## Repository Layout

```text
NeuroSpectral-GNN/
├── synthetic_data/
│   ├── data/                          # Synthetic data descriptions and quick-test fixtures
│   └── generate_synthetic.py          # CLI/API to generate the twin dataset
├── model/
│   ├── gnn_graph_estimator.py         # Voxel-face spatial graph adjacency from structural inputs
│   ├── gnn_predictor.py               # Siamese GNN: MZ vs DZ discrimination from graph features
│   └── multi_modal_cross_channel_attention.py  # Cross-channel attention over imaging modalities
├── training_routine/
│   ├── train.py                       # Main training loop (seed locking, logging, checkpoints)
│   ├── datasets.py                    # TwinBrainDataset loader for synthetic cohort profiles
│   └── utils.py                       # Metrics (AUC, accuracy), seed init, training helpers
├── inference/
│   ├── inference.py                   # Load checkpoints and run on held-out samples
│   └── predict_example.ipynb          # Step-by-step inference notebook
└── model_trained/
    └── checkpoints/                   # Saved weight artifacts (.pt)
```

Cohort metadata, manifests, and fixture layout are documented in **`synthetic_data/data/README.md`**.

### Model variants

Three encoder configurations are selectable from `training_routine/train.py` via `--model-variant`:

| Variant | `multi_modal_cross_channel_attention.py` | `gnn_graph_estimator.py` | `gnn_predictor.py` |
|---------|------------------------------------------|--------------------------|-------------------|
| `full_mha_gcn` | Enabled (image-domain MHA) | Enabled (scaled GCN) | Siamese head + triplet / Falconer loss |
| `attention_node_mlp_no_gcn` | Enabled | Disabled | Siamese head only |
| `graph_only_concat` | Disabled | Disabled (concat fusion) | Siamese head only |

Checkpoints from cross-validation are written under **`model_trained/checkpoints/<experiment>/`**.

---

## Installation

Run all commands from the repository root.

**1. Create the Conda environment**

```bash
conda create -n neurognn python=3.10 -y
conda activate neurognn
```

**2. Install PyTorch**

```bash
python -m pip install torch torchvision torchaudio
```

**3. Install PyTorch Geometric, MONAI, and neuroimaging dependencies**

```bash
python -m pip install torch-geometric
python -m pip install monai nibabel nilearn scikit-image
python -m pip install -r requirements.txt
```

**4. Confirm hardware acceleration**

Apple Silicon (MPS):

```bash
python -c "import torch; print('MPS:', torch.backends.mps.is_available())"
```

NVIDIA GPU (CUDA):

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

Pass `--device mps`, `--device cuda`, or `--device auto` to `training_routine/train.py`.

---

## Data Isolation and Local Test Bench

All synthetic cohort files live under **`synthetic_data/data/`**. See **`synthetic_data/data/README.md`** for manifest schemas, output paths, and fixture descriptions.

> **DO NOT UPLOAD ANY CLINICAL DATA. Only synthetic example data should be added.**

Do not commit real participant MRI, DWI, FreeSurfer derivatives, or study identifiers. Use only the BrainWeb-derived synthetic cohort and locally generated mocks for development and grading.

### Verification sequence

The commands below reproduce the local test bench: generate the expanded **20-subject** twin dataset, preprocess at **64³** to stay within laptop GPU memory, compute phenotypic Falconer baseline metrics, and run **3-fold** stratified cross-validation.

**Step 1 — Generate synthetic cohort**

```bash
python synthetic_data/generate_synthetic.py --overwrite
```

Writes BIDS-like fixtures and `synthetic_data/data/structural_manifest.csv`.

**Step 2 — Preprocess to 68-node graphs (memory limit)**

```bash
python synthetic_data/preprocess_structural_twins.py \
  --manifest synthetic_data/data/structural_manifest.csv \
  --output-dir synthetic_data/data/brainweb_synthetic/cohort \
  --include-unrelated --overwrite \
  --image-volume-size 64 64 64 \
  --n-jobs 1 \
  --cache-dir /tmp/neuro_gnn_brainweb_cache
```

The **`--image-volume-size 64 64 64`** flag is required on laptop hardware; full-resolution BrainWeb volumes (181×217×181) exceed MPS/CUDA memory during image-domain attention.

**Step 3 — Phenotypic baseline (Falconer h² on node features)**

```bash
python training_routine/baseline_structural_heritability.py \
  --cohort-root synthetic_data/data/brainweb_synthetic/cohort \
  --manifest synthetic_data/data/structural_manifest.csv \
  --output-dir synthetic_data/data/brainweb_synthetic/baseline_h2
```

Reports per-channel Falconer h² on the **68 × 6** phenotype matrix (CT, SA, FA, MD, AD, RD), independent of the GNN.

**Step 4 — Cross-validation training**

```bash
python training_routine/train.py \
  --data-root synthetic_data/data/brainweb_synthetic/cohort \
  --output-dir model_trained/checkpoints/brainweb_synthetic \
  --in-channels 6 --modality-parts 2 \
  --modality-names morphology diffusion \
  --use-image-domain-attention \
  --use-triplet-loss \
  --include-zygosities MZ DZ UNREL \
  --gcn-channel-dims 64 32 16 --num-layers 3 \
  --max-epochs 10 --batch-size 2 --n-splits 3 \
  --device mps
```

Use **`--batch-size 2`** on the synthetic cohort (BatchNorm requires more than one sample per batch). Replace `--device mps` with `--device cuda` on NVIDIA hardware.

Training logs can be inspected with:

```bash
tensorboard --logdir model_trained/checkpoints/brainweb_synthetic
```

Held-out inference after training:

```bash
python inference/inference.py \
  --checkpoint model_trained/checkpoints/brainweb_synthetic/fold_00/best.pt \
  --data-root synthetic_data/data/brainweb_synthetic/cohort
```

See **`inference/predict_example.ipynb`** for a worked example.
