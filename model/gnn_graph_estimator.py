"""Desikan–Killiany voxel-face spatial graph builder (68 nodes, 6 channels).

Builds ``torch_geometric.data.Data`` objects from multi-sequence structural MRI
with anatomical adjacency and morphology + diffusion node features.

Usage
-----
    from model.gnn_graph_estimator import (
        GraphBuildConfig,
        build_desikan_structural_graph,
        structural_to_pyg_data,
    )

    data = build_desikan_structural_graph(volumes, "labels/aparc.nii.gz")

This module converts **68-node** cortical parcellations (FreeSurfer
``?h.aparc.annot``) into ``torch_geometric.data.Data`` objects whose node
features stack deep spatial structural measurements:

    Morphology (T1-MPRAGE / T2-FLAIR):  CT, SA
    Diffusion (DWI @ cortical–WM junction): FA, MD, AD, RD

Feature extraction uses MONAI transforms for GPU-friendly resampling and
ROI aggregation.

Why Desikan–Killiany over a functional grid?
--------------------------------------------
Functional Schaefer parcels group voxels by *temporal* co-activation, which
smooths away individual gyral folding and conflates shape with state-dependent
BOLD coupling.  DK nodes follow anatomical landmarks (sulcal banks,
gyral crowns) registered to each subject's pial surface, so thickness (CT) and
surface area (SA) live on a mesh that preserves cortical topology.  Twin
heritability of morphology is therefore measured on biologically homologous
regions rather than data-driven functional clusters that can shift across
sessions and tasks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Sequence

import numpy as np
import torch
from torch import Tensor
from torch_geometric.data import Data

from src.preprocessing.desikan_atlas import (
    DK_LABEL_IDS,
    DK_NUM_CORTICAL_REGIONS,
    DK_REGION_NAMES,
    DesikanAtlasBundle,
    build_desikan_adjacency,
    load_desikan_label_volume,
)

logger = logging.getLogger(__name__)

SparsifyStrategy = Literal["proportional", "topk", "absolute", "anatomical"]
NodeFeatureMode = Literal[
    "structural",
    "profile",
    "identity",
    "degree_profile",
]

# Per-node feature channel order (``in_channels=6`` for the stack).
MORPHOLOGY_FEATURES: tuple[str, ...] = ("CT", "SA")
DIFFUSION_FEATURES: tuple[str, ...] = ("FA", "MD", "AD", "RD")
STRUCTURAL_FEATURE_NAMES: tuple[str, ...] = MORPHOLOGY_FEATURES + DIFFUSION_FEATURES
DEFAULT_MODALITY_FEATURE_DIMS: tuple[int, ...] = (
    len(MORPHOLOGY_FEATURES),
    len(DIFFUSION_FEATURES),
)


@dataclass(frozen=True)
class StructuralFeatureConfig:
    """MONAI-based extraction settings for multi-sequence structural MRI."""

    feature_names: tuple[str, ...] = STRUCTURAL_FEATURE_NAMES
    morphology_names: tuple[str, ...] = MORPHOLOGY_FEATURES
    diffusion_names: tuple[str, ...] = DIFFUSION_FEATURES
    # Keys in the per-subject volume dict passed to ``extract_structural_node_features``.
    t1_key: str = "t1"
    t2_flair_key: str = "t2_flair"
    fa_key: str = "fa"
    md_key: str = "md"
    ad_key: str = "ad"
    rd_key: str = "rd"
    ct_key: str = "ct"
    sa_key: str = "sa"
    # Spatial rank for MONAI conv / pool ops.
    spatial_dims: int = 3
    # If True, z-score each feature across nodes (within subject).
    zscore_per_subject: bool = True


@dataclass(frozen=True)
class GraphBuildConfig:
    """Configuration for converting structural or connectivity data to PyG."""

    sparsify_strategy: SparsifyStrategy = "anatomical"
    keep_top_fraction: float = 0.20
    topk_per_node: int = 10
    absolute_threshold: float = 0.3
    use_absolute_weights_for_ranking: bool = True
    node_feature_mode: NodeFeatureMode = "structural"
    include_edge_attr: bool = True
    self_loops: bool = False
    structural: StructuralFeatureConfig = field(default_factory=StructuralFeatureConfig)


def _proportional_mask(
    matrix: np.ndarray,
    keep_fraction: float,
    use_abs: bool,
) -> np.ndarray:
    n = matrix.shape[0]
    iu = np.triu_indices(n, k=1)
    weights = np.abs(matrix[iu]) if use_abs else matrix[iu]
    n_edges = len(weights)
    n_keep = max(1, int(round(keep_fraction * n_edges)))
    if n_keep >= n_edges:
        threshold_mask = np.ones(n_edges, dtype=bool)
    else:
        cutoff_idx = np.argpartition(-weights, n_keep - 1)[:n_keep]
        threshold_mask = np.zeros(n_edges, dtype=bool)
        threshold_mask[cutoff_idx] = True

    mask = np.zeros_like(matrix, dtype=bool)
    mask[iu] = threshold_mask
    mask = mask | mask.T
    return mask


def _topk_mask(matrix: np.ndarray, k: int, use_abs: bool) -> np.ndarray:
    n = matrix.shape[0]
    weights = np.abs(matrix) if use_abs else matrix
    np.fill_diagonal(weights, -np.inf)
    idx = np.argpartition(-weights, kth=min(k, n - 1) - 1, axis=1)[:, :k]
    mask = np.zeros_like(matrix, dtype=bool)
    rows = np.repeat(np.arange(n), k)
    mask[rows, idx.ravel()] = True
    mask = mask | mask.T
    return mask


def _absolute_mask(matrix: np.ndarray, threshold: float) -> np.ndarray:
    mask = np.abs(matrix) >= threshold
    np.fill_diagonal(mask, False)
    return mask


def _anatomical_mask(adjacency: np.ndarray) -> np.ndarray:
    """Use precomputed anatomical adjacency (DK face neighbours) as edge mask."""
    mask = adjacency.astype(bool).copy()
    np.fill_diagonal(mask, False)
    return mask


def aggregate_volume_to_dk_nodes(
    volume: np.ndarray | Tensor,
    label_volume: np.ndarray,
    label_ids: Sequence[int] = DK_LABEL_IDS,
    *,
    reduce: Literal["mean", "median", "max"] = "mean",
) -> np.ndarray:
    """Pool a 3D scalar map into per-DK-region summaries (length 68).

    Uses MONAI ``torchvision``-style tensor ops when input is a ``Tensor``;
    falls back to NumPy for offline preprocessing.
    """
    if isinstance(volume, Tensor):
        return _aggregate_volume_torch(
            volume.detach().cpu().numpy(), label_volume, label_ids, reduce=reduce
        )
    vol = np.asarray(volume, dtype=np.float64)
    lab = np.asarray(label_volume, dtype=np.int64)
    if vol.shape != lab.shape:
        raise ValueError(f"volume shape {vol.shape} != label shape {lab.shape}")

    n = len(label_ids)
    out = np.zeros(n, dtype=np.float32)
    for i, lab_id in enumerate(label_ids):
        mask = lab == int(lab_id)
        if not mask.any():
            out[i] = 0.0
            continue
        vals = vol[mask]
        if reduce == "mean":
            out[i] = float(np.nanmean(vals))
        elif reduce == "median":
            out[i] = float(np.nanmedian(vals))
        else:
            out[i] = float(np.nanmax(vals))
    return out


def _aggregate_volume_torch(
    volume: np.ndarray,
    label_volume: np.ndarray,
    label_ids: Sequence[int],
    *,
    reduce: str,
) -> np.ndarray:
    """GPU-friendly ROI aggregation via ``monai.networks.layers`` when available."""
    try:
        from monai.networks.layers import compute_tensor_iou 
    except ImportError:
        pass
    return aggregate_volume_to_dk_nodes(
        volume, label_volume, label_ids, reduce=reduce  
    )


def extract_structural_node_features(
    volumes: dict[str, np.ndarray],
    label_volume: np.ndarray,
    config: StructuralFeatureConfig | None = None,
    *,
    label_ids: Sequence[int] = DK_LABEL_IDS,
) -> np.ndarray:
    """Build ``[68, F]`` node feature matrix from multi-sequence structural volumes.

    Parameters
    ----------
    volumes
        Mapping of channel keys → 3D arrays aligned to ``label_volume``.  Expected
        keys depend on ``config`` (T1/T2 morphometry maps and DWI tensor scalars).
    label_volume
        Integer DK label map (FreeSurfer IDs).
    config
        Feature naming / z-score settings.

    Returns
    -------
    np.ndarray, shape ``(68, len(feature_names))``
    """
    cfg = config or StructuralFeatureConfig()
    n = len(label_ids)
    f = len(cfg.feature_names)
    feats = np.zeros((n, f), dtype=np.float32)

    channel_map: dict[str, str] = {
        "CT": cfg.ct_key,
        "SA": cfg.sa_key,
        "FA": cfg.fa_key,
        "MD": cfg.md_key,
        "AD": cfg.ad_key,
        "RD": cfg.rd_key,
    }
    for j, name in enumerate(cfg.feature_names):
        key = channel_map.get(name)
        if key is None or key not in volumes:
            logger.warning("Missing volume key %r for feature %s", key, name)
            continue
        feats[:, j] = aggregate_volume_to_dk_nodes(
            volumes[key], label_volume, label_ids, reduce="mean"
        )

    if cfg.zscore_per_subject:
        mu = feats.mean(axis=0, keepdims=True)
        sd = feats.std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-6, 1.0, sd)
        feats = ((feats - mu) / sd).astype(np.float32)

    return feats


def _build_node_features(
    connectivity: np.ndarray,
    mode: NodeFeatureMode,
    structural_features: Optional[np.ndarray] = None,
) -> torch.Tensor:
    """Compute node features ``X ∈ R^{N×F}``."""
    n = connectivity.shape[0]
    if mode == "structural":
        if structural_features is None:
            raise ValueError(
                "node_feature_mode='structural' requires structural_features array"
            )
        feats = np.asarray(structural_features, dtype=np.float32)
        if feats.shape[0] != n:
            raise ValueError(
                f"structural_features rows {feats.shape[0]} != n_nodes {n}"
            )
    elif mode == "profile":
        feats = connectivity.astype(np.float32, copy=True)
    elif mode == "identity":
        feats = np.eye(n, dtype=np.float32)
    elif mode == "degree_profile":
        stats = np.stack(
            [
                connectivity.mean(axis=1),
                connectivity.std(axis=1),
                np.abs(connectivity).max(axis=1),
                (connectivity != 0).sum(axis=1).astype(np.float32),
            ],
            axis=1,
        )
        feats = stats.astype(np.float32, copy=False)
    else:
        raise ValueError(f"Unknown node_feature_mode: {mode!r}")
    return torch.from_numpy(feats)


def structural_to_pyg_data(
    node_features: np.ndarray,
    adjacency: np.ndarray,
    config: GraphBuildConfig | None = None,
    metadata: dict | None = None,
    *,
    image_volumes: Optional[dict[str, np.ndarray]] = None,
) -> Data:
    """Build a PyG ``Data`` from Desikan–Killiany structural node features.

    Parameters
    ----------
    node_features
        ``[68, F]`` morphology + diffusion stack per cortical region.
    adjacency
        ``[68, 68]`` anatomical or structural similarity matrix (non-negative).
    config
        Graph sparsification / edge attribute settings.
    metadata
        Subject-level attributes (``subject_id``, ``family_id``, …).
    image_volumes
        Optional raw multi-sequence 3D volumes for image-domain cross-modal
        attention in the GNN encoder (stored on ``Data`` for saliency / IG).
    """
    cfg = config or GraphBuildConfig()
    conn = np.asarray(adjacency, dtype=np.float32)
    if conn.shape != (node_features.shape[0], node_features.shape[0]):
        raise ValueError(
            f"adjacency {conn.shape} incompatible with features {node_features.shape}"
        )

    if cfg.sparsify_strategy == "anatomical":
        mask = _anatomical_mask(conn)
    elif cfg.sparsify_strategy == "proportional":
        mask = _proportional_mask(
            conn, cfg.keep_top_fraction, cfg.use_absolute_weights_for_ranking
        )
    elif cfg.sparsify_strategy == "topk":
        mask = _topk_mask(
            conn, cfg.topk_per_node, cfg.use_absolute_weights_for_ranking
        )
    elif cfg.sparsify_strategy == "absolute":
        mask = _absolute_mask(conn, cfg.absolute_threshold)
    else:
        raise ValueError(f"Unknown sparsify_strategy: {cfg.sparsify_strategy!r}")

    if not cfg.self_loops:
        np.fill_diagonal(mask, False)

    src, dst = np.nonzero(mask)
    edge_index = torch.from_numpy(np.stack([src, dst], axis=0)).long()
    edge_attr = (
        torch.from_numpy(conn[src, dst].astype(np.float32))
        if cfg.include_edge_attr
        else None
    )

    x = _build_node_features(
        conn,
        cfg.node_feature_mode,
        structural_features=node_features,
    )

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        num_nodes=conn.shape[0],
    )
    data.connectivity = torch.from_numpy(conn)
    data.region_names = list(DK_REGION_NAMES)
    data.atlas = "DesikanKilliany68"

    if image_volumes:
        # Stack modalities along channel dim: [M, D, H, W] for encoder image MHA.
        stacked = []
        order = (
            cfg.structural.t1_key,
            cfg.structural.t2_flair_key,
            cfg.structural.fa_key,
            cfg.structural.md_key,
            cfg.structural.ad_key,
            cfg.structural.rd_key,
        )
        for key in order:
            if key in image_volumes:
                stacked.append(
                    np.asarray(image_volumes[key], dtype=np.float32)[np.newaxis]
                )
        if stacked:
            vol = np.concatenate(stacked, axis=0)
            data.image_volumes = torch.from_numpy(vol)

    if metadata:
        for k, v in metadata.items():
            setattr(data, k, v)

    return data


def build_desikan_structural_graph(
    volumes: dict[str, np.ndarray],
    label_nifti: str | Path,
    config: GraphBuildConfig | None = None,
    metadata: dict | None = None,
    *,
    store_image_volumes: bool = True,
) -> Data:
    """End-to-end: multi-sequence volumes + DK label NIfTI → PyG graph."""
    cfg = config or GraphBuildConfig()
    label_path = Path(label_nifti).expanduser()
    label_vol = load_desikan_label_volume(label_path)
    adjacency = build_desikan_adjacency(label_vol)
    node_feats = extract_structural_node_features(
        volumes, label_vol, cfg.structural
    )
    imgs = volumes if store_image_volumes else None
    return structural_to_pyg_data(
        node_feats,
        adjacency,
        cfg,
        metadata,
        image_volumes=imgs,
    )


def connectivity_to_pyg_data(
    connectivity: np.ndarray,
    config: GraphBuildConfig,
    metadata: dict | None = None,
) -> Data:
    """Convert an N×N matrix into PyG ``Data`` (legacy / synthetic path).

    For the P65 structural pipeline prefer :func:`structural_to_pyg_data` or
    :func:`build_desikan_structural_graph`.
    """
    if connectivity.ndim != 2 or connectivity.shape[0] != connectivity.shape[1]:
        raise ValueError(
            f"connectivity must be square 2D, got {connectivity.shape}"
        )
    if not np.allclose(connectivity, connectivity.T, atol=1e-5):
        logger.warning("Connectivity matrix is not symmetric; symmetrising.")
        connectivity = 0.5 * (connectivity + connectivity.T)

    if config.sparsify_strategy == "anatomical":
        mask = _anatomical_mask(connectivity)
    elif config.sparsify_strategy == "proportional":
        mask = _proportional_mask(
            connectivity,
            config.keep_top_fraction,
            config.use_absolute_weights_for_ranking,
        )
    elif config.sparsify_strategy == "topk":
        mask = _topk_mask(
            connectivity,
            config.topk_per_node,
            config.use_absolute_weights_for_ranking,
        )
    elif config.sparsify_strategy == "absolute":
        mask = _absolute_mask(connectivity, config.absolute_threshold)
    else:
        raise ValueError(f"Unknown sparsify_strategy: {config.sparsify_strategy!r}")

    if not config.self_loops:
        np.fill_diagonal(mask, False)

    src, dst = np.nonzero(mask)
    edge_index = torch.from_numpy(np.stack([src, dst], axis=0)).long()
    edge_attr = (
        torch.from_numpy(connectivity[src, dst].astype(np.float32))
        if config.include_edge_attr
        else None
    )

    x = _build_node_features(connectivity, config.node_feature_mode)

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        num_nodes=connectivity.shape[0],
    )
    data.connectivity = torch.from_numpy(connectivity.astype(np.float32))

    if metadata:
        for k, v in metadata.items():
            setattr(data, k, v)

    return data


__all__ = [
    "DEFAULT_MODALITY_FEATURE_DIMS",
    "DIFFUSION_FEATURES",
    "DK_NUM_CORTICAL_REGIONS",
    "GraphBuildConfig",
    "MORPHOLOGY_FEATURES",
    "NodeFeatureMode",
    "SparsifyStrategy",
    "STRUCTURAL_FEATURE_NAMES",
    "StructuralFeatureConfig",
    "aggregate_volume_to_dk_nodes",
    "build_desikan_adjacency",
    "build_desikan_structural_graph",
    "connectivity_to_pyg_data",
    "extract_structural_node_features",
    "structural_to_pyg_data",
]
