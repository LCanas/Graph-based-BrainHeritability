"""Core training loop: per-fold trainer + cross-validation driver.

Decoupled from the CLI so it can be unit-tested and reused by the h^2 sweep
script (``scripts/run_h2_sweep.py``) without spawning subprocesses.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from src.analysis.dual_head_metrics import dual_head_metrics_from_logits
from src.analysis.heritability import (
    HeritabilityEstimate,
    falconer_h2,
    pair_similarities_from_embeddings,
    twin_separation_metrics,
)
from src.analysis.splits import (
    family_stratified_kfold,
    filter_complete_case_pairs,
    summarise_splits,
)
from src.data.covariates import (
    CovariateNormalizer,
    build_covariate_vector,
    covariate_dim,
)
from src.data.clinical_codebook import load_clinical_codebook
from src.data.registry import collect_subject_ids_from_pairs, resolve_subject_registry_row, load_registry_index
from model.gnn_predictor import (
    ContrastiveLoss,
    FalconerTripletLoss,
    HeritabilityAuxLoss,
    MultiTaskClassificationLoss,
    SiameseConfig,
    build_siamese_model,
)
from src.training.losses.latent_heritability import LatentHeritabilityRegLoss
from src.preprocessing.comorbidity_graph import ComorbidityNormalizer
from training_routine.datasets import (
    TwinBrainDataset,
    make_triplet_collate_fn,
    make_twin_collate_fn,
    twin_collate,
)
from training_routine.utils import get_device, set_seed

logger = logging.getLogger(__name__)

try:
    from torch.utils.tensorboard import SummaryWriter
    _TB_AVAILABLE = True
except Exception:  # pragma: no cover
    _TB_AVAILABLE = False


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    """All knobs exposed to the CLI and the sweep driver."""

    # Data
    data_root: Path = Path("data/synthetic_h060")
    pairs_csv: str = "pairs_valid.csv"
    include_zygosities: tuple[str, ...] = ("MZ", "DZ")
    preload: bool = True

    # Model
    in_channels: int = 100
    hidden_channels: int = 64
    num_layers: int = 3
    dropout: float = 0.2
    projection_dim: int = 32
    projection_hidden: int = 64
    use_edge_weight: bool = True
    pooling: str = "topk"
    topk_ratio: float = 0.5
    num_communities: int = 4
    use_region_aware_conv: bool = True
    normalize_embeddings: bool = True

    # Loss
    contrastive_margin: float = 1.0
    contrastive_metric: str = "cosine"
    use_triplet_loss: bool = False
    triplet_margin: float = 0.5
    triplet_margin_dz: float = 0.3
    triplet_margin_unrel: float = 0.7
    falconer_loss_weight: float = 0.1
    h2_prior_weight: float = 0.0
    h2_prior_mask_path: Optional[Path] = None
    # Latent cosine-sim heritability regularizer (MZ→1, DZ→0.5, UNREL→0); 0 disables
    weight_herit_reg: float = 0.5

    # GCN channel scaling (P65 structural default: 256→128→64)
    gcn_channel_dims: Optional[tuple[int, ...]] = None
    use_image_domain_attention: bool = False

    # Heritability auxiliary loss (synthetic data only; set h^2_target to enable)
    heritability_aux_weight: float = 0.0
    heritability_aux_target: Optional[float] = None

    # Multimodal PRS fusion (synthetic generator must have been run with prs_dim > 0)
    prs_dim: int = 0
    prs_hidden: int = 64
    prs_embed_dim: int = 64
    prs_dropout: float = 0.1
    prs_fusion: str = "concat"
    genetics_mlp_num_hidden_blocks: int = 2
    # auto | graph | multimodal | genetics_only | fused (see SiameseConfig.model_type)
    model_type: str = "auto"

    # KCL P65: SLIC supervoxel node layout + cross-modal attention (optional)
    modality_feature_dims: Optional[tuple[int, ...]] = None
    use_cross_modal_attention: bool = False
    skip_graph_conv: bool = False
    cross_modal_d_model: int = 64
    cross_modal_num_heads: int = 4
    cross_modal_dropout: float = 0.1
    modality_names: tuple[str, ...] = ()

    # Optimisation
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 8
    max_epochs: int = 50  # fixed schedule — no early stopping
    lr_min_ratio: float = 0.01  # eta_min = lr * lr_min_ratio
    grad_clip: float = 1.0

    # Checkpoint selection (best val loss); early stopping disabled by supervisor request
    min_delta: float = 1e-4
    # Deprecated: retained for old config.json loads only; ignored by the training loop.
    patience: int = 15

    # CV
    n_splits: int = 5
    complete_cases_only: bool = False
    modality: str = "structural"  # structural | diffusion

    # Registry / clinical phenotypes (default off)
    registry_path: Optional[Path] = None
    clinical_codebook_path: Optional[Path] = None
    age_matched_triplets: bool = False
    age_tolerance_years: float = 2.0
    use_covariate_conditioning: bool = False
    conditioning_mode: str = "concat"
    covariate_fields: tuple[str, ...] = ("Age", "Sex", "Education")
    conditioning_dim: int = 0

    # Graph modes (default off)
    use_line_graph: bool = False
    learnable_edges: bool = False
    line_graph_hidden: int = 32
    # Higher-order line graph (covariance features); separate from use_line_graph
    enable_line_graph: bool = False
    # Comorbidity: "off" | "late_fusion" | "graph_integrated"
    comorb_mode: str = "off"
    use_comorbidity_nodes: bool = False  # legacy alias → graph_integrated
    preintegrated_clinical_nodes: bool = False
    comorbidity_hidden: int = 64
    num_structural: int = 68
    comorbidity_dim: int = 10

    # Dual-head multi-task (default off — keep contrastive-only training)
    use_multitask_heads: bool = False
    weight_zygosity: float = 1.0
    weight_kinship: float = 1.0
    weight_graph_reg: float = 1.0

    # AUC-boosting upgrades (all default off)
    use_pareto_selection: bool = False
    # Joint backup score: "zyg_h2" = zygAUC+h² (default); "zyg_emb" = zygAUC+embAUC
    pareto_mode: str = "zyg_h2"
    use_focal_loss: bool = False
    focal_gamma: float = 2.0
    focal_alpha: float = 1.0
    focal_alpha_mz: float = 1.0  # zygosity class 1 (MZ)
    focal_alpha_dz: float = 1.0  # zygosity class 0 (DZ)
    weight_sparsity: float = 1e-4  # L1 on MLP input weights (--model-type mlp)
    dropedge_prob: float = 0.0

    # Experimental extensions (all default off — bit-identical baseline)
    enable_gmae: bool = False
    gmae_loss_weight: float = 0.1
    gmae_mask_ratio: float = 0.3
    enable_cross_attention: bool = False
    tract_data_root: Optional[Path] = None
    structural_data_root: Optional[Path] = None
    enable_ace_loss: bool = False
    ace_loss_weight: float = 0.1

    # I/O
    output_dir: Path = Path("runs/exp")
    tensorboard: bool = True
    save_checkpoints: bool = True

    # Reproducibility
    seed: int = 42
    # torch device: "auto" | "mps" | "cuda" | "cpu" (see ``get_device``)
    device_preference: str = "auto"

    def resolved_comorb_mode(self) -> str:
        if self.use_comorbidity_nodes and self.comorb_mode == "off":
            return "graph_integrated"
        return self.comorb_mode

    def to_siamese(self) -> SiameseConfig:
        mode = self.resolved_comorb_mode()
        return SiameseConfig(
            in_channels=self.in_channels,
            hidden_channels=self.hidden_channels,
            num_layers=self.num_layers,
            gcn_channel_dims=self.gcn_channel_dims,
            dropout=self.dropout,
            use_edge_weight=self.use_edge_weight,
            pooling=self.pooling,  # type: ignore[arg-type]
            topk_ratio=self.topk_ratio,
            num_communities=self.num_communities,
            use_region_aware_conv=self.use_region_aware_conv,
            projection_dim=self.projection_dim,
            projection_hidden=self.projection_hidden,
            normalize_embeddings=self.normalize_embeddings,
            modality_feature_dims=self.modality_feature_dims,
            use_cross_modal_attention=self.use_cross_modal_attention,
            use_image_domain_attention=self.use_image_domain_attention,
            skip_graph_conv=self.skip_graph_conv,
            cross_modal_d_model=self.cross_modal_d_model,
            cross_modal_num_heads=self.cross_modal_num_heads,
            cross_modal_dropout=self.cross_modal_dropout,
            modality_names=self.modality_names,
            prs_dim=self.prs_dim,
            prs_hidden=self.prs_hidden,
            prs_embed_dim=self.prs_embed_dim,
            prs_dropout=self.prs_dropout,
            prs_fusion=self.prs_fusion,  # type: ignore[arg-type]
            genetics_mlp_num_hidden_blocks=self.genetics_mlp_num_hidden_blocks,
            model_type=self.model_type,  # type: ignore[arg-type]
            use_triplet_loss=self.use_triplet_loss,
            triplet_margin=self.triplet_margin,
            falconer_loss_weight=self.falconer_loss_weight,
            h2_prior_weight=self.h2_prior_weight,
            use_covariate_conditioning=self.use_covariate_conditioning,
            conditioning_mode=self.conditioning_mode,  # type: ignore[arg-type]
            conditioning_dim=self.conditioning_dim,
            use_line_graph=self.use_line_graph,
            learnable_edges=self.learnable_edges,
            line_graph_hidden=self.line_graph_hidden,
            enable_higher_order_line_graph=self.enable_line_graph,
            comorb_mode=mode,  # type: ignore[arg-type]
            use_comorbidity_nodes=mode == "graph_integrated",
            preintegrated_clinical_nodes=self.preintegrated_clinical_nodes,
            comorbidity_hidden=self.comorbidity_hidden,
            num_structural=self.num_structural,
            comorbidity_dim=self.comorbidity_dim,
            use_multitask_heads=bool(self.use_multitask_heads),
            weight_zygosity=self.weight_zygosity,
            weight_kinship=self.weight_kinship,
            weight_graph_reg=self.weight_graph_reg,
            dropedge_prob=float(self.dropedge_prob),
        )


@dataclass
class FoldResult:
    fold: int
    best_val_loss: float
    best_epoch: int
    train_loss_history: list[float] = field(default_factory=list)
    val_loss_history: list[float] = field(default_factory=list)
    val_metrics_history: list[dict] = field(default_factory=list)
    final_metrics: dict = field(default_factory=dict)
    heritability: Optional[dict] = None
    checkpoint_path: Optional[Path] = None
    best_pareto_score: float = float("-inf")
    # Independent specialized trackers (not tied to joint Pareto selection).
    best_val_h2: float = float("-inf")
    best_val_zyg_auc: float = float("-inf")
    best_val_emb_auc: float = float("-inf")
    best_h2_epoch: int = -1
    best_zyg_auc_epoch: int = -1
    best_emb_auc_epoch: int = -1
    heritability_checkpoint_path: Optional[Path] = None
    classification_checkpoint_path: Optional[Path] = None
    embedding_checkpoint_path: Optional[Path] = None
    # Backward-compatible aliases populated from the specialized trackers.
    best_zygosity_auc: float = float("nan")
    best_embedding_auc: float = float("nan")
    best_h2: float = float("nan")


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


def _is_improved(value: float, best: float, min_delta: float) -> bool:
    """True when ``value`` improves on ``best`` by at least ``min_delta`` (lower better)."""
    return value < best - min_delta


def _is_improved_higher(value: float, best: float, min_delta: float) -> bool:
    """True when ``value`` improves on ``best`` by at least ``min_delta`` (higher better)."""
    return value > best + min_delta


def _pareto_score(
    mode: str,
    zyg_auc: float,
    emb_auc: float,
    h2: float,
) -> float:
    """Joint selection score for ``use_pareto_selection``."""
    mode_n = str(mode).strip().lower().replace("-", "_")
    if mode_n in {"zyg_emb", "zygemb", "emb"}:
        return _finite_or_zero(zyg_auc) + _finite_or_zero(emb_auc)
    # Default / legacy: zygosity AUC + Falconer h²
    return _finite_or_zero(zyg_auc) + _finite_or_zero(h2)


def _pareto_mode_label(mode: str) -> str:
    mode_n = str(mode).strip().lower().replace("-", "_")
    if mode_n in {"zyg_emb", "zygemb", "emb"}:
        return "zygAUC + embAUC"
    return "zygAUC + h²"


def _finite_or_zero(value: float) -> float:
    v = float(value)
    return v if np.isfinite(v) else 0.0


def _clone_model_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }


def _build_checkpoint_payload(
    *,
    model: torch.nn.Module,
    epoch: int,
    val_loss: float,
    val_metrics: dict,
    h2_est: HeritabilityEstimate,
    zyg_auc: float,
    selection: str,
    pareto_score: float | None = None,
    use_pareto_selection: bool = False,
) -> dict:
    """Serialize a fold checkpoint with selection metadata."""
    return {
        "model_state_dict": _clone_model_state(model),
        "epoch": epoch,
        "val_loss": val_loss,
        "val_metrics": val_metrics,
        "h2": h2_est.as_dict(),
        "zygosity_auc": zyg_auc,
        "selection": selection,
        "pareto_score": pareto_score,
        "use_pareto_selection": bool(use_pareto_selection),
    }

# ---------------------------------------------------------------------------
# Epoch runners
# ---------------------------------------------------------------------------


def _pairwise_metric_distances(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    metric: str,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Pair distances matching ContrastiveLoss / FalconerTripletLoss metrics."""
    if metric == "euclidean":
        return torch.sqrt(
            torch.clamp(((z_a - z_b) ** 2).sum(dim=-1), min=eps)
        )
    # cosine distance = 1 - cos similarity
    import torch.nn.functional as F

    return 1.0 - (
        F.normalize(z_a, dim=-1, eps=eps) * F.normalize(z_b, dim=-1, eps=eps)
    ).sum(dim=-1)


def _encode_pair_embeddings(
    model: torch.nn.Module,
    batch,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode Twin A/B; prefer ``encode_from_tokens`` for multimodal MLP."""
    encode_tokens = getattr(model, "encode_from_tokens", None)
    if encode_tokens is not None:
        struct_a = getattr(batch, "struct_tokens", None)
        tract_a = getattr(batch, "tract_tokens", None)
        struct_b = getattr(batch, "struct_tokens_b", None)
        tract_b = getattr(batch, "tract_tokens_b", None)
        if struct_a is None or tract_a is None or struct_b is None or tract_b is None:
            raise RuntimeError(
                "encode_from_tokens requires struct/tract tokens on TwinBatch "
                "(enable dual-modality collate for --model-type mlp)."
            )
        return encode_tokens(struct_a, tract_a), encode_tokens(struct_b, tract_b)
    z_a = model.encode(batch.data_a, getattr(batch, "covariates_a", None))
    z_b = model.encode(batch.data_b, getattr(batch, "covariates_b", None))
    return z_a, z_b


def _encode_negative_embedding(
    model: torch.nn.Module,
    batch,
) -> torch.Tensor:
    """Encode triplet negatives via tokens when available, else graph encode."""
    encode_tokens = getattr(model, "encode_from_tokens", None)
    struct_n = getattr(batch, "struct_tokens_neg", None)
    tract_n = getattr(batch, "tract_tokens_neg", None)
    if encode_tokens is not None and struct_n is not None and tract_n is not None:
        return encode_tokens(struct_n, tract_n)
    if batch.data_neg is None:
        raise RuntimeError("Triplet negative requested but batch.data_neg is None")
    return model.encode(batch.data_neg, getattr(batch, "covariates_neg", None))


def _run_train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: ContrastiveLoss,
    optim: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
    aux_loss_fn: Optional[HeritabilityAuxLoss] = None,
    aux_weight: float = 0.0,
    triplet_loss_fn: Optional[FalconerTripletLoss] = None,
    multitask_loss_fn: Optional[MultiTaskClassificationLoss] = None,
    herit_reg_loss_fn: Optional[LatentHeritabilityRegLoss] = None,
    weight_herit_reg: float = 0.0,
    *,
    enable_gmae: bool = False,
    gmae_loss_weight: float = 0.1,
    enable_ace_loss: bool = False,
    ace_loss_weight: float = 0.1,
    enable_cross_attention: bool = False,
    contrastive_metric: str = "cosine",
    weight_sparsity: float = 0.0,
) -> dict[str, float]:
    """Run one training epoch. Returns a dict of mean losses for logging."""
    model.train()
    total_contrastive = 0.0
    total_triplet = 0.0
    total_aux = 0.0
    total_combined = 0.0
    total_zyg = 0.0
    total_kin = 0.0
    total_gmae = 0.0
    total_ace = 0.0
    total_sparsity = 0.0
    total_herit_reg = 0.0
    n_batches = 0
    n_aux_valid = 0
    for batch in loader:
        batch = batch.to(device)
        z_a_enc, z_b_enc = _encode_pair_embeddings(model, batch, device)
        z_a_proj = model.project(z_a_enc)
        z_b_proj = model.project(z_b_enc)

        contrastive = loss_fn(z_a_proj, z_b_proj, batch.label)
        triplet = z_a_enc.new_zeros(())
        if triplet_loss_fn is not None and (
            batch.data_neg is not None
            or (
                getattr(batch, "struct_tokens_neg", None) is not None
                and getattr(batch, "tract_tokens_neg", None) is not None
            )
        ):
            z_neg_enc = _encode_negative_embedding(model, batch)
            attn = None
            if hasattr(model, "encode_modality_attention"):
                attn = model.encode_modality_attention(batch.data_a)  # type: ignore[union-attr]
            triplet, _ = triplet_loss_fn(
                z_a_proj,
                z_b_proj,
                model.project(z_neg_enc),
                batch.zygosities,
                attention_weights=attn,
            )

        aux = z_a_enc.new_zeros(())
        aux_is_valid = False
        if aux_loss_fn is not None and aux_weight > 0:
            aux, aux_is_valid = aux_loss_fn(z_a_enc, z_b_enc, batch.zygosities)

        if triplet_loss_fn is not None and (
            batch.data_neg is not None
            or getattr(batch, "struct_tokens_neg", None) is not None
        ):
            graph_reg = triplet + aux_weight * aux
        else:
            graph_reg = contrastive + aux_weight * aux

        herit_reg = z_a_enc.new_zeros(())
        if herit_reg_loss_fn is not None and weight_herit_reg > 0:
            herit_reg = herit_reg_loss_fn(z_a_enc, z_b_enc, batch.zygosities)
            graph_reg = graph_reg + float(weight_herit_reg) * herit_reg

        mt_zyg = 0.0
        mt_kin = 0.0
        cross_a = cross_b = None
        # Bridge only when attached (GNN xattn); MLP uses tokens for encode only.
        if enable_cross_attention and getattr(model, "cross_attention_bridge", None) is not None:
            bridge = getattr(model, "cross_attention_bridge", None)
            if bridge is None:
                raise RuntimeError(
                    "enable_cross_attention=True but model.cross_attention_bridge "
                    "is not attached"
                )
            struct_t = getattr(batch, "struct_tokens", None)
            tract_t = getattr(batch, "tract_tokens", None)
            struct_b = getattr(batch, "struct_tokens_b", None)
            tract_b = getattr(batch, "tract_tokens_b", None)
            if struct_t is None or tract_t is None:
                raise RuntimeError(
                    "Dual-modality batching tensors are required for "
                    "Cross-Attention execution."
                )
            if struct_b is None or tract_b is None:
                raise RuntimeError(
                    "Twin-B dual-modality tokens (struct_tokens_b / "
                    "tract_tokens_b) are required for Cross-Attention heads."
                )
            cross_a = bridge(struct_t, tract_t)
            cross_b = bridge(struct_b, tract_b)

        if multitask_loss_fn is not None and hasattr(model, "classify_pair"):
            if cross_a is not None and cross_b is not None:
                zyg_logits, kin_logits = model.classify_pair(
                    z_a_enc, z_b_enc, cross_a=cross_a, cross_b=cross_b
                )
            else:
                zyg_logits, kin_logits = model.classify_pair(z_a_enc, z_b_enc)
            if zyg_logits is not None and kin_logits is not None:
                zyg_y = getattr(batch, "zygosity_label", None)
                kin_y = getattr(batch, "kinship_label", None)
                if zyg_y is not None and kin_y is not None:
                    combined, mt_stats = multitask_loss_fn(
                        zyg_logits, kin_logits, zyg_y, kin_y, graph_reg=graph_reg
                    )
                    mt_zyg = mt_stats["loss_zygosity"]
                    mt_kin = mt_stats["loss_kinship"]
                else:
                    combined = graph_reg
            else:
                combined = graph_reg
        else:
            combined = graph_reg

        # --- Experimental auxiliaries (default-off; skipped when flags False) ---
        gmae_loss_val = 0.0
        ace_loss_val = 0.0
        if enable_gmae:
            gmae_mod = getattr(model, "gmae", None)
            if gmae_mod is None:
                raise RuntimeError("enable_gmae=True but model.gmae is not attached")
            zyg_for_gmae = getattr(batch, "zygosity_label", None)
            if zyg_for_gmae is None:
                zyg_for_gmae = batch.zygosities
            gmae_loss = gmae_mod(
                z_a_enc,
                z_b_enc,
                batch.data_a.x,
                batch.data_b.x,
                zyg_for_gmae,
                edge_index1=getattr(batch.data_a, "edge_index", None),
                edge_index2=getattr(batch.data_b, "edge_index", None),
                batch1=getattr(batch.data_a, "batch", None),
                batch2=getattr(batch.data_b, "batch", None),
            )
            combined = combined + gmae_loss_weight * gmae_loss
            gmae_loss_val = float(gmae_loss.detach().cpu())

        if enable_ace_loss:
            from src.training.losses.ace_loss import differentiable_ace_loss

            dists = _pairwise_metric_distances(
                z_a_proj, z_b_proj, contrastive_metric
            )
            is_mz = torch.tensor(
                [z == "MZ" for z in batch.zygosities],
                device=dists.device,
                dtype=torch.bool,
            )
            is_dz = torch.tensor(
                [z == "DZ" for z in batch.zygosities],
                device=dists.device,
                dtype=torch.bool,
            )
            ace_loss = differentiable_ace_loss(dists[is_mz], dists[is_dz])
            combined = combined + ace_loss_weight * ace_loss
            ace_loss_val = float(ace_loss.detach().cpu())

        sparsity_val = 0.0
        if weight_sparsity > 0 and hasattr(model, "sparsity_loss"):
            spar = model.sparsity_loss()
            combined = combined + float(weight_sparsity) * spar
            sparsity_val = float(spar.detach().cpu())

        optim.zero_grad()
        combined.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optim.step()

        total_contrastive += float(contrastive.detach().cpu())
        total_triplet += float(triplet.detach().cpu())
        total_aux += float(aux.detach().cpu()) if aux_is_valid else 0.0
        total_combined += float(combined.detach().cpu())
        total_zyg += mt_zyg
        total_kin += mt_kin
        total_gmae += gmae_loss_val
        total_ace += ace_loss_val
        total_sparsity += sparsity_val
        total_herit_reg += float(herit_reg.detach().cpu())
        n_batches += 1
        if aux_is_valid:
            n_aux_valid += 1
    denom = max(n_batches, 1)
    aux_denom = max(n_aux_valid, 1)
    out = {
        "loss": total_combined / denom,
        "loss_contrastive": total_contrastive / denom,
        "loss_triplet": total_triplet / denom,
        "loss_aux": total_aux / aux_denom,
        "loss_zygosity": total_zyg / denom,
        "loss_kinship": total_kin / denom,
        "loss_herit_reg": total_herit_reg / denom,
        "n_aux_valid": n_aux_valid,
        "n_batches": n_batches,
    }
    if enable_gmae:
        out["loss_gmae"] = total_gmae / denom
    if enable_ace_loss:
        out["loss_ace"] = total_ace / denom
    if weight_sparsity > 0:
        out["loss_sparsity"] = total_sparsity / denom
    return out


@torch.no_grad()
def _run_eval_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: ContrastiveLoss,
    device: torch.device,
) -> tuple[float, dict, torch.Tensor, torch.Tensor, list[str]]:
    model.eval()
    total = 0.0
    n_batches = 0
    all_z_a = []
    all_z_b = []
    all_zyg: list[str] = []
    zyg_logit_chunks: list[torch.Tensor] = []
    kin_logit_chunks: list[torch.Tensor] = []
    zyg_y_chunks: list[torch.Tensor] = []
    kin_y_chunks: list[torch.Tensor] = []
    for batch in loader:
        batch = batch.to(device)
        # Use encoder outputs (not projection) for metric reporting - these are
        # what we'd keep for downstream analysis per SimCLR convention.
        z_a_enc, z_b_enc = _encode_pair_embeddings(model, batch, device)
        # Training loss uses projector outputs to stay consistent with train.
        z_a_p = model.project(z_a_enc)
        z_b_p = model.project(z_b_enc)
        loss = loss_fn(z_a_p, z_b_p, batch.label)
        total += float(loss.detach().cpu())
        n_batches += 1
        all_z_a.append(z_a_enc.detach().cpu())
        all_z_b.append(z_b_enc.detach().cpu())
        all_zyg.extend(batch.zygosities)

        if hasattr(model, "classify_pair"):
            bridge = getattr(model, "cross_attention_bridge", None)
            struct_t = getattr(batch, "struct_tokens", None)
            tract_t = getattr(batch, "tract_tokens", None)
            struct_b = getattr(batch, "struct_tokens_b", None)
            tract_b = getattr(batch, "tract_tokens_b", None)
            if (
                bridge is not None
                and getattr(model, "pair_fusion", None) is not None
                and struct_t is not None
                and tract_t is not None
                and struct_b is not None
                and tract_b is not None
            ):
                cross_a = bridge(struct_t, tract_t)
                cross_b = bridge(struct_b, tract_b)
                zyg_logits, kin_logits = model.classify_pair(
                    z_a_enc, z_b_enc, cross_a=cross_a, cross_b=cross_b
                )
            else:
                zyg_logits, kin_logits = model.classify_pair(z_a_enc, z_b_enc)
            zyg_y = getattr(batch, "zygosity_label", None)
            kin_y = getattr(batch, "kinship_label", None)
            if (
                zyg_logits is not None
                and kin_logits is not None
                and zyg_y is not None
                and kin_y is not None
            ):
                zyg_logit_chunks.append(zyg_logits.detach().cpu())
                kin_logit_chunks.append(kin_logits.detach().cpu())
                zyg_y_chunks.append(zyg_y.detach().cpu())
                kin_y_chunks.append(kin_y.detach().cpu())

    z_a_cat = torch.cat(all_z_a, dim=0) if all_z_a else torch.empty(0)
    z_b_cat = torch.cat(all_z_b, dim=0) if all_z_b else torch.empty(0)
    metrics = twin_separation_metrics(z_a_cat, z_b_cat, all_zyg, distance_metric="cosine")
    if zyg_logit_chunks:
        head_metrics = dual_head_metrics_from_logits(
            torch.cat(zyg_logit_chunks, dim=0),
            torch.cat(kin_logit_chunks, dim=0),
            torch.cat(zyg_y_chunks, dim=0),
            torch.cat(kin_y_chunks, dim=0),
        )
        metrics.update(head_metrics)
    else:
        metrics.update(dual_head_metrics_from_logits(None, None, None, None))
    return total / max(n_batches, 1), metrics, z_a_cat, z_b_cat, all_zyg


# ---------------------------------------------------------------------------
# Covariate helpers
# ---------------------------------------------------------------------------


def _fit_fold_covariate_normalizer(
    cfg: TrainConfig,
    pairs_df: pd.DataFrame,
    train_indices: list[int],
) -> Optional[CovariateNormalizer]:
    if not cfg.use_covariate_conditioning or cfg.registry_path is None:
        return None
    codebook = (
        load_clinical_codebook(cfg.clinical_codebook_path)
        if cfg.clinical_codebook_path is not None
        else load_clinical_codebook(
            Path(__file__).resolve().parents[2] / "data" / "clinical_data_20260513.json"
        )
    )
    registry_index = load_registry_index(cfg.registry_path)
    subject_ids: set[str] = set()
    for i in train_indices:
        row = pairs_df.iloc[int(i)]
        subject_ids.add(str(row["subject_a"]))
        subject_ids.add(str(row["subject_b"]))
    vectors = []
    for sid in sorted(subject_ids):
        row = resolve_subject_registry_row(sid, registry_index)
        if row is None:
            continue
        vectors.append(build_covariate_vector(row, codebook, cfg.covariate_fields))
    if not vectors:
        return None
    normalizer = CovariateNormalizer(cfg.covariate_fields)
    normalizer.fit(np.stack(vectors, axis=0))
    return normalizer


def _fit_fold_comorbidity_normalizer(
    cfg: TrainConfig,
    pairs_df: pd.DataFrame,
    train_indices: list[int],
) -> Optional[ComorbidityNormalizer]:
    mode = cfg.resolved_comorb_mode()
    if mode == "off" or cfg.registry_path is None:
        return None
    registry_index = load_registry_index(cfg.registry_path)
    subject_ids: set[str] = set()
    for i in train_indices:
        row = pairs_df.iloc[int(i)]
        subject_ids.add(str(row["subject_a"]))
        subject_ids.add(str(row["subject_b"]))
    rows: list[pd.Series] = []
    for sid in sorted(subject_ids):
        row = resolve_subject_registry_row(sid, registry_index)
        if row is not None:
            rows.append(row)
    if not rows:
        return None
    normalizer = ComorbidityNormalizer()
    normalizer.fit(rows)
    return normalizer


def _channel_slice_for_modality(modality: str) -> Optional[slice]:
    if modality == "diffusion":
        return slice(2, 6)
    return None


# ---------------------------------------------------------------------------
# Single-fold training
# ---------------------------------------------------------------------------


def train_single_fold(
    fold: int,
    train_dataset,
    val_dataset,
    cfg: TrainConfig,
    device: torch.device,
    *,
    base_dataset: Optional[TwinBrainDataset] = None,
    train_indices: Optional[list[int]] = None,
) -> FoldResult:
    fold_dir = cfg.output_dir / f"fold_{fold:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    writer = None
    if cfg.tensorboard and _TB_AVAILABLE:
        writer = SummaryWriter(log_dir=str(fold_dir / "tb"))

    # drop_last=True keeps BatchNorm stable when the last minibatch has size 1.
    needs_dual_tokens = bool(cfg.enable_cross_attention) or cfg.model_type == "mlp"
    attach_bridge = bool(cfg.enable_cross_attention) and cfg.model_type != "mlp"
    struct_subj_dir = None
    tract_subj_dir = None
    if needs_dual_tokens:
        struct_root = Path(cfg.structural_data_root or cfg.data_root)
        tract_root = cfg.tract_data_root
        if tract_root is None:
            raise ValueError(
                "Dual-modality tokens (cross-attention or --model-type mlp) "
                "require TrainConfig.tract_data_root"
            )
        if cfg.model_type == "mlp" and cfg.structural_data_root is None:
            raise ValueError(
                "--model-type mlp requires --structural-data-root "
                "(CT/SA subjects for multimodal tokens)"
            )
        struct_subj_dir = struct_root / "subjects"
        tract_subj_dir = Path(tract_root) / "subjects"
        if base_dataset is not None:
            struct_subj_dir = getattr(
                base_dataset, "structural_subjects_dir", None
            ) or struct_subj_dir
            tract_subj_dir = getattr(
                base_dataset, "tract_subjects_dir", None
            ) or tract_subj_dir

    collate_fn = make_twin_collate_fn(
        enable_cross_attention=needs_dual_tokens,
        structural_subjects_dir=struct_subj_dir,
        tract_subjects_dir=tract_subj_dir,
    )
    if cfg.use_triplet_loss and base_dataset is not None and train_indices is not None:
        collate_fn = make_triplet_collate_fn(
            base_dataset,
            train_indices,
            seed=cfg.seed + fold,
            age_matched=cfg.age_matched_triplets,
            registry_path=cfg.registry_path,
            age_tolerance_years=cfg.age_tolerance_years,
            enable_cross_attention=needs_dual_tokens,
            structural_subjects_dir=struct_subj_dir,
            tract_subjects_dir=tract_subj_dir,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=make_twin_collate_fn(
            enable_cross_attention=needs_dual_tokens,
            structural_subjects_dir=struct_subj_dir,
            tract_subjects_dir=tract_subj_dir,
        ),
    )

    model = build_siamese_model(cfg.to_siamese()).to(device)
    loss_fn = ContrastiveLoss(
        margin=cfg.contrastive_margin, metric=cfg.contrastive_metric  # type: ignore[arg-type]
    )

    aux_loss_fn: Optional[HeritabilityAuxLoss] = None
    if cfg.heritability_aux_weight > 0 and cfg.heritability_aux_target is not None:
        aux_loss_fn = HeritabilityAuxLoss(
            target_h2=cfg.heritability_aux_target
        ).to(device)
        logger.info(
            "[fold %d] Aux h^2 loss enabled (target=%.3f, weight=%.3f)",
            fold, cfg.heritability_aux_target, cfg.heritability_aux_weight,
        )

    triplet_loss_fn: Optional[FalconerTripletLoss] = None
    if cfg.use_triplet_loss:
        h2_prior = None
        if cfg.h2_prior_mask_path is not None and cfg.h2_prior_mask_path.is_file():
            h2_prior = torch.from_numpy(
                np.load(cfg.h2_prior_mask_path).astype(np.float32)
            )
        triplet_loss_fn = FalconerTripletLoss(
            triplet_margin=cfg.triplet_margin,
            triplet_margin_dz=cfg.triplet_margin_dz,
            triplet_margin_unrel=cfg.triplet_margin_unrel,
            falconer_weight=cfg.falconer_loss_weight,
            metric=cfg.contrastive_metric,  # type: ignore[arg-type]
            h2_prior_weight=cfg.h2_prior_weight,
            h2_prior_mask=h2_prior,
        ).to(device)
        logger.info(
            "[fold %d] Falconer triplet loss enabled "
            "(margin=%.3f, m_dz=%.3f, m_unrel=%.3f, falconer_w=%.3f)",
            fold,
            cfg.triplet_margin,
            cfg.triplet_margin_dz,
            cfg.triplet_margin_unrel,
            cfg.falconer_loss_weight,
        )

    herit_reg_loss_fn: Optional[LatentHeritabilityRegLoss] = None
    if cfg.weight_herit_reg > 0:
        herit_reg_loss_fn = LatentHeritabilityRegLoss().to(device)
        logger.info(
            "[fold %d] Latent heritability regularizer enabled (weight=%.3f)",
            fold,
            cfg.weight_herit_reg,
        )

    multitask_loss_fn: Optional[MultiTaskClassificationLoss] = None
    if cfg.use_multitask_heads:
        multitask_loss_fn = MultiTaskClassificationLoss(
            weight_zygosity=cfg.weight_zygosity,
            weight_kinship=cfg.weight_kinship,
            weight_graph_reg=cfg.weight_graph_reg,
            use_focal_loss=cfg.use_focal_loss,
            focal_gamma=cfg.focal_gamma,
            focal_alpha=cfg.focal_alpha,
            focal_alpha_mz=cfg.focal_alpha_mz,
            focal_alpha_dz=cfg.focal_alpha_dz,
        )
        logger.info(
            "[fold %d] Multi-task heads enabled (γ_zyg=%.3f, γ_kin=%.3f, λ_reg=%.3f, "
            "focal=%s γ=%.2f α=%.2f α_dz=%.2f α_mz=%.2f)",
            fold,
            cfg.weight_zygosity,
            cfg.weight_kinship,
            cfg.weight_graph_reg,
            cfg.use_focal_loss,
            cfg.focal_gamma,
            cfg.focal_alpha,
            cfg.focal_alpha_dz,
            cfg.focal_alpha_mz,
        )
    logger.info(
        "[fold %d] Dual specialized checkpoints enabled "
        "(best heritability + best classification + best embedding); "
        "joint backup = %s",
        fold,
        (
            f"Pareto ({_pareto_mode_label(cfg.pareto_mode)})"
            if cfg.use_pareto_selection
            else "val loss"
        ),
    )
    if cfg.use_pareto_selection:
        logger.info(
            "[fold %d] Pareto joint checkpointing enabled (score = %s)",
            fold,
            _pareto_mode_label(cfg.pareto_mode),
        )
    if cfg.dropedge_prob > 0:
        logger.info(
            "[fold %d] DropEdge enabled (p=%.3f, train-only)",
            fold,
            cfg.dropedge_prob,
        )

    # Optional experimental extensions (attached before optimiser construction).
    if cfg.enable_gmae:
        from src.models.extensions.gmae_recon import SiblingGMAE

        model.gmae = SiblingGMAE(
            embed_dim=model.fused_dim,
            node_feat_dim=cfg.in_channels,
            mask_ratio=cfg.gmae_mask_ratio,
        ).to(device)
        logger.info(
            "[fold %d] SiblingGMAE enabled (mask_ratio=%.2f, weight=%.3f)",
            fold,
            cfg.gmae_mask_ratio,
            cfg.gmae_loss_weight,
        )
    if attach_bridge:
        from src.models.extensions.cross_attention import CrossModalAttentionBridge

        model.cross_attention_bridge = CrossModalAttentionBridge(
            embed_dim=model.fused_dim,
            struct_in_dim=2,
            tract_in_dim=2,
        ).to(device)
        if hasattr(model, "attach_cross_attention_pair_fusion"):
            model.attach_cross_attention_pair_fusion()
            model.pair_fusion = model.pair_fusion.to(device)  # type: ignore[union-attr]
        logger.info(
            "[fold %d] CrossModalAttentionBridge + pair_fusion attached "
            "(struct_in_dim=2, tract_in_dim=2, embed_dim=%d) → DualTaskHeads",
            fold,
            model.fused_dim,
        )
    elif needs_dual_tokens and cfg.model_type == "mlp":
        logger.info(
            "[fold %d] Multimodal MLP: dual-modality tokens enabled "
            "(no CrossModalAttentionBridge); weight_sparsity=%.2e",
            fold,
            cfg.weight_sparsity,
        )
    if cfg.enable_line_graph:
        logger.info(
            "[fold %d] Higher-order line-graph residual enabled "
            "(covariance node features)",
            fold,
        )
    if cfg.enable_ace_loss:
        logger.info(
            "[fold %d] Differentiable ACE loss enabled (weight=%.3f)",
            fold,
            cfg.ace_loss_weight,
        )

    optim = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=cfg.max_epochs, eta_min=cfg.lr * cfg.lr_min_ratio
    )

    result = FoldResult(fold=fold, best_val_loss=float("inf"), best_epoch=-1)

    best_state = None
    for epoch in range(cfg.max_epochs):
        t0 = time.perf_counter()
        train_stats = _run_train_epoch(
            model, train_loader, loss_fn, optim, device, cfg.grad_clip,
            aux_loss_fn=aux_loss_fn,
            aux_weight=cfg.heritability_aux_weight,
            triplet_loss_fn=triplet_loss_fn,
            multitask_loss_fn=multitask_loss_fn,
            herit_reg_loss_fn=herit_reg_loss_fn,
            weight_herit_reg=cfg.weight_herit_reg,
            enable_gmae=cfg.enable_gmae,
            gmae_loss_weight=cfg.gmae_loss_weight,
            enable_ace_loss=cfg.enable_ace_loss,
            ace_loss_weight=cfg.ace_loss_weight,
            enable_cross_attention=attach_bridge,
            contrastive_metric=cfg.contrastive_metric,
            weight_sparsity=cfg.weight_sparsity if cfg.model_type == "mlp" else 0.0,
        )
        train_loss = train_stats["loss"]
        val_loss, val_metrics, z_a_val, z_b_val, zyg_val = _run_eval_epoch(
            model, val_loader, loss_fn, device
        )

        # Heritability estimate on the validation fold (encoder space).
        sims = pair_similarities_from_embeddings(
            z_a_val, z_b_val, zyg_val, metric="cosine"
        )
        h2_est = falconer_h2(
            sims.get("MZ", torch.empty(0)),
            sims.get("DZ", torch.empty(0)),
            bootstrap=0,
            method="cosine_encoder",
        )

        sched.step()
        result.train_loss_history.append(train_loss)
        result.val_loss_history.append(val_loss)
        result.val_metrics_history.append({**val_metrics, "h2": h2_est.h2})

        if writer is not None:
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/train_contrastive",
                              train_stats["loss_contrastive"], epoch)
            if aux_loss_fn is not None:
                writer.add_scalar("loss/train_aux_h2",
                                  train_stats["loss_aux"], epoch)
            if triplet_loss_fn is not None:
                writer.add_scalar("loss/train_triplet",
                                  train_stats["loss_triplet"], epoch)
            if herit_reg_loss_fn is not None:
                writer.add_scalar(
                    "loss/train_herit_reg",
                    train_stats["loss_herit_reg"],
                    epoch,
                )
            if multitask_loss_fn is not None:
                writer.add_scalar("loss/train_zygosity",
                                  train_stats["loss_zygosity"], epoch)
                writer.add_scalar("loss/train_kinship",
                                  train_stats["loss_kinship"], epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("lr", sched.get_last_lr()[0], epoch)
            for k, v in val_metrics.items():
                if isinstance(v, (int, float)) and not np.isnan(v) and not k.startswith("n_"):
                    writer.add_scalar(f"val/{k}", v, epoch)
            if not np.isnan(h2_est.h2):
                writer.add_scalar("val/h2", h2_est.h2, epoch)

        improved = False
        zyg_auc = float(val_metrics.get("zygosity_auc", float("nan")))
        emb_auc = float(val_metrics.get("auc", float("nan")))
        h2_now = float(h2_est.h2)
        pareto_score_now = (
            _pareto_score(cfg.pareto_mode, zyg_auc, emb_auc, h2_now)
            if cfg.use_pareto_selection
            else None
        )

        # --- Specialized tracker 1: peak embedding heritability ---
        if np.isfinite(h2_now) and _is_improved_higher(
            h2_now, result.best_val_h2, cfg.min_delta
        ):
            result.best_val_h2 = h2_now
            result.best_h2 = h2_now  # backward-compatible alias
            result.best_h2_epoch = epoch
            if writer is not None:
                writer.add_scalar("best/val_h2", h2_now, epoch)
            if cfg.save_checkpoints:
                h2_ckpt_path = (
                    cfg.output_dir / f"fold_{fold:02d}_best_heritability.pt"
                )
                torch.save(
                    _build_checkpoint_payload(
                        model=model,
                        epoch=epoch,
                        val_loss=val_loss,
                        val_metrics=val_metrics,
                        h2_est=h2_est,
                        zyg_auc=zyg_auc,
                        selection="best_heritability",
                        pareto_score=pareto_score_now,
                        use_pareto_selection=cfg.use_pareto_selection,
                    ),
                    h2_ckpt_path,
                )
                result.heritability_checkpoint_path = h2_ckpt_path
                logger.info(
                    "[INFO] [fold %d] New best heritability checkpoint saved! (h2 = %.4f)",
                    fold,
                    h2_now,
                )

        # --- Specialized tracker 2: peak zygosity classification AUC ---
        if np.isfinite(zyg_auc) and _is_improved_higher(
            zyg_auc, result.best_val_zyg_auc, cfg.min_delta
        ):
            result.best_val_zyg_auc = zyg_auc
            result.best_zygosity_auc = zyg_auc  # backward-compatible alias
            result.best_zyg_auc_epoch = epoch
            if writer is not None:
                writer.add_scalar("best/val_zyg_auc", zyg_auc, epoch)
            if cfg.save_checkpoints:
                cls_ckpt_path = (
                    cfg.output_dir / f"fold_{fold:02d}_best_classification.pt"
                )
                torch.save(
                    _build_checkpoint_payload(
                        model=model,
                        epoch=epoch,
                        val_loss=val_loss,
                        val_metrics=val_metrics,
                        h2_est=h2_est,
                        zyg_auc=zyg_auc,
                        selection="best_classification",
                        pareto_score=pareto_score_now,
                        use_pareto_selection=cfg.use_pareto_selection,
                    ),
                    cls_ckpt_path,
                )
                result.classification_checkpoint_path = cls_ckpt_path
                logger.info(
                    "[INFO] [fold %d] New best classification checkpoint saved! "
                    "(zygAUC = %.4f)",
                    fold,
                    zyg_auc,
                )

        # --- Specialized tracker 3: peak embedding AUC (distance ranking) ---
        if np.isfinite(emb_auc) and _is_improved_higher(
            emb_auc, result.best_val_emb_auc, cfg.min_delta
        ):
            result.best_val_emb_auc = emb_auc
            result.best_embedding_auc = emb_auc
            result.best_emb_auc_epoch = epoch
            if writer is not None:
                writer.add_scalar("best/val_emb_auc", emb_auc, epoch)
            if cfg.save_checkpoints:
                emb_ckpt_path = (
                    cfg.output_dir / f"fold_{fold:02d}_best_embedding.pt"
                )
                torch.save(
                    _build_checkpoint_payload(
                        model=model,
                        epoch=epoch,
                        val_loss=val_loss,
                        val_metrics=val_metrics,
                        h2_est=h2_est,
                        zyg_auc=zyg_auc,
                        selection="best_embedding",
                        pareto_score=pareto_score_now,
                        use_pareto_selection=cfg.use_pareto_selection,
                    ),
                    emb_ckpt_path,
                )
                result.embedding_checkpoint_path = emb_ckpt_path
                logger.info(
                    "[INFO] [fold %d] New best embedding checkpoint saved! "
                    "(embAUC = %.4f)",
                    fold,
                    emb_auc,
                )

        # --- Joint backup (Pareto or val-loss) for backward compatibility ---
        if cfg.use_pareto_selection:
            current_score = _pareto_score(
                cfg.pareto_mode, zyg_auc, emb_auc, h2_now
            )
            if not np.isfinite(zyg_auc):
                logger.warning(
                    "[fold %d] epoch %d: zygosity_auc missing/non-finite; "
                    "Pareto score uses 0.0 for that term",
                    fold,
                    epoch + 1,
                )
            improved = _is_improved_higher(
                current_score, result.best_pareto_score, cfg.min_delta
            )
            if improved:
                result.best_pareto_score = current_score
                result.best_val_loss = val_loss
                result.best_epoch = epoch
        else:
            improved = _is_improved(val_loss, result.best_val_loss, cfg.min_delta)
            if improved:
                result.best_val_loss = val_loss
                result.best_epoch = epoch

        if improved and cfg.save_checkpoints:
            best_state = _build_checkpoint_payload(
                model=model,
                epoch=epoch,
                val_loss=val_loss,
                val_metrics=val_metrics,
                h2_est=h2_est,
                zyg_auc=zyg_auc,
                selection=(
                    "best_pareto" if cfg.use_pareto_selection else "best_val_loss"
                ),
                pareto_score=pareto_score_now,
                use_pareto_selection=cfg.use_pareto_selection,
            )
            # Persist joint backup immediately so crashes still leave a usable ckpt.
            joint_path = fold_dir / "best.pt"
            torch.save(best_state, joint_path)
            result.checkpoint_path = joint_path
            if cfg.use_pareto_selection:
                pareto_path = fold_dir / "best_pareto.pt"
                torch.save(best_state, pareto_path)
                logger.info(
                    "[INFO] [fold %d] New best joint Pareto checkpoint saved! "
                    "(score = %.4f, mode=%s)",
                    fold,
                    float(result.best_pareto_score),
                    cfg.pareto_mode,
                )

        dt = time.perf_counter() - t0
        u_extra = (
            f" UNREL={val_metrics['mean_unrel_distance']:.3f}"
            if int(val_metrics.get("n_unrel", 0)) > 0
            and not np.isnan(val_metrics.get("mean_unrel_distance", float("nan")))
            else ""
        )
        zyg_auc_s = (
            f" zygAUC={zyg_auc:.3f}"
            if np.isfinite(zyg_auc)
            else ""
        )
        pareto_s = ""
        if cfg.use_pareto_selection:
            score_now = _pareto_score(cfg.pareto_mode, zyg_auc, emb_auc, h2_now)
            pareto_s = f" pareto={score_now:.3f}"
        logger.info(
            "[fold %d] epoch %03d/%03d | train=%.4f val=%.4f | MZ=%.3f DZ=%.3f%s gap=%.3f "
            "AUC=%.3f%s h2=%.3f%s lr=%.2e | %.1fs%s",
            fold, epoch + 1, cfg.max_epochs, train_loss, val_loss,
            val_metrics["mean_mz_distance"],
            val_metrics["mean_dz_distance"],
            u_extra,
            val_metrics["distance_gap"],
            val_metrics["auc"],
            zyg_auc_s,
            h2_now,
            pareto_s,
            sched.get_last_lr()[0],
            dt,
            " *" if improved else "",
        )
        # Early stopping intentionally disabled: always run full max_epochs.

    # Reload joint-best state and compute final metrics + bootstrapped h^2 CI.
    if best_state is not None:
        model.load_state_dict(best_state["model_state_dict"])

    _, val_metrics, z_a_val, z_b_val, zyg_val = _run_eval_epoch(
        model, val_loader, loss_fn, device
    )
    sims = pair_similarities_from_embeddings(z_a_val, z_b_val, zyg_val, metric="cosine")
    h2_final = falconer_h2(
        sims.get("MZ", torch.empty(0)),
        sims.get("DZ", torch.empty(0)),
        bootstrap=1000,
        rng_seed=cfg.seed + fold,
        method="cosine_encoder",
    )
    result.final_metrics = val_metrics
    result.heritability = h2_final.as_dict()

    if cfg.save_checkpoints and best_state is not None:
        ckpt_path = fold_dir / "best.pt"
        torch.save(best_state, ckpt_path)
        result.checkpoint_path = ckpt_path
        if cfg.use_pareto_selection:
            torch.save(best_state, fold_dir / "best_pareto.pt")

    (fold_dir / "fold_result.json").write_text(
        json.dumps(
            {
                "fold": result.fold,
                "best_epoch": result.best_epoch,
                "best_val_loss": result.best_val_loss,
                "best_pareto_score": result.best_pareto_score,
                "best_val_h2": result.best_val_h2,
                "best_val_zyg_auc": result.best_val_zyg_auc,
                "best_val_emb_auc": result.best_val_emb_auc,
                "best_h2_epoch": result.best_h2_epoch,
                "best_zyg_auc_epoch": result.best_zyg_auc_epoch,
                "best_emb_auc_epoch": result.best_emb_auc_epoch,
                "best_zygosity_auc": result.best_zygosity_auc,
                "best_embedding_auc": result.best_embedding_auc,
                "best_h2": result.best_h2,
                "checkpoint_path": (
                    str(result.checkpoint_path) if result.checkpoint_path else None
                ),
                "heritability_checkpoint_path": (
                    str(result.heritability_checkpoint_path)
                    if result.heritability_checkpoint_path
                    else None
                ),
                "classification_checkpoint_path": (
                    str(result.classification_checkpoint_path)
                    if result.classification_checkpoint_path
                    else None
                ),
                "embedding_checkpoint_path": (
                    str(result.embedding_checkpoint_path)
                    if result.embedding_checkpoint_path
                    else None
                ),
                "use_pareto_selection": bool(cfg.use_pareto_selection),
                "pareto_mode": cfg.pareto_mode,
                "final_metrics": result.final_metrics,
                "heritability": result.heritability,
                "train_loss_history": result.train_loss_history,
                "val_loss_history": result.val_loss_history,
            },
            indent=2,
            default=str,
        )
    )

    if writer is not None:
        writer.close()

    return result


# ---------------------------------------------------------------------------
# Cross-validation driver
# ---------------------------------------------------------------------------


def run_cross_validation(cfg: TrainConfig) -> dict:
    """Run family-stratified K-fold CV and return an aggregated report."""
    set_seed(cfg.seed)
    device = get_device(cfg.device_preference)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    (cfg.output_dir / "config.json").write_text(
        json.dumps(asdict(cfg), indent=2, default=str)
    )

    comorb_mode = cfg.resolved_comorb_mode()
    needs_registry = cfg.use_covariate_conditioning or comorb_mode != "off"

    struct_root = cfg.structural_data_root or cfg.data_root
    tract_root = cfg.tract_data_root
    needs_dual_tokens = bool(cfg.enable_cross_attention) or cfg.model_type == "mlp"
    if needs_dual_tokens and tract_root is None:
        raise ValueError(
            "Dual-modality tokens (cross-attention or --model-type mlp) require "
            "--tract-data-root (or TrainConfig.tract_data_root)"
        )
    if cfg.model_type == "mlp" and cfg.structural_data_root is None:
        raise ValueError(
            "--model-type mlp requires --structural-data-root for CT/SA tokens"
        )

    base_dataset = TwinBrainDataset(
        cfg.data_root,
        pairs_csv=cfg.pairs_csv,
        include_zygosities=set(cfg.include_zygosities),
        preload=cfg.preload,
        channel_slice=_channel_slice_for_modality(cfg.modality),
        registry_path=cfg.registry_path if needs_registry else None,
        clinical_codebook_path=cfg.clinical_codebook_path,
        covariate_fields=cfg.covariate_fields if cfg.use_covariate_conditioning else None,
        use_comorbidity_nodes=comorb_mode == "graph_integrated",
        comorb_mode=comorb_mode,  # type: ignore[arg-type]
        enable_cross_attention=needs_dual_tokens,
        structural_data_root=struct_root if needs_dual_tokens else None,
        tract_data_root=tract_root if needs_dual_tokens else None,
    )
    pairs_df = pd.DataFrame(base_dataset.pairs)
    if cfg.complete_cases_only:
        pairs_df, stats = filter_complete_case_pairs(
            pairs_df, base_dataset.subjects_dir
        )
        logger.info(
            "Complete-case filtration complete. Retained: %d pairs. Dropped: %d pairs.",
            stats["kept"],
            stats["dropped"],
        )
        if stats["kept"] < cfg.n_splits:
            raise ValueError(
                f"Complete-case filter left {stats['kept']} pairs; "
                f"need at least {cfg.n_splits} for n_splits={cfg.n_splits}"
            )
        base_dataset = TwinBrainDataset(
            cfg.data_root,
            pairs_csv=cfg.pairs_csv,
            include_zygosities=set(cfg.include_zygosities),
            preload=cfg.preload,
            pairs_df=pairs_df,
            channel_slice=_channel_slice_for_modality(cfg.modality),
            registry_path=cfg.registry_path if needs_registry else None,
            clinical_codebook_path=cfg.clinical_codebook_path,
            covariate_fields=cfg.covariate_fields if cfg.use_covariate_conditioning else None,
            use_comorbidity_nodes=comorb_mode == "graph_integrated",
            comorb_mode=comorb_mode,  # type: ignore[arg-type]
            enable_cross_attention=needs_dual_tokens,
            structural_data_root=struct_root if needs_dual_tokens else None,
            tract_data_root=tract_root if needs_dual_tokens else None,
        )
    else:
        logger.info(
            "Using full cohort population space without listwise deletion."
        )
    logger.info(
        "Loaded %d pairs (%s)",
        len(pairs_df),
        pairs_df["zygosity"].value_counts().to_dict(),
    )

    splits = list(
        family_stratified_kfold(
            pairs_df, n_splits=cfg.n_splits, shuffle=True, seed=cfg.seed
        )
    )
    splits_summary = summarise_splits(pairs_df, splits)
    splits_summary.to_csv(cfg.output_dir / "splits_summary.csv", index=False)
    logger.info("CV split summary:\n%s", splits_summary.to_string(index=False))

    fold_results: list[FoldResult] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        logger.info(
            "======== Fold %d/%d (n_train=%d n_val=%d) ========",
            fold_idx + 1, len(splits), len(tr_idx), len(va_idx),
        )
        # Fold-aware graph artifacts retain one train-fitted imputation per
        # split. Select it before creating subsets or sampling triplet negatives.
        base_dataset.set_active_fold(fold_idx)
        train_ds = Subset(base_dataset, tr_idx.tolist())
        val_ds = Subset(base_dataset, va_idx.tolist())
        cache_dirty = False
        if cfg.use_covariate_conditioning:
            normalizer = _fit_fold_covariate_normalizer(cfg, pairs_df, tr_idx.tolist())
            base_dataset.covariate_normalizer = normalizer
            cache_dirty = True
        if comorb_mode != "off":
            comorb_norm = _fit_fold_comorbidity_normalizer(
                cfg, pairs_df, tr_idx.tolist()
            )
            base_dataset.comorbidity_normalizer = comorb_norm
            cache_dirty = True
        if cache_dirty:
            base_dataset._cache.clear()
        result = train_single_fold(
            fold_idx,
            train_ds,
            val_ds,
            cfg,
            device,
            base_dataset=base_dataset,
            train_indices=tr_idx.tolist(),
        )
        fold_results.append(result)

    # Cross-fold aggregation
    h2_list = [
        fr.heritability["h2"] for fr in fold_results
        if fr.heritability is not None and not np.isnan(fr.heritability["h2"])
    ]
    gap_list = [
        fr.final_metrics.get("distance_gap", float("nan")) for fr in fold_results
    ]
    auc_list = [fr.final_metrics.get("auc", float("nan")) for fr in fold_results]
    acc_list = [
        fr.final_metrics.get("pair_accuracy", float("nan")) for fr in fold_results
    ]
    zyg_acc_list = [
        fr.final_metrics.get("zygosity_accuracy", float("nan")) for fr in fold_results
    ]
    zyg_auc_list = [
        fr.final_metrics.get("zygosity_auc", float("nan")) for fr in fold_results
    ]
    kin_acc_list = [
        fr.final_metrics.get("kinship_accuracy", float("nan")) for fr in fold_results
    ]
    kin_auc_list = [
        fr.final_metrics.get("kinship_auc", float("nan")) for fr in fold_results
    ]

    summary = {
        "n_folds": len(fold_results),
        "comorb_mode": comorb_mode,
        "use_pareto_selection": bool(cfg.use_pareto_selection),
        "pareto_mode": cfg.pareto_mode,
        "use_focal_loss": bool(cfg.use_focal_loss),
        "dropedge_prob": float(cfg.dropedge_prob),
        "mean_h2": float(np.mean(h2_list)) if h2_list else float("nan"),
        "std_h2": float(np.std(h2_list)) if h2_list else float("nan"),
        "mean_distance_gap": float(np.nanmean(gap_list)) if gap_list else float("nan"),
        "mean_auc": float(np.nanmean(auc_list)) if auc_list else float("nan"),
        "mean_pair_accuracy": float(np.nanmean(acc_list)) if acc_list else float("nan"),
        "mean_zygosity_accuracy": float(np.nanmean(zyg_acc_list)) if zyg_acc_list else float("nan"),
        "mean_zygosity_auc": float(np.nanmean(zyg_auc_list)) if zyg_auc_list else float("nan"),
        "mean_kinship_accuracy": float(np.nanmean(kin_acc_list)) if kin_acc_list else float("nan"),
        "mean_kinship_auc": float(np.nanmean(kin_auc_list)) if kin_auc_list else float("nan"),
        "per_fold": [
            {
                "fold": fr.fold,
                "best_epoch": fr.best_epoch,
                "best_val_loss": fr.best_val_loss,
                "best_pareto_score": fr.best_pareto_score,
                "best_val_h2": fr.best_val_h2,
                "best_val_zyg_auc": fr.best_val_zyg_auc,
                "best_val_emb_auc": fr.best_val_emb_auc,
                "best_h2_epoch": fr.best_h2_epoch,
                "best_zyg_auc_epoch": fr.best_zyg_auc_epoch,
                "best_emb_auc_epoch": fr.best_emb_auc_epoch,
                "best_zygosity_auc": fr.best_zygosity_auc,
                "best_embedding_auc": fr.best_embedding_auc,
                "best_h2": fr.best_h2,
                "checkpoint_path": (
                    str(fr.checkpoint_path) if fr.checkpoint_path else None
                ),
                "heritability_checkpoint_path": (
                    str(fr.heritability_checkpoint_path)
                    if fr.heritability_checkpoint_path
                    else None
                ),
                "classification_checkpoint_path": (
                    str(fr.classification_checkpoint_path)
                    if fr.classification_checkpoint_path
                    else None
                ),
                "embedding_checkpoint_path": (
                    str(fr.embedding_checkpoint_path)
                    if fr.embedding_checkpoint_path
                    else None
                ),
                "h2": fr.heritability["h2"] if fr.heritability else float("nan"),
                "distance_gap": fr.final_metrics.get("distance_gap", float("nan")),
                "auc": fr.final_metrics.get("auc", float("nan")),
                "pair_accuracy": fr.final_metrics.get("pair_accuracy", float("nan")),
                "zygosity_accuracy": fr.final_metrics.get("zygosity_accuracy", float("nan")),
                "zygosity_auc": fr.final_metrics.get("zygosity_auc", float("nan")),
                "kinship_accuracy": fr.final_metrics.get("kinship_accuracy", float("nan")),
                "kinship_auc": fr.final_metrics.get("kinship_auc", float("nan")),
            }
            for fr in fold_results
        ],
    }
    (cfg.output_dir / "cv_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    logger.info(
        "===== CV summary =====  h2 = %.3f +/- %.3f  |  AUC = %.3f  |  acc = %.3f  |  gap = %.3f",
        summary["mean_h2"], summary["std_h2"],
        summary["mean_auc"],
        summary["mean_pair_accuracy"],
        summary["mean_distance_gap"],
    )
    return summary
