"""Siamese GCN predictor: 256→128→64 encoder + twin metric learning.

Scaled GCN stack with BatchNorm, LeakyReLU, dropout; optional image-domain MHA
(from ``model.multi_modal_cross_channel_attention``) before graph convolutions.

Usage
-----
    from model.gnn_predictor import SiameseConfig, build_siamese_model

    cfg = SiameseConfig(
        in_channels=6,
        gcn_channel_dims=(256, 128, 64),
        use_image_domain_attention=True,
    )
    model = build_siamese_model(cfg)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GCNConv, TopKPooling, global_add_pool, global_mean_pool
from torch_geometric.utils import dropout_edge

from model.region_aware_conv import RegionAwareConv
from model.graph_modes import LearnableEdgeWeight, LineGraphEncoder

import importlib

from src.preprocessing.desikan_atlas import DK_NUM_CORTICAL_REGIONS

_genetics_mod = importlib.import_module("src.models.genetics_encoder")
GeneticsEncoder = _genetics_mod.GeneticsEncoder

# Deprecated name (use ``GeneticsEncoder``); kept for older imports.
GeneticEncoder = GeneticsEncoder

PoolingStrategy = Literal["mean", "add", "mean+add", "topk"]
ModelTypeName = Literal["auto", "graph", "multimodal", "genetics_only", "fused", "mlp"]
ComorbModeName = Literal["off", "late_fusion", "graph_integrated"]


def resolve_comorb_mode(cfg: "SiameseConfig") -> ComorbModeName:
    """Resolve comorbidity mode; ``use_comorbidity_nodes`` maps to graph_integrated."""
    mode = getattr(cfg, "comorb_mode", "off") or "off"
    if getattr(cfg, "use_comorbidity_nodes", False) and mode == "off":
        return "graph_integrated"
    if mode == "graph_integrated":
        return "graph_integrated"
    if mode == "late_fusion":
        return "late_fusion"
    return "off"


@dataclass
class SiameseConfig:
    """Hyperparameters for the Siamese encoder + projection head."""

    in_channels: int = 100  # 2 for DK CT+SA; 6 for full structural; 100 for fMRI
    hidden_channels: int = 64  # fallback when gcn_channel_dims is None
    num_layers: int = 3
    gcn_channel_dims: Optional[tuple[int, ...]] = None  # default: repeat hidden_channels
    gcn_leaky_relu_slope: float = 0.2
    dropout: float = 0.2
    use_edge_weight: bool = True
    pooling: PoolingStrategy = "topk"
    topk_ratio: float = 0.5
    num_communities: int = 4
    use_region_aware_conv: bool = True
    projection_dim: int = 32
    projection_hidden: int = 64
    normalize_embeddings: bool = True

    # --- Structural multimodal (DK 68-node + MONAI image MHA) ---
    modality_feature_dims: Optional[tuple[int, ...]] = None
    use_cross_modal_attention: bool = False
    use_image_domain_attention: bool = False
    cross_modal_d_model: int = 64
    cross_modal_num_heads: int = 4
    cross_modal_dropout: float = 0.1
    image_encoder_base_channels: int = 16
    modality_names: tuple[str, ...] = ("morphology", "diffusion")
    skip_graph_conv: bool = False

    # Multimodal PRS fusion — applied **after** graph pooling (late fusion).
    prs_dim: int = 0
    prs_hidden: int = 64
    prs_embed_dim: int = 64
    prs_dropout: float = 0.1
    prs_fusion: Literal["concat", "gated"] = "concat"
    genetics_mlp_num_hidden_blocks: int = 2
    model_type: ModelTypeName = "auto"

    # Loss engine
    use_triplet_loss: bool = False
    triplet_margin: float = 0.5
    falconer_loss_weight: float = 0.1
    h2_prior_weight: float = 0.0  # weight for h² mask regularisation

    # Demographic / covariate conditioning (default off — backward compatible)
    use_covariate_conditioning: bool = False
    conditioning_mode: Literal["concat", "ragconv_alpha"] = "concat"
    conditioning_dim: int = 0

    # Graph topology modes (mutually exclusive when enabled)
    use_line_graph: bool = False
    learnable_edges: bool = False
    line_graph_hidden: int = 32
    # Separate higher-order line-graph residual (covariance edge features).
    # Independent of ``use_line_graph`` / ``--line-graph-mode``.
    enable_higher_order_line_graph: bool = False

    # Comorbidity ingestion: "off" | "late_fusion" | "graph_integrated"
    # ``use_comorbidity_nodes=True`` is legacy alias for graph_integrated.
    comorb_mode: Literal["off", "late_fusion", "graph_integrated"] = "off"
    use_comorbidity_nodes: bool = False
    # Clinical nodes are already present in serialized Data objects.  This
    # enables heterogeneous projection without asking the dataset to append
    # registry nodes a second time.
    preintegrated_clinical_nodes: bool = False
    comorbidity_hidden: int = 64
    num_structural: int = DK_NUM_CORTICAL_REGIONS
    comorbidity_dim: int = 10

    # Dual-head multi-task classification (zygosity + kinship); default off.
    use_multitask_heads: bool = False
    weight_zygosity: float = 1.0
    weight_kinship: float = 1.0
    weight_graph_reg: float = 1.0

    # Stochastic edge dropout (DropEdge); 0.0 = disabled.
    dropedge_prob: float = 0.0


def _resolve_gcn_dims(cfg: SiameseConfig) -> tuple[int, ...]:
    if cfg.gcn_channel_dims is not None:
        dims = tuple(cfg.gcn_channel_dims)
        if len(dims) != cfg.num_layers:
            raise ValueError(
                f"gcn_channel_dims length {len(dims)} must equal num_layers={cfg.num_layers}"
            )
        return dims
    return tuple([cfg.hidden_channels] * cfg.num_layers)


def _modality_dim_tuple(cfg: SiameseConfig) -> tuple[int, ...]:
    if cfg.modality_feature_dims is None:
        return (cfg.in_channels,)
    m = cfg.modality_feature_dims
    if sum(m) != cfg.in_channels:
        raise ValueError(
            f"modality_feature_dims {m} must sum to in_channels={cfg.in_channels}"
        )
    return m


from model.multi_modal_cross_channel_attention import (
    ImageDomainCrossModalBlock,
    _monai_conv_block,
)


class ModalityCrossAttentionBlock(nn.Module):
    r"""Per-node fusion of modality-specific vectors with self-attention over modalities.

    For each supervoxel (graph node) we form a short sequence
    :math:`\{\mathbf{h}^{(m)}\}_{m=1}^{M}` of length :math:`M` (modalities) after
    linear projection to a shared :math:`d_{\text{model}}` space, apply one
    multi-head self-attention block (residual + layer norm) and a small FFN, then
    mean-pool over :math:`m` to obtain a single node descriptor before GCN layers.

    This is the natural PyTorch analogue of *cross-modality* mixing used in
    multi-parametric imaging: attention weights
    :math:`\mathbb{R}^{M \times M}` (averaged over heads) can be visualised *per
    supervoxel* to build a **modality / heritability-relevant atlas** in concert
    with node-wise gradients of the task loss.

    Args:
        dims: per-modality raw feature sizes (``sum(dims) == in_channels`` on ``Data``).
        d_model: hidden width (must be divisible by ``n_heads``).
    """

    def __init__(
        self,
        dims: tuple[int, ...],
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        if len(dims) < 2:
            raise ValueError("ModalityCrossAttentionBlock needs at least two modalities")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.dims = dims
        self.n_mod = len(dims)
        self.d_model = d_model
        self.proj = nn.ModuleList([nn.Linear(d, d_model) for d in dims])
        self.mha = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(
        self, x: Tensor, return_attn: bool = False
    ) -> Union[Tensor, tuple[Tensor, Tensor]]:
        """``x`` is ``[N, sum(dims)]``; returns ``[N, d_model]`` (or + attn weights)."""
        parts = torch.split(x, self.dims, dim=-1)
        seq = torch.stack([p(f) for p, f in zip(self.proj, parts)], dim=1)  # [N, M, d]
        out, w = self.mha(
            seq,
            seq,
            seq,
            need_weights=return_attn,
            average_attn_weights=True,
        )
        h = self.norm1(seq + self.dropout(out))
        h = self.norm2(h + self.dropout(self.ffn(h)))
        fused = h.mean(dim=1)  # [N, d_model]
        if return_attn:
            return fused, w
        return fused


class HeterogeneousNodeEncoder(nn.Module):
    """Project structural (2-D) and comorbidity scalar (1-D) nodes to a shared width."""

    def __init__(self, hidden_channels: int, num_structural: int = DK_NUM_CORTICAL_REGIONS):
        super().__init__()
        self.num_structural = num_structural
        self.struct_proj = nn.Linear(2, hidden_channels)
        self.scalar_proj = nn.Linear(1, hidden_channels)

    def forward(
        self,
        x: Tensor,
        node_kind: Optional[Tensor] = None,
        num_structural: Optional[int] = None,
    ) -> Tensor:
        n_struct = num_structural if num_structural is not None else self.num_structural
        hidden = self.struct_proj.out_features
        out = x.new_zeros(x.size(0), hidden)
        if node_kind is not None:
            struct_mask = node_kind == 0
            comorb_mask = node_kind == 1
        else:
            idx = torch.arange(x.size(0), device=x.device)
            struct_mask = idx < n_struct
            comorb_mask = idx >= n_struct
        if struct_mask.any():
            out[struct_mask] = self.struct_proj(x[struct_mask])
        if comorb_mask.any():
            comorb_x = x[comorb_mask]
            if comorb_x.size(1) > 1:
                comorb_x = comorb_x[:, :1]
            out[comorb_mask] = self.scalar_proj(comorb_x)
        return out


class BrainGNNEncoder(nn.Module):
    """Graph encoder: shared by both twins (weight sharing is the 'Siamese' part).

    Inputs
    ------
    x : Tensor [num_nodes_total, in_channels]
    edge_index : LongTensor [2, num_edges_total]
    edge_weight : Tensor [num_edges_total], optional
    batch : LongTensor [num_nodes_total], graph-membership indices

    **Cross-modal (optional).**  When ``cfg.use_cross_modal_attention`` and more
    than one block is listed in ``modality_feature_dims``, a
    :class:`ModalityCrossAttentionBlock` runs *before* the GCN stack.  Use
    `forward(..., return_modality_attn=True)` to obtain per-node :math:`M \times M`
    attention for interpretability (Heritability / modality importance maps on the
    supervoxel graph).

    Output
    ------
    graph_embedding : Tensor [batch_size, graph_embed_dim]
        Where ``graph_embed_dim = hidden_channels * (2 if pooling=='mean+add' else 1)``.
    """

    def __init__(self, cfg: SiameseConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.use_line_graph and cfg.learnable_edges:
            raise ValueError("use_line_graph and learnable_edges are mutually exclusive")
        if (
            cfg.use_covariate_conditioning
            and cfg.conditioning_mode == "ragconv_alpha"
            and not cfg.use_region_aware_conv
            and cfg.conditioning_dim > 0
        ):
            import logging
            logging.getLogger(__name__).warning(
                "conditioning_mode=ragconv_alpha requires Ra-GConv; using concat instead"
            )
            conditioning_mode = "concat"
        else:
            conditioning_mode = cfg.conditioning_mode
        self._conditioning_mode = conditioning_mode
        self._modality_dims: tuple[int, ...] = _modality_dim_tuple(cfg)
        self._gcn_out_dims = _resolve_gcn_dims(cfg)
        self.modality_mha: Optional[ModalityCrossAttentionBlock] = None
        self.image_mha: Optional[ImageDomainCrossModalBlock] = None

        gcn_in: int
        if cfg.use_image_domain_attention and len(self._modality_dims) > 1:
            self.image_mha = ImageDomainCrossModalBlock(
                modality_in_channels=(1, 1),
                d_model=cfg.cross_modal_d_model,
                n_heads=cfg.cross_modal_num_heads,
                dropout=cfg.cross_modal_dropout,
                base_channels=cfg.image_encoder_base_channels,
            )
            gcn_in = cfg.cross_modal_d_model
        elif cfg.use_cross_modal_attention and len(self._modality_dims) > 1:
            self.modality_mha = ModalityCrossAttentionBlock(
                self._modality_dims,
                cfg.cross_modal_d_model,
                cfg.cross_modal_num_heads,
                cfg.cross_modal_dropout,
            )
            gcn_in = cfg.cross_modal_d_model
        else:
            gcn_in = cfg.in_channels

        self.heterogeneous_encoder: Optional[HeterogeneousNodeEncoder] = None
        if (
            resolve_comorb_mode(cfg) == "graph_integrated"
            or cfg.preintegrated_clinical_nodes
        ):
            self.heterogeneous_encoder = HeterogeneousNodeEncoder(
                cfg.comorbidity_hidden,
                num_structural=cfg.num_structural,
            )
            gcn_in = cfg.comorbidity_hidden

        self._cov_dim = cfg.conditioning_dim if cfg.use_covariate_conditioning else 0
        self._concat_cov = (
            cfg.use_covariate_conditioning
            and self._conditioning_mode == "concat"
            and self._cov_dim > 0
        )
        self._ragconv_cov = (
            cfg.use_covariate_conditioning
            and self._conditioning_mode == "ragconv_alpha"
            and self._cov_dim > 0
        )
        if self._concat_cov:
            gcn_in = gcn_in + self._cov_dim

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self._gcn_in_channels = gcn_in
        self.skip_graph_conv: bool = bool(cfg.skip_graph_conv)
        slope = cfg.gcn_leaky_relu_slope

        if cfg.in_channels > 2:
            self.feature_standardizer: nn.Module = nn.BatchNorm1d(
                num_features=cfg.in_channels, affine=False
            )
        else:
            self.feature_standardizer = nn.Identity()

        if self.skip_graph_conv:
            stack: list[nn.Module] = []
            d_in = gcn_in
            for h in self._gcn_out_dims:
                stack += [
                    nn.Linear(d_in, h),
                    nn.BatchNorm1d(h),
                    nn.LeakyReLU(slope),
                    nn.Dropout(p=cfg.dropout),
                ]
                d_in = h
            self.node_mlp = nn.Sequential(*stack) if stack else nn.Identity()  # type: ignore[assignment]
        else:
            self.node_mlp = None  # type: ignore[assignment]
            dims = [gcn_in] + list(self._gcn_out_dims)
            for i in range(cfg.num_layers):
                out_ch = dims[i + 1]
                if cfg.use_region_aware_conv:
                    cov_ch = self._cov_dim if self._ragconv_cov else 0
                    self.convs.append(
                        RegionAwareConv(
                            dims[i],
                            out_ch,
                            num_communities=cfg.num_communities,
                            cov_channels=cov_ch,
                        )
                    )
                else:
                    self.convs.append(
                        GCNConv(dims[i], out_ch, add_self_loops=True, improved=False)
                    )
                self.norms.append(nn.BatchNorm1d(out_ch))

        final_dim = self._gcn_out_dims[-1]
        if cfg.pooling == "topk":
            pooled_dim = final_dim
            self.topk_pool = TopKPooling(final_dim, ratio=cfg.topk_ratio)
        else:
            self.topk_pool = None
            pooled_dim = final_dim * (2 if cfg.pooling == "mean+add" else 1)
        self.graph_embed_dim = pooled_dim
        self.last_pool_scores: Optional[Tensor] = None
        self.last_edge_weights: Optional[Tensor] = None
        self.learnable_edge_gate: Optional[LearnableEdgeWeight] = None
        if cfg.learnable_edges:
            self.learnable_edge_gate = LearnableEdgeWeight(
                gcn_in,
                use_static_edge_attr=cfg.use_edge_weight,
                support_virtual_edges=(
                    resolve_comorb_mode(cfg) == "graph_integrated"
                    or cfg.preintegrated_clinical_nodes
                ),
            )
        self.line_graph_encoder: Optional[LineGraphEncoder] = None
        if cfg.use_line_graph and not self.skip_graph_conv:
            self.line_graph_encoder = LineGraphEncoder(
                self._gcn_out_dims[-1],
                cfg.line_graph_hidden,
                self._gcn_out_dims[-1],
            )
        self.higher_order_line_graph_encoder = None
        if cfg.enable_higher_order_line_graph and not self.skip_graph_conv:
            from src.utils.graph_line_transform import HigherOrderLineGraphEncoder

            self.higher_order_line_graph_encoder = HigherOrderLineGraphEncoder(
                self._gcn_out_dims[-1],
                cfg.line_graph_hidden,
                self._gcn_out_dims[-1],
            )
        if self.skip_graph_conv and cfg.num_layers < 1:
            raise ValueError("skip_graph_conv=True requires num_layers >= 1")

    def _pool(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Tensor,
        edge_weight: Optional[Tensor] = None,
        *,
        return_pool_scores: bool = False,
    ) -> Union[Tensor, tuple[Tensor, Tensor]]:
        if self.cfg.pooling == "topk":
            if self.topk_pool is None:
                raise RuntimeError("topk_pool is not initialized")
            n_nodes = x.size(0)
            x, edge_index, edge_weight, batch, perm, score = self.topk_pool(
                x,
                edge_index,
                edge_attr=edge_weight,
                batch=batch,
            )
            score_norm = (score - score.mean()) / (score.std() + 1e-6)
            self.last_pool_scores = score_norm.detach()
            out = global_mean_pool(x, batch)
            if return_pool_scores:
                full_scores = score.new_zeros(n_nodes)
                full_scores[perm] = score_norm
                return out, full_scores
            return out
        if self.cfg.pooling == "mean":
            out = global_mean_pool(x, batch)
        elif self.cfg.pooling == "add":
            out = global_add_pool(x, batch)
        elif self.cfg.pooling == "mean+add":
            out = torch.cat([global_mean_pool(x, batch), global_add_pool(x, batch)], dim=-1)
        else:
            raise ValueError(f"Unknown pooling: {self.cfg.pooling!r}")
        if return_pool_scores:
            return out, x.new_zeros(x.size(0))
        return out

    @staticmethod
    def _collate_image_volumes(volumes: Tensor, n_mod: int, batch: Tensor) -> Tensor:
        """Restore ``[B, M, D, H, W]`` after PyG ``Batch`` cats ``[M, D, H, W]`` on dim 0."""
        if volumes.dim() == 5:
            return volumes
        if volumes.dim() != 4:
            raise ValueError(f"image_volumes must be 4D or 5D, got {volumes.shape}")
        n_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
        if volumes.size(0) == n_mod:
            return volumes.unsqueeze(0)
        if volumes.size(0) == n_graphs * n_mod:
            return volumes.view(n_graphs, n_mod, *volumes.shape[1:])
        raise ValueError(
            f"Cannot reshape image_volumes {volumes.shape} for {n_graphs} graphs "
            f"and {n_mod} modalities"
        )

    @staticmethod
    def _collate_dk_labels(labels: Optional[Tensor], batch: Tensor) -> Optional[Tensor]:
        """Restore ``[B, D, H, W]`` after PyG batch concatenation."""
        if labels is None:
            return None
        if labels.dim() == 4:
            return labels
        if labels.dim() != 3:
            return labels
        n_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
        if n_graphs == 1:
            return labels.unsqueeze(0)
        if labels.shape[0] % n_graphs == 0:
            chunk = labels.shape[0] // n_graphs
            return labels.view(n_graphs, chunk, labels.shape[1], labels.shape[2])
        return labels.unsqueeze(0)

    def _broadcast_covariates(
        self,
        covariates: Optional[Tensor],
        batch: Tensor,
        n_nodes: int,
    ) -> Optional[Tensor]:
        if covariates is None or self._cov_dim <= 0:
            return None
        if covariates.dim() == 1:
            covariates = covariates.unsqueeze(0)
        if covariates.size(0) == 1 and batch.max().item() > 0:
            covariates = covariates.expand(int(batch.max().item()) + 1, -1)
        return covariates[batch]

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Optional[Tensor] = None,
        batch: Optional[Tensor] = None,
        return_modality_attn: bool = False,
        return_node_features: bool = False,
        return_pool_scores: bool = False,
        image_volumes: Optional[Tensor] = None,
        dk_label_volume: Optional[Tensor] = None,
        dk_label_ids: Optional[Sequence[int]] = None,
        covariates: Optional[Tensor] = None,
        edge_type: Optional[Tensor] = None,
        node_kind: Optional[Tensor] = None,
        num_structural: Optional[int] = None,
    ) -> Union[
        Tensor,
        tuple[Tensor, Tensor],
        tuple[Tensor, Tensor, Tensor],
    ]:
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)

        if self.heterogeneous_encoder is not None:
            x = self.heterogeneous_encoder(
                x,
                node_kind=node_kind,
                num_structural=num_structural,
            )

        mod_attn: Optional[Tensor] = None
        if self.image_mha is not None and image_volumes is not None:
            vols = self._collate_image_volumes(
                image_volumes, self.image_mha.n_mod, batch
            )
            labs = self._collate_dk_labels(dk_label_volume, batch)
            if return_modality_attn:
                x, mod_attn = self.image_mha(  # type: ignore[assignment]
                    vols,
                    labs,
                    dk_label_ids,
                    return_attn=True,
                )
            else:
                x = self.image_mha(vols, labs, dk_label_ids, return_attn=False)
        elif self.modality_mha is not None:
            if return_modality_attn:
                x, mod_attn = self.modality_mha(x, return_attn=True)  # type: ignore[assignment]
            else:
                x = self.modality_mha(x, return_attn=False)  # type: ignore[assignment]
        elif self.heterogeneous_encoder is None and x.size(1) != self.cfg.in_channels:
            raise ValueError(
                f"Node features have {x.size(1)} channels; encoder expects {self.cfg.in_channels}"
            )

        if (
            self.cfg.in_channels > 2
            and self.modality_mha is None
            and self.image_mha is None
        ):
            x = self.feature_standardizer(x)

        cov_nodes = self._broadcast_covariates(covariates, batch, x.size(0))
        x_gcn = x
        if self._concat_cov and cov_nodes is not None:
            x_gcn = torch.cat([x, cov_nodes], dim=-1)

        ew: Optional[Tensor]
        if self.learnable_edge_gate is not None:
            ew = self.learnable_edge_gate(
                x_gcn,
                edge_index,
                edge_weight,
                edge_type=edge_type,
            )
            self.last_edge_weights = self.learnable_edge_gate.last_edge_weights
        elif self.cfg.use_edge_weight and edge_weight is not None:
            ew = edge_weight.abs()
            self.last_edge_weights = ew.detach() if ew is not None else None
        else:
            ew = None
            self.last_edge_weights = None
        # Stochastic DropEdge — train only; keep full topology at eval time.
        if self.training and float(getattr(self.cfg, "dropedge_prob", 0.0) or 0.0) > 0:
            edge_index, edge_mask = dropout_edge(
                edge_index,
                p=float(self.cfg.dropedge_prob),
                training=self.training,
            )
            if ew is not None:
                ew = ew[edge_mask]
        if self.skip_graph_conv:
            x_out = self.node_mlp(x_gcn)  # type: ignore[operator]
        else:
            slope = self.cfg.gcn_leaky_relu_slope
            x_out = x_gcn
            for conv, norm in zip(self.convs, self.norms):
                if isinstance(conv, RegionAwareConv):
                    x_out = conv(
                        x_out,
                        edge_index,
                        edge_weight=ew,
                        cov=cov_nodes if self._ragconv_cov else None,
                    )
                else:
                    x_out = conv(x_out, edge_index, edge_weight=ew)
                x_out = norm(x_out)
                x_out = F.leaky_relu(x_out, negative_slope=slope)
                x_out = F.dropout(x_out, p=self.cfg.dropout, training=self.training)
            if self.line_graph_encoder is not None:
                x_out = x_out + self.line_graph_encoder(x_out, edge_index, batch)
            if self.higher_order_line_graph_encoder is not None:
                x_out = x_out + self.higher_order_line_graph_encoder(
                    x_out, edge_index, batch
                )
        x = x_out
        pool_scores: Optional[Tensor] = None
        if self.cfg.pooling == "topk" and return_pool_scores:
            out, pool_scores = self._pool(
                x, edge_index, batch, ew, return_pool_scores=True
            )
        else:
            out = self._pool(x, edge_index, batch, ew)
        if return_node_features and return_modality_attn and return_pool_scores:
            return out, x, mod_attn, pool_scores  # type: ignore[misc]
        if return_node_features and return_pool_scores:
            return out, x, pool_scores  # type: ignore[misc]
        if return_modality_attn and return_pool_scores:
            return out, mod_attn, pool_scores  # type: ignore[return-value]
        if return_pool_scores:
            return out, pool_scores  # type: ignore[return-value]
        if return_node_features and return_modality_attn:
            return out, x, mod_attn  # type: ignore[misc]
        if return_node_features:
            return out, x
        if return_modality_attn:
            return out, mod_attn  # type: ignore[return-value]
        return out


class GatedFusion(nn.Module):
    """Learned sigmoid gate g in [0, 1]^d that mixes graph and PRS embeddings:

        h = g * z_graph + (1 - g) * z_prs

    Requires ``dim(z_graph) == dim(z_prs)``. More expressive than concat when
    the two modalities carry redundant information (which is our prior here).
    """

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.Sigmoid(),
        )

    def forward(self, z_graph: Tensor, z_prs: Tensor) -> Tensor:
        g = self.gate(torch.cat([z_graph, z_prs], dim=-1))
        return g * z_graph + (1.0 - g) * z_prs


class ProjectionHead(nn.Module):
    """2-layer MLP on top of the encoder. Used for training only (SimCLR-style)."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class DualTaskHeads(nn.Module):
    """Independent zygosity + kinship linear heads over the fused embedding.

    Head A — Monozygotic (1) vs Dizygotic (0)
    Head B — Real twin lineage (1) vs shuffled UNREL control (0)

    Softmax is applied for probabilities; CrossEntropy expects raw logits.
    """

    def __init__(self, fused_dim: int):
        super().__init__()
        self.zygosity_head = nn.Linear(fused_dim, 2)
        self.kinship_head = nn.Linear(fused_dim, 2)

    def forward(self, z: Tensor) -> tuple[Tensor, Tensor]:
        return self.zygosity_head(z), self.kinship_head(z)

    def predict_proba(self, z: Tensor) -> tuple[Tensor, Tensor]:
        z_logits, k_logits = self.forward(z)
        return F.softmax(z_logits, dim=-1), F.softmax(k_logits, dim=-1)


class MultiTaskClassificationLoss(nn.Module):
    r"""Joint multi-task CE/Focal + optional graph-regularisation term:

        L = γ₁ L_zygosity + γ₂ L_kinship + λ L_graph_reg

    Zygosity focal uses per-class α_t with label convention DZ=0, MZ=1:

        α_t = focal_alpha * [focal_alpha_dz, focal_alpha_mz][y]

    Kinship keeps the scalar ``focal_alpha`` only.
    """

    def __init__(
        self,
        weight_zygosity: float = 1.0,
        weight_kinship: float = 1.0,
        weight_graph_reg: float = 1.0,
        *,
        use_focal_loss: bool = False,
        focal_gamma: float = 2.0,
        focal_alpha: float = 1.0,
        focal_alpha_mz: float = 1.0,
        focal_alpha_dz: float = 1.0,
    ):
        super().__init__()
        self.weight_zygosity = float(weight_zygosity)
        self.weight_kinship = float(weight_kinship)
        self.weight_graph_reg = float(weight_graph_reg)
        self.use_focal_loss = bool(use_focal_loss)
        self.focal_gamma = float(focal_gamma)
        self.focal_alpha = float(focal_alpha)
        self.focal_alpha_mz = float(focal_alpha_mz)
        self.focal_alpha_dz = float(focal_alpha_dz)
        self.ce = nn.CrossEntropyLoss(reduction="mean")
        # Class index: 0=DZ, 1=MZ (see zygosity_class_label).
        self.register_buffer(
            "zygosity_class_alpha",
            torch.tensor(
                [self.focal_alpha_dz, self.focal_alpha_mz], dtype=torch.float32
            ),
        )

    def _classification_loss(
        self,
        logits: Tensor,
        targets: Tensor,
        *,
        per_class_alpha: Optional[Tensor] = None,
    ) -> Tensor:
        tgt_long = targets.long()
        if not self.use_focal_loss:
            if per_class_alpha is None:
                return self.ce(logits, tgt_long)
            return F.cross_entropy(
                logits,
                tgt_long,
                weight=per_class_alpha.to(device=logits.device, dtype=logits.dtype),
            )
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        tgt = tgt_long.view(-1, 1)
        log_pt = log_probs.gather(1, tgt).squeeze(1)
        pt = probs.gather(1, tgt).squeeze(1).clamp(min=1e-8, max=1.0)
        if per_class_alpha is None:
            alpha_t = self.focal_alpha
        else:
            alpha_t = self.focal_alpha * per_class_alpha.to(
                device=logits.device, dtype=logits.dtype
            )[tgt_long]
        loss = -alpha_t * ((1.0 - pt) ** self.focal_gamma) * log_pt
        return loss.mean()

    def forward(
        self,
        zyg_logits: Tensor,
        kin_logits: Tensor,
        zyg_labels: Tensor,
        kin_labels: Tensor,
        graph_reg: Optional[Tensor] = None,
    ) -> tuple[Tensor, dict[str, float]]:
        # Ignore labels < 0 (e.g. UNREL has no zygosity class).
        zyg_mask = zyg_labels >= 0
        if zyg_mask.any():
            loss_zyg = self._classification_loss(
                zyg_logits[zyg_mask],
                zyg_labels[zyg_mask],
                per_class_alpha=self.zygosity_class_alpha,
            )
        else:
            loss_zyg = zyg_logits.new_zeros(())

        kin_mask = kin_labels >= 0
        if kin_mask.any():
            # Kinship: scalar focal_alpha only (no MZ/DZ asymmetry).
            loss_kin = self._classification_loss(
                kin_logits[kin_mask], kin_labels[kin_mask]
            )
        else:
            loss_kin = kin_logits.new_zeros(())

        if graph_reg is None:
            graph_reg = zyg_logits.new_zeros(())
        total = (
            self.weight_zygosity * loss_zyg
            + self.weight_kinship * loss_kin
            + self.weight_graph_reg * graph_reg
        )
        stats = {
            "loss_zygosity": float(loss_zyg.detach().cpu()),
            "loss_kinship": float(loss_kin.detach().cpu()),
            "loss_graph_reg": float(graph_reg.detach().cpu()),
            "loss_multitask": float(total.detach().cpu()),
        }
        return total, stats


class SiameseBrainNet(nn.Module):
    """Twin Siamese wrapper: encodes Twin A and Twin B with shared weights.

    **Ablation modes** (via :func:`build_siamese_model` / ``SiameseConfig.model_type``):

    - ``graph`` — GNN on ``x`` only (``prs`` ignored).
    - ``genetics_only`` — :class:`GeneticsEncoder` on ``data.prs`` only.
    - ``multimodal`` or ``fused`` — GNN + PRS branch, then concat or gated fusion.

    Inference-time usage:
        z_a = model.encode(data_a)  # [B, graph_embed_dim]  <- use this for analysis
    Training-time usage:
        z_a_proj, z_b_proj = model(data_a, data_b)
        loss = contrastive_loss(z_a_proj, z_b_proj, label)
    """

    def __init__(self, cfg: SiameseConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = BrainGNNEncoder(cfg)
        self._comorb_mode = resolve_comorb_mode(cfg)
        graph_dim = self.encoder.graph_embed_dim
        if self._comorb_mode == "late_fusion":
            self.fused_dim = graph_dim + int(cfg.comorbidity_dim)
        else:
            self.fused_dim = graph_dim
        self.projector = ProjectionHead(
            self.fused_dim,
            cfg.projection_hidden,
            cfg.projection_dim,
        )
        self.dual_heads: Optional[DualTaskHeads] = None
        if cfg.use_multitask_heads:
            self.dual_heads = DualTaskHeads(self.fused_dim)
        # Optional experimental extensions (attached only when corresponding
        # TrainConfig flags are True; see train_single_fold wiring).
        self.gmae = None
        self.cross_attention_bridge = None
        # Fuses |z_a-z_b| with |cross_a-cross_b| into DualTaskHeads input dim.
        self.pair_fusion: Optional[nn.Module] = None

    def attach_cross_attention_pair_fusion(self) -> None:
        """Build MLP that mixes graph discordance with cross-modal discordance."""
        d = self.fused_dim
        self.pair_fusion = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.ReLU(inplace=True),
            nn.Linear(d, d),
        )

    @staticmethod
    def _extract(data) -> tuple[
        Tensor,
        Tensor,
        Optional[Tensor],
        Tensor,
        Optional[Tensor],
        Optional[Tensor],
        Optional[Tensor],
        Optional[Tensor],
        Optional[Tensor],
        Optional[int],
    ]:
        edge_weight = getattr(data, "edge_attr", None)
        if edge_weight is not None and edge_weight.dim() > 1:
            edge_weight = edge_weight.view(-1)
        image_volumes = getattr(data, "image_volumes", None)
        dk_label = getattr(data, "dk_label_volume", None)
        covariates = getattr(data, "covariates", None)
        if covariates is not None and covariates.dim() == 1:
            covariates = covariates.unsqueeze(0)
        edge_type = getattr(data, "edge_type", None)
        node_kind = getattr(data, "node_kind", None)
        num_structural = getattr(data, "num_structural", None)
        if num_structural is not None:
            from src.preprocessing.comorbidity_graph import scalar_graph_int_attr

            num_structural = scalar_graph_int_attr(num_structural)
        return (
            data.x,
            data.edge_index,
            edge_weight,
            getattr(data, "batch", None),
            image_volumes,
            dk_label,
            covariates,
            edge_type,
            node_kind,
            num_structural,
        )

    @staticmethod
    def _extract_x_comorb(data) -> Optional[Tensor]:
        """Return ``[B, 10]`` comorbidity vector if present on the Data/Batch."""
        x_comorb = getattr(data, "x_comorb", None)
        if x_comorb is None:
            return None
        if x_comorb.dim() == 1:
            x_comorb = x_comorb.view(1, -1)
        return x_comorb

    def _encode_graph(self, data, covariates: Optional[Tensor] = None) -> Tensor:
        (
            x,
            edge_index,
            edge_weight,
            batch,
            image_volumes,
            dk_label,
            data_cov,
            edge_type,
            node_kind,
            num_structural,
        ) = self._extract(data)
        cov = covariates if covariates is not None else data_cov
        from src.preprocessing.desikan_atlas import DK_LABEL_IDS

        z = self.encoder(
            x,
            edge_index,
            edge_weight,
            batch,
            image_volumes=image_volumes,
            dk_label_volume=dk_label,
            dk_label_ids=list(DK_LABEL_IDS),
            covariates=cov,
            edge_type=edge_type,
            node_kind=node_kind,
            num_structural=num_structural,
        )
        return z

    def _late_fuse(self, z_brain: Tensor, data) -> Tensor:
        """Concat graph embedding with 10-D clinical vector → 64+10=74."""
        if self._comorb_mode != "late_fusion":
            return z_brain
        x_comorb = self._extract_x_comorb(data)
        if x_comorb is None:
            # Defensive zero-pad so shape stays consistent if a subject lacks registry.
            pad = z_brain.new_zeros(z_brain.size(0), self.cfg.comorbidity_dim)
            return torch.cat([z_brain, pad], dim=-1)
        if x_comorb.size(0) != z_brain.size(0):
            if x_comorb.size(0) == 1:
                x_comorb = x_comorb.expand(z_brain.size(0), -1)
            else:
                raise ValueError(
                    f"x_comorb batch {x_comorb.size(0)} != z_brain batch {z_brain.size(0)}"
                )
        return torch.cat([z_brain, x_comorb.to(dtype=z_brain.dtype, device=z_brain.device)], dim=-1)

    def encode(self, data, covariates: Optional[Tensor] = None) -> Tensor:
        """Compute the encoder embedding (no projection). For downstream analysis."""
        z = self._encode_graph(data, covariates=covariates)
        z = self._late_fuse(z, data)
        if self.cfg.normalize_embeddings:
            z = F.normalize(z, dim=-1, eps=1e-8)
        return z

    def classify_pair(
        self,
        z_a: Tensor,
        z_b: Tensor,
        *,
        cross_a: Optional[Tensor] = None,
        cross_b: Optional[Tensor] = None,
    ) -> tuple[Optional[Tensor], Optional[Tensor]]:
        """Dual-head logits from pair discordance ``|z_a - z_b|`` (fused_dim).

        When ``cross_a`` / ``cross_b`` (cross-attention fused vectors) and
        ``pair_fusion`` are present, mixes graph and cross-modal discordance
        before the heads. With both absent, behaviour matches the baseline.
        """
        if self.dual_heads is None:
            return None, None
        z_pair = (z_a - z_b).abs()
        if (
            cross_a is not None
            and cross_b is not None
            and self.pair_fusion is not None
        ):
            c_pair = (cross_a - cross_b).abs()
            z_pair = self.pair_fusion(torch.cat([z_pair, c_pair], dim=-1))
        return self.dual_heads(z_pair)

    def encode_modality_attention(self, data) -> Optional[Tensor]:
        """Cross-modal attention weights (image-domain or node-tabular), or ``None``."""
        enc = self.encoder
        if not isinstance(enc, BrainGNNEncoder):
            return None
        if enc.modality_mha is None and enc.image_mha is None:
            return None
        x, edge_index, edge_weight, batch, image_volumes, dk_label, _cov, edge_type, node_kind, num_structural = (
            self._extract(data)
        )
        from src.preprocessing.desikan_atlas import DK_LABEL_IDS

        out = enc(
            x,
            edge_index,
            edge_weight,
            batch,
            return_modality_attn=True,
            image_volumes=image_volumes,
            dk_label_volume=dk_label,
            dk_label_ids=list(DK_LABEL_IDS),
            covariates=_cov,
            edge_type=edge_type,
            node_kind=node_kind,
            num_structural=num_structural,
        )
        if isinstance(out, tuple) and len(out) == 2:
            attn = out[1]
            if attn is not None and attn.dim() == 2:
                # Broadcast global M×M to per-node for atlas compatibility.
                n = x.size(0)
                return attn.unsqueeze(0).expand(n, -1, -1)
            return attn
        return None

    def project(self, z: Tensor) -> Tensor:
        out = self.projector(z)
        if self.cfg.normalize_embeddings:
            out = F.normalize(out, dim=-1, eps=1e-8)
        return out

    def forward(self, data_a, data_b) -> tuple[Tensor, Tensor]:
        """Training forward: returns projected embeddings for both twins."""
        z_a = self.encode(data_a)
        z_b = self.encode(data_b)
        return self.project(z_a), self.project(z_b)


class GeneticsOnlySiameseNet(nn.Module):
    """PRS-only Siamese path for ablation: no GNN, only :class:`GeneticsEncoder` + head.

    Expects each ``Data`` to have ``prs`` of shape ``[B, prs_dim]`` (batched) or
    ``[1, prs_dim]`` (single graph). The graph structure in ``x`` / ``edge_index``
    is ignored—use the same preprocessed files as the multimodal run so the
    ablation is fair except for the encoder.
    """

    def __init__(self, cfg: SiameseConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.prs_dim <= 0:
            raise ValueError("GeneticsOnlySiameseNet requires cfg.prs_dim > 0")
        self.prs_encoder = GeneticsEncoder.from_dims(
            in_dim=cfg.prs_dim,
            hidden_dim=cfg.prs_hidden,
            out_dim=cfg.prs_embed_dim,
            num_hidden_blocks=cfg.genetics_mlp_num_hidden_blocks,
            dropout=cfg.prs_dropout,
        )
        self.projector = ProjectionHead(
            cfg.prs_embed_dim, cfg.projection_hidden, cfg.projection_dim
        )

    def encode(self, data) -> Tensor:
        prs = getattr(data, "prs", None)
        if prs is None:
            raise ValueError(
                "GeneticsOnlySiameseNet requires data.prs. Generate cohorts with --prs-dim > 0."
            )
        z = self.prs_encoder(prs)
        if self.cfg.normalize_embeddings:
            z = F.normalize(z, dim=-1, eps=1e-8)
        return z

    def project(self, z: Tensor) -> Tensor:
        out = self.projector(z)
        if self.cfg.normalize_embeddings:
            out = F.normalize(out, dim=-1, eps=1e-8)
        return out

    def forward(self, data_a, data_b) -> tuple[Tensor, Tensor]:
        return self.project(self.encode(data_a)), self.project(self.encode(data_b))


def _resolve_siamese_model_type(cfg: SiameseConfig) -> str:
    if cfg.model_type == "auto":
        return "graph" if cfg.prs_dim <= 0 else "multimodal"
    if cfg.model_type == "fused":
        return "multimodal"
    return cfg.model_type


class MultimodalSiameseBrainNet(SiameseBrainNet):
    """Fuses the graph embedding with a polygenic risk score (PRS) embedding.

    Forward-path topology:

        data.x, data.edge_index --[GNN encoder]--> z_graph  (R^G)
              data.prs          --[GeneticsEncoder]--> z_prs (R^P)
                   |__________ fuse (concat or gated) __________|
                                         v
                                      z_fused  (R^F)
                                         |
                                         v
                                   ProjectionHead  (R^D)

    The encoder-level embedding returned by :meth:`encode` is the fused
    representation (pre-projection), so the HeritabilityAuxLoss operates on
    the multimodal manifold - exactly what we want for grant validation.
    """

    def __init__(self, cfg: SiameseConfig):
        if cfg.prs_dim <= 0:
            raise ValueError(
                "MultimodalSiameseBrainNet requires cfg.prs_dim > 0; "
                "use SiameseBrainNet for graph-only."
            )
        super().__init__(cfg)
        # Rebuild projector so it operates on the fused dimension.
        graph_dim = self.encoder.graph_embed_dim
        prs_dim = cfg.prs_embed_dim

        self.prs_encoder = GeneticsEncoder.from_dims(
            in_dim=cfg.prs_dim,
            hidden_dim=cfg.prs_hidden,
            out_dim=prs_dim,
            num_hidden_blocks=cfg.genetics_mlp_num_hidden_blocks,
            dropout=cfg.prs_dropout,
        )

        if cfg.prs_fusion == "concat":
            fused_dim = graph_dim + prs_dim
            self.fusion: Optional[nn.Module] = None
        elif cfg.prs_fusion == "gated":
            if graph_dim != prs_dim:
                raise ValueError(
                    f"Gated fusion requires matching dims (got graph={graph_dim}, "
                    f"prs={prs_dim}); set hidden_channels and prs_embed_dim equal "
                    f"or use concat fusion."
                )
            fused_dim = graph_dim
            self.fusion = GatedFusion(fused_dim)
        else:
            raise ValueError(f"Unknown prs_fusion: {cfg.prs_fusion}")

        if resolve_comorb_mode(cfg) == "late_fusion":
            fused_dim = fused_dim + int(cfg.comorbidity_dim)

        self.fused_dim = fused_dim
        self.projector = ProjectionHead(
            fused_dim, cfg.projection_hidden, cfg.projection_dim
        )
        if cfg.use_multitask_heads:
            self.dual_heads = DualTaskHeads(fused_dim)

    def encode(self, data) -> Tensor:  # type: ignore[override]
        (
            x,
            edge_index,
            edge_weight,
            batch,
            image_volumes,
            dk_label,
            cov,
            edge_type,
            node_kind,
            num_structural,
        ) = self._extract(data)
        from src.preprocessing.desikan_atlas import DK_LABEL_IDS

        z_graph = self.encoder(
            x,
            edge_index,
            edge_weight,
            batch,
            image_volumes=image_volumes,
            dk_label_volume=dk_label,
            dk_label_ids=list(DK_LABEL_IDS),
            covariates=cov,
            edge_type=edge_type,
            node_kind=node_kind,
            num_structural=num_structural,
        )
        prs = getattr(data, "prs", None)
        if prs is None:
            raise ValueError(
                "MultimodalSiameseBrainNet.encode: data.prs is missing. "
                "Ensure the synthetic generator was run with --prs-dim > 0."
            )
        # PyG's Batch stacks prs tensors of shape [1, d] into [B, d].
        # When called with a single Data (no batch), prs is [1, d] already.
        z_prs = self.prs_encoder(prs)
        if self.fusion is None:  # concat
            z = torch.cat([z_graph, z_prs], dim=-1)
        else:
            z = self.fusion(z_graph, z_prs)
        z = self._late_fuse(z, data) if self._comorb_mode == "late_fusion" else z
        if self.cfg.normalize_embeddings:
            z = F.normalize(z, dim=-1, eps=1e-8)
        return z


def build_siamese_model(cfg: SiameseConfig) -> nn.Module:
    """Factory: graph, multimodal (GNN+PRS), genetics-only, or multimodal MLP."""
    kind = _resolve_siamese_model_type(cfg)
    if kind == "mlp":
        from model.mlp_predictor import SiameseMultimodalMLP

        return SiameseMultimodalMLP(cfg)
    if kind == "genetics_only":
        return GeneticsOnlySiameseNet(cfg)
    if kind == "multimodal":
        if cfg.prs_dim <= 0:
            raise ValueError("model_type=multimodal requires prs_dim > 0")
        return MultimodalSiameseBrainNet(cfg)
    # kind == "graph" — graph encoder only; PRS in files is ignored
    return SiameseBrainNet(cfg)


class ContrastiveLoss(nn.Module):
    """Hadsell-et-al 2006 contrastive loss for Siamese twin embeddings.

        L(z_a, z_b, y) =  (1 - y) * 0.5 * D^2
                        +   y     * 0.5 * max(0, margin - D)^2

    Convention matching our manifest labels:
        y = 0  -> positive pair (MZ)           -> minimise distance.
        y = 1  -> negative pair (DZ / UNREL)   -> push apart beyond margin.

    Distance metric is configurable:
        'euclidean' : sqrt(sum((z_a - z_b)^2 + eps))
        'cosine'    : 1 - <z_a, z_b>  (inputs assumed L2-normalised)

    The cosine flavour is numerically well-behaved on MPS and scale-invariant.
    """

    def __init__(
        self,
        margin: float = 1.0,
        metric: Literal["euclidean", "cosine"] = "cosine",
        eps: float = 1e-8,
    ):
        super().__init__()
        self.margin = margin
        self.metric = metric
        self.eps = eps

    def distance(self, z_a: Tensor, z_b: Tensor) -> Tensor:
        if self.metric == "euclidean":
            # sqrt of sum-of-squares with epsilon for grad stability at 0.
            return torch.sqrt(torch.clamp(((z_a - z_b) ** 2).sum(dim=-1), min=self.eps))
        if self.metric == "cosine":
            return 1.0 - (z_a * z_b).sum(dim=-1)
        raise ValueError(f"Unknown metric: {self.metric!r}")

    def forward(self, z_a: Tensor, z_b: Tensor, label: Tensor) -> Tensor:
        d = self.distance(z_a, z_b)
        label = label.float().view(-1)
        positive = (1.0 - label) * 0.5 * d.pow(2)
        negative = label * 0.5 * torch.clamp(self.margin - d, min=0.0).pow(2)
        return (positive + negative).mean()


class HeritabilityAuxLoss(nn.Module):
    r"""Mean-squared error between the batch-level \hat{h}^2 and a known
    ground-truth target. Only defined on synthetic cohorts where h^2 is known.
    The differentiable h^2 estimate is
        \hat{h}^2 = 2 * (mean(cos(z_MZ_a, z_MZ_b)) - mean(cos(z_DZ_a, z_DZ_b)))
    If a mini-batch lacks either MZ or DZ pairs we emit 0 (and a flag) so the
    caller can either skip or weight the aux term accordingly.
    """

    def __init__(self, target_h2: float, clamp: bool = True):
        super().__init__()
        # Use a buffer so it auto-moves with .to(device) and lives in state_dict.
        self.register_buffer("target_h2", torch.tensor(float(target_h2)))
        self.clamp = clamp

    def forward(
        self,
        z_a: Tensor,
        z_b: Tensor,
        zygosities: list[str],
    ) -> tuple[Tensor, bool]:
        """Returns (loss, is_valid). ``is_valid`` is False when the batch
        cannot produce a well-defined heritability estimate."""
        is_mz = torch.tensor(
            [z == "MZ" for z in zygosities], device=z_a.device, dtype=torch.bool
        )
        is_dz = torch.tensor(
            [z == "DZ" for z in zygosities], device=z_a.device, dtype=torch.bool
        )
        if is_mz.sum() == 0 or is_dz.sum() == 0:
            return z_a.new_zeros(()), False

        za = F.normalize(z_a, dim=-1, eps=1e-8)
        zb = F.normalize(z_b, dim=-1, eps=1e-8)
        sims = (za * zb).sum(dim=-1)
        r_mz = sims[is_mz].mean()
        r_dz = sims[is_dz].mean()
        h2 = 2.0 * (r_mz - r_dz)
        if self.clamp:
            h2 = h2.clamp(0.0, 1.0)
        return (h2 - self.target_h2).pow(2), True


class FalconerTripletLoss(nn.Module):
    r"""Triplet margin loss + Falconer heritability constraint + optional h² prior mask.

    **Triplet term** (anchor :math:`\mathbf{z}_a`, positive twin :math:`\mathbf{z}_b`,
    negative outsider :math:`\mathbf{z}_n`):

        L_\text{triplet} = \max\big(0,\; d(\mathbf{z}_a, \mathbf{z}_b) - d(\mathbf{z}_a, \mathbf{z}_n) + m\big)

    **Falconer auxiliary** on the batch embedding similarities:

        \hat{h}^2 = 2\,( \bar{r}_\text{MZ} - \bar{r}_\text{DZ} )

    The interaction forces the metric space to satisfy *both* relative ordering
    (MZ closer than unrelated) *and* quantitative twin concordance levels
    predicted by classical quantitative genetics.

    **Prior mask** (optional): literature-derived voxel/region h² weights
    (e.g. Blokland meta-analysis) regularise cross-modal attention streams so
    high-heritability regions receive stronger gradient signal during training.
    """

    def __init__(
        self,
        triplet_margin: float = 0.5,
        falconer_weight: float = 0.1,
        metric: Literal["euclidean", "cosine"] = "cosine",
        h2_prior_weight: float = 0.0,
        h2_prior_mask: Optional[Tensor] = None,
        clamp_h2: bool = True,
        eps: float = 1e-8,
        triplet_margin_dz: float = 0.3,
        triplet_margin_unrel: float = 0.7,
    ):
        super().__init__()
        self.triplet_margin = triplet_margin
        self.triplet_margin_dz = float(triplet_margin_dz)
        self.triplet_margin_unrel = float(triplet_margin_unrel)
        self.falconer_weight = falconer_weight
        self.metric = metric
        self.h2_prior_weight = h2_prior_weight
        self.clamp_h2 = clamp_h2
        self.eps = eps
        if h2_prior_mask is not None:
            self.register_buffer("h2_prior_mask", h2_prior_mask.float())
        else:
            self.h2_prior_mask = None  # type: ignore[assignment]

    def _distance(self, z_a: Tensor, z_b: Tensor) -> Tensor:
        if self.metric == "euclidean":
            return torch.sqrt(
                torch.clamp(((z_a - z_b) ** 2).sum(dim=-1), min=self.eps)
            )
        return 1.0 - (F.normalize(z_a, dim=-1) * F.normalize(z_b, dim=-1)).sum(dim=-1)

    def _falconer_term(
        self, z_a: Tensor, z_b: Tensor, zygosities: list[str]
    ) -> tuple[Tensor, bool]:
        is_mz = torch.tensor(
            [z == "MZ" for z in zygosities], device=z_a.device, dtype=torch.bool
        )
        is_dz = torch.tensor(
            [z == "DZ" for z in zygosities], device=z_a.device, dtype=torch.bool
        )
        if is_mz.sum() == 0 or is_dz.sum() == 0:
            return z_a.new_zeros(()), False
        sims = (
            F.normalize(z_a, dim=-1, eps=self.eps) * F.normalize(z_b, dim=-1, eps=self.eps)
        ).sum(dim=-1)
        h2 = 2.0 * (sims[is_mz].mean() - sims[is_dz].mean())
        if self.clamp_h2:
            h2 = h2.clamp(0.0, 1.0)
        # Penalise embeddings that violate MZ > DZ ordering at the population level.
        return F.relu(-h2), True

    def _prior_term(self, attention_weights: Optional[Tensor], device: torch.device) -> Tensor:
        if (
            self.h2_prior_mask is None
            or self.h2_prior_weight <= 0
            or attention_weights is None
        ):
            return torch.tensor(0.0, device=device)
        aw = attention_weights
        if aw.dim() == 3:
            aw = aw.mean(dim=0)
        prior = self.h2_prior_mask.to(aw.device)
        if prior.shape != aw.shape and prior.numel() == aw.numel():
            prior = prior.view_as(aw)
        if prior.shape != aw.shape:
            return torch.tensor(0.0, device=device)
        return self.h2_prior_weight * F.mse_loss(aw, prior)

    def forward(
        self,
        z_a: Tensor,
        z_b: Tensor,
        z_neg: Tensor,
        zygosities: list[str],
        *,
        attention_weights: Optional[Tensor] = None,
    ) -> tuple[Tensor, dict[str, float]]:
        d_pos = self._distance(z_a, z_b)
        d_neg = self._distance(z_a, z_neg)
        # Adaptive margin by positive-pair zygosity (negatives are UNREL outsiders).
        margins = torch.tensor(
            [
                self.triplet_margin_dz
                if z == "DZ"
                else self.triplet_margin_unrel
                if z == "MZ"
                else self.triplet_margin
                for z in zygosities
            ],
            device=z_a.device,
            dtype=d_pos.dtype,
        )
        triplet = F.relu(d_pos - d_neg + margins).mean()

        falconer, fal_valid = self._falconer_term(z_a, z_b, zygosities)
        prior = self._prior_term(attention_weights, z_a.device)
        total = triplet + self.falconer_weight * falconer + prior

        stats = {
            "loss_triplet": float(triplet.detach().cpu()),
            "loss_falconer": float(falconer.detach().cpu()) if fal_valid else 0.0,
            "loss_prior": float(prior.detach().cpu()) if isinstance(prior, Tensor) else 0.0,
        }
        return total, stats


@dataclass
class TwinBatch:
    """Type-safe container for twin (and optional triplet) minibatches."""

    data_a: object  # torch_geometric.data.Batch
    data_b: object  # torch_geometric.data.Batch
    label: Tensor
    family_ids: list[str] = field(default_factory=list)
    zygosities: list[str] = field(default_factory=list)
    data_neg: Optional[object] = None  # unrelated negative outsider graphs
    covariates_a: Optional[Tensor] = None
    covariates_b: Optional[Tensor] = None
    covariates_neg: Optional[Tensor] = None
    # Dual-head multi-task targets (optional; -1 = ignore)
    zygosity_label: Optional[Tensor] = None  # MZ=1, DZ=0
    kinship_label: Optional[Tensor] = None  # real twin=1, UNREL=0
    # Cross-attention dual-modality tokens (optional; None when flag off)
    struct_tokens: Optional[Tensor] = None  # Twin A [B, 68, Fs]
    tract_tokens: Optional[Tensor] = None  # Twin A [B, 48, Ft]
    struct_tokens_b: Optional[Tensor] = None  # Twin B [B, 68, Fs]
    tract_tokens_b: Optional[Tensor] = None  # Twin B [B, 48, Ft]
    # Triplet negative outsider tokens (optional; MLP / dual-modality)
    struct_tokens_neg: Optional[Tensor] = None
    tract_tokens_neg: Optional[Tensor] = None

    def to(self, device: torch.device) -> "TwinBatch":
        neg = self.data_neg.to(device) if self.data_neg is not None else None
        return TwinBatch(
            data_a=self.data_a.to(device),
            data_b=self.data_b.to(device),
            label=self.label.to(device),
            family_ids=self.family_ids,
            zygosities=self.zygosities,
            data_neg=neg,
            covariates_a=(
                self.covariates_a.to(device) if self.covariates_a is not None else None
            ),
            covariates_b=(
                self.covariates_b.to(device) if self.covariates_b is not None else None
            ),
            covariates_neg=(
                self.covariates_neg.to(device) if self.covariates_neg is not None else None
            ),
            zygosity_label=(
                self.zygosity_label.to(device) if self.zygosity_label is not None else None
            ),
            kinship_label=(
                self.kinship_label.to(device) if self.kinship_label is not None else None
            ),
            struct_tokens=(
                self.struct_tokens.to(device) if self.struct_tokens is not None else None
            ),
            tract_tokens=(
                self.tract_tokens.to(device) if self.tract_tokens is not None else None
            ),
            struct_tokens_b=(
                self.struct_tokens_b.to(device)
                if self.struct_tokens_b is not None
                else None
            ),
            tract_tokens_b=(
                self.tract_tokens_b.to(device)
                if self.tract_tokens_b is not None
                else None
            ),
            struct_tokens_neg=(
                self.struct_tokens_neg.to(device)
                if self.struct_tokens_neg is not None
                else None
            ),
            tract_tokens_neg=(
                self.tract_tokens_neg.to(device)
                if self.tract_tokens_neg is not None
                else None
            ),
        )



BrainGNN = BrainGNNEncoder

__all__ = [
    "BrainGNN",
    "BrainGNNEncoder",
    "ContrastiveLoss",
    "DualTaskHeads",
    "FalconerTripletLoss",
    "GatedFusion",
    "GeneticEncoder",
    "GeneticsEncoder",
    "GeneticsOnlySiameseNet",
    "HeritabilityAuxLoss",
    "HeterogeneousNodeEncoder",
    "ImageDomainCrossModalBlock",
    "ModalityCrossAttentionBlock",
    "MultiTaskClassificationLoss",
    "MultimodalSiameseBrainNet",
    "ProjectionHead",
    "SiameseBrainNet",
    "SiameseConfig",
    "TwinBatch",
    "build_siamese_model",
    "resolve_comorb_mode",
]
