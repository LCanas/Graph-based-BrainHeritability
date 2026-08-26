"""Multimodal MLP baseline: flattened CT/SA + FA/MD → 64-D Siamese embeddings.

Assembles structural tokens ``[B, 68, 2]`` (CT/SA) and tract tokens
``[B, 48, 2]`` (FA/MD) into a 232-D vector per subject, then maps through a
two-layer MLP with L1 sparsity on the first-layer weights.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    from model.gnn_predictor import SiameseConfig

NUM_STRUCT = 68
NUM_TRACT = 48
FEAT_DIM = 2
STRUCT_FLAT = NUM_STRUCT * FEAT_DIM  # 136
TRACT_FLAT = NUM_TRACT * FEAT_DIM  # 96
MULTIMODAL_IN_DIM = STRUCT_FLAT + TRACT_FLAT  # 232
MLP_HIDDEN = 128
MLP_OUT = 64


def assemble_multimodal_vector(struct: Tensor, tract: Tensor) -> Tensor:
    """Flatten and concat structural + tract tokens → ``[B, 232]``."""
    if struct.dim() == 2:
        struct = struct.unsqueeze(0)
    if tract.dim() == 2:
        tract = tract.unsqueeze(0)
    if struct.dim() != 3 or tract.dim() != 3:
        raise ValueError(
            f"Expected struct/tract rank 3 [B,N,F], got "
            f"{tuple(struct.shape)} / {tuple(tract.shape)}"
        )
    if struct.size(1) < NUM_STRUCT or struct.size(-1) < FEAT_DIM:
        raise ValueError(
            f"Structural tokens need >= [{NUM_STRUCT}, {FEAT_DIM}], got {tuple(struct.shape)}"
        )
    if tract.size(1) < NUM_TRACT or tract.size(-1) < FEAT_DIM:
        raise ValueError(
            f"Tract tokens need >= [{NUM_TRACT}, {FEAT_DIM}], got {tuple(tract.shape)}"
        )
    if struct.size(0) != tract.size(0):
        raise ValueError(
            f"Batch size mismatch: struct B={struct.size(0)} vs tract B={tract.size(0)}"
        )
    s = struct[:, :NUM_STRUCT, :FEAT_DIM].reshape(struct.size(0), -1)
    t = tract[:, :NUM_TRACT, :FEAT_DIM].reshape(tract.size(0), -1)
    return torch.cat([s, t], dim=-1)


class MultimodalMLPEncoder(nn.Module):
    """Linear(232→128) → LN → ReLU → Dropout → Linear(128→64)."""

    def __init__(
        self,
        in_dim: int = MULTIMODAL_IN_DIM,
        hidden_dim: int = MLP_HIDDEN,
        out_dim: int = MLP_OUT,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.fc1 = nn.Linear(self.in_dim, hidden_dim)
        self.ln = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(hidden_dim, self.out_dim)

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() != 2 or x.size(-1) != self.in_dim:
            raise ValueError(
                f"Expected [B, {self.in_dim}] multimodal vector, got {tuple(x.shape)}"
            )
        h = self.fc1(x)
        h = self.ln(h)
        h = F.relu(h, inplace=True)
        h = self.dropout(h)
        return self.fc2(h)

    def input_weight_l1(self) -> Tensor:
        """L1 penalty on the first-layer weights (soft ROI feature pruning)."""
        return self.fc1.weight.abs().sum()


class SiameseMultimodalMLP(nn.Module):
    """Siamese wrapper around :class:`MultimodalMLPEncoder` for twin training.

    Exposes the same surface as :class:`SiameseBrainNet` used by the trainer:
    ``encode_from_tokens``, ``encode``, ``project``, ``classify_pair``,
    ``sparsity_loss``.
    """

    def __init__(self, cfg: "SiameseConfig"):
        super().__init__()
        from model.gnn_predictor import DualTaskHeads, ProjectionHead

        self.cfg = cfg
        dropout = float(getattr(cfg, "dropout", 0.2))
        self.encoder = MultimodalMLPEncoder(
            in_dim=MULTIMODAL_IN_DIM,
            hidden_dim=MLP_HIDDEN,
            out_dim=MLP_OUT,
            dropout=dropout,
        )
        self.fused_dim = MLP_OUT
        self.projector = ProjectionHead(
            self.fused_dim,
            cfg.projection_hidden,
            cfg.projection_dim,
        )
        self.dual_heads: Optional[DualTaskHeads] = None
        if getattr(cfg, "use_multitask_heads", False):
            self.dual_heads = DualTaskHeads(self.fused_dim)
        # Kept for trainer duck-typing (never attached for MLP).
        self.cross_attention_bridge = None
        self.pair_fusion = None
        self.gmae = None

    def encode_from_tokens(self, struct: Tensor, tract: Tensor) -> Tensor:
        x = assemble_multimodal_vector(struct, tract)
        z = self.encoder(x)
        if self.cfg.normalize_embeddings:
            z = F.normalize(z, dim=-1, eps=1e-8)
        return z

    def encode(self, data, covariates: Optional[Tensor] = None) -> Tensor:
        """Encode from ``data.multimodal_x`` ``[B, 232]`` if present."""
        del covariates  # unused — MLP has no covariate path
        multimodal_x = getattr(data, "multimodal_x", None)
        if multimodal_x is None:
            raise RuntimeError(
                "SiameseMultimodalMLP.encode requires data.multimodal_x [B, 232] "
                "or call encode_from_tokens(struct_tokens, tract_tokens)."
            )
        if multimodal_x.dim() == 1:
            multimodal_x = multimodal_x.unsqueeze(0)
        z = self.encoder(multimodal_x)
        if self.cfg.normalize_embeddings:
            z = F.normalize(z, dim=-1, eps=1e-8)
        return z

    def project(self, z: Tensor) -> Tensor:
        out = self.projector(z)
        if self.cfg.normalize_embeddings:
            out = F.normalize(out, dim=-1, eps=1e-8)
        return out

    def classify_pair(
        self,
        z_a: Tensor,
        z_b: Tensor,
        *,
        cross_a: Optional[Tensor] = None,
        cross_b: Optional[Tensor] = None,
    ) -> tuple[Optional[Tensor], Optional[Tensor]]:
        del cross_a, cross_b  # MLP baseline does not fuse cross-attention
        if self.dual_heads is None:
            return None, None
        return self.dual_heads((z_a - z_b).abs())

    def encode_modality_attention(self, data) -> Optional[Tensor]:
        del data
        return None

    def sparsity_loss(self) -> Tensor:
        return self.encoder.input_weight_l1()

    def forward(self, data_a, data_b) -> tuple[Tensor, Tensor]:
        z_a = self.encode(data_a)
        z_b = self.encode(data_b)
        return self.project(z_a), self.project(z_b)


__all__ = [
    "MULTIMODAL_IN_DIM",
    "NUM_STRUCT",
    "NUM_TRACT",
    "FEAT_DIM",
    "assemble_multimodal_vector",
    "MultimodalMLPEncoder",
    "SiameseMultimodalMLP",
]
