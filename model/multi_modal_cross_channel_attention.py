"""Multi-modal cross-channel attention on 3D structural volumes (P65).

MONAI 3D convolution encoders per modality channel, fused with native PyTorch
``nn.MultiheadAttention`` over the modality sequence at each spatial location.

Usage
-----
    from model.multi_modal_cross_channel_attention import ImageDomainCrossModalBlock

    block = ImageDomainCrossModalBlock(
        modality_in_channels=(1, 1),
        d_model=64,
        n_heads=4,
    )
    node_x = block(volumes, label_volume, dk_label_ids)
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.preprocessing.desikan_atlas import DK_NUM_CORTICAL_REGIONS

def _monai_conv_block(
    spatial_dims: int,
    in_ch: int,
    out_ch: int,
    stride: int = 1,
) -> nn.Module:
    """3D convolution block using MONAI when available, else ``Conv3d`` fallback."""
    try:
        from monai.networks.blocks import Convolution

        return Convolution(
            spatial_dims=spatial_dims,
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=3,
            strides=stride,
            padding=1,
            act="LEAKYRELU",
            norm="BATCH",
        )
    except ImportError:
        layers: list[nn.Module] = [
            nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        return nn.Sequential(*layers)


class ImageDomainCrossModalBlock(nn.Module):
    r"""Cross-modal attention on dense 3D structural volumes before DK aggregation."""

    def __init__(
        self,
        modality_in_channels: tuple[int, ...],
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        spatial_dims: int = 3,
        base_channels: int = 16,
        n_regions: int = DK_NUM_CORTICAL_REGIONS,
    ):
        super().__init__()
        if len(modality_in_channels) < 2:
            raise ValueError("ImageDomainCrossModalBlock needs >= 2 modalities")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.modality_in_channels = modality_in_channels
        self.n_mod = len(modality_in_channels)
        self.d_model = d_model
        self.n_regions = n_regions

        self.encoders = nn.ModuleList()
        for c in modality_in_channels:
            mid = max(base_channels, d_model // 2)
            self.encoders.append(
                nn.Sequential(
                    _monai_conv_block(spatial_dims, c, mid, stride=1),
                    _monai_conv_block(spatial_dims, mid, d_model, stride=2),
                )
            )
        self.mha = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def _pool_to_regions(
        self,
        feat: Tensor,
        label_volume: Tensor,
        label_ids: Sequence[int],
    ) -> Tensor:
        """Average-pool ``[B, d, D', H', W']`` → ``[B, N, d]`` using DK labels."""
        b, d = feat.shape[:2]
        n = len(label_ids)
        lab = label_volume.float()
        if lab.dim() == 3:
            lab = lab.unsqueeze(0).unsqueeze(0)
        elif lab.dim() == 4:
            lab = lab.unsqueeze(1)
        lab_ds = F.interpolate(lab, size=feat.shape[2:], mode="nearest").long().squeeze(1)

        out = feat.new_zeros(b, n, d)
        for i, lab_id in enumerate(label_ids):
            mask = lab_ds == int(lab_id)
            if not mask.any():
                continue
            m = mask.unsqueeze(1).expand(-1, d, -1, -1, -1)
            sel = feat.masked_select(m).view(b, d, -1)
            out[:, i, :] = sel.mean(dim=-1)
        return out

    def forward(
        self,
        volumes: Tensor,
        label_volume: Optional[Tensor] = None,
        label_ids: Optional[Sequence[int]] = None,
        return_attn: bool = False,
    ) -> Union[Tensor, tuple[Tensor, Tensor]]:
        if volumes.dim() == 4:
            volumes = volumes.unsqueeze(0)
        b, m, *_ = volumes.shape
        if m != self.n_mod:
            raise ValueError(f"Expected {self.n_mod} modality channels, got {m}")

        maps = [enc(volumes[:, i : i + 1]) for i, enc in enumerate(self.encoders)]
        min_shape = tuple(min(f.shape[k] for f in maps) for k in range(2, len(maps[0].shape)))
        maps = [
            F.interpolate(f, size=min_shape, mode="trilinear", align_corners=False)
            for f in maps
        ]

        stacked = torch.stack(maps, dim=2)
        _, nmod, d, h, w, depth = (
            stacked.size(0),
            stacked.size(2),
            stacked.size(1),
            stacked.size(3),
            stacked.size(4),
            stacked.size(5),
        )
        seq = stacked.permute(0, 3, 4, 5, 2, 1).reshape(b * h * w * depth, nmod, d)
        out, attn_w = self.mha(
            seq, seq, seq, need_weights=return_attn, average_attn_weights=True
        )
        h_seq = self.norm(seq + self.dropout(out))
        fused_map = h_seq.mean(dim=1).view(b, h, w, depth, d).permute(0, 4, 1, 2, 3)

        if label_volume is not None and label_ids is not None:
            node_x = self._pool_to_regions(fused_map, label_volume, label_ids)
            node_x = node_x.reshape(b * self.n_regions, d)
        else:
            node_x = (
                fused_map.mean(dim=(2, 3, 4))
                .unsqueeze(1)
                .expand(-1, self.n_regions, -1)
                .reshape(b * self.n_regions, d)
            )

        if return_attn:
            aw = attn_w.mean(dim=0) if attn_w is not None and attn_w.dim() == 3 else attn_w
            return node_x, aw
        return node_x
