"""Generative Sibling Masked Autoencoder (GMAE) — auxiliary MZ reconstruction."""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

try:
    from torch_geometric.nn import GCNConv
except ImportError:  # pragma: no cover
    GCNConv = None  # type: ignore[misc, assignment]


def _mz_mask(zygosity: Union[Tensor, list, tuple], device: torch.device) -> Tensor:
    """Return boolean mask over the batch: True where the pair is MZ."""
    if isinstance(zygosity, Tensor):
        if zygosity.dtype == torch.bool:
            return zygosity.to(device=device)
        if zygosity.dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
            return (zygosity.to(device=device) == 1)
        # String tensors are uncommon; fall through via list conversion.
        zygosity = zygosity.tolist()
    flags = []
    for z in zygosity:
        if isinstance(z, (bytes, bytearray)):
            z = z.decode()
        if isinstance(z, str):
            flags.append(z.upper() == "MZ")
        else:
            flags.append(int(z) == 1)
    return torch.tensor(flags, device=device, dtype=torch.bool)


class SiblingGMAE(nn.Module):
    """Cross-branch masked reconstruction between MZ twin graph embeddings.

    For monozygotic pairs only, randomly masks ``mask_ratio`` of Twin B's node
    features and asks Twin A's latent embedding (via a linear or 2-layer GCN
    decoder) to reconstruct them, and vice versa. Returns mean MSE over valid
    MZ pairs.
    """

    def __init__(
        self,
        embed_dim: int,
        node_feat_dim: int,
        mask_ratio: float = 0.3,
        decoder: str = "linear",
    ):
        super().__init__()
        if not 0.0 < float(mask_ratio) < 1.0:
            raise ValueError(f"mask_ratio must be in (0, 1), got {mask_ratio}")
        if decoder not in ("linear", "gcn"):
            raise ValueError(f"decoder must be 'linear' or 'gcn', got {decoder!r}")
        self.embed_dim = int(embed_dim)
        self.node_feat_dim = int(node_feat_dim)
        self.mask_ratio = float(mask_ratio)
        self.decoder_kind = decoder

        self.lin_decode = nn.Linear(self.embed_dim, self.node_feat_dim)
        self.gcn1: Optional[nn.Module] = None
        self.gcn2: Optional[nn.Module] = None
        if decoder == "gcn":
            if GCNConv is None:
                raise ImportError("torch_geometric is required for decoder='gcn'")
            self.gcn1 = GCNConv(self.node_feat_dim, self.node_feat_dim)
            self.gcn2 = GCNConv(self.node_feat_dim, self.node_feat_dim)

    def _broadcast_z(self, z: Tensor, num_nodes: int, batch: Optional[Tensor]) -> Tensor:
        """Expand graph embeddings [B, D] to per-node [N, D] using PyG batch."""
        if batch is None:
            if z.size(0) != 1:
                raise ValueError("batch is required when z covers more than one graph")
            return z.expand(num_nodes, -1)
        return z[batch]

    def _decode_nodes(
        self,
        z: Tensor,
        x_template: Tensor,
        edge_index: Optional[Tensor],
        batch: Optional[Tensor],
    ) -> Tensor:
        """Map graph embedding ``z`` to node-feature predictions matching ``x_template``."""
        z_nodes = self._broadcast_z(z, x_template.size(0), batch)
        pred = self.lin_decode(z_nodes)
        if (
            self.decoder_kind == "gcn"
            and self.gcn1 is not None
            and self.gcn2 is not None
            and edge_index is not None
            and edge_index.numel() > 0
        ):
            pred = F.relu(self.gcn1(pred, edge_index))
            pred = self.gcn2(pred, edge_index)
        return pred

    def _masked_mse(
        self,
        z_src: Tensor,
        x_tgt: Tensor,
        edge_index_tgt: Optional[Tensor],
        batch_tgt: Optional[Tensor],
        pair_ok: Tensor,
    ) -> Tensor:
        """Reconstruct masked nodes of target graphs from source embeddings."""
        if not pair_ok.any():
            return z_src.sum() * 0.0

        pred = self._decode_nodes(z_src, x_tgt, edge_index_tgt, batch_tgt)
        n_nodes = x_tgt.size(0)
        # Per-node pair membership
        if batch_tgt is None:
            node_ok = pair_ok.expand(n_nodes)
        else:
            node_ok = pair_ok[batch_tgt]

        # Random node mask among eligible (MZ) nodes
        rand = torch.rand(n_nodes, device=x_tgt.device)
        mask = (rand < self.mask_ratio) & node_ok
        if not mask.any():
            # Force at least one masked MZ node so the loss is informative.
            eligible = node_ok.nonzero(as_tuple=False).view(-1)
            if eligible.numel() == 0:
                return z_src.sum() * 0.0
            pick = eligible[torch.randint(0, eligible.numel(), (1,), device=x_tgt.device)]
            mask = torch.zeros_like(node_ok)
            mask[pick] = True

        return F.mse_loss(pred[mask], x_tgt[mask])

    def forward(
        self,
        z1: Tensor,
        z2: Tensor,
        x1: Tensor,
        x2: Tensor,
        zygosity: Union[Tensor, list, tuple],
        edge_index1: Optional[Tensor] = None,
        edge_index2: Optional[Tensor] = None,
        batch1: Optional[Tensor] = None,
        batch2: Optional[Tensor] = None,
    ) -> Tensor:
        is_mz = _mz_mask(zygosity, z1.device)
        if not is_mz.any():
            return z1.sum() * 0.0

        loss_ab = self._masked_mse(z1, x2, edge_index2, batch2, is_mz)
        loss_ba = self._masked_mse(z2, x1, edge_index1, batch1, is_mz)
        return 0.5 * (loss_ab + loss_ba)
