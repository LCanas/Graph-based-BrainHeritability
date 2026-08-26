"""Cross-modal attention bridge: structural (macro) Q ← tract (micro) K/V."""

from __future__ import annotations

from typing import Any, Literal, Optional, Union

import torch
import torch.nn as nn
from torch import Tensor


class CrossModalAttentionBridge(nn.Module):
    """Map macrostructural cortical tokens against microstructural tract tokens.

    Intended pairing: 68 Desikan–Killiany CT/SA landmarks (Queries) attending to
    48 white-matter tract FA/MD embeddings (Keys / Values). Returns a pooled
    fused vector suitable for downstream :class:`DualTaskHeads` / MLP layers.

    Parameters
    ----------
    embed_dim
        Shared attention channel dimension after optional input projections.
    num_heads
        Multi-head attention heads (must divide ``embed_dim``).
    dropout
        Attention / projection dropout.
    pool
        Pooling over the structural sequence after attention (``mean`` or ``cls``).
    struct_in_dim, tract_in_dim
        Optional raw feature widths. When set, ``nn.Linear`` maps into
        ``embed_dim`` before LayerNorm / MHA. When ``None``, tokens are assumed
        to already have width ``embed_dim``.

    Notes
    -----
    There is **no residual** add-back of projected T1 tokens onto the attended
    sequence. Fusion is also **parallel** to the GNN ``encode()`` path: the
    pooled vector feeds classification via ``pair_fusion``, not graph pooling.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        pool: Literal["mean", "cls"] = "mean",
        struct_in_dim: Optional[int] = None,
        tract_in_dim: Optional[int] = None,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.embed_dim = int(embed_dim)
        self.pool = pool
        self.struct_in_proj: Optional[nn.Linear] = None
        self.tract_in_proj: Optional[nn.Linear] = None
        if struct_in_dim is not None:
            self.struct_in_proj = nn.Linear(int(struct_in_dim), self.embed_dim)
        if tract_in_dim is not None:
            self.tract_in_proj = nn.Linear(int(tract_in_dim), self.embed_dim)
        self.norm_q = nn.LayerNorm(self.embed_dim)
        self.norm_kv = nn.LayerNorm(self.embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, self.embed_dim),
        )

    @staticmethod
    def _ensure_batched(tokens: Tensor) -> Tensor:
        """Accept [N, D] or [B, N, D]; return [B, N, D]."""
        if tokens.dim() == 2:
            return tokens.unsqueeze(0)
        if tokens.dim() == 3:
            return tokens
        raise ValueError(
            f"Expected tokens with rank 2 or 3, got shape {tuple(tokens.shape)}"
        )

    def forward(
        self,
        struct_tokens: Tensor,
        tract_tokens: Tensor,
        *,
        return_details: bool = False,
    ) -> Union[Tensor, dict[str, Any]]:
        """Fuse modalities: Q=structural, K/V=tractography.

        Parameters
        ----------
        return_details
            When ``True``, return a dict with pooled ``fused``, projected
            pre-norm structural tokens ``q_proj`` (Z_raw), post-``out_proj``
            attended sequence ``attended`` (Z_fused), and averaged attention
            weights ``attn_weights`` of shape ``[B, N_struct, N_tract]``.
            Default ``False`` returns only the pooled ``[B, embed_dim]`` tensor.

        Returns
        -------
        fused or details
            ``[B, embed_dim]`` pooled multi-modal representation, or a details
            dict when ``return_details=True``.
        """
        q_raw = self._ensure_batched(struct_tokens)
        kv_raw = self._ensure_batched(tract_tokens)
        if self.struct_in_proj is not None:
            q_raw = self.struct_in_proj(q_raw)
        if self.tract_in_proj is not None:
            kv_raw = self.tract_in_proj(kv_raw)
        if q_raw.size(-1) != self.embed_dim or kv_raw.size(-1) != self.embed_dim:
            raise ValueError(
                f"Token dim must equal embed_dim={self.embed_dim}; "
                f"got struct={q_raw.size(-1)}, tract={kv_raw.size(-1)}"
            )
        # Z_raw: after input projection, before LayerNorm / MHA.
        q_proj = q_raw
        q = self.norm_q(q_raw)
        kv = self.norm_kv(kv_raw)
        attended, attn_weights = self.attn(
            query=q,
            key=kv,
            value=kv,
            need_weights=return_details,
            average_attn_weights=True,
        )
        attended = self.out_proj(attended)
        if self.pool == "cls":
            fused = attended[:, 0, :]
        else:
            fused = attended.mean(dim=1)
        if not return_details:
            return fused
        if attn_weights is None:
            raise RuntimeError("MHA did not return attention weights")
        return {
            "fused": fused,
            "q_proj": q_proj,
            "attended": attended,
            "attn_weights": attn_weights,
        }
