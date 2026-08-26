"""Gradient coupling and return_details diagnostics for CrossModalAttentionBridge."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.extensions.cross_attention import CrossModalAttentionBridge


def _cosine_distance_pooled(z_raw: torch.Tensor, z_fused: torch.Tensor) -> torch.Tensor:
    a = F.normalize(z_raw.mean(dim=1), dim=-1, eps=1e-8)
    b = F.normalize(z_fused.mean(dim=1), dim=-1, eps=1e-8)
    return 1.0 - (a * b).sum(dim=-1)


def test_gradients_flow_through_t1_and_dwi_projections():
    """Backward pass couples both T1 (struct) and DWI (tract) input projections."""
    torch.manual_seed(0)
    bridge = CrossModalAttentionBridge(
        embed_dim=16,
        num_heads=4,
        struct_in_dim=2,
        tract_in_dim=2,
    )
    struct = torch.randn(2, 68, 2, requires_grad=True)
    tract = torch.randn(2, 48, 2, requires_grad=True)
    fused = bridge(struct, tract)
    assert isinstance(fused, torch.Tensor)
    fused.sum().backward()

    assert struct.grad is not None
    assert tract.grad is not None
    assert torch.isfinite(struct.grad).all()
    assert torch.isfinite(tract.grad).all()
    assert struct.grad.abs().sum() > 0
    assert tract.grad.abs().sum() > 0

    assert bridge.struct_in_proj is not None
    assert bridge.tract_in_proj is not None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in bridge.struct_in_proj.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in bridge.tract_in_proj.parameters())


def test_return_details_shapes_and_latent_shift():
    torch.manual_seed(1)
    bridge = CrossModalAttentionBridge(
        embed_dim=16,
        num_heads=4,
        struct_in_dim=2,
        tract_in_dim=2,
        dropout=0.0,
    )
    bridge.eval()
    struct = torch.randn(3, 68, 2)
    tract = torch.randn(3, 48, 2)
    with torch.no_grad():
        details = bridge(struct, tract, return_details=True)
    assert isinstance(details, dict)
    assert details["fused"].shape == (3, 16)
    assert details["q_proj"].shape == (3, 68, 16)
    assert details["attended"].shape == (3, 68, 16)
    assert details["attn_weights"].shape == (3, 68, 48)
    # Averaged attention weights are non-negative and row-stochastic in eval.
    assert (details["attn_weights"] >= 0).all()
    row_sums = details["attn_weights"].sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4)

    deltas = _cosine_distance_pooled(details["q_proj"], details["attended"])
    assert deltas.shape == (3,)
    assert torch.isfinite(deltas).all()
    assert (deltas > 0).all()


def test_default_forward_still_returns_tensor():
    bridge = CrossModalAttentionBridge(embed_dim=8, num_heads=2, struct_in_dim=2, tract_in_dim=2)
    out = bridge(torch.randn(1, 10, 2), torch.randn(1, 6, 2))
    assert isinstance(out, torch.Tensor)
    assert out.shape == (1, 8)
