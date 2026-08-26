"""Unit tests for CrossModalAttentionBridge shape contracts."""

from __future__ import annotations

import torch
import pytest

from src.models.extensions.cross_attention import CrossModalAttentionBridge


def test_cross_attention_pooled_shape():
    bridge = CrossModalAttentionBridge(embed_dim=16, num_heads=4)
    # Structural: 68 landmarks; tract: 48 tracts; batch=2
    struct = torch.randn(2, 68, 16)
    tract = torch.randn(2, 48, 16)
    fused = bridge(struct, tract)
    assert fused.shape == (2, 16)


def test_cross_attention_unbatched_tokens():
    bridge = CrossModalAttentionBridge(embed_dim=8, num_heads=2)
    struct = torch.randn(10, 8)
    tract = torch.randn(6, 8)
    fused = bridge(struct, tract)
    assert fused.shape == (1, 8)


def test_cross_attention_dim_mismatch_raises():
    bridge = CrossModalAttentionBridge(embed_dim=16, num_heads=4)
    with pytest.raises(ValueError):
        bridge(torch.randn(1, 5, 16), torch.randn(1, 5, 8))


def test_cross_attention_gradients():
    bridge = CrossModalAttentionBridge(embed_dim=16, num_heads=4)
    struct = torch.randn(2, 8, 16, requires_grad=True)
    tract = torch.randn(2, 12, 16, requires_grad=True)
    fused = bridge(struct, tract)
    fused.sum().backward()
    assert struct.grad is not None
    assert tract.grad is not None


def test_cross_attention_input_projections():
    """Raw 2-D CT/SA and FA/MD tokens project into embed_dim before MHA."""
    bridge = CrossModalAttentionBridge(
        embed_dim=16,
        num_heads=4,
        struct_in_dim=2,
        tract_in_dim=2,
    )
    struct = torch.randn(2, 68, 2, requires_grad=True)
    tract = torch.randn(2, 48, 2, requires_grad=True)
    fused = bridge(struct, tract)
    assert fused.shape == (2, 16)
    fused.sum().backward()
    assert struct.grad is not None
    assert tract.grad is not None
    assert bridge.struct_in_proj is not None
    assert bridge.tract_in_proj is not None
    assert any(p.grad is not None for p in bridge.struct_in_proj.parameters())
