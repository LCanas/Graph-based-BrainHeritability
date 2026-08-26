"""Tests for cross-attention → DualTaskHeads wiring."""

from __future__ import annotations

import torch

from model.gnn_predictor import SiameseConfig, build_siamese_model
from src.models.extensions.cross_attention import CrossModalAttentionBridge


def test_classify_pair_baseline_unchanged_without_cross():
    cfg = SiameseConfig(
        in_channels=2,
        gcn_channel_dims=(16, 16, 16),
        num_layers=3,
        use_multitask_heads=True,
        use_region_aware_conv=False,
    )
    model = build_siamese_model(cfg)
    z_a = torch.randn(4, model.fused_dim)
    z_b = torch.randn(4, model.fused_dim)
    zyg, kin = model.classify_pair(z_a, z_b)
    assert zyg is not None and zyg.shape == (4, 2)
    assert kin is not None and kin.shape == (4, 2)


def test_classify_pair_uses_cross_attention_fusion():
    cfg = SiameseConfig(
        in_channels=2,
        gcn_channel_dims=(16, 16, 16),
        num_layers=3,
        use_multitask_heads=True,
        use_region_aware_conv=False,
    )
    model = build_siamese_model(cfg)
    model.cross_attention_bridge = CrossModalAttentionBridge(
        embed_dim=model.fused_dim,
        struct_in_dim=2,
        tract_in_dim=2,
        num_heads=4,
    )
    model.attach_cross_attention_pair_fusion()

    z_a = torch.randn(3, model.fused_dim, requires_grad=True)
    z_b = torch.randn(3, model.fused_dim, requires_grad=True)
    struct_a = torch.randn(3, 68, 2)
    tract_a = torch.randn(3, 48, 2)
    struct_b = torch.randn(3, 68, 2)
    tract_b = torch.randn(3, 48, 2)
    cross_a = model.cross_attention_bridge(struct_a, tract_a)
    cross_b = model.cross_attention_bridge(struct_b, tract_b)
    zyg, kin = model.classify_pair(z_a, z_b, cross_a=cross_a, cross_b=cross_b)
    assert zyg.shape == (3, 2)
    loss = zyg.sum() + kin.sum()
    loss.backward()
    assert z_a.grad is not None
    assert any(p.grad is not None for p in model.pair_fusion.parameters())
    assert any(p.grad is not None for p in model.cross_attention_bridge.parameters())
