"""Unit tests for SiblingGMAE auxiliary reconstruction loss."""

from __future__ import annotations

import torch

from src.models.extensions.gmae_recon import SiblingGMAE


def _toy_batch(n_graphs: int = 2, n_nodes: int = 4, feat: int = 2, embed: int = 8):
    z1 = torch.randn(n_graphs, embed, requires_grad=True)
    z2 = torch.randn(n_graphs, embed, requires_grad=True)
    x1 = torch.randn(n_graphs * n_nodes, feat)
    x2 = torch.randn(n_graphs * n_nodes, feat)
    batch = torch.arange(n_graphs).repeat_interleave(n_nodes)
    return z1, z2, x1, x2, batch


def test_gmae_mz_loss_positive():
    z1, z2, x1, x2, batch = _toy_batch()
    model = SiblingGMAE(embed_dim=8, node_feat_dim=2, mask_ratio=0.5)
    loss = model(z1, z2, x1, x2, zygosity=[1, 1], batch1=batch, batch2=batch)
    assert loss.ndim == 0
    assert float(loss.detach()) > 0.0


def test_gmae_dz_returns_zero():
    z1, z2, x1, x2, batch = _toy_batch()
    model = SiblingGMAE(embed_dim=8, node_feat_dim=2, mask_ratio=0.3)
    loss = model(z1, z2, x1, x2, zygosity=[0, 0], batch1=batch, batch2=batch)
    assert float(loss.detach()) == 0.0


def test_gmae_string_mz_labels():
    z1, z2, x1, x2, batch = _toy_batch()
    model = SiblingGMAE(embed_dim=8, node_feat_dim=2, mask_ratio=0.4)
    loss = model(
        z1, z2, x1, x2, zygosity=["MZ", "DZ"], batch1=batch, batch2=batch
    )
    assert float(loss.detach()) > 0.0


def test_gmae_gradients_flow():
    z1, z2, x1, x2, batch = _toy_batch()
    model = SiblingGMAE(embed_dim=8, node_feat_dim=2, mask_ratio=0.5)
    loss = model(z1, z2, x1, x2, zygosity=torch.tensor([1, 1]), batch1=batch, batch2=batch)
    loss.backward()
    assert z1.grad is not None
    assert z2.grad is not None
    assert any(p.grad is not None for p in model.parameters())
