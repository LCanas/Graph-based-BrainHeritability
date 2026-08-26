"""Unit tests for multimodal MLP baseline + L1 sparsity."""

from __future__ import annotations

import pytest
import torch

from model.gnn_predictor import SiameseConfig, build_siamese_model
from model.mlp_predictor import (
    MULTIMODAL_IN_DIM,
    MultimodalMLPEncoder,
    SiameseMultimodalMLP,
    assemble_multimodal_vector,
)


def test_assemble_multimodal_vector_shape():
    b = 4
    struct = torch.randn(b, 68, 2)
    tract = torch.randn(b, 48, 2)
    x = assemble_multimodal_vector(struct, tract)
    assert x.shape == (b, MULTIMODAL_IN_DIM)
    assert MULTIMODAL_IN_DIM == 232


def test_encoder_forward_and_sparsity_backward():
    enc = MultimodalMLPEncoder()
    x = torch.randn(3, 232)
    z = enc(x)
    assert z.shape == (3, 64)
    spar = enc.input_weight_l1()
    assert spar.ndim == 0
    assert spar.detach().item() > 0.0
    spar.backward()
    assert enc.fc1.weight.grad is not None
    assert torch.isfinite(enc.fc1.weight.grad).all()


def test_siamese_mlp_classify_pair_and_factory():
    cfg = SiameseConfig(
        model_type="mlp",
        use_multitask_heads=True,
        projection_dim=64,
        projection_hidden=64,
        dropout=0.1,
    )
    model = build_siamese_model(cfg)
    assert isinstance(model, SiameseMultimodalMLP)
    struct = torch.randn(2, 68, 2)
    tract = torch.randn(2, 48, 2)
    z_a = model.encode_from_tokens(struct, tract)
    z_b = model.encode_from_tokens(struct + 0.1, tract + 0.1)
    assert z_a.shape == (2, 64)
    zyg, kin = model.classify_pair(z_a, z_b)
    assert zyg is not None and kin is not None
    assert zyg.shape == (2, 2) and kin.shape == (2, 2)
    loss = model.sparsity_loss()
    (loss + zyg.mean()).backward()
    assert model.encoder.fc1.weight.grad is not None


def test_assemble_rejects_short_sequences():
    with pytest.raises(ValueError):
        assemble_multimodal_vector(torch.randn(1, 10, 2), torch.randn(1, 48, 2))
