"""Focused tests for frozen-embedding zygosity probing."""

from __future__ import annotations

import pytest
import torch

from scripts.evaluate_decoupled_probing import (
    BinaryFocalLoss,
    ZygosityProbeMLP,
    _pair_features,
    _standardize_from_train,
    train_probe,
)


def test_probe_mlp_uses_dynamic_concatenated_dimension():
    z_a = torch.randn(5, 16)
    z_b = torch.randn(5, 16)
    features = _pair_features(z_a, z_b)
    assert features.shape == (5, 32)

    probe = ZygosityProbeMLP(features.shape[1])
    assert probe(features).shape == (5,)


def test_pair_features_reject_mismatched_twins():
    with pytest.raises(ValueError, match="shapes differ"):
        _pair_features(torch.randn(3, 16), torch.randn(4, 16))


def test_focal_loss_downweights_easy_predictions():
    loss_fn = BinaryFocalLoss(gamma=2.0, alpha=1.0)
    easy = loss_fn(torch.tensor([8.0, -8.0]), torch.tensor([1.0, 0.0]))
    hard = loss_fn(torch.tensor([0.1, -0.1]), torch.tensor([1.0, 0.0]))
    assert hard > easy


def test_standardization_fits_training_only():
    train = torch.tensor([[0.0, 10.0], [2.0, 14.0]])
    val = torch.tensor([[100.0, 100.0]])
    train_z, val_z, mean, std = _standardize_from_train(train, val)
    assert torch.allclose(mean, torch.tensor([1.0, 12.0]))
    assert torch.allclose(std, torch.tensor([1.0, 2.0]))
    assert torch.allclose(train_z.mean(0), torch.zeros(2))
    # Validation cannot influence fitted train statistics.
    assert torch.allclose(val_z, torch.tensor([[99.0, 44.0]]))


def test_train_probe_selects_by_validation_auc():
    torch.manual_seed(7)
    # Easily separable synthetic train/validation sets.
    train_x = torch.cat(
        [torch.randn(30, 4) - 2.0, torch.randn(30, 4) + 2.0], dim=0
    )
    train_y = torch.cat(
        [torch.zeros(30, dtype=torch.long), torch.ones(30, dtype=torch.long)]
    )
    val_x = torch.cat(
        [torch.randn(12, 4) - 2.0, torch.randn(12, 4) + 2.0], dim=0
    )
    val_y = torch.cat(
        [torch.zeros(12, dtype=torch.long), torch.ones(12, dtype=torch.long)]
    )
    probe, result = train_probe(
        train_x,
        train_y,
        val_x,
        val_y,
        device=torch.device("cpu"),
        epochs=12,
        batch_size=16,
        lr=1e-2,
        weight_decay=0.0,
        dropout=0.0,
        focal_gamma=2.0,
        focal_alpha=1.0,
        balanced_bce=False,
        seed=42,
        fold=0,
    )
    assert isinstance(probe, ZygosityProbeMLP)
    assert result["best_epoch"] >= 0
    assert result["best_val_auc"] >= 0.95
    assert len(result["history"]) == 12
