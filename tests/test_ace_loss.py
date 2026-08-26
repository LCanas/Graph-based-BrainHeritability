"""Unit tests for differentiable ACE regularisation loss."""

from __future__ import annotations

import torch

from src.training.losses.ace_loss import differentiable_ace_loss


def test_ace_loss_known_values():
    # MZ distances constant → var_mz = 0; DZ = [0, 2] → var = 1
    # Loss = |1 - 2*0| = 1
    mz = torch.tensor([1.0, 1.0, 1.0], requires_grad=True)
    dz = torch.tensor([0.0, 2.0], requires_grad=True)
    loss = differentiable_ace_loss(mz, dz)
    assert torch.isclose(loss, torch.tensor(1.0), atol=1e-5)
    assert loss.requires_grad


def test_ace_loss_formula_unbiased_false():
    mz = torch.tensor([0.0, 2.0, 4.0])
    dz = torch.tensor([1.0, 3.0, 5.0, 7.0])
    var_mz = torch.var(mz, unbiased=False)
    var_dz = torch.var(dz, unbiased=False)
    expected = torch.abs(var_dz - 2.0 * var_mz)
    loss = differentiable_ace_loss(mz, dz)
    assert torch.isclose(loss, expected, atol=1e-6)


def test_ace_loss_empty_cohort_zero():
    mz = torch.tensor([0.5, 1.5], requires_grad=True)
    dz = torch.tensor([], dtype=torch.float32)
    loss = differentiable_ace_loss(mz, dz)
    assert float(loss.detach()) == 0.0
    loss.backward()
    assert mz.grad is not None


def test_ace_loss_both_empty():
    mz = torch.tensor([], dtype=torch.float32, requires_grad=True)
    dz = torch.tensor([], dtype=torch.float32, requires_grad=True)
    loss = differentiable_ace_loss(mz, dz)
    assert float(loss.detach()) == 0.0
