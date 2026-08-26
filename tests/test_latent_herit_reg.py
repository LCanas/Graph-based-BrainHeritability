"""Unit tests for latent heritability regularizer + adaptive triplet margins."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from model.gnn_predictor import FalconerTripletLoss
from src.training.losses.latent_heritability import LatentHeritabilityRegLoss


def _unit(v: torch.Tensor) -> torch.Tensor:
    return F.normalize(v, dim=-1, eps=1e-8)


def test_herit_reg_perfect_targets_near_zero():
    """MZ sims≈1, DZ≈0.5, UNREL≈0 → near-zero loss."""
    dim = 8
    mz_a = _unit(torch.ones(2, dim))
    mz_b = mz_a.clone()
    dz_a = _unit(torch.tensor([[1.0] + [0.0] * (dim - 1)] * 2))
    dz_b = _unit(
        torch.tensor([[0.5, (3.0**0.5) / 2.0] + [0.0] * (dim - 2)] * 2)
    )
    un_a = _unit(torch.tensor([[1.0] + [0.0] * (dim - 1)] * 2))
    un_b = _unit(torch.tensor([[0.0, 1.0] + [0.0] * (dim - 2)] * 2))

    z_a = torch.cat([mz_a, dz_a, un_a], dim=0)
    z_b = torch.cat([mz_b, dz_b, un_b], dim=0)
    zyg = ["MZ", "MZ", "DZ", "DZ", "UNREL", "UNREL"]

    loss = LatentHeritabilityRegLoss()(z_a, z_b, zyg)
    assert float(loss) < 1e-5


def test_herit_reg_wrong_targets_higher_and_backward():
    """Misaligned similarities → higher loss; gradients flow."""
    dim = 4
    z_a = _unit(torch.randn(6, dim)).detach().requires_grad_(True)
    z_b = z_a.detach().clone().requires_grad_(True)
    zyg = ["MZ", "MZ", "DZ", "DZ", "UNREL", "UNREL"]

    loss_fn = LatentHeritabilityRegLoss()
    loss_bad = loss_fn(z_a, z_b, zyg)
    assert float(loss_bad) > 0.1

    mz_a = _unit(torch.ones(2, dim))
    mz_b = mz_a.clone()
    dz_a = _unit(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2))
    dz_b = _unit(torch.tensor([[0.5, (3.0**0.5) / 2.0, 0.0, 0.0]] * 2))
    un_a = _unit(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2))
    un_b = _unit(torch.tensor([[0.0, 1.0, 0.0, 0.0]] * 2))
    z_a_ok = torch.cat([mz_a, dz_a, un_a], dim=0)
    z_b_ok = torch.cat([mz_b, dz_b, un_b], dim=0)
    loss_ok = loss_fn(z_a_ok, z_b_ok, zyg)
    assert float(loss_bad) > float(loss_ok)

    loss_bad.backward()
    assert z_a.grad is not None and z_a.grad.abs().sum() > 0


def test_herit_reg_skips_empty_buckets():
    """Batch with only MZ should not NaN."""
    z_a = _unit(torch.ones(3, 4))
    z_b = z_a.clone()
    loss = LatentHeritabilityRegLoss()(z_a, z_b, ["MZ", "MZ", "MZ"])
    assert torch.isfinite(loss)
    assert float(loss) < 1e-5


def _triplet_hinge_only(
    loss_fn: FalconerTripletLoss,
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    z_neg: torch.Tensor,
    zygosities: list[str],
) -> torch.Tensor:
    """Isolate the adaptive-margin hinge (no Falconer / prior)."""
    d_pos = loss_fn._distance(z_a, z_b)
    d_neg = loss_fn._distance(z_a, z_neg)
    margins = torch.tensor(
        [
            loss_fn.triplet_margin_dz
            if z == "DZ"
            else loss_fn.triplet_margin_unrel
            if z == "MZ"
            else loss_fn.triplet_margin
            for z in zygosities
        ],
        device=z_a.device,
        dtype=d_pos.dtype,
    )
    return F.relu(d_pos - d_neg + margins)


def test_adaptive_margin_mz_larger_hinge_than_dz():
    """Same distances: MZ margin 0.7 yields larger hinge than DZ margin 0.3."""
    loss_fn = FalconerTripletLoss(
        triplet_margin=0.5,
        triplet_margin_dz=0.3,
        triplet_margin_unrel=0.7,
        falconer_weight=0.0,
        metric="cosine",
    )
    # Cosine distance = 1 - cos; fixed d_pos / d_neg via unit vectors.
    z_a = _unit(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    z_b = _unit(torch.tensor([[0.8, 0.6, 0.0, 0.0]]))  # cos≈0.8 → d≈0.2
    z_neg = _unit(torch.tensor([[0.5, (3.0**0.5) / 2.0, 0.0, 0.0]]))  # cos=0.5

    hinge_mz = _triplet_hinge_only(loss_fn, z_a, z_b, z_neg, ["MZ"])
    hinge_dz = _triplet_hinge_only(loss_fn, z_a, z_b, z_neg, ["DZ"])
    # d_pos - d_neg ≈ -0.3; + m_MZ=0.7 → 0.4; + m_DZ=0.3 → 0.0
    assert float(hinge_mz) > float(hinge_dz)
    assert float(hinge_mz) == pytest.approx(0.4, abs=0.05)
    assert float(hinge_dz) == pytest.approx(0.0, abs=0.05)
