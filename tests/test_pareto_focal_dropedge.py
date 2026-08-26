"""Unit tests for Pareto selection, Focal Loss, and DropEdge upgrades."""

from __future__ import annotations

import pytest
import torch

from model.gnn_predictor import (
    BrainGNNEncoder,
    MultiTaskClassificationLoss,
    SiameseConfig,
)
from src.analysis.dual_head_metrics import dual_head_metrics_from_logits
from src.training.trainer import _finite_or_zero, _is_improved, _is_improved_higher


def test_dual_head_metrics_shared_module_masks_unrel():
    zyg_logits = torch.tensor(
        [[0.0, 5.0], [5.0, 0.0], [0.0, 5.0]], dtype=torch.float32
    )
    kin_logits = torch.tensor(
        [[0.0, 4.0], [0.0, 4.0], [4.0, 0.0]], dtype=torch.float32
    )
    zyg_y = torch.tensor([1, 0, -1], dtype=torch.long)
    kin_y = torch.tensor([1, 1, 0], dtype=torch.long)
    metrics = dual_head_metrics_from_logits(zyg_logits, kin_logits, zyg_y, kin_y)
    assert metrics["n_zygosity"] == pytest.approx(2.0)
    assert metrics["n_kinship"] == pytest.approx(3.0)
    assert metrics["zygosity_auc"] == pytest.approx(1.0)


def test_focal_off_matches_cross_entropy():
    logits = torch.tensor([[2.0, 0.1], [0.2, 1.5]], dtype=torch.float32)
    targets = torch.tensor([0, 1], dtype=torch.long)
    ce = MultiTaskClassificationLoss(use_focal_loss=False)
    focal_off = MultiTaskClassificationLoss(use_focal_loss=False, focal_gamma=2.0)
    loss_ce, _ = ce(logits, logits, targets, targets)
    loss_off, _ = focal_off(logits, logits, targets, targets)
    assert float(loss_ce) == pytest.approx(float(loss_off), rel=1e-5)


def test_focal_downweights_easy_examples():
    # Easy: high confidence correct; hard: near-uniform.
    easy_logits = torch.tensor([[5.0, -5.0]], dtype=torch.float32)
    hard_logits = torch.tensor([[0.05, 0.0]], dtype=torch.float32)
    targets = torch.tensor([0], dtype=torch.long)
    loss_fn = MultiTaskClassificationLoss(
        use_focal_loss=True, focal_gamma=2.0, focal_alpha=1.0
    )
    easy, _ = loss_fn(easy_logits, easy_logits, targets, targets)
    hard, _ = loss_fn(hard_logits, hard_logits, targets, targets)
    assert float(hard) > float(easy)


def test_focal_default_class_alpha_matches_scalar():
    """α_dz=α_mz=1 leaves zygosity loss identical to legacy scalar α."""
    logits = torch.tensor([[1.2, -0.3], [-0.5, 0.8], [0.1, 0.2]], dtype=torch.float32)
    targets = torch.tensor([0, 1, 0], dtype=torch.long)  # DZ, MZ, DZ
    legacy = MultiTaskClassificationLoss(
        use_focal_loss=True, focal_gamma=2.0, focal_alpha=1.0
    )
    asymmetric_default = MultiTaskClassificationLoss(
        use_focal_loss=True,
        focal_gamma=2.0,
        focal_alpha=1.0,
        focal_alpha_dz=1.0,
        focal_alpha_mz=1.0,
    )
    # Isolate zygosity: kinship labels ignored (-1).
    kin_ignore = torch.full_like(targets, -1)
    loss_legacy, stats_l = legacy(logits, logits, targets, kin_ignore)
    loss_new, stats_n = asymmetric_default(logits, logits, targets, kin_ignore)
    assert float(loss_legacy) == pytest.approx(float(loss_new), rel=1e-5, abs=1e-6)
    assert stats_l["loss_zygosity"] == pytest.approx(stats_n["loss_zygosity"], rel=1e-5)


def test_focal_dz_alpha_doubles_dz_vs_mz():
    """Same logits / confidence: DZ (y=0) loss ≈ 2× MZ (y=1) when α_dz=2."""
    # Symmetric logits → same p_t for either class when gathering the true class.
    logits = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
    loss_fn = MultiTaskClassificationLoss(
        use_focal_loss=True,
        focal_gamma=2.0,
        focal_alpha=1.0,
        focal_alpha_dz=2.0,
        focal_alpha_mz=1.0,
    )
    kin_ignore = torch.tensor([-1], dtype=torch.long)
    loss_dz, stats_dz = loss_fn(
        logits, logits, torch.tensor([0], dtype=torch.long), kin_ignore
    )
    loss_mz, stats_mz = loss_fn(
        logits, logits, torch.tensor([1], dtype=torch.long), kin_ignore
    )
    assert float(loss_dz) == pytest.approx(2.0 * float(loss_mz), rel=1e-5, abs=1e-6)
    assert stats_dz["loss_zygosity"] == pytest.approx(
        2.0 * stats_mz["loss_zygosity"], rel=1e-5
    )


def test_focal_asymmetric_backward_and_kinship_isolation():
    logits = torch.tensor(
        [[0.4, -0.1], [-0.2, 0.6]], dtype=torch.float32, requires_grad=True
    )
    zyg_y = torch.tensor([0, 1], dtype=torch.long)  # DZ, MZ
    kin_y = torch.tensor([1, 0], dtype=torch.long)
    weighted = MultiTaskClassificationLoss(
        use_focal_loss=True,
        focal_gamma=2.0,
        focal_alpha_dz=2.0,
        focal_alpha_mz=1.0,
    )
    baseline = MultiTaskClassificationLoss(
        use_focal_loss=True,
        focal_gamma=2.0,
        focal_alpha_dz=1.0,
        focal_alpha_mz=1.0,
    )
    total_w, stats_w = weighted(logits, logits, zyg_y, kin_y)
    total_b, stats_b = baseline(logits.detach().requires_grad_(True), logits.detach(), zyg_y, kin_y)
    assert stats_w["loss_kinship"] == pytest.approx(stats_b["loss_kinship"], rel=1e-5)
    total_w.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_pareto_higher_is_better_selection():
    assert _is_improved(0.10, 0.20, 1e-4)  # lower val loss wins
    assert not _is_improved(0.20, 0.10, 1e-4)
    assert _is_improved_higher(0.95, 0.80, 1e-4)  # higher pareto wins
    assert not _is_improved_higher(0.80, 0.95, 1e-4)
    assert _finite_or_zero(float("nan")) == 0.0
    assert _finite_or_zero(0.42) == pytest.approx(0.42)


def _tiny_encoder(dropedge_prob: float) -> BrainGNNEncoder:
    cfg = SiameseConfig(
        in_channels=2,
        hidden_channels=8,
        num_layers=2,
        gcn_channel_dims=(8, 8),
        pooling="mean",
        use_region_aware_conv=False,
        learnable_edges=False,
        dropedge_prob=dropedge_prob,
    )
    return BrainGNNEncoder(cfg)


def test_dropedge_train_applies_eval_skips(monkeypatch):
    calls: list[bool] = []
    from torch_geometric.utils import dropout_edge as _real_dropout_edge
    import model.gnn_predictor as gp

    def _spy(edge_index, p=0.5, force_undirected=False, training=True):
        calls.append(bool(training))
        return _real_dropout_edge(
            edge_index, p=p, force_undirected=force_undirected, training=training
        )

    monkeypatch.setattr(gp, "dropout_edge", _spy)

    enc = _tiny_encoder(dropedge_prob=0.15)
    n_nodes = 8
    edge_index = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 0]], dtype=torch.long
    )
    x = torch.randn(n_nodes, 2)
    batch = torch.zeros(n_nodes, dtype=torch.long)

    enc.train()
    calls.clear()
    _ = enc(x, edge_index.clone(), None, batch)
    assert calls == [True]

    enc.eval()
    calls.clear()
    _ = enc(x, edge_index.clone(), None, batch)
    assert calls == []  # DropEdge gated by self.training
