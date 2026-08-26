"""Dual-head classification metrics (zygosity + kinship) with UNREL masking.

Single source of truth for training-time Pareto selection and post-hoc
``evaluate_run`` aggregation.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import auc as sklearn_auc
from sklearn.metrics import roc_curve


def binary_score_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """ROC-AUC for binary labels with continuous scores; NaN if undefined."""
    y_true = np.asarray(y_true).reshape(-1)
    y_score = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if y_true.size < 2 or np.unique(y_true).size < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(sklearn_auc(fpr, tpr)) if fpr.size > 1 else float("nan")


def dual_head_metrics_from_logits(
    zyg_logits: Optional[torch.Tensor],
    kin_logits: Optional[torch.Tensor],
    zyg_y: Optional[torch.Tensor],
    kin_y: Optional[torch.Tensor],
) -> dict[str, float]:
    """Accuracy + ROC-AUC for dual heads with explicit UNREL masking.

    Zygosity metrics use only true twin pairs (``kinship_label != 0`` and
    ``zygosity_label >= 0``). Kinship metrics keep MZ, DZ, and UNREL
    (``kinship_label >= 0``).
    """
    out: dict[str, float] = {
        "zygosity_accuracy": float("nan"),
        "zygosity_auc": float("nan"),
        "kinship_accuracy": float("nan"),
        "kinship_auc": float("nan"),
        "n_zygosity": 0.0,
        "n_kinship": 0.0,
    }
    if (
        zyg_logits is not None
        and zyg_y is not None
        and kin_y is not None
        and zyg_logits.numel() > 0
    ):
        # Drop UNREL (kinship_label == 0); zygosity has no valid target there.
        twin_mask = (kin_y != 0) & (zyg_y >= 0)
        n_zyg = int(twin_mask.sum().item())
        out["n_zygosity"] = float(n_zyg)
        if n_zyg > 0:
            zl = zyg_logits[twin_mask]
            zy = zyg_y[twin_mask].long()
            pred = zl.argmax(dim=-1)
            out["zygosity_accuracy"] = float((pred == zy).float().mean().item())
            # Positive class = MZ (index 1).
            scores = F.softmax(zl.float(), dim=-1)[:, 1].detach().cpu().numpy()
            labels = zy.detach().cpu().numpy()
            out["zygosity_auc"] = binary_score_auc(labels, scores)

    if kin_logits is not None and kin_y is not None and kin_logits.numel() > 0:
        # Keep all labeled rows (MZ / DZ / UNREL).
        kin_mask = kin_y >= 0
        n_kin = int(kin_mask.sum().item())
        out["n_kinship"] = float(n_kin)
        if n_kin > 0:
            kl = kin_logits[kin_mask]
            ky = kin_y[kin_mask].long()
            pred = kl.argmax(dim=-1)
            out["kinship_accuracy"] = float((pred == ky).float().mean().item())
            # Positive class = real twin (index 1).
            scores = F.softmax(kl.float(), dim=-1)[:, 1].detach().cpu().numpy()
            labels = ky.detach().cpu().numpy()
            out["kinship_auc"] = binary_score_auc(labels, scores)

    return out
