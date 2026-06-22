"""Integrated gradients / guided backprop through MONAI image volumes (P65).

Backpropagates from embedding-similarity objectives (contrastive or Falconer
triplet loss) through the image-domain cross-modal attention path onto raw
multi-sequence structural volumes, then aggregates voxel gradients into the
68 Desikan–Killiany gyral/sulcal regions for heritability dominance atlases.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from src.models.siamese_gnn import ContrastiveLoss, FalconerTripletLoss
from src.preprocessing.desikan_atlas import DK_LABEL_IDS
from src.preprocessing.graph import aggregate_volume_to_dk_nodes


def _replace_image_volumes(data, volumes: Tensor):
    out = data.clone()
    out.image_volumes = volumes
    return out


@torch.enable_grad()
def integrated_gradients_image_volumes(
    model: torch.nn.Module,
    data_a,
    data_b,
    label: Tensor,
    device: torch.device,
    *,
    twin: Literal["a", "b"] = "a",
    n_steps: int = 16,
    loss_fn: Optional[ContrastiveLoss] = None,
    use_triplet: bool = False,
    data_neg=None,
) -> np.ndarray:
    """IG of the training loss w.r.t. ``image_volumes`` on ``data_a`` or ``data_b``.

    Returns a numpy array with the same shape as ``image_volumes`` (M, D, H, W).
    """
    if loss_fn is None:
        loss_fn = ContrastiveLoss(margin=1.0, metric="cosine")

    model.to(device)
    model.eval()
    data_a = data_a.to(device)
    data_b = data_b.to(device)

    src = data_a if twin == "a" else data_b
    vol_full = getattr(src, "image_volumes", None)
    if vol_full is None:
        raise ValueError("Data object has no image_volumes for IG saliency")

    vol_full = vol_full.detach().float()
    if vol_full.dim() == 4:
        vol_full = vol_full.unsqueeze(0)
    vol_full = vol_full[0]  # single graph

    baseline = torch.zeros_like(vol_full)
    diff = vol_full - baseline
    integral = torch.zeros_like(vol_full)

    for k in range(1, n_steps + 1):
        t = k / n_steps
        vol = (baseline + t * diff).clone().requires_grad_(True)
        if twin == "a":
            da = _replace_image_volumes(data_a, vol)
            z_a = model.encode(da)
            z_b = model.encode(data_b)
        else:
            db = _replace_image_volumes(data_b, vol)
            z_a = model.encode(data_a)
            z_b = model.encode(db)

        z_ap = model.project(z_a)
        z_bp = model.project(z_b)

        if use_triplet and data_neg is not None:
            z_neg = model.project(model.encode(data_neg.to(device)))
            loss_obj = FalconerTripletLoss()
            loss, _ = loss_obj(z_ap, z_bp, z_neg, ["MZ"])
        else:
            lab = label.to(z_ap.device)
            if lab.dim() == 0:
                lab = lab.view(1)
            loss = loss_fn(z_ap, z_bp, lab)

        g = torch.autograd.grad(loss, vol, retain_graph=False)[0]
        if g is not None:
            integral = integral + g.detach()

    ig = (diff * integral) / float(n_steps)
    return ig.abs().cpu().numpy().astype(np.float32)


def project_image_gradients_to_dk_regions(
    image_gradients: np.ndarray,
    dk_label_volume: np.ndarray,
    *,
    label_ids: tuple[int, ...] = DK_LABEL_IDS,
    reduce: Literal["mean", "max"] = "mean",
) -> np.ndarray:
    """Pool per-voxel IG magnitudes into 68 DK region scores."""
    # Sum across modality channels for a scalar saliency map per voxel.
    if image_gradients.ndim == 4:
        saliency_vol = np.abs(image_gradients).sum(axis=0)
    else:
        saliency_vol = np.abs(image_gradients)

    return aggregate_volume_to_dk_nodes(
        saliency_vol,
        dk_label_volume,
        label_ids,
        reduce=reduce,
    )


def guided_backprop_heritability_scalar(
    model: torch.nn.Module,
    data_a,
    data_b,
    device: torch.device,
    *,
    zygosity: str = "MZ",
) -> Tensor:
    """Scalar heritability proxy :math:`\\hat{h}^2 = 2(r_{MZ} - r_{DZ})` for backprop."""
    z_a = model.encode(data_a.to(device))
    z_b = model.encode(data_b.to(device))
    sim = (F.normalize(z_a, dim=-1) * F.normalize(z_b, dim=-1)).sum(dim=-1).mean()
    # Single-pair proxy; batch-level Falconer uses stratified means in training loss.
    return 2.0 * sim if zygosity == "MZ" else sim
