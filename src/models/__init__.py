"""Legacy model package — canonical implementations live under ``model/``."""

from __future__ import annotations

from typing import Any

from src.models.genetics_encoder import GeneticsEncoder

GeneticEncoder = GeneticsEncoder

_GNN_EXPORTS = {
    "BrainGNN",
    "BrainGNNEncoder",
    "ModalityCrossAttentionBlock",
    "ContrastiveLoss",
    "FalconerTripletLoss",
    "GatedFusion",
    "GeneticsOnlySiameseNet",
    "HeritabilityAuxLoss",
    "MultimodalSiameseBrainNet",
    "ProjectionHead",
    "SiameseBrainNet",
    "SiameseConfig",
    "TwinBatch",
    "build_siamese_model",
    "ImageDomainCrossModalBlock",
}


def __getattr__(name: str) -> Any:
    if name in _GNN_EXPORTS:
        if name == "ImageDomainCrossModalBlock":
            from model.multi_modal_cross_channel_attention import (
                ImageDomainCrossModalBlock,
            )

            return ImageDomainCrossModalBlock
        from model import gnn_predictor as gp

        return getattr(gp, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = list(_GNN_EXPORTS) + ["GeneticsEncoder", "GeneticEncoder"]
