"""Backward-compatible re-exports — canonical modules live under ``model/``."""

from model.gnn_predictor import (  # noqa: F401
    BrainGNN,
    BrainGNNEncoder,
    ContrastiveLoss,
    FalconerTripletLoss,
    GatedFusion,
    GeneticEncoder,
    GeneticsEncoder,
    GeneticsOnlySiameseNet,
    HeritabilityAuxLoss,
    ModalityCrossAttentionBlock,
    MultimodalSiameseBrainNet,
    ProjectionHead,
    SiameseBrainNet,
    SiameseConfig,
    TwinBatch,
    build_siamese_model,
)
from model.mlp_predictor import SiameseMultimodalMLP  # noqa: F401
from model.multi_modal_cross_channel_attention import ImageDomainCrossModalBlock  # noqa: F401

__all__ = [
    "BrainGNN",
    "BrainGNNEncoder",
    "ImageDomainCrossModalBlock",
    "ModalityCrossAttentionBlock",
    "ContrastiveLoss",
    "FalconerTripletLoss",
    "GatedFusion",
    "GeneticEncoder",
    "GeneticsEncoder",
    "GeneticsOnlySiameseNet",
    "HeritabilityAuxLoss",
    "MultimodalSiameseBrainNet",
    "ProjectionHead",
    "SiameseBrainNet",
    "SiameseConfig",
    "SiameseMultimodalMLP",
    "TwinBatch",
    "build_siamese_model",
]
