"""Optional experimental model extensions (GMAE, cross-modal bridge, …)."""

from src.models.extensions.cross_attention import CrossModalAttentionBridge
from src.models.extensions.gmae_recon import SiblingGMAE

__all__ = ["SiblingGMAE", "CrossModalAttentionBridge"]
