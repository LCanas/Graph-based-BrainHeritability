"""Auxiliary training losses (ACE biometric regulariser, latent heritability, …)."""

from src.training.losses.ace_loss import differentiable_ace_loss
from src.training.losses.latent_heritability import LatentHeritabilityRegLoss

__all__ = ["differentiable_ace_loss", "LatentHeritabilityRegLoss"]
