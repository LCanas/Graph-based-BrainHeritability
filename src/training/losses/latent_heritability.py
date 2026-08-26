"""Latent cosine-similarity heritability regularizer.

Pulls twin embedding similarities toward classical Falconer targets:

    MZ → 1.0,  DZ → 0.5,  UNREL → 0.0

    L_herit = Σ_c || mean(sim_c) − t_c ||²   (over zygosity classes present in the batch)
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# Classical twin-correlation targets under ACE with A≈ shared additive genetics.
_TARGETS: dict[str, float] = {
    "MZ": 1.0,
    "DZ": 0.5,
    "UNREL": 0.0,
}


class LatentHeritabilityRegLoss(nn.Module):
    """Mean-squared error between batch mean cosine sims and zygosity targets."""

    def __init__(self, targets: dict[str, float] | None = None):
        super().__init__()
        self.targets = dict(targets) if targets is not None else dict(_TARGETS)

    def forward(
        self,
        z_a: Tensor,
        z_b: Tensor,
        zygosities: Sequence[str],
    ) -> Tensor:
        if z_a.size(0) == 0:
            return z_a.new_zeros(())

        za = F.normalize(z_a, dim=-1, eps=1e-8)
        zb = F.normalize(z_b, dim=-1, eps=1e-8)
        sims = (za * zb).sum(dim=-1)

        terms: list[Tensor] = []
        for label, target in self.targets.items():
            mask = torch.tensor(
                [str(z).upper() == label for z in zygosities],
                device=sims.device,
                dtype=torch.bool,
            )
            if mask.any():
                terms.append((sims[mask].mean() - float(target)).pow(2))

        if not terms:
            return z_a.new_zeros(())
        return torch.stack(terms).mean()
