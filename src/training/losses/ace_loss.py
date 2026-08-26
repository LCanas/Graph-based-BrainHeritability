"""Differentiable A/C/E structural-equation regularisation on twin distances."""

from __future__ import annotations

import torch
from torch import Tensor


def differentiable_ace_loss(
    mz_distances: Tensor,
    dz_distances: Tensor,
) -> Tensor:
    r"""Penalise latent geometry that violates polygenic twin variance scaling.

    Under additive genetic (A) inheritance, DZ distance variance should scale as
    twice the MZ distance variance:

    .. math::

        \mathrm{Loss}_{ACE}
            = \left\| \mathrm{Var}(\mathbf{d}_{DZ})
              - 2 \cdot \mathrm{Var}(\mathbf{d}_{MZ}) \right\|_2

    Variances use ``unbiased=False`` (population variance) for stable mini-batch
    gradients. Empty MZ or DZ cohorts return a zero scalar that retains autograd
    via ``distances.sum() * 0.0``.
    """
    if mz_distances.numel() == 0 or dz_distances.numel() == 0:
        ref = mz_distances if mz_distances.numel() > 0 else dz_distances
        if ref.numel() == 0:
            # Both empty — synthesise a zero that still tracks the input graphs.
            ref = mz_distances.new_zeros(())
            if mz_distances.requires_grad or dz_distances.requires_grad:
                # Touch both tensors so unused inputs remain connected when possible.
                return (mz_distances.sum() + dz_distances.sum()) * 0.0
            return ref
        return ref.sum() * 0.0

    var_mz = torch.var(mz_distances.reshape(-1).float(), unbiased=False)
    var_dz = torch.var(dz_distances.reshape(-1).float(), unbiased=False)
    diff = var_dz - 2.0 * var_mz
    return torch.linalg.vector_norm(diff.reshape(-1), ord=2)
