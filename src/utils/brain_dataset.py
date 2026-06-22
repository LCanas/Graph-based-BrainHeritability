"""Legacy import path — canonical implementation: ``training_routine.datasets``."""

from training_routine.datasets import (  # noqa: F401
    TwinBrainDataset,
    make_triplet_collate_fn,
    twin_collate,
)

__all__ = ["TwinBrainDataset", "make_triplet_collate_fn", "twin_collate"]
