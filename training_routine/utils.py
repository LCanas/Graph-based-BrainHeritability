"""Training utilities: global seed locking (default 42) and device routing.

Usage
-----
    from training_routine.utils import set_seed, get_device

    set_seed(42)
    device = get_device(prefer="mps")
"""

from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch (CPU + CUDA + MPS) for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as exc:
            logger.warning("Could not enable full determinism: %s", exc)

    logger.info("Global seed set to %d (deterministic=%s)", seed, deterministic)


def get_device(prefer: str = "auto", verbose: bool = True) -> torch.device:
    """Return the best available torch device (CUDA → MPS → CPU)."""
    prefer = prefer.lower()

    if prefer == "cuda" or (prefer == "auto" and torch.cuda.is_available()):
        device = torch.device("cuda")
    elif prefer == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            device = torch.device("mps")
        else:
            if verbose:
                logger.warning("MPS requested but not available; using CPU")
            device = torch.device("cpu")
    elif (
        prefer == "auto"
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    if verbose:
        logger.info("Selected torch device: %s", device)
    return device


__all__ = ["get_device", "set_seed"]
