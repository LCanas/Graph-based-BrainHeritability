"""Family-stratified K-fold cross-validation and triplet negative sampling.

Key property: both twins of every family land in the same fold. This prevents
the trivial leak where Twin A sits in train and Twin B in validation.

Triplet extension (P65 structural pipeline)
-----------------------------------------
For each twin pair (anchor A, positive B), we sample an **unrelated negative
outsider** from a different family within the active training fold.  This
3-person structural triplet stabilises metric learning: the network must satisfy
sim(A, B) > sim(A, N) for MZ pairs while simultaneously respecting DZ ordering,
rather than memorising family-specific embedding offsets from isolated pairs.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch import Tensor

logger = logging.getLogger(__name__)

DIFFUSION_CHANNEL_START = 2
DIFFUSION_CHANNEL_END = 6  # exclusive: columns 2–5 (FA, MD, AD, RD)


def subject_has_valid_diffusion(
    x: Tensor,
    *,
    eps: float = 1e-6,
    start: int = DIFFUSION_CHANNEL_START,
    end: int = DIFFUSION_CHANNEL_END,
) -> bool:
    """True when all diffusion columns have non-trivial variance and magnitude."""
    if x.ndim != 2 or x.size(1) < end:
        return False
    diffusion = x[:, start:end].detach().cpu().float()
    for col_idx in range(diffusion.size(1)):
        col = diffusion[:, col_idx]
        if float(col.std()) < eps or float(col.abs().max()) < eps:
            return False
    return True


def _load_subject_x(subjects_dir: Path, subject_id: str) -> Tensor | None:
    path = subjects_dir / f"{subject_id}.pt"
    if not path.is_file():
        return None
    data = torch.load(path, map_location="cpu", weights_only=False)
    x = getattr(data, "x", None)
    if x is None:
        return None
    return x


def filter_complete_case_pairs(
    pairs_df: pd.DataFrame,
    subjects_dir: Path | str,
    eps: float = 1e-6,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Keep twin-pair rows where both twins have valid diffusion tracks (cols 2–5).

    Returns a reset-indexed ``pairs_df`` and summary counts
    ``{'kept', 'dropped', 'initial'}``.
    """
    subjects_dir = Path(subjects_dir)
    required = {"subject_a", "subject_b"}
    if not required.issubset(pairs_df.columns):
        raise ValueError(
            f"pairs_df missing required columns; needs {required}, got {set(pairs_df.columns)}"
        )

    keep_mask: list[bool] = []
    dropped = 0
    for row in pairs_df.itertuples(index=False):
        sa, sb = str(row.subject_a), str(row.subject_b)
        xa = _load_subject_x(subjects_dir, sa)
        xb = _load_subject_x(subjects_dir, sb)
        valid = (
            xa is not None
            and xb is not None
            and subject_has_valid_diffusion(xa, eps=eps)
            and subject_has_valid_diffusion(xb, eps=eps)
        )
        keep_mask.append(valid)
        if not valid:
            dropped += 1

    initial = len(pairs_df)
    filtered = pairs_df.loc[keep_mask].reset_index(drop=True)
    kept = len(filtered)
    stats = {"initial": initial, "kept": kept, "dropped": dropped}
    logger.info(
        "Complete-case filter: kept %d / %d pairs (dropped %d with zero-padded diffusion)",
        kept,
        initial,
        dropped,
    )
    return filtered, stats


def family_stratified_kfold(
    pairs_df: pd.DataFrame,
    n_splits: int = 5,
    shuffle: bool = True,
    seed: int = 42,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, val_idx) index arrays into ``pairs_df``.

    Each index refers to a ROW of ``pairs_df`` (i.e. one twin pair). Rows are
    stratified by zygosity (MZ, DZ, UNREL, …) via round-robin assignment.
    """
    required = {"family_id", "zygosity"}
    if not required.issubset(pairs_df.columns):
        raise ValueError(
            f"pairs_df missing required columns; needs {required}, got {set(pairs_df.columns)}"
        )

    # Materialized fold-aware datasets already carry assignments used to fit
    # their train-only imputers. Honour those assignments exactly.
    if "fold" in pairs_df.columns:
        fold_values = pd.to_numeric(pairs_df["fold"], errors="raise").to_numpy(
            dtype=int
        )
        if np.any((fold_values < 0) | (fold_values >= n_splits)):
            raise ValueError(
                f"Preassigned fold values must be in [0, {n_splits})"
            )
        for fold in range(n_splits):
            val_idx = np.where(fold_values == fold)[0]
            train_idx = np.where(fold_values != fold)[0]
            if len(val_idx) == 0 or len(train_idx) == 0:
                logger.warning("Fold %d is empty; skipping.", fold)
                continue
            yield train_idx, val_idx
        return

    rng = np.random.default_rng(seed)

    fold_assignments = np.full(len(pairs_df), -1, dtype=int)
    for _zyg, group in pairs_df.groupby("zygosity"):
        idx = group.index.to_numpy(copy=True)
        if shuffle:
            rng.shuffle(idx)
        for i, row_idx in enumerate(idx):
            fold_assignments[row_idx] = i % n_splits

    for fold in range(n_splits):
        val_idx = np.where(fold_assignments == fold)[0]
        train_idx = np.where(fold_assignments != fold)[0]
        if len(val_idx) == 0 or len(train_idx) == 0:
            logger.warning("Fold %d is empty; skipping.", fold)
            continue
        yield train_idx, val_idx


def assign_fold_membership(
    pairs_df: pd.DataFrame,
    n_splits: int = 5,
    shuffle: bool = True,
    seed: int = 42,
) -> np.ndarray:
    """Return per-row fold id in ``[0, n_splits)`` (same logic as k-fold)."""
    assignments = np.full(len(pairs_df), -1, dtype=int)
    rng = np.random.default_rng(seed)
    for _zyg, group in pairs_df.groupby("zygosity"):
        idx = group.index.to_numpy(copy=True)
        if shuffle:
            rng.shuffle(idx)
        for i, row_idx in enumerate(idx):
            assignments[row_idx] = i % n_splits
    return assignments


def build_family_index(pairs_df: pd.DataFrame) -> dict[str, list[int]]:
    """Map ``family_id`` → list of row indices in ``pairs_df``."""
    out: dict[str, list[int]] = {}
    for i, fid in enumerate(pairs_df["family_id"].astype(str)):
        out.setdefault(fid, []).append(i)
    return out


def build_subject_to_pair_index(pairs_df: pd.DataFrame) -> dict[str, int]:
    """Map any ``subject_id`` → first pair row index containing that subject."""
    idx: dict[str, int] = {}
    for i, row in pairs_df.iterrows():
        for sid in (str(row["subject_a"]), str(row["subject_b"])):
            idx.setdefault(sid, int(i))
    return idx


class TripletNegativeSampler:
    """Sample unrelated negative outsiders for structural triplet training.

    Parameters
    ----------
    pairs_df
        Cohort pair table with ``family_id``, ``subject_a``, ``subject_b``.
    train_indices
        Row indices belonging to the current training fold.
    seed
        RNG seed for reproducible negative selection.
    prefer_zygosity
        If set (e.g. ``'UNREL'``), prefer pairs with this zygosity as negative
        sources when available in the training fold.
    """

    def __init__(
        self,
        pairs_df: pd.DataFrame,
        train_indices: Sequence[int],
        *,
        seed: int = 42,
        prefer_zygosity: Optional[str] = "UNREL",
    ):
        self.pairs_df = pairs_df.reset_index(drop=True)
        self.train_indices = list(train_indices)
        self.rng = np.random.default_rng(seed)
        self.prefer_zygosity = prefer_zygosity

        self._train_families: set[str] = set(
            self.pairs_df.iloc[self.train_indices]["family_id"].astype(str)
        )
        self._family_to_rows = build_family_index(self.pairs_df)

    def _candidate_rows(self, anchor_family: str) -> list[int]:
        """Training-fold rows from families != ``anchor_family``."""
        cands: list[int] = []
        for i in self.train_indices:
            fid = str(self.pairs_df.iloc[i]["family_id"])
            if fid != anchor_family:
                cands.append(i)
        if self.prefer_zygosity and cands:
            preferred = [
                i
                for i in cands
                if str(self.pairs_df.iloc[i]["zygosity"]) == self.prefer_zygosity
            ]
            if preferred:
                return preferred
        return cands

    def sample_negative_row(self, anchor_family: str) -> int:
        """Return a pair-row index for an unrelated outsider graph."""
        cands = self._candidate_rows(anchor_family)
        if not cands:
            raise RuntimeError(
                f"No negative candidates outside family {anchor_family!r} in training fold"
            )
        return int(self.rng.choice(cands))

    def sample_negative_subject(self, anchor_family: str) -> tuple[int, str]:
        """Return (pair_row_index, subject_id) for the negative outsider twin."""
        row_idx = self.sample_negative_row(anchor_family)
        rec = self.pairs_df.iloc[row_idx]
        # Pick one twin from the unrelated pair at random.
        if self.rng.random() < 0.5:
            return row_idx, str(rec["subject_a"])
        return row_idx, str(rec["subject_b"])

    def sample_batch_negatives(
        self,
        anchor_families: Sequence[str],
    ) -> list[tuple[int, str]]:
        """One negative (pair_idx, subject_id) per anchor family in the minibatch."""
        return [self.sample_negative_subject(fid) for fid in anchor_families]


def summarise_splits(
    pairs_df: pd.DataFrame,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """Return a per-fold summary DataFrame for logging / sanity checking."""
    rows = []
    for i, (tr, va) in enumerate(splits):
        tr_df = pairs_df.iloc[tr]
        va_df = pairs_df.iloc[va]
        rows.append({
            "fold": i,
            "n_train": len(tr_df),
            "n_val": len(va_df),
            "train_mz": int((tr_df["zygosity"] == "MZ").sum()),
            "train_dz": int((tr_df["zygosity"] == "DZ").sum()),
            "train_unrel": int((tr_df["zygosity"] == "UNREL").sum()),
            "val_mz": int((va_df["zygosity"] == "MZ").sum()),
            "val_dz": int((va_df["zygosity"] == "DZ").sum()),
            "val_unrel": int((va_df["zygosity"] == "UNREL").sum()),
        })
    return pd.DataFrame(rows)
