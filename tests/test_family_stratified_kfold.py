"""Tests for family-stratified CV splits."""

from __future__ import annotations

import pandas as pd

from src.analysis.splits import assign_fold_membership, family_stratified_kfold


def _sample_pairs_df(n: int = 20) -> pd.DataFrame:
    rows = []
    for i in range(n):
        zyg = "MZ" if i % 2 == 0 else "DZ"
        rows.append(
            {
                "family_id": f"F{i:03d}",
                "zygosity": zyg,
                "subject_a": f"sub-{i}a",
                "subject_b": f"sub-{i}b",
                "label": 1 if zyg == "MZ" else 0,
            }
        )
    return pd.DataFrame(rows)


def test_family_stratified_kfold_on_reset_indexed_pairs():
    """Shuffle must work on pairs_df after reset_index (read-only index views)."""
    pairs_df = _sample_pairs_df().reset_index(drop=True)
    splits = list(
        family_stratified_kfold(pairs_df, n_splits=5, shuffle=True, seed=42)
    )
    assert len(splits) == 5
    all_val = set()
    for _tr, va in splits:
        assert len(va) > 0
        all_val.update(va.tolist())
    assert all_val == set(range(len(pairs_df)))


def test_assign_fold_membership_on_reset_indexed_pairs():
    pairs_df = _sample_pairs_df().reset_index(drop=True)
    assignments = assign_fold_membership(pairs_df, n_splits=5, shuffle=True, seed=7)
    assert len(assignments) == len(pairs_df)
    assert set(assignments.tolist()).issubset({0, 1, 2, 3, 4})


def test_family_stratified_kfold_honours_preassigned_fold():
    pairs_df = _sample_pairs_df()
    pairs_df["fold"] = [i % 5 for i in range(len(pairs_df))]
    splits = list(family_stratified_kfold(pairs_df, n_splits=5, seed=999))
    for fold, (_train, val) in enumerate(splits):
        assert set(val.tolist()) == set(
            pairs_df.index[pairs_df["fold"] == fold].tolist()
        )
