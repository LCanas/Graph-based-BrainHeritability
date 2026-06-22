"""Tests for classical structural Falconer baseline."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from scripts.baseline_structural_heritability import (
    STRUCTURAL_CHANNELS,
    compute_baseline_structural_h2,
)


def _write_cohort(tmp_path, rng: np.random.Generator, *, n_mz: int = 5, n_dz: int = 5):
    subjects = tmp_path / "subjects"
    subjects.mkdir(parents=True)
    rows = []
    for i in range(n_mz):
        fam = f"FAM_MZ_{i:03d}"
        for tid, suffix in (("a", "001"), ("b", "002")):
            sid = f"sub-mz-{i}-{suffix}"
            base = rng.standard_normal((68, 6)).astype(np.float32)
            torch.save(Data(x=torch.from_numpy(base)), subjects / f"{sid}.pt")
        rows.append(
            {
                "family_id": fam,
                "subject_a": f"sub-mz-{i}-001",
                "subject_b": f"sub-mz-{i}-002",
                "zygosity": "MZ",
            }
        )
    for i in range(n_dz):
        fam = f"FAM_DZ_{i:03d}"
        for tid, suffix in (("a", "001"), ("b", "002")):
            sid = f"sub-dz-{i}-{suffix}"
            base = rng.standard_normal((68, 6)).astype(np.float32)
            torch.save(Data(x=torch.from_numpy(base)), subjects / f"{sid}.pt")
        rows.append(
            {
                "family_id": fam,
                "subject_a": f"sub-dz-{i}-001",
                "subject_b": f"sub-dz-{i}-002",
                "zygosity": "DZ",
            }
        )
    return rows


def test_compute_baseline_structural_h2_runs(tmp_path):
    rng = np.random.default_rng(0)
    pair_rows = _write_cohort(tmp_path, rng)
    out = compute_baseline_structural_h2(tmp_path, pair_rows)
    assert out["n_mz_pairs"] == 5
    assert out["n_dz_pairs"] == 5
    assert set(out["per_channel"]) == set(STRUCTURAL_CHANNELS)
    for ch in STRUCTURAL_CHANNELS:
        assert 0.0 <= out["per_channel"][ch]["mean_h2"] <= 1.0
