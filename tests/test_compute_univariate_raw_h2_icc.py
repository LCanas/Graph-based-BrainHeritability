"""Tests for univariate raw Falconer h² / ICC baseline script."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from scripts.compute_univariate_raw_h2_icc import (
    build_parcel_table,
    correlation_summary,
    icc_one_way_11,
    load_gnn_h_by_region,
)


def _write_morphology_cohort(
    tmp_path,
    rng: np.random.Generator,
    *,
    n_mz: int = 8,
    n_dz: int = 8,
    genetic_scale: float = 0.6,
) -> list[dict]:
    subjects = tmp_path / "subjects"
    subjects.mkdir(parents=True)
    rows: list[dict] = []

    def _save_pair(
        sid_a: str,
        sid_b: str,
        shared: np.ndarray,
        *,
        same_genotype: bool,
    ) -> None:
        noise_a = rng.standard_normal((68, 2)).astype(np.float32) * (1.0 - genetic_scale)
        noise_b = rng.standard_normal((68, 2)).astype(np.float32) * (1.0 - genetic_scale)
        if same_genotype:
            xa = shared + noise_a
            xb = shared + noise_b
        else:
            half = shared * 0.5
            xa = half + noise_a
            xb = half + noise_b
        torch.save(Data(x=torch.from_numpy(xa)), subjects / f"{sid_a}.pt")
        torch.save(Data(x=torch.from_numpy(xb)), subjects / f"{sid_b}.pt")

    for i in range(n_mz):
        shared = rng.standard_normal((68, 2)).astype(np.float32) * genetic_scale
        sid_a, sid_b = f"sub-mz-{i}-a", f"sub-mz-{i}-b"
        _save_pair(sid_a, sid_b, shared, same_genotype=True)
        rows.append(
            {
                "family_id": f"FAM_MZ_{i:03d}",
                "subject_a": sid_a,
                "subject_b": sid_b,
                "zygosity": "MZ",
            }
        )
    for i in range(n_dz):
        shared = rng.standard_normal((68, 2)).astype(np.float32) * genetic_scale
        sid_a, sid_b = f"sub-dz-{i}-a", f"sub-dz-{i}-b"
        _save_pair(sid_a, sid_b, shared, same_genotype=False)
        rows.append(
            {
                "family_id": f"FAM_DZ_{i:03d}",
                "subject_a": sid_a,
                "subject_b": sid_b,
                "zygosity": "DZ",
            }
        )
    return rows


def _write_gnn_atlas(tmp_path, h_values: np.ndarray) -> dict[str, float]:
    from src.preprocessing.desikan_atlas import DK_REGION_NAMES

    regions = [
        {"index": i, "name": name, "H": float(h_values[i])}
        for i, name in enumerate(DK_REGION_NAMES)
    ]
    path = tmp_path / "heritability_regions_summary.json"
    path.write_text(json.dumps({"regions": regions}))
    return load_gnn_h_by_region(path)


def test_icc_one_way_11_perfect_agreement():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert icc_one_way_11(x, x) == pytest.approx(1.0, abs=1e-6)


def test_build_parcel_table_columns_and_bounds(tmp_path):
    rng = np.random.default_rng(42)
    pair_rows = _write_morphology_cohort(tmp_path, rng)
    gnn_h = _write_gnn_atlas(tmp_path, rng.random(68))

    from scripts.baseline_structural_heritability import _load_node_features

    features = {
        sid: _load_node_features(tmp_path / "subjects", sid, ("CT", "SA"))
        for row in pair_rows
        for sid in (row["subject_a"], row["subject_b"])
    }
    df = build_parcel_table(pair_rows, features, gnn_h)

    expected_cols = [
        "parcel_name",
        "lobe",
        "icc_mz_ct",
        "icc_dz_ct",
        "h2_raw_ct",
        "icc_mz_sa",
        "icc_dz_sa",
        "h2_raw_sa",
        "mean_h2_raw",
        "gnn_H_score",
    ]
    assert list(df.columns) == expected_cols
    assert len(df) == 68
    for col in ("h2_raw_ct", "h2_raw_sa", "mean_h2_raw"):
        assert df[col].between(0.0, 1.0).all()
    assert df["gnn_H_score"].notna().all()


def test_correlation_summary_returns_finite_stats(tmp_path):
    df = pd.DataFrame(
        {
            "mean_h2_raw": np.linspace(0.1, 0.9, 68),
            "gnn_H_score": np.linspace(0.2, 0.8, 68) + np.random.default_rng(0).normal(
                0, 0.05, 68
            ),
        }
    )
    corr = correlation_summary(df)
    assert corr["n"] == 68.0
    assert np.isfinite(corr["spearman_rho"])
    assert np.isfinite(corr["pearson_r"])
