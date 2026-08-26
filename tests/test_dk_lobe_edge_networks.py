"""Unit tests for DK lobe mapping and edge-network ranking helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from analysis.analyze_edge_heritability import (
    aggregate_edge_scores_across_groups,
    landmark_edges_from_df,
    select_top_edges,
)
from src.preprocessing.desikan_atlas import (
    DK_LOBE_COLORS,
    DK_LOBE_LABELS,
    DK_NUM_HEMISPHERE_REGIONS,
    DK_REGION_NAMES,
    DK_STEM_TO_LOBE,
    dk_lobe_color_for_region,
    dk_lobe_for_region,
    dk_stem_from_name,
)


def test_dk_stem_to_lobe_covers_all_34_stems():
    stems = set()
    for name in DK_REGION_NAMES:
        stem = dk_stem_from_name(name)
        assert stem is not None
        stems.add(stem)
    assert len(stems) == DK_NUM_HEMISPHERE_REGIONS
    assert set(DK_STEM_TO_LOBE) == stems
    for stem in stems:
        assert dk_lobe_for_region(stem) in DK_LOBE_COLORS
        assert dk_lobe_for_region(f"ctx-lh-{stem}") == DK_STEM_TO_LOBE[stem]
        assert dk_lobe_for_region(f"lh-{stem}") == DK_STEM_TO_LOBE[stem]


def test_lobe_palette_and_labels():
    assert set(DK_LOBE_COLORS) == set(DK_LOBE_LABELS)
    assert DK_LOBE_COLORS["frontal"] == "#4C72B0"
    assert DK_LOBE_COLORS["temporal"] == "#55A868"
    assert DK_LOBE_COLORS["parietal"] == "#DD8452"
    assert DK_LOBE_COLORS["occipital"] == "#8172B3"
    assert DK_LOBE_COLORS["cingulate_insula"] == "#C44E52"
    assert dk_lobe_color_for_region("ctx-lh-insula") == "#C44E52"
    assert dk_lobe_color_for_region("ctx-rh-cuneus") == "#8172B3"


def test_select_top_edges_ranking():
    edges = [
        ("a", "b", 0.1),
        ("c", "d", 0.9),
        ("e", "f", float("nan")),
        ("g", "h", 0.5),
    ]
    top = select_top_edges(edges, top_k=2)
    assert len(top) == 2
    assert top[0][:2] == ("c", "d")
    assert top[1][:2] == ("g", "h")


def test_landmark_edges_and_aggregate():
    df = pd.DataFrame(
        [
            {
                "age_group": "50–65 years",
                "node_u": "ctx-lh-cuneus",
                "node_v": "ctx-lh-insula",
                "edge_id": "lh-cuneus–lh-insula",
                "r_mz": 0.8,
                "r_dz": 0.4,
                "h2_edge": 0.8,
            },
            {
                "age_group": "65–80 years",
                "node_u": "ctx-lh-cuneus",
                "node_v": "ctx-lh-insula",
                "edge_id": "lh-cuneus–lh-insula",
                "r_mz": 0.6,
                "r_dz": 0.2,
                "h2_edge": 0.8,
            },
            {
                "age_group": "50–65 years",
                "node_u": "ctx-lh-unknown",
                "node_v": "ctx-lh-cuneus",
                "edge_id": "lh-unknown–lh-cuneus",
                "r_mz": 0.99,
                "r_dz": 0.99,
                "h2_edge": 0.0,
            },
        ]
    )
    nodes, edges = landmark_edges_from_df(df, weight_col="h2_edge")
    assert "lh-cuneus" in nodes
    assert any(u == "lh-cuneus" and v == "lh-insula" for u, v, _ in edges)
    # Non-landmark edge dropped
    assert not any("unknown" in u or "unknown" in v for u, v, _ in edges)

    mz = aggregate_edge_scores_across_groups(df, weight_col="r_mz")
    row = mz.loc[mz["edge_id"] == "lh-cuneus–lh-insula"].iloc[0]
    assert row["r_mz"] == pytest.approx(0.7)


def test_batch_stratum_job_listing():
    from pathlib import Path

    import importlib.util

    mod_path = Path(__file__).resolve().parents[1] / "scripts" / "run_strata_edge_heritability.py"
    spec = importlib.util.spec_from_file_location("run_strata_edge_heritability", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    jobs = mod.list_stratum_jobs(
        sensitivity_dir=Path("/tmp/sens"),
        discordance_dir=Path("/tmp/disc"),
        out_root=Path("/tmp/out"),
    )
    assert len(jobs) == 18
    assert len(mod.ALL_STRATA) == 18
    names = [j["name"] for j in jobs]
    assert "bmi_healthy" in names
    assert "activity_disc_high" in names
    disc = next(j for j in jobs if j["name"] == "bmi_disc_mid")
    assert Path(disc["pairs_csv"]) == Path("/tmp/disc/bmi_disc_mid.csv")
