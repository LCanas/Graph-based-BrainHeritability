"""Unit tests for demographic sensitivity stratum slicing and metric aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.analysis.sensitivity_strata import (
    ALL_STRATA,
    DISCORDANCE_STRATA,
    DemographicsLookup,
    assign_activity_discordance,
    assign_activity_stratum,
    assign_age_stratum,
    assign_bmi_discordance,
    assign_bmi_stratum,
    assign_edu_discordance,
    assign_edu_stratum,
    build_master_summary,
    extract_stratum_metrics,
    filter_folds_by_min_pairs,
    format_discordance_markdown,
    format_results_markdown,
    pair_delta_activity,
    pair_delta_bmi,
    pair_delta_edu,
    raw_ipaq_category,
    slice_pairs_by_discordance,
    slice_pairs_by_strata,
    validate_pairs_df,
)
from src.preprocessing.comorbidity_graph import clean_comorbidity_scalar


@pytest.mark.parametrize(
    "age,expected",
    [
        (49.9, None),
        (50.0, "age_50_65"),
        (64.99, "age_50_65"),
        (65.0, "age_65_80"),
        (79.99, "age_65_80"),
        (80.0, "age_80_above"),
        (95.0, "age_80_above"),
        (None, None),
    ],
)
def test_assign_age_stratum_boundaries(age, expected):
    assert assign_age_stratum(age) == expected


@pytest.mark.parametrize(
    "edu,expected",
    [
        (0, None),
        (9, None),
        (999906.0, None),
        (1, "edu_low"),
        (3, "edu_low"),
        (4, "edu_mid"),
        (6, "edu_mid"),
        (7, "edu_high"),
        (8, "edu_high"),
        (None, None),
    ],
)
def test_assign_edu_stratum_boundaries(edu, expected):
    assert assign_edu_stratum(edu) == expected


def _pairs_row(subject_a: str, subject_b: str = "other") -> dict:
    return {
        "family_id": 1,
        "subject_a": subject_a,
        "subject_b": subject_b,
        "zygosity": "MZ",
        "label": 0,
    }


def test_slice_uses_twin_a_only():
    pairs_df = pd.DataFrame(
        [
            _pairs_row("young_in_bracket", "old_outside"),
            _pairs_row("old_outside", "young_in_bracket"),
        ]
    )
    lookup = DemographicsLookup(
        ages={
            "young_in_bracket": 55.0,
            "old_outside": 85.0,
        },
        education={},
    )
    slices = slice_pairs_by_strata(pairs_df, lookup, min_pairs=1, strata=["age_50_65"])
    assert slices["age_50_65"].n_pairs == 1
    assert slices["age_50_65"].pairs_df.iloc[0]["subject_a"] == "young_in_bracket"


def test_min_pairs_skip():
    rows = [_pairs_row(f"s{i}") for i in range(9)]
    pairs_df = pd.DataFrame(rows)
    lookup = DemographicsLookup(
        ages={f"s{i}": 55.0 for i in range(9)},
        education={},
    )
    slices = slice_pairs_by_strata(pairs_df, lookup, min_pairs=10, strata=["age_50_65"])
    slc = slices["age_50_65"]
    assert slc.n_pairs == 9
    assert slc.status == "skipped"
    assert slc.skipped_reason is not None


def test_validate_pairs_df_missing_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        validate_pairs_df(pd.DataFrame({"subject_a": ["a"]}))


def test_extract_stratum_metrics_from_mock_json(tmp_path: Path):
    eval_path = tmp_path / "metrics_summary.json"
    eval_path.write_text(
        json.dumps(
            {
                "aggregate": {
                    "h2": {"mean": 0.42, "std": 0.1, "median": 0.40, "iqr": 0.08},
                    "distance_gap": {"mean": 0.18, "std": 0.02, "median": 0.17, "iqr": 0.03},
                    "auc": {"mean": 0.67, "std": 0.03, "median": 0.66, "iqr": 0.04},
                }
            }
        )
    )
    atlas_path = tmp_path / "heritability_regions_summary.json"
    atlas_path.write_text(
        json.dumps(
            {
                "regions": [
                    {"index": 0, "name": "ctx-lh-a", "H": 0.2},
                    {"index": 1, "name": "ctx-rh-b", "H": 0.9},
                    {"index": 2, "name": "ctx-lh-c", "H": 0.5},
                ]
            }
        )
    )
    out = extract_stratum_metrics(eval_path, atlas_path)
    assert out["metrics"]["h2"] == pytest.approx(0.42)
    assert out["metrics"]["h2_median"] == pytest.approx(0.40)
    assert out["metrics"]["h2_iqr"] == pytest.approx(0.08)
    assert out["metrics"]["distance_gap"] == pytest.approx(0.18)
    assert out["metrics"]["auc"] == pytest.approx(0.67)
    assert [r["name"] for r in out["top_regions"]] == [
        "ctx-rh-b",
        "ctx-lh-c",
        "ctx-lh-a",
    ]


def test_format_results_markdown():
    master = build_master_summary(
        {
            "age_50_65": {
                "n_pairs": 100,
                "status": "completed",
                "metrics": {"h2": 0.3, "distance_gap": 0.1, "auc": 0.65},
                "top_regions": [{"short_name": "entorhinal", "H": 0.8}],
            }
        },
        champion_config={"model": "test"},
    )
    md = format_results_markdown(master)
    assert "age_50_65" in md
    assert "0.300" in md
    assert "entorhinal" in md


def test_all_strata_count():
    assert len(ALL_STRATA) == 14


@pytest.mark.parametrize(
    "bmi,expected",
    [
        (17.9, "bmi_underweight"),
        (18.5, "bmi_healthy"),
        (24.9, "bmi_healthy"),
        (25.0, "bmi_overweight"),
        (35.0, "bmi_obese_class_1_2"),
        (40.0, "bmi_obese_class_3"),
        (None, None),
    ],
)
def test_assign_bmi_stratum_boundaries(bmi, expected):
    assert assign_bmi_stratum(bmi) == expected


def test_ipaq_graph_fill_decoupled_from_activity_stratum():
    assert clean_comorbidity_scalar(None, "ipaqscore") == 0.0
    assert raw_ipaq_category(None) is None
    assert assign_activity_stratum(raw_ipaq_category(None)) is None


def test_format_results_markdown_includes_median_iqr():
    master = build_master_summary(
        {
            "bmi_healthy": {
                "n_pairs": 50,
                "status": "completed",
                "metrics": {
                    "h2": 0.3,
                    "h2_median": 0.28,
                    "h2_iqr": 0.05,
                    "distance_gap": 0.1,
                    "auc": 0.65,
                },
                "top_regions": [],
            }
        },
        champion_config={"model": "test"},
    )
    md = format_results_markdown(master)
    assert "h² med" in md
    assert "0.280" in md


def test_comorb_sensitivity_strata_excludes_sparse_bmi():
    from src.analysis.sensitivity_strata import COMORB_SENSITIVITY_STRATA

    assert len(COMORB_SENSITIVITY_STRATA) == 12
    assert "bmi_underweight" not in COMORB_SENSITIVITY_STRATA
    assert "bmi_obese_class_3" not in COMORB_SENSITIVITY_STRATA
    assert "bmi_healthy" in COMORB_SENSITIVITY_STRATA
    assert "bmi_obese_class_1_2" in COMORB_SENSITIVITY_STRATA


def test_extract_stratum_metrics_dual_head_fields(tmp_path: Path):
    eval_path = tmp_path / "metrics_summary.json"
    eval_path.write_text(
        json.dumps(
            {
                "aggregate": {
                    "h2": {"mean": 0.42, "median": 0.40, "iqr": 0.08},
                    "distance_gap": {"mean": 0.18, "median": 0.17, "iqr": 0.03},
                    "auc": {"mean": 0.67, "median": 0.66, "iqr": 0.04},
                    "zygosity_auc": {"mean": 0.71, "median": 0.70, "iqr": 0.05},
                    "zygosity_accuracy": {"mean": 0.62, "median": 0.61, "iqr": 0.02},
                    "kinship_auc": {"mean": 0.80, "median": 0.79, "iqr": 0.06},
                    "kinship_accuracy": {"mean": 0.74, "median": 0.73, "iqr": 0.03},
                }
            }
        )
    )
    out = extract_stratum_metrics(eval_path, None)
    assert out["metrics"]["zygosity_auc"] == pytest.approx(0.71)
    assert out["metrics"]["zygosity_auc_median"] == pytest.approx(0.70)
    assert out["metrics"]["kinship_accuracy"] == pytest.approx(0.74)
    assert out["metrics"]["kinship_auc_iqr"] == pytest.approx(0.06)


# ---------------------------------------------------------------------------
# Pairwise environmental discordance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "delta,expected",
    [
        (0, "activity_disc_low"),
        (0.0, "activity_disc_low"),
        (1, "activity_disc_mid"),
        (2, "activity_disc_high"),
        (3, "activity_disc_high"),
        (None, None),
    ],
)
def test_assign_activity_discordance(delta, expected):
    assert assign_activity_discordance(delta) == expected


@pytest.mark.parametrize(
    "delta,expected",
    [
        (0.0, "bmi_disc_low"),
        (1.99, "bmi_disc_low"),
        (2.0, "bmi_disc_mid"),
        (4.99, "bmi_disc_mid"),
        (5.0, "bmi_disc_high"),
        (12.0, "bmi_disc_high"),
        (None, None),
    ],
)
def test_assign_bmi_discordance(delta, expected):
    assert assign_bmi_discordance(delta) == expected


@pytest.mark.parametrize(
    "delta,expected",
    [
        (0, "edu_disc_low"),
        (1, "edu_disc_mid"),
        (2, "edu_disc_mid"),
        (3, "edu_disc_high"),
        (7, "edu_disc_high"),
        (None, None),
    ],
)
def test_assign_edu_discordance(delta, expected):
    assert assign_edu_discordance(delta) == expected


def test_pair_delta_missing_either_twin():
    assert pair_delta_activity(1, None) is None
    assert pair_delta_activity(None, 2) is None
    assert pair_delta_bmi(25.0, None) is None
    assert pair_delta_edu(None, 4.0) is None
    assert pair_delta_activity(1, 3) == pytest.approx(2.0)
    assert pair_delta_bmi(22.0, 27.5) == pytest.approx(5.5)
    assert pair_delta_edu(2.0, 7.0) == pytest.approx(5.0)


def test_slice_pairs_by_discordance_bins_and_missing():
    pairs_df = pd.DataFrame(
        [
            {
                "family_id": 1,
                "subject_a": "a1",
                "subject_b": "b1",
                "zygosity": "MZ",
                "label": 0,
            },
            {
                "family_id": 2,
                "subject_a": "a2",
                "subject_b": "b2",
                "zygosity": "DZ",
                "label": 1,
            },
            {
                "family_id": 3,
                "subject_a": "a3",
                "subject_b": "b3",
                "zygosity": "MZ",
                "label": 0,
            },
            {
                "family_id": 4,
                "subject_a": "a4",
                "subject_b": "b4",
                "zygosity": "DZ",
                "label": 1,
            },
        ]
    )
    lookup = DemographicsLookup(
        ages={},
        education={
            "a1": 2.0,
            "b1": 2.0,  # Δ=0 low
            "a2": 2.0,
            "b2": 4.0,  # Δ=2 mid
            "a3": 1.0,
            "b3": 8.0,  # Δ=7 high
            # a4/b4 education missing → excluded
        },
        bmi={
            "a1": 22.0,
            "b1": 22.5,  # Δ=0.5 low
            "a2": 22.0,
            "b2": 25.0,  # Δ=3 mid
            "a3": 20.0,
            "b3": 30.0,  # Δ=10 high
            "a4": 24.0,
            # b4 missing BMI → excluded from BMI bins
        },
        ipaq_category={
            "a1": 1,
            "b1": 1,  # Δ=0 low
            "a2": 1,
            "b2": 2,  # Δ=1 mid
            "a3": 1,
            "b3": 3,  # Δ=2 high
            "a4": 2,
            # b4 missing IPAQ → excluded
        },
    )
    slices = slice_pairs_by_discordance(pairs_df, lookup, min_pairs=1)
    assert slices["edu_disc_low"].n_pairs == 1
    assert slices["edu_disc_mid"].n_pairs == 1
    assert slices["edu_disc_high"].n_pairs == 1
    assert slices["bmi_disc_low"].n_pairs == 1
    assert slices["bmi_disc_mid"].n_pairs == 1
    assert slices["bmi_disc_high"].n_pairs == 1
    assert slices["activity_disc_low"].n_pairs == 1
    assert slices["activity_disc_mid"].n_pairs == 1
    assert slices["activity_disc_high"].n_pairs == 1
    # Missing co-twin phenotype must not land in any bin for that phenotype
    edu_subjects = set()
    for name in ("edu_disc_low", "edu_disc_mid", "edu_disc_high"):
        edu_subjects |= set(slices[name].pairs_df["subject_a"])
    assert "a4" not in edu_subjects


def test_slice_pairs_by_discordance_min_pairs_skip():
    pairs_df = pd.DataFrame(
        [
            {
                "family_id": i,
                "subject_a": f"a{i}",
                "subject_b": f"b{i}",
                "zygosity": "MZ",
                "label": 0,
            }
            for i in range(3)
        ]
    )
    lookup = DemographicsLookup(
        ages={},
        education={f"a{i}": 2.0 for i in range(3)} | {f"b{i}": 2.0 for i in range(3)},
        bmi={},
        ipaq_category={},
    )
    slices = slice_pairs_by_discordance(
        pairs_df, lookup, min_pairs=5, strata=["edu_disc_low"]
    )
    assert slices["edu_disc_low"].n_pairs == 3
    assert slices["edu_disc_low"].status == "skipped"


def test_filter_folds_by_min_pairs():
    per_fold = [
        {"fold": 0, "n_val_pairs": 10, "zygosity_auc": 0.7, "heritability": {"h2": 0.4}},
        {"fold": 1, "n_val_pairs": 3, "zygosity_auc": 0.9, "heritability": {"h2": 0.9}},
        {"fold": 2, "n_val_pairs": 8, "zygosity_auc": 0.6, "heritability": {"h2": 0.3}},
    ]
    kept = filter_folds_by_min_pairs(per_fold, min_fold_pairs=5)
    assert [r["fold"] for r in kept] == [0, 2]


def test_extract_stratum_metrics_fold_filter(tmp_path: Path):
    eval_path = tmp_path / "metrics_summary.json"
    eval_path.write_text(
        json.dumps(
            {
                "aggregate": {
                    "h2": {"mean": 0.99, "std": 0.0, "median": 0.99, "iqr": 0.0},
                    "zygosity_auc": {
                        "mean": 0.99,
                        "std": 0.0,
                        "median": 0.99,
                        "iqr": 0.0,
                    },
                    "distance_gap": {"mean": 0.1, "std": 0.0, "median": 0.1, "iqr": 0.0},
                    "auc": {"mean": 0.5, "std": 0.0, "median": 0.5, "iqr": 0.0},
                    "zygosity_accuracy": {
                        "mean": 0.5,
                        "std": 0.0,
                        "median": 0.5,
                        "iqr": 0.0,
                    },
                    "kinship_auc": {
                        "mean": 0.5,
                        "std": 0.0,
                        "median": 0.5,
                        "iqr": 0.0,
                    },
                    "kinship_accuracy": {
                        "mean": 0.5,
                        "std": 0.0,
                        "median": 0.5,
                        "iqr": 0.0,
                    },
                },
                "per_fold": [
                    {
                        "fold": 0,
                        "n_val_pairs": 10,
                        "zygosity_auc": 0.70,
                        "zygosity_accuracy": 0.6,
                        "kinship_auc": 0.8,
                        "kinship_accuracy": 0.7,
                        "auc": 0.65,
                        "heritability": {"h2": 0.40},
                        "separation_metrics": {"distance_gap": 0.12},
                    },
                    {
                        "fold": 1,
                        "n_val_pairs": 2,
                        "zygosity_auc": 0.99,
                        "zygosity_accuracy": 0.99,
                        "kinship_auc": 0.99,
                        "kinship_accuracy": 0.99,
                        "auc": 0.99,
                        "heritability": {"h2": 0.99},
                        "separation_metrics": {"distance_gap": 0.99},
                    },
                    {
                        "fold": 2,
                        "n_val_pairs": 12,
                        "zygosity_auc": 0.60,
                        "zygosity_accuracy": 0.55,
                        "kinship_auc": 0.75,
                        "kinship_accuracy": 0.65,
                        "auc": 0.55,
                        "heritability": {"h2": 0.30},
                        "separation_metrics": {"distance_gap": 0.10},
                    },
                ],
            }
        )
    )
    out = extract_stratum_metrics(eval_path, None, min_fold_pairs=5)
    assert out["fold_filter"]["n_folds_kept"] == 2
    assert out["metrics"]["zygosity_auc"] == pytest.approx(0.65)
    assert out["metrics"]["h2"] == pytest.approx(0.35)
    assert out["metrics"]["zygosity_auc_std"] == pytest.approx(0.05)


def test_format_discordance_markdown():
    master = build_master_summary(
        {
            "activity_disc_high": {
                "n_pairs": 40,
                "status": "completed",
                "metrics": {
                    "zygosity_auc": 0.72,
                    "zygosity_auc_std": 0.03,
                    "h2": 0.41,
                    "h2_std": 0.05,
                },
            }
        }
    )
    md = format_discordance_markdown(master)
    assert "activity_disc_high" in md
    assert "0.720 ± 0.030" in md
    assert "0.410 ± 0.050" in md


def test_discordance_strata_count():
    assert len(DISCORDANCE_STRATA) == 9
