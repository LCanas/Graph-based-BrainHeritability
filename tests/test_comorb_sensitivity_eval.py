"""Tests for dual-head eval metrics and comorb sensitivity footprint checks."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.analysis.dual_head_metrics import dual_head_metrics_from_logits
from scripts.evaluate_sensitivity_comorb import (
    _paths_for_stratum,
    require_json_footprint,
)


def test_zygosity_auc_masks_unrel_kinship_keeps_all():
    # Batch: MZ, DZ, UNREL (kinship 1, 1, 0).
    # Zygosity logits strongly prefer true classes for twins; UNREL has junk zyg label -1.
    zyg_logits = torch.tensor(
        [
            [0.0, 5.0],  # MZ
            [5.0, 0.0],  # DZ
            [0.0, 5.0],  # UNREL — must be excluded from zygosity metrics
        ],
        dtype=torch.float32,
    )
    kin_logits = torch.tensor(
        [
            [0.0, 4.0],  # twin
            [0.0, 4.0],  # twin
            [4.0, 0.0],  # UNREL
        ],
        dtype=torch.float32,
    )
    zyg_y = torch.tensor([1, 0, -1], dtype=torch.long)
    kin_y = torch.tensor([1, 1, 0], dtype=torch.long)

    metrics = dual_head_metrics_from_logits(zyg_logits, kin_logits, zyg_y, kin_y)

    assert metrics["n_zygosity"] == pytest.approx(2.0)
    assert metrics["n_kinship"] == pytest.approx(3.0)
    assert metrics["zygosity_accuracy"] == pytest.approx(1.0)
    assert metrics["kinship_accuracy"] == pytest.approx(1.0)
    assert metrics["zygosity_auc"] == pytest.approx(1.0)
    assert metrics["kinship_auc"] == pytest.approx(1.0)


def test_zygosity_mask_uses_kinship_label_zero():
    """Explicit kinship_label == 0 rows are dropped even if zygosity_label >= 0."""
    zyg_logits = torch.tensor(
        [
            [0.0, 3.0],
            [3.0, 0.0],
            [0.0, 3.0],  # would look like MZ but kinship says UNREL
        ],
        dtype=torch.float32,
    )
    kin_logits = torch.zeros(3, 2)
    zyg_y = torch.tensor([1, 0, 1], dtype=torch.long)
    kin_y = torch.tensor([1, 1, 0], dtype=torch.long)

    metrics = dual_head_metrics_from_logits(zyg_logits, kin_logits, zyg_y, kin_y)
    assert metrics["n_zygosity"] == pytest.approx(2.0)


def test_require_json_footprint_ok(tmp_path: Path):
    path = tmp_path / "metrics_summary.json"
    path.write_text("{}")
    assert require_json_footprint(path, stratum="age_50_65") == path


def test_require_json_footprint_missing(tmp_path: Path):
    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError, match="stratum age_50_65"):
        require_json_footprint(missing, stratum="age_50_65")


def test_paths_for_stratum_preserves_default_comorb_prefix(tmp_path: Path):
    paths = _paths_for_stratum(
        "age_50_65",
        tmp_path / "pairs.csv",
        tmp_path / "runs",
        tmp_path / "maps",
        population_run_dir=tmp_path / "population",
    )
    assert paths["eval_dir"] == (
        tmp_path / "runs/sensitivity_eval_only/comorb_age_50_65/eval"
    )
    assert paths["map_dir"] == (
        tmp_path / "maps/sensitivity_eval_only/comorb_age_50_65"
    )


def test_paths_for_stratum_isolates_upgraded_outputs(tmp_path: Path):
    paths = _paths_for_stratum(
        "bmi_healthy",
        tmp_path / "pairs.csv",
        tmp_path / "runs",
        tmp_path / "maps",
        population_run_dir=tmp_path / "upgraded_checkpoints",
        output_prefix="upgraded",
    )
    assert paths["run_dir"] == tmp_path / "upgraded_checkpoints"
    assert paths["eval_json"] == (
        tmp_path
        / "runs/sensitivity_eval_only/upgraded_bmi_healthy/eval/metrics_summary.json"
    )
    assert paths["atlas_json"] == (
        tmp_path
        / "maps/sensitivity_eval_only/upgraded_bmi_healthy/heritability_regions_summary.json"
    )
