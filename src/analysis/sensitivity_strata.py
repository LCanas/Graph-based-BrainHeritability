"""Demographic stratum slicing and sensitivity-analysis metric aggregation."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.analysis.metrics_aggregate import aggregate_numeric
from src.data.clinical_codebook import ClinicalCodebook, load_clinical_codebook
from src.data.registry import load_registry_index, resolve_subject_registry_row

logger = logging.getLogger(__name__)

AGE_STRATA: dict[str, tuple[float, float | None]] = {
    "age_50_65": (50.0, 65.0),
    "age_65_80": (65.0, 80.0),
    "age_80_above": (80.0, None),
}
EDU_STRATA: dict[str, tuple[int, int]] = {
    "edu_low": (1, 3),
    "edu_mid": (4, 6),
    "edu_high": (7, 8),
}
BMI_STRATA: dict[str, tuple[float | None, float | None]] = {
    "bmi_underweight": (None, 18.5),
    "bmi_healthy": (18.5, 25.0),
    "bmi_overweight": (25.0, 30.0),
    "bmi_obese_class_1_2": (30.0, 40.0),
    "bmi_obese_class_3": (40.0, None),
}
ACTIVITY_STRATA: dict[str, int] = {
    "activity_low": 1,
    "activity_moderate": 2,
    "activity_high": 3,
}
ALL_STRATA: tuple[str, ...] = (
    tuple(AGE_STRATA)
    + tuple(EDU_STRATA)
    + tuple(BMI_STRATA)
    + tuple(ACTIVITY_STRATA)
)

# Eval-only comorb multitask sensitivity: skip sparse BMI bins.
COMORB_SENSITIVITY_STRATA: tuple[str, ...] = (
    "age_50_65",
    "age_65_80",
    "age_80_above",
    "edu_low",
    "edu_mid",
    "edu_high",
    "bmi_healthy",
    "bmi_overweight",
    "bmi_obese_class_1_2",
    "activity_low",
    "activity_moderate",
    "activity_high",
)
MIN_PAIRS_DEFAULT = 10
MIN_PAIRS_DISCORDANCE_DEFAULT = 5
MIN_FOLD_PAIRS_DEFAULT = 5

# Pairwise environmental discordance bins (Δ = |phenotype_A − phenotype_B|).
ACTIVITY_DISCORDANCE_STRATA: tuple[str, ...] = (
    "activity_disc_low",
    "activity_disc_mid",
    "activity_disc_high",
)
BMI_DISCORDANCE_STRATA: tuple[str, ...] = (
    "bmi_disc_low",
    "bmi_disc_mid",
    "bmi_disc_high",
)
EDU_DISCORDANCE_STRATA: tuple[str, ...] = (
    "edu_disc_low",
    "edu_disc_mid",
    "edu_disc_high",
)
DISCORDANCE_STRATA: tuple[str, ...] = (
    ACTIVITY_DISCORDANCE_STRATA
    + BMI_DISCORDANCE_STRATA
    + EDU_DISCORDANCE_STRATA
)

REQUIRED_PAIR_COLUMNS = ("family_id", "subject_a", "subject_b", "zygosity", "label")


@dataclass
class DemographicsLookup:
    """Subject-level demographics resolved from registry + codebook."""

    ages: dict[str, float] = field(default_factory=dict)
    education: dict[str, float] = field(default_factory=dict)
    bmi: dict[str, float] = field(default_factory=dict)
    ipaq_category: dict[str, int] = field(default_factory=dict)


@dataclass
class StratumSlice:
    """One demographic sub-cohort ready for pipeline execution."""

    name: str
    pairs_df: pd.DataFrame
    n_pairs: int
    status: str = "pending"
    skipped_reason: str | None = None


def _education_column(row: pd.Series) -> Any:
    if "education" in row.index:
        return row["education"]
    if "Education" in row.index:
        return row["Education"]
    return None


def raw_ipaq_category(raw: Any) -> int | None:
    """Map raw registry ipaqscore to {1,2,3}; None if missing/sentinel/out-of-range."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if val in (999911.0, 999906.0):
        return None
    code = int(val)
    if code in (1, 2, 3):
        return code
    return None


def load_demographics(
    registry_path: Path | str,
    codebook_path: Path | str,
    *,
    subject_ids: Iterable[str] | None = None,
) -> DemographicsLookup:
    """Build subject_id → age / education maps from registry and clinical codebook."""
    registry_index = load_registry_index(registry_path)
    codebook = load_clinical_codebook(codebook_path)
    ages: dict[str, float] = {}
    education: dict[str, float] = {}
    bmi_map: dict[str, float] = {}
    ipaq_map: dict[str, int] = {}
    ids = list(subject_ids) if subject_ids is not None else []
    if not ids:
        for row in registry_index.values():
            if "study_id" not in row.index or pd.isna(row["study_id"]):
                continue
            sid_num = int(float(row["study_id"]))
            ids.append(f"{sid_num:06d}_neuro1-brain")
    for subject_id in ids:
        row = resolve_subject_registry_row(str(subject_id), registry_index)
        if row is None:
            continue
        if "age" in row.index and not pd.isna(row["age"]):
            ages[str(subject_id)] = float(row["age"])
        if "bmi" in row.index and not pd.isna(row["bmi"]):
            bmi_val = float(row["bmi"])
            if np.isfinite(bmi_val) and bmi_val > 0:
                bmi_map[str(subject_id)] = bmi_val
        ipaq = raw_ipaq_category(row["ipaqscore"] if "ipaqscore" in row.index else None)
        if ipaq is not None:
            ipaq_map[str(subject_id)] = ipaq
        edu_ord = codebook.decode_education_ordinal(_education_column(row))
        if edu_ord is not None:
            education[str(subject_id)] = float(edu_ord)
    return DemographicsLookup(
        ages=ages,
        education=education,
        bmi=bmi_map,
        ipaq_category=ipaq_map,
    )


def build_demographics_lookup(
    pairs_df: pd.DataFrame,
    registry_path: Path | str,
    codebook_path: Path | str,
) -> DemographicsLookup:
    """Resolve demographics for all subjects appearing in a pairs table."""
    validate_pairs_df(pairs_df)
    subject_ids = set(pairs_df["subject_a"].astype(str)) | set(
        pairs_df["subject_b"].astype(str)
    )
    return load_demographics(
        registry_path,
        codebook_path,
        subject_ids=sorted(subject_ids),
    )


def lookup_age(subject_id: str, lookup: DemographicsLookup) -> float | None:
    return lookup.ages.get(subject_id)


def lookup_education(subject_id: str, lookup: DemographicsLookup) -> float | None:
    return lookup.education.get(subject_id)


def assign_age_stratum(age: float | None) -> str | None:
    """Assign age to exactly one bracket; boundaries are [low, high) except 80+."""
    if age is None or not np.isfinite(age):
        return None
    for name, (low, high) in AGE_STRATA.items():
        if high is None:
            if age >= low:
                return name
        elif low <= age < high:
            return name
    return None


def lookup_bmi(subject_id: str, lookup: DemographicsLookup) -> float | None:
    return lookup.bmi.get(subject_id)


def lookup_ipaq_category(subject_id: str, lookup: DemographicsLookup) -> int | None:
    return lookup.ipaq_category.get(subject_id)


def assign_bmi_stratum(bmi: float | None) -> str | None:
    """Assign BMI to exactly one bracket; boundaries are [low, high) except open-ended."""
    if bmi is None or not np.isfinite(bmi) or bmi <= 0:
        return None
    for name, (low, high) in BMI_STRATA.items():
        if low is None:
            if bmi < high:  # type: ignore[operator]
                return name
        elif high is None:
            if bmi >= low:
                return name
        elif low <= bmi < high:
            return name
    return None


def assign_activity_stratum(ipaq_cat: int | None) -> str | None:
    if ipaq_cat is None:
        return None
    for name, code in ACTIVITY_STRATA.items():
        if ipaq_cat == code:
            return name
    return None


def assign_edu_stratum(edu: float | None) -> str | None:
    """Assign education ordinal 1–8 to low/mid/high; None for missing/invalid."""
    if edu is None or not np.isfinite(edu):
        return None
    code = int(edu)
    for name, (low, high) in EDU_STRATA.items():
        if low <= code <= high:
            return name
    return None


def pair_delta_activity(ipaq_a: int | None, ipaq_b: int | None) -> float | None:
    """Absolute IPAQ category discordance; None if either twin is missing."""
    if ipaq_a is None or ipaq_b is None:
        return None
    return float(abs(int(ipaq_a) - int(ipaq_b)))


def pair_delta_bmi(bmi_a: float | None, bmi_b: float | None) -> float | None:
    """Absolute BMI discordance (kg/m²); None if either twin is missing."""
    if bmi_a is None or bmi_b is None:
        return None
    if not (np.isfinite(bmi_a) and np.isfinite(bmi_b)):
        return None
    return float(abs(float(bmi_a) - float(bmi_b)))


def pair_delta_edu(edu_a: float | None, edu_b: float | None) -> float | None:
    """Absolute ordinal education discordance; None if either twin is missing."""
    if edu_a is None or edu_b is None:
        return None
    if not (np.isfinite(edu_a) and np.isfinite(edu_b)):
        return None
    return float(abs(int(edu_a) - int(edu_b)))


def assign_activity_discordance(delta: float | None) -> str | None:
    """Δ=0 low, Δ=1 mid, Δ≥2 high."""
    if delta is None or not np.isfinite(delta):
        return None
    d = int(delta)
    if d == 0:
        return "activity_disc_low"
    if d == 1:
        return "activity_disc_mid"
    if d >= 2:
        return "activity_disc_high"
    return None


def assign_bmi_discordance(delta: float | None) -> str | None:
    """Δ<2 low, 2≤Δ<5 mid, Δ≥5 high."""
    if delta is None or not np.isfinite(delta):
        return None
    if delta < 2.0:
        return "bmi_disc_low"
    if delta < 5.0:
        return "bmi_disc_mid"
    return "bmi_disc_high"


def assign_edu_discordance(delta: float | None) -> str | None:
    """Δ=0 low, 1≤Δ≤2 mid, Δ≥3 high."""
    if delta is None or not np.isfinite(delta):
        return None
    d = int(delta)
    if d == 0:
        return "edu_disc_low"
    if 1 <= d <= 2:
        return "edu_disc_mid"
    if d >= 3:
        return "edu_disc_high"
    return None


def validate_pairs_df(pairs_df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_PAIR_COLUMNS if c not in pairs_df.columns]
    if missing:
        raise ValueError(f"pairs CSV missing required columns: {missing}")


def slice_pairs_by_strata(
    pairs_df: pd.DataFrame,
    lookup: DemographicsLookup,
    *,
    min_pairs: int = MIN_PAIRS_DEFAULT,
    strata: Iterable[str] | None = None,
) -> dict[str, StratumSlice]:
    """Slice pairs by Twin A demographics into independent sub-cohorts."""
    validate_pairs_df(pairs_df)
    requested = set(strata) if strata is not None else set(ALL_STRATA)
    unknown = requested - set(ALL_STRATA)
    if unknown:
        raise ValueError(f"Unknown strata: {sorted(unknown)}")

    subject_a = pairs_df["subject_a"].astype(str)
    ages_a = subject_a.map(lambda s: lookup_age(s, lookup))
    edu_a = subject_a.map(lambda s: lookup_education(s, lookup))
    bmi_a = subject_a.map(lambda s: lookup_bmi(s, lookup))
    ipaq_a = subject_a.map(lambda s: lookup_ipaq_category(s, lookup))

    out: dict[str, StratumSlice] = {}
    for name in ALL_STRATA:
        if name not in requested:
            continue
        if name in AGE_STRATA:
            mask = ages_a.map(lambda a, n=name: assign_age_stratum(a) == n)
        elif name in EDU_STRATA:
            mask = edu_a.map(lambda e, n=name: assign_edu_stratum(e) == n)
        elif name in BMI_STRATA:
            mask = bmi_a.map(lambda b, n=name: assign_bmi_stratum(b) == n)
        else:
            mask = ipaq_a.map(lambda c, n=name: assign_activity_stratum(c) == n)
        sub = pairs_df.loc[mask.fillna(False)].reset_index(drop=True)
        n_pairs = len(sub)
        if n_pairs < min_pairs:
            logger.warning(
                "Stratum %s has %d pairs (< %d); skipping execution",
                name,
                n_pairs,
                min_pairs,
            )
            out[name] = StratumSlice(
                name=name,
                pairs_df=sub,
                n_pairs=n_pairs,
                status="skipped",
                skipped_reason=f"fewer than {min_pairs} pairs",
            )
        else:
            logger.info("Stratum %s: %d pairs", name, n_pairs)
            out[name] = StratumSlice(
                name=name,
                pairs_df=sub,
                n_pairs=n_pairs,
                status="pending",
            )
    return out


def slice_pairs_by_discordance(
    pairs_df: pd.DataFrame,
    lookup: DemographicsLookup,
    *,
    min_pairs: int = MIN_PAIRS_DISCORDANCE_DEFAULT,
    strata: Iterable[str] | None = None,
) -> dict[str, StratumSlice]:
    """Slice pairs by pairwise environmental discordance into independent sub-cohorts.

    Unlike absolute Twin-A strata, both co-twins must have the phenotype; pairs with
    missing values on either side are excluded from that phenotype's bins.
    """
    validate_pairs_df(pairs_df)
    requested = set(strata) if strata is not None else set(DISCORDANCE_STRATA)
    unknown = requested - set(DISCORDANCE_STRATA)
    if unknown:
        raise ValueError(f"Unknown discordance strata: {sorted(unknown)}")

    subject_a = pairs_df["subject_a"].astype(str)
    subject_b = pairs_df["subject_b"].astype(str)
    delta_act = [
        pair_delta_activity(
            lookup_ipaq_category(a, lookup),
            lookup_ipaq_category(b, lookup),
        )
        for a, b in zip(subject_a, subject_b)
    ]
    delta_bmi = [
        pair_delta_bmi(lookup_bmi(a, lookup), lookup_bmi(b, lookup))
        for a, b in zip(subject_a, subject_b)
    ]
    delta_edu = [
        pair_delta_edu(lookup_education(a, lookup), lookup_education(b, lookup))
        for a, b in zip(subject_a, subject_b)
    ]
    act_labels = pd.Series(
        [assign_activity_discordance(d) for d in delta_act], index=pairs_df.index
    )
    bmi_labels = pd.Series(
        [assign_bmi_discordance(d) for d in delta_bmi], index=pairs_df.index
    )
    edu_labels = pd.Series(
        [assign_edu_discordance(d) for d in delta_edu], index=pairs_df.index
    )

    out: dict[str, StratumSlice] = {}
    for name in DISCORDANCE_STRATA:
        if name not in requested:
            continue
        if name in ACTIVITY_DISCORDANCE_STRATA:
            mask = act_labels == name
        elif name in BMI_DISCORDANCE_STRATA:
            mask = bmi_labels == name
        else:
            mask = edu_labels == name
        sub = pairs_df.loc[mask.fillna(False)].reset_index(drop=True)
        n_pairs = len(sub)
        if n_pairs < min_pairs:
            logger.warning(
                "Discordance stratum %s has %d pairs (< %d); skipping execution",
                name,
                n_pairs,
                min_pairs,
            )
            out[name] = StratumSlice(
                name=name,
                pairs_df=sub,
                n_pairs=n_pairs,
                status="skipped",
                skipped_reason=f"fewer than {min_pairs} pairs",
            )
        else:
            logger.info("Discordance stratum %s: %d pairs", name, n_pairs)
            out[name] = StratumSlice(
                name=name,
                pairs_df=sub,
                n_pairs=n_pairs,
                status="pending",
            )
    return out


def write_stratum_csvs(
    slices: dict[str, StratumSlice],
    output_dir: Path | str,
) -> dict[str, Path]:
    """Write non-skipped stratum pair tables to CSV files."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, slc in slices.items():
        if slc.status == "skipped" and slc.n_pairs == 0:
            continue
        path = out_dir / f"{name}.csv"
        slc.pairs_df.to_csv(path, index=False)
        paths[name] = path
        logger.info("Wrote %s (%d pairs)", path, slc.n_pairs)
    return paths


def adaptive_n_splits(n_pairs: int, requested: int = 5) -> int:
    """Reduce CV folds for small strata while keeping at least 2."""
    if n_pairs < 4:
        return 2
    return max(2, min(requested, n_pairs // 2))


def _short_region_name(name: str) -> str:
    for prefix in ("ctx-lh-", "ctx-rh-"):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def extract_stratum_metrics(
    eval_json: Path | str | None,
    atlas_json: Path | str | None,
    *,
    top_k: int = 3,
    min_fold_pairs: int | None = None,
) -> dict[str, Any]:
    """Parse eval and atlas JSON artifacts into summary metrics.

    When ``min_fold_pairs`` is set, re-aggregate zygosity_auc / h2 (and related
    keys) from ``per_fold`` after dropping folds with ``n_val_pairs`` below the
    threshold. Absolute sensitivity callers leave this as ``None``.
    """
    metric_keys = (
        "h2",
        "distance_gap",
        "auc",
        "zygosity_auc",
        "zygosity_accuracy",
        "kinship_auc",
        "kinship_accuracy",
    )
    metrics: dict[str, Any] = {}
    for key in metric_keys:
        metrics[key] = float("nan")
        metrics[f"{key}_median"] = float("nan")
        metrics[f"{key}_iqr"] = float("nan")
        metrics[f"{key}_std"] = float("nan")
    top_regions: list[dict[str, Any]] = []
    fold_filter_meta: dict[str, Any] = {}

    if eval_json is not None and Path(eval_json).is_file():
        raw = json.loads(Path(eval_json).read_text())
        agg = raw.get("aggregate", {})
        for key in metric_keys:
            block = agg.get(key, {})
            if isinstance(block, dict):
                if "mean" in block:
                    metrics[key] = float(block["mean"])
                if "median" in block:
                    metrics[f"{key}_median"] = float(block["median"])
                if "iqr" in block:
                    metrics[f"{key}_iqr"] = float(block["iqr"])
                if "std" in block:
                    metrics[f"{key}_std"] = float(block["std"])
            elif isinstance(block, (int, float)):
                metrics[key] = float(block)

        if min_fold_pairs is not None:
            filtered = filter_folds_by_min_pairs(
                raw.get("per_fold") or [],
                min_fold_pairs=min_fold_pairs,
            )
            fold_filter_meta = {
                "min_fold_pairs": min_fold_pairs,
                "n_folds_kept": len(filtered),
                "n_folds_total": len(raw.get("per_fold") or []),
            }
            if len(filtered) < 2:
                logger.warning(
                    "Fewer than 2 usable folds after n_val_pairs >= %d filter; "
                    "metrics set to NaN",
                    min_fold_pairs,
                )
                for key in metric_keys:
                    metrics[key] = float("nan")
                    metrics[f"{key}_median"] = float("nan")
                    metrics[f"{key}_iqr"] = float("nan")
                    metrics[f"{key}_std"] = float("nan")
                fold_filter_meta["insufficient_folds"] = True
            else:
                key_paths = {
                    "h2": ("heritability", "h2"),
                    "distance_gap": ("separation_metrics", "distance_gap"),
                    "auc": ("auc",),
                    "zygosity_auc": ("zygosity_auc",),
                    "zygosity_accuracy": ("zygosity_accuracy",),
                    "kinship_auc": ("kinship_auc",),
                    "kinship_accuracy": ("kinship_accuracy",),
                }
                for key, path in key_paths.items():
                    try:
                        block = aggregate_numeric(filtered, path)
                    except (KeyError, TypeError, ValueError):
                        continue
                    metrics[key] = float(block["mean"])
                    metrics[f"{key}_median"] = float(block["median"])
                    metrics[f"{key}_iqr"] = float(block["iqr"])
                    metrics[f"{key}_std"] = float(block["std"])
                fold_filter_meta["insufficient_folds"] = False

    if atlas_json is not None and Path(atlas_json).is_file():
        raw = json.loads(Path(atlas_json).read_text())
        regions = raw.get("regions", [])
        ranked = sorted(regions, key=lambda r: float(r.get("H", 0.0)), reverse=True)
        for r in ranked[:top_k]:
            top_regions.append(
                {
                    "name": str(r.get("name", "")),
                    "short_name": _short_region_name(str(r.get("name", ""))),
                    "H": float(r.get("H", 0.0)),
                    "index": int(r.get("index", -1)),
                }
            )

    out: dict[str, Any] = {"metrics": metrics, "top_regions": top_regions}
    if fold_filter_meta:
        out["fold_filter"] = fold_filter_meta
    return out


def filter_folds_by_min_pairs(
    per_fold: list[dict[str, Any]],
    *,
    min_fold_pairs: int = MIN_FOLD_PAIRS_DEFAULT,
) -> list[dict[str, Any]]:
    """Drop folds with too few validation pairs; log each skip."""
    kept: list[dict[str, Any]] = []
    for row in per_fold:
        n_val = int(row.get("n_val_pairs", 0) or 0)
        fold = row.get("fold", "?")
        if n_val < min_fold_pairs:
            logger.warning(
                "Skipping fold %s: n_val_pairs=%d < %d",
                fold,
                n_val,
                min_fold_pairs,
            )
            continue
        kept.append(row)
    return kept


def build_master_summary(
    stratum_results: dict[str, dict[str, Any]],
    *,
    champion_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the master sensitivity-analysis JSON document."""
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "champion_config": champion_config or {},
        "strata": stratum_results,
    }


def format_results_markdown(master: dict[str, Any]) -> str:
    """Render a readable Markdown table for stdout."""
    strata: dict[str, Any] = master.get("strata", {})
    if not strata:
        return "_No strata results to display._\n"

    headers = [
        "Stratum",
        "N",
        "Status",
        "h²",
        "h² med",
        "h² IQR",
        "Gap",
        "AUC",
        "Zyg AUC",
        "Zyg Acc",
        "Kin AUC",
        "Kin Acc",
        "Top 3 regions (H)",
    ]
    rows: list[list[str]] = []
    for name in sorted(strata.keys()):
        entry = strata[name]
        metrics = entry.get("metrics") or {}
        top = entry.get("top_regions") or []
        top_str = ", ".join(
            f"{r.get('short_name', r.get('name', '?'))} ({r.get('H', 0):.2f})"
            for r in top[:3]
        ) or "—"
        rows.append(
            [
                name,
                str(entry.get("n_pairs", "—")),
                str(entry.get("status", "—")),
                _fmt_float(metrics.get("h2")),
                _fmt_float(metrics.get("h2_median")),
                _fmt_float(metrics.get("h2_iqr")),
                _fmt_float(metrics.get("distance_gap")),
                _fmt_float(metrics.get("auc")),
                _fmt_float(metrics.get("zygosity_auc")),
                _fmt_float(metrics.get("zygosity_accuracy")),
                _fmt_float(metrics.get("kinship_auc")),
                _fmt_float(metrics.get("kinship_accuracy")),
                top_str,
            ]
        )

    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    sep = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    divider = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    body = "\n".join(
        "| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        for r in rows
    )
    return f"## Sensitivity analysis results\n\n{sep}\n{divider}\n{body}\n"


def _fmt_mean_sd(mean: Any, std: Any) -> str:
    mean_s = _fmt_float(mean)
    if mean_s == "—":
        return "—"
    std_s = _fmt_float(std)
    if std_s == "—":
        return mean_s
    return f"{mean_s} ± {std_s}"


def format_discordance_markdown(master: dict[str, Any]) -> str:
    """Compact Markdown table for pairwise discordance bins."""
    strata: dict[str, Any] = master.get("strata", {})
    if not strata:
        return "_No discordance strata results to display._\n"

    headers = [
        "Stratum",
        "N_pairs",
        "zygAUC mean±SD",
        "h² mean±SD",
        "Status",
    ]
    order = list(DISCORDANCE_STRATA) + sorted(
        k for k in strata.keys() if k not in DISCORDANCE_STRATA
    )
    rows: list[list[str]] = []
    for name in order:
        if name not in strata:
            continue
        entry = strata[name]
        metrics = entry.get("metrics") or {}
        rows.append(
            [
                name,
                str(entry.get("n_pairs", "—")),
                _fmt_mean_sd(metrics.get("zygosity_auc"), metrics.get("zygosity_auc_std")),
                _fmt_mean_sd(metrics.get("h2"), metrics.get("h2_std")),
                str(entry.get("status", "—")),
            ]
        )

    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    sep = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    divider = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    body = "\n".join(
        "| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        for r in rows
    )
    return f"## Pairwise environmental discordance results\n\n{sep}\n{divider}\n{body}\n"


def _fmt_float(value: Any) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    return f"{v:.3f}"
