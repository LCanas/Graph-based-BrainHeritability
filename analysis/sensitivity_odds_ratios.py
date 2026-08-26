"""Logistic odds ratios for zygosity ~ environmental stratum / discordance.

Fits pair-level logistic models (MZ=1 vs DZ=0; UNREL dropped) within each
environmental axis and returns OR with 95% Wald CIs for forest plotting.
Uses scikit-learn + analytic Fisher information (no statsmodels dependency).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Reference level per axis (OR=1).
ABSOLUTE_AXIS_REFS: dict[str, str] = {
    "age": "age_50_65",
    "edu": "edu_mid",
    "bmi": "bmi_healthy",
    "activity": "activity_moderate",
}
DISCORDANCE_AXIS_REFS: dict[str, str] = {
    "edu_disc": "edu_disc_mid",
    "bmi_disc": "bmi_disc_mid",
    "activity_disc": "activity_disc_mid",
}

ABSOLUTE_AXIS_MEMBERS: dict[str, tuple[str, ...]] = {
    "age": ("age_50_65", "age_65_80", "age_80_above"),
    "edu": ("edu_low", "edu_mid", "edu_high"),
    "bmi": ("bmi_healthy", "bmi_overweight", "bmi_obese_class_1_2"),
    "activity": ("activity_low", "activity_moderate", "activity_high"),
}
DISCORDANCE_AXIS_MEMBERS: dict[str, tuple[str, ...]] = {
    "edu_disc": ("edu_disc_low", "edu_disc_mid", "edu_disc_high"),
    "bmi_disc": ("bmi_disc_low", "bmi_disc_mid", "bmi_disc_high"),
    "activity_disc": ("activity_disc_low", "activity_disc_mid", "activity_disc_high"),
}


def _resolve_path(raw: Any, *, repo_root: Optional[Path] = None) -> Optional[Path]:
    if raw is None:
        return None
    p = Path(str(raw)).expanduser()
    if p.is_file():
        return p
    if repo_root is not None and not p.is_absolute():
        cand = (repo_root / p).resolve()
        if cand.is_file():
            return cand
    # Absolute paths from another machine: try suffix under repo.
    if repo_root is not None:
        parts = p.parts
        for i, part in enumerate(parts):
            if part == "NeuroSpectral-GNN" and i + 1 < len(parts):
                cand = repo_root.joinpath(*parts[i + 1 :])
                if cand.is_file():
                    return cand
            if part in {"data", "results", "runs"}:
                cand = repo_root.joinpath(*parts[i:])
                if cand.is_file():
                    return cand
    return None


def _load_mz_dz_pairs(pairs_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(pairs_csv)
    if "zygosity" not in df.columns:
        raise ValueError(f"{pairs_csv} missing zygosity")
    z = df["zygosity"].astype(str).str.upper()
    sub = df.loc[z.isin(["MZ", "DZ"])].copy()
    sub["y_mz"] = (sub["zygosity"].astype(str).str.upper() == "MZ").astype(int)
    return sub


def _fit_logit_ors(
    y: np.ndarray,
    strata: np.ndarray,
    *,
    levels: Sequence[str],
    reference: str,
) -> dict[str, tuple[float, float, float, float, float]]:
    """Return ``{level: (or, or_lo, or_hi, coef, p)}`` for non-reference levels.

    Uses unpenalized logistic regression + Wald CI from the observed information.
    """
    from scipy import stats as scipy_stats
    from sklearn.linear_model import LogisticRegression

    non_ref = [lev for lev in levels if lev != reference and lev in set(strata)]
    if not non_ref:
        return {}
    # Design: intercept + dummies for non-reference levels.
    X = np.column_stack([(strata == lev).astype(float) for lev in non_ref])
    clf = LogisticRegression(
        solver="lbfgs",
        max_iter=2000,
        fit_intercept=True,
        C=1e12,
    )
    clf.fit(X, y)
    coef = np.asarray(clf.coef_).ravel()
    intercept = float(np.asarray(clf.intercept_).ravel()[0])
    # Observed information: Xd' W Xd where Xd = [1 | X]
    eta = intercept + X @ coef
    p = 1.0 / (1.0 + np.exp(-eta))
    w = np.clip(p * (1.0 - p), 1e-8, None)
    Xd = np.column_stack([np.ones(len(y)), X])
    hess = Xd.T @ (w[:, None] * Xd)
    try:
        cov = np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(hess)
    se = np.sqrt(np.clip(np.diag(cov)[1:], 1e-12, None))  # skip intercept
    zcrit = float(scipy_stats.norm.ppf(0.975))
    out: dict[str, tuple[float, float, float, float, float]] = {}
    for i, lev in enumerate(non_ref):
        c = float(coef[i])
        s = float(se[i])
        lo = c - zcrit * s
        hi = c + zcrit * s
        # two-sided Wald p
        z = c / s if s > 0 else 0.0
        pval = float(2.0 * scipy_stats.norm.sf(abs(z)))
        out[lev] = (float(np.exp(c)), float(np.exp(lo)), float(np.exp(hi)), c, pval)
    return out


def _fit_axis_ors(
    level_frames: dict[str, pd.DataFrame],
    *,
    levels: Sequence[str],
    reference: str,
    labels: dict[str, str],
    axis: str,
) -> list[dict[str, Any]]:
    """One logistic model per axis: y_mz ~ C(stratum) with Treatment(reference)."""
    rows_out: list[dict[str, Any]] = []
    parts: list[pd.DataFrame] = []
    for lev in levels:
        frame = level_frames.get(lev)
        if frame is None or frame.empty:
            continue
        chunk = frame[["y_mz"]].copy()
        chunk["stratum"] = lev
        parts.append(chunk)
    if not parts:
        return rows_out
    data = pd.concat(parts, ignore_index=True)
    if data["y_mz"].nunique() < 2 or data["stratum"].nunique() < 2:
        logger.warning("Axis %s: insufficient class/stratum diversity for logit", axis)
        return rows_out
    if reference not in set(data["stratum"]):
        reference = str(sorted(data["stratum"].unique())[0])
        logger.warning("Axis %s: falling back to reference %s", axis, reference)

    y = data["y_mz"].to_numpy(dtype=int)
    strata = data["stratum"].astype(str).to_numpy()

    def _counts(lev: str) -> tuple[int, int, int]:
        mask = strata == lev
        n = int(mask.sum())
        n_mz = int(((mask) & (y == 1)).sum())
        n_dz = int(((mask) & (y == 0)).sum())
        return n, n_mz, n_dz

    n_ref, n_mz_ref, n_dz_ref = _counts(reference)
    rows_out.append(
        {
            "axis": axis,
            "stratum": reference,
            "label": labels.get(reference, reference),
            "is_reference": True,
            "or": 1.0,
            "or_lo": 1.0,
            "or_hi": 1.0,
            "coef": 0.0,
            "se": 0.0,
            "p": 1.0,
            "n_pairs": n_ref,
            "n_mz": n_mz_ref,
            "n_dz": n_dz_ref,
        }
    )

    try:
        estimates = _fit_logit_ors(y, strata, levels=levels, reference=reference)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Logit failed for axis %s: %s", axis, exc)
        return rows_out

    for lev in levels:
        if lev == reference or lev not in estimates:
            continue
        or_, lo, hi, coef, pval = estimates[lev]
        n, n_mz, n_dz = _counts(lev)
        rows_out.append(
            {
                "axis": axis,
                "stratum": lev,
                "label": labels.get(lev, lev),
                "is_reference": False,
                "or": or_,
                "or_lo": lo,
                "or_hi": hi,
                "coef": coef,
                "se": float("nan"),
                "p": pval,
                "n_pairs": n,
                "n_mz": n_mz,
                "n_dz": n_dz,
            }
        )
    return rows_out


def load_level_frames_from_master(
    master_json: Path,
    stratum_order: Sequence[str],
    *,
    repo_root: Optional[Path] = None,
    pair_loader: Any = _load_mz_dz_pairs,
) -> dict[str, pd.DataFrame]:
    """Load per-stratum pair tables from a sensitivity master JSON."""
    master = json.loads(Path(master_json).read_text())
    strata = master.get("strata", {})
    level_frames: dict[str, pd.DataFrame] = {}
    for key in stratum_order:
        block = strata.get(key) or {}
        if block.get("status") != "completed":
            continue
        pairs_path = _resolve_path(
            (block.get("paths") or {}).get("pairs_csv"), repo_root=repo_root
        )
        if pairs_path is None:
            logger.warning("OR: missing pairs_csv for %s", key)
            continue
        try:
            level_frames[key] = pair_loader(pairs_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("OR: failed loading %s: %s", pairs_path, exc)
    return level_frames


def compute_odds_ratios_from_level_frames(
    level_frames: dict[str, pd.DataFrame],
    stratum_labels: dict[str, str],
    *,
    axis_members: dict[str, tuple[str, ...]],
    axis_refs: dict[str, str],
) -> pd.DataFrame:
    """Fit pair-level logistic ORs from pre-built stratum frames (``y_mz`` column)."""
    rows: list[dict[str, Any]] = []
    for axis, members in axis_members.items():
        ref = axis_refs[axis]
        rows.extend(
            _fit_axis_ors(
                level_frames,
                levels=members,
                reference=ref,
                labels=dict(stratum_labels),
                axis=axis,
            )
        )
    return pd.DataFrame(rows)


def compute_odds_ratios_from_master(
    master_json: Path,
    stratum_order: Sequence[str],
    stratum_labels: dict[str, str],
    *,
    axis_members: dict[str, tuple[str, ...]],
    axis_refs: dict[str, str],
    repo_root: Optional[Path] = None,
) -> pd.DataFrame:
    """Load per-stratum pair CSVs from a sensitivity master JSON and fit ORs."""
    level_frames = load_level_frames_from_master(
        master_json,
        stratum_order,
        repo_root=repo_root,
        pair_loader=_load_mz_dz_pairs,
    )
    return compute_odds_ratios_from_level_frames(
        level_frames,
        stratum_labels,
        axis_members=axis_members,
        axis_refs=axis_refs,
    )
