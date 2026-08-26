"""Biological Aging Clock helpers for heritability-atlas XAI exports.

Hypothesis
----------
Unconditioned population models isolate a genetically conserved structural core
(e.g. superior parietal lobule, entorhinal cortex). Monozygotic twins share an
identical genetic sequence, so morphology in these high-heritability landmarks
should remain symmetrical. Localized MZ discordance in these regions is an
individual marker of accelerated biological brain aging / environmental decay.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence

import numpy as np

from src.preprocessing.desikan_atlas import DK_REGION_NAMES

# Landmark fields framed by the Biological Aging Clock hypothesis.
AGING_CLOCK_LANDMARK_SUBSTRINGS: tuple[str, ...] = (
    "superiorparietal",
    "entorhinal",
)


def landmark_region_indices(
    region_names: Sequence[str] = DK_REGION_NAMES,
    substrings: Sequence[str] = AGING_CLOCK_LANDMARK_SUBSTRINGS,
) -> list[int]:
    """Return DK indices whose names contain any landmark substring."""
    out: list[int] = []
    lower_subs = [s.lower() for s in substrings]
    for i, name in enumerate(region_names):
        n = name.lower()
        if any(s in n for s in lower_subs):
            out.append(i)
    return out


def isolate_structural_attribution(
    vec: np.ndarray,
    n_structural: int = 68,
) -> np.ndarray:
    """Keep attributions on the first ``n_structural`` cortical coordinates only.

    Prevents clinical lifestyle / comorbidity embeddings (nodes 68+) from
    bleeding into physical brain coordinate files under 78-node mode.
    """
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.shape[0] > n_structural:
        return arr[:n_structural].copy()
    if arr.shape[0] < n_structural:
        pad = np.zeros(n_structural, dtype=np.float32)
        pad[: arr.shape[0]] = arr
        return pad
    return arr.copy()


def twin_landmark_discordance(
    features_a: np.ndarray,
    features_b: np.ndarray,
    landmark_indices: Sequence[int],
) -> dict[str, Any]:
    """Absolute morphological discordance on aging-clock landmarks.

    ``features_*`` are per-region vectors (e.g. CT, or CT+SA mean) of length ≥ 68.
    """
    a = np.asarray(features_a, dtype=np.float64).reshape(-1)
    b = np.asarray(features_b, dtype=np.float64).reshape(-1)
    per_region: list[dict[str, Any]] = []
    abs_diffs: list[float] = []
    for idx in landmark_indices:
        if idx >= a.shape[0] or idx >= b.shape[0]:
            continue
        d = float(abs(a[idx] - b[idx]))
        abs_diffs.append(d)
        name = DK_REGION_NAMES[idx] if idx < len(DK_REGION_NAMES) else f"region_{idx}"
        per_region.append(
            {
                "index": int(idx),
                "name": name,
                "value_a": float(a[idx]),
                "value_b": float(b[idx]),
                "abs_diff": d,
            }
        )
    mean_discord = float(np.mean(abs_diffs)) if abs_diffs else float("nan")
    return {
        "mean_landmark_discordance": mean_discord,
        "regions": per_region,
    }


def flag_accelerated_aging_pairs(
    pair_records: Iterable[dict[str, Any]],
    *,
    zygosity_key: str = "zygosity",
    discordance_key: str = "mean_landmark_discordance",
    mz_only: bool = True,
    percentile: float = 90.0,
) -> list[dict[str, Any]]:
    """Flag pairs whose landmark discordance exceeds the cohort percentile.

    Default focuses on MZ pairs (identical genetics → discordance ≈ environment /
    accelerated aging). Returns flagged records with ``aging_clock_flag=True``.
    """
    records = list(pair_records)
    eligible = [
        r
        for r in records
        if (not mz_only or str(r.get(zygosity_key, "")).upper() == "MZ")
        and np.isfinite(r.get(discordance_key, float("nan")))
    ]
    if not eligible:
        return []
    vals = np.asarray([r[discordance_key] for r in eligible], dtype=np.float64)
    thresh = float(np.percentile(vals, percentile))
    flagged: list[dict[str, Any]] = []
    for r in eligible:
        if float(r[discordance_key]) >= thresh:
            out = dict(r)
            out["aging_clock_flag"] = True
            out["aging_clock_threshold"] = thresh
            out["aging_clock_percentile"] = percentile
            flagged.append(out)
    return flagged


def build_aging_clock_summary(
    *,
    H: np.ndarray,
    pair_discordance_rows: Optional[list[dict[str, Any]]] = None,
    n_structural: int = 68,
) -> dict[str, Any]:
    """Assemble a JSON-serialisable Biological Aging Clock block for atlas exports."""
    H_struct = isolate_structural_attribution(H, n_structural=n_structural)
    landmarks = landmark_region_indices()
    landmark_rows = []
    for idx in landmarks:
        landmark_rows.append(
            {
                "index": idx,
                "name": DK_REGION_NAMES[idx],
                "H": float(H_struct[idx]) if idx < H_struct.shape[0] else float("nan"),
            }
        )
    flagged = flag_accelerated_aging_pairs(pair_discordance_rows or [])
    return {
        "hypothesis": (
            "Biological Aging Clock: genetically conserved structural core "
            "(superior parietal / entorhinal) should be symmetrical in MZ twins; "
            "localized morphological discordance marks accelerated biological aging."
        ),
        "n_structural_isolated": n_structural,
        "landmark_regions": landmark_rows,
        "n_flagged_mz_pairs": len(flagged),
        "flagged_pairs": flagged,
    }
