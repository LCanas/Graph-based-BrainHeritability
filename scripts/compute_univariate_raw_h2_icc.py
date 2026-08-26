#!/usr/bin/env python
"""Univariate raw Falconer h² and ICC(1,1) on DK CT/SA vs champion GNN atlas H.

Computes classical sibling correlations, Falconer h² = clip(2(r_MZ − r_DZ), 0, 1),
and one-way random-effects ICC(1,1) per Desikan–Killiany parcel for cortical
thickness (CT) and surface area (SA), then benchmarks against the champion GNN
regional attribution index H from ``heritability_regions_summary.json``.

Usage
-----
    python scripts/compute_univariate_raw_h2_icc.py

    python scripts/compute_univariate_raw_h2_icc.py \\
        --cohort-root data/structural/twinsuk_cohort_ct_sa \\
        --pairs-csv data/structural/twinsuk_cohort_ct_sa/pairs_valid.csv \\
        --gnn-atlas-json results/maps/38_emb_auc_push/heritability_regions_summary.json \\
        --output-dir results/univariate_baselines
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.baseline_structural_heritability import (  # noqa: E402
    N_DK_REGIONS,
    _load_node_features,
    _stack_channel,
)
from src.analysis.heritability import per_feature_falconer_h2  # noqa: E402
from src.preprocessing.desikan_atlas import (  # noqa: E402
    DK_LOBE_COLORS,
    DK_LOBE_LABELS,
    DK_REGION_NAMES,
    dk_lobe_for_region,
    display_short_region_name,
)

logger = logging.getLogger(__name__)

try:
    import pingouin as pg  # type: ignore

    _HAS_PINGOUIN = True
except ImportError:
    pg = None  # type: ignore[assignment,misc]
    _HAS_PINGOUIN = False

MORPHOLOGY_CHANNELS: tuple[str, ...] = ("CT", "SA")
DEFAULT_COHORT = REPO_ROOT / "data" / "structural" / "twinsuk_cohort_ct_sa"
DEFAULT_PAIRS = DEFAULT_COHORT / "pairs_valid.csv"
DEFAULT_GNN_ATLAS = (
    REPO_ROOT / "results" / "maps" / "38_emb_auc_push" / "heritability_regions_summary.json"
)
DEFAULT_OUTPUT = REPO_ROOT / "results" / "univariate_baselines"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--cohort-root",
        type=Path,
        default=DEFAULT_COHORT,
        help="Processed cohort with subjects/*.pt (68×2 CT/SA node features).",
    )
    p.add_argument(
        "--pairs-csv",
        type=Path,
        default=DEFAULT_PAIRS,
        help="Twin pairs table (MZ/DZ only; UNREL excluded).",
    )
    p.add_argument(
        "--subjects-subdir",
        type=str,
        default="subjects",
        help="Subdirectory under cohort-root with {subject_id}.pt graphs.",
    )
    p.add_argument(
        "--gnn-atlas-json",
        type=Path,
        default=DEFAULT_GNN_ATLAS,
        help="Champion GNN regional H atlas summary JSON.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for CSV and scatter plot outputs.",
    )
    p.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Figure DPI for scatter plot.",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return p.parse_args()


def load_mz_dz_pair_rows(pairs_csv: Path) -> list[dict[str, Any]]:
    df = pd.read_csv(pairs_csv)
    if "zygosity" not in df.columns:
        raise ValueError(f"{pairs_csv} missing zygosity column")
    sub = df.loc[df["zygosity"].astype(str).str.upper().isin(["MZ", "DZ"])].copy()
    if sub.empty:
        raise ValueError(f"No MZ/DZ pairs in {pairs_csv}")
    return sub.to_dict(orient="records")


def load_subject_features(
    cohort_root: Path,
    pair_rows: list[dict[str, Any]],
    *,
    subjects_subdir: str,
) -> dict[str, np.ndarray]:
    subjects_dir = cohort_root / subjects_subdir
    if not subjects_dir.is_dir():
        raise FileNotFoundError(f"Subjects directory not found: {subjects_dir}")

    subject_ids = {
        str(sid)
        for row in pair_rows
        for sid in (row["subject_a"], row["subject_b"])
    }
    features: dict[str, np.ndarray] = {}
    for sid in sorted(subject_ids):
        arr = _load_node_features(subjects_dir, sid, MORPHOLOGY_CHANNELS)
        if arr.shape != (N_DK_REGIONS, len(MORPHOLOGY_CHANNELS)):
            raise ValueError(
                f"{sid}: expected shape ({N_DK_REGIONS}, 2) for CT/SA, got {arr.shape}"
            )
        features[sid] = arr
    return features


def icc_one_way_11(x_a: np.ndarray, x_b: np.ndarray) -> float:
    """ICC(1,1) — one-way random effects, single measurement (Shrout & Fleiss)."""
    x_a = np.asarray(x_a, dtype=np.float64).ravel()
    x_b = np.asarray(x_b, dtype=np.float64).ravel()
    if x_a.size != x_b.size:
        raise ValueError("Twin A/B vectors must have equal length")
    mask = np.isfinite(x_a) & np.isfinite(x_b)
    x_a = x_a[mask]
    x_b = x_b[mask]
    n = x_a.size
    if n < 2:
        return float("nan")

    if _HAS_PINGOUIN and pg is not None:
        df = pd.DataFrame(
            {
                "pair": np.arange(n),
                "twin": ["A"] * n + ["B"] * n,
                "value": np.concatenate([x_a, x_b]),
            }
        )
        icc_df = pg.intraclass_corr(
            data=df,
            targets="pair",
            raters="twin",
            ratings="value",
        )
        row = icc_df.loc[icc_df["Type"] == "ICC1"]
        if not row.empty:
            return float(row["ICC"].iloc[0])

    values = np.column_stack([x_a, x_b])
    n_pairs, k = values.shape
    grand_mean = float(np.mean(values))
    row_means = np.mean(values, axis=1)
    ss_rows = float(k * np.sum((row_means - grand_mean) ** 2))
    ss_error = float(np.sum((values - row_means[:, None]) ** 2))
    df_rows = n_pairs - 1
    df_error = n_pairs * (k - 1)
    ms_rows = ss_rows / df_rows if df_rows > 0 else 0.0
    ms_error = ss_error / df_error if df_error > 0 else 0.0
    denom = ms_rows + (k - 1) * ms_error
    if denom <= 0.0:
        return float("nan")
    return float((ms_rows - ms_error) / denom)


def per_parcel_icc(
    twin_a: np.ndarray,
    twin_b: np.ndarray,
) -> np.ndarray:
    """ICC(1,1) per parcel column for paired twin matrices (n_pairs, 68)."""
    twin_a = np.asarray(twin_a, dtype=np.float64)
    twin_b = np.asarray(twin_b, dtype=np.float64)
    if twin_a.shape != twin_b.shape:
        raise ValueError("Twin A/B arrays must share shape")
    n_parcels = int(twin_a.shape[1])
    out = np.empty(n_parcels, dtype=np.float64)
    for j in range(n_parcels):
        out[j] = icc_one_way_11(twin_a[:, j], twin_b[:, j])
    return out


def load_gnn_h_by_region(atlas_json: Path) -> dict[str, float]:
    if not atlas_json.is_file():
        raise FileNotFoundError(f"GNN atlas JSON not found: {atlas_json}")
    raw = json.loads(atlas_json.read_text())
    regions = raw.get("regions", [])
    if not regions:
        raise ValueError(f"No regions[] in {atlas_json}")
    out: dict[str, float] = {}
    for rec in regions:
        name = str(rec.get("name", ""))
        if not name:
            continue
        out[name] = float(rec.get("H", float("nan")))
    if len(out) != N_DK_REGIONS:
        logger.warning(
            "GNN atlas has %d regions (expected %d); missing names filled with NaN",
            len(out),
            N_DK_REGIONS,
        )
    return out


def lobe_label_for_region(region_name: str) -> str:
    lobe_key = dk_lobe_for_region(region_name)
    if lobe_key is None:
        return "Unknown"
    return DK_LOBE_LABELS.get(lobe_key, lobe_key)


def build_parcel_table(
    pair_rows: list[dict[str, Any]],
    features: dict[str, np.ndarray],
    gnn_h: dict[str, float],
) -> pd.DataFrame:
    ct_idx, sa_idx = 0, 1
    a_mz_ct, b_mz_ct = _stack_channel(pair_rows, features, ct_idx, "MZ")
    a_dz_ct, b_dz_ct = _stack_channel(pair_rows, features, ct_idx, "DZ")
    a_mz_sa, b_mz_sa = _stack_channel(pair_rows, features, sa_idx, "MZ")
    a_dz_sa, b_dz_sa = _stack_channel(pair_rows, features, sa_idx, "DZ")

    n_mz = int(a_mz_ct.shape[0])
    n_dz = int(a_dz_ct.shape[0])
    if n_mz < 2 or n_dz < 2:
        raise ValueError(
            f"Need ≥2 MZ and ≥2 DZ pairs for Falconer/ICC; got MZ={n_mz} DZ={n_dz}"
        )

    h2_ct = per_feature_falconer_h2(a_mz_ct, b_mz_ct, a_dz_ct, b_dz_ct).astype(np.float64)
    h2_sa = per_feature_falconer_h2(a_mz_sa, b_mz_sa, a_dz_sa, b_dz_sa).astype(np.float64)

    icc_mz_ct = per_parcel_icc(a_mz_ct, b_mz_ct)
    icc_dz_ct = per_parcel_icc(a_dz_ct, b_dz_ct)
    icc_mz_sa = per_parcel_icc(a_mz_sa, b_mz_sa)
    icc_dz_sa = per_parcel_icc(a_dz_sa, b_dz_sa)

    rows: list[dict[str, Any]] = []
    for j, parcel_name in enumerate(DK_REGION_NAMES):
        h_ct = float(h2_ct[j])
        h_sa = float(h2_sa[j])
        gnn_score = float(gnn_h.get(parcel_name, float("nan")))
        rows.append(
            {
                "parcel_name": parcel_name,
                "lobe": lobe_label_for_region(parcel_name),
                "icc_mz_ct": float(icc_mz_ct[j]),
                "icc_dz_ct": float(icc_dz_ct[j]),
                "h2_raw_ct": h_ct,
                "icc_mz_sa": float(icc_mz_sa[j]),
                "icc_dz_sa": float(icc_dz_sa[j]),
                "h2_raw_sa": h_sa,
                "mean_h2_raw": float(np.mean([h_ct, h_sa])),
                "gnn_H_score": gnn_score,
            }
        )
    return pd.DataFrame(rows)


def correlation_summary(
    df: pd.DataFrame,
    *,
    x_col: str = "mean_h2_raw",
    y_col: str = "gnn_H_score",
) -> dict[str, float]:
    sub = df[[x_col, y_col]].dropna()
    if sub.shape[0] < 3:
        return {
            "n": float(sub.shape[0]),
            "pearson_r": float("nan"),
            "pearson_p": float("nan"),
            "spearman_rho": float("nan"),
            "spearman_p": float("nan"),
        }
    pr = stats.pearsonr(sub[x_col].to_numpy(), sub[y_col].to_numpy())
    sr = stats.spearmanr(sub[x_col].to_numpy(), sub[y_col].to_numpy())
    return {
        "n": float(sub.shape[0]),
        "pearson_r": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
        "spearman_rho": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
    }


def plot_h2_vs_gnn_scatter(
    df: pd.DataFrame,
    out_path: Path,
    *,
    corr: dict[str, float],
    dpi: int = 200,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=dpi)

    for lobe in sorted(df["lobe"].unique()):
        chunk = df.loc[df["lobe"] == lobe]
        lobe_key = dk_lobe_for_region(str(chunk["parcel_name"].iloc[0]))
        color = DK_LOBE_COLORS.get(lobe_key or "", "#94a3b8")
        ax.scatter(
            chunk["mean_h2_raw"],
            chunk["gnn_H_score"],
            s=36,
            alpha=0.85,
            c=color,
            edgecolors="#334155",
            linewidths=0.4,
            label=lobe,
        )

    sub = df[["mean_h2_raw", "gnn_H_score"]].dropna()
    if sub.shape[0] >= 2:
        x = sub["mean_h2_raw"].to_numpy(dtype=np.float64)
        y = sub["gnn_H_score"].to_numpy(dtype=np.float64)
        slope, intercept, _, _, _ = stats.linregress(x, y)
        x_line = np.linspace(float(np.min(x)), float(np.max(x)), 100)
        ax.plot(x_line, slope * x_line + intercept, color="#334155", lw=1.2, alpha=0.8)

    rho = corr.get("spearman_rho", float("nan"))
    pval = corr.get("spearman_p", float("nan"))
    ax.text(
        0.03,
        0.97,
        f"Spearman ρ = {rho:.3f}\np = {pval:.3g}\nn = {int(corr.get('n', 0))}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cbd5e1"},
    )
    ax.set_xlabel("Raw univariate Falconer h² (mean CT + SA)")
    ax.set_ylabel("GNN regional attribution H")
    ax.set_title("Parcel-wise raw h² vs champion GNN H")
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(loc="lower right", fontsize=7, frameon=True, title="Lobe")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def print_summary_table(
    df: pd.DataFrame,
    corr: dict[str, float],
    *,
    n_mz: int,
    n_dz: int,
) -> None:
    mean_ct = float(df["h2_raw_ct"].mean())
    mean_sa = float(df["h2_raw_sa"].mean())

    print("=== Univariate raw Falconer h² & ICC(1,1) — TwinsUK DK-68 ===")
    print(f"Pairs: MZ={n_mz}  DZ={n_dz}  parcels={len(df)}")
    print()
    print(f"Overall mean h²_raw  CT : {mean_ct:.4f}")
    print(f"Overall mean h²_raw  SA : {mean_sa:.4f}")
    print(f"Overall mean h²_raw  (CT+SA)/2 : {float(df['mean_h2_raw'].mean()):.4f}")
    print()

    def _top_bottom(col: str, label: str) -> None:
        ranked = df.sort_values(col, ascending=False)
        print(f"Top 5 highest raw h² ({label}):")
        for _, row in ranked.head(5).iterrows():
            print(
                f"  {display_short_region_name(str(row['parcel_name'])):<28} "
                f"h²={float(row[col]):.3f}  H={float(row['gnn_H_score']):.3f}"
            )
        print(f"Top 5 lowest raw h² ({label}):")
        for _, row in ranked.tail(5).iloc[::-1].iterrows():
            print(
                f"  {display_short_region_name(str(row['parcel_name'])):<28} "
                f"h²={float(row[col]):.3f}  H={float(row['gnn_H_score']):.3f}"
            )
        print()

    _top_bottom("mean_h2_raw", "mean CT+SA")
    print("Correlation vs GNN H (68 parcels):")
    print(
        f"  Spearman ρ = {corr['spearman_rho']:.4f}  "
        f"p = {corr['spearman_p']:.4g}  (n={int(corr['n'])})"
    )
    print(
        f"  Pearson  r = {corr['pearson_r']:.4f}  "
        f"p = {corr['pearson_p']:.4g}  (n={int(corr['n'])})"
    )


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cohort_root = args.cohort_root.expanduser().resolve()
    pairs_csv = args.pairs_csv.expanduser().resolve()
    gnn_json = args.gnn_atlas_json.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()

    if not pairs_csv.is_file():
        logger.error("Pairs CSV not found: %s", pairs_csv)
        return 1

    try:
        pair_rows = load_mz_dz_pair_rows(pairs_csv)
        features = load_subject_features(
            cohort_root,
            pair_rows,
            subjects_subdir=args.subjects_subdir,
        )
        gnn_h = load_gnn_h_by_region(gnn_json)
        df = build_parcel_table(pair_rows, features, gnn_h)
        corr = correlation_summary(df)
    except Exception as exc:  # noqa: BLE001
        logger.exception("compute_univariate_raw_h2_icc failed: %s", exc)
        return 1

    n_mz = sum(1 for r in pair_rows if str(r["zygosity"]).upper() == "MZ")
    n_dz = sum(1 for r in pair_rows if str(r["zygosity"]).upper() == "DZ")

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "raw_parcel_icc_heritability.csv"
    df.to_csv(csv_path, index=False)
    logger.info("Wrote %s", csv_path)

    plot_path = out_dir / "raw_h2_vs_gnn_H_correlation.png"
    plot_h2_vs_gnn_scatter(df, plot_path, corr=corr, dpi=args.dpi)
    logger.info("Wrote %s", plot_path)

    print_summary_table(df, corr, n_mz=n_mz, n_dz=n_dz)
    print()
    print(f"CSV   → {csv_path}")
    print(f"Plot  → {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
