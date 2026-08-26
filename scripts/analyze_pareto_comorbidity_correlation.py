#!/usr/bin/env python
"""Correlate Pareto-GNN latent twin distances with comorbidity deltas.

For each CV fold, load the joint Pareto checkpoint (``best_pareto.pt``, falling
back to ``best.pt``), extract frozen encoder embeddings for MZ/DZ validation
pairs, compute Euclidean twin distance, and correlate against absolute twin
differences in registry phenotypes (Physical Activity, BMI, …).

Outputs
-------
* ``{run_dir}/plots/pareto_comorbidity_distance_correlation.png``
* ``{run_dir}/plots/pareto_comorbidity_distance_correlations.json``
* ``{run_dir}/plots/pareto_comorbidity_latent_deltas.csv``
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from scipy import stats
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_run import _load_train_config  # noqa: E402
from src.analysis.sensitivity_strata import raw_ipaq_category  # noqa: E402
from src.analysis.splits import family_stratified_kfold  # noqa: E402
from src.data.registry import load_registry_index, resolve_subject_registry_row  # noqa: E402
from src.models.siamese_gnn import build_siamese_model  # noqa: E402
from src.preprocessing.comorbidity_graph import SMOKING_SENTINELS  # noqa: E402
from src.training.trainer import (  # noqa: E402
    _fit_fold_comorbidity_normalizer,
    _fit_fold_covariate_normalizer,
)
from training_routine.datasets import TwinBrainDataset, twin_collate  # noqa: E402
from training_routine.utils import get_device, set_seed  # noqa: E402

logger = logging.getLogger(__name__)

KCL_NAVY = "#1B365D"
KCL_GOLD = "#D3A123"

# Display name → registry column. Absolute twin deltas use raw registry values.
PHENOTYPES: tuple[tuple[str, str], ...] = (
    ("Physical Activities", "ipaqscore"),
    ("BMI", "bmi"),
    ("Weight", "weight"),
    ("Height", "height"),
    ("Smoking Years", "smoking_years"),
    ("Number of Morbidities", "nmorb"),
    ("Anxiety / Stress", "AnxietyStress"),
    ("Depression", "Depression"),
    ("Hypertension", "Hypertension"),
    ("CVD", "CVD"),
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-dir",
        type=Path,
        default=REPO_ROOT
        / "runs/twinsuk_comorb_graph_integrated_pareto_focal_dropedge",
        help="Training run with config.json and fold_XX checkpoints.",
    )
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--pairs-csv", type=str, default=None)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument(
        "--window-size",
        type=int,
        default=20,
        help="Moving-average window for the gold trend line (default: 20).",
    )
    p.add_argument(
        "--ncols",
        type=int,
        default=5,
        help="Panel columns (default: 5 → landscape 2×5 for 10 phenotypes).",
    )
    p.add_argument(
        "--replot-only",
        action="store_true",
        help="Skip encoding; rebuild PNG from existing CSV + JSON in plots/.",
    )
    p.add_argument(
        "--split",
        choices=["val", "all"],
        default="val",
        help="Which pairs to encode per fold (default: validation only).",
    )
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def _resolve_checkpoint(fold_dir: Path) -> Path:
    pareto = fold_dir / "best_pareto.pt"
    best = fold_dir / "best.pt"
    if pareto.is_file():
        return pareto
    if best.is_file():
        return best
    raise FileNotFoundError(
        f"Missing Pareto checkpoint in {fold_dir} "
        "(looked for best_pareto.pt and best.pt)"
    )


def _build_dataset(cfg: Any, data_root: Path, pairs_csv: str) -> TwinBrainDataset:
    mode = cfg.resolved_comorb_mode()
    return TwinBrainDataset(
        data_root,
        pairs_csv=pairs_csv,
        include_zygosities=set(cfg.include_zygosities),
        preload=True,
        registry_path=cfg.registry_path
        if (cfg.use_covariate_conditioning or mode != "off")
        else None,
        clinical_codebook_path=cfg.clinical_codebook_path,
        covariate_fields=cfg.covariate_fields if cfg.use_covariate_conditioning else None,
        use_comorbidity_nodes=mode == "graph_integrated",
        comorb_mode=mode,
    )


def _parse_raw_phenotype(raw: Any, field: str) -> float:
    """Return a finite phenotype value, or NaN if missing / sentinel."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return float("nan")
    if field == "ipaqscore":
        cat = raw_ipaq_category(raw)
        return float(cat) if cat is not None else float("nan")
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite(val):
        return float("nan")
    if field == "smoking_years" and val in SMOKING_SENTINELS:
        return float("nan")
    if field in {"bmi", "weight", "height"} and val <= 0:
        return float("nan")
    return val


def _twin_abs_delta(
    row_a: pd.Series | None, row_b: pd.Series | None, field: str
) -> float:
    if row_a is None or row_b is None:
        return float("nan")
    if field not in row_a.index or field not in row_b.index:
        return float("nan")
    a = _parse_raw_phenotype(row_a[field], field)
    b = _parse_raw_phenotype(row_b[field], field)
    if not (np.isfinite(a) and np.isfinite(b)):
        return float("nan")
    return float(abs(a - b))


@torch.no_grad()
def _encode_pairs(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    pair_indices: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, list[str]]:
    """Return (z_a, z_b, kept_pair_indices, zygosities) excluding UNREL."""
    model.eval()
    z_a_chunks: list[torch.Tensor] = []
    z_b_chunks: list[torch.Tensor] = []
    zyg_chunks: list[str] = []
    for batch in loader:
        batch = batch.to(device)
        z_a = model.encode(batch.data_a, getattr(batch, "covariates_a", None))
        z_b = model.encode(batch.data_b, getattr(batch, "covariates_b", None))
        z_a_chunks.append(z_a.detach().cpu())
        z_b_chunks.append(z_b.detach().cpu())
        zyg_chunks.extend([str(z).upper() for z in batch.zygosities])

    if not z_a_chunks:
        raise RuntimeError("Embedding loader produced no batches")
    z_a = torch.cat(z_a_chunks)
    z_b = torch.cat(z_b_chunks)
    if len(pair_indices) != z_a.shape[0]:
        raise RuntimeError(
            f"Pair-index/embedding count mismatch: "
            f"{len(pair_indices)} vs {z_a.shape[0]}"
        )
    keep = np.asarray([z in {"MZ", "DZ"} for z in zyg_chunks], dtype=bool)
    return (
        z_a[keep],
        z_b[keep],
        np.asarray(pair_indices, dtype=int)[keep],
        [zyg_chunks[i] for i in np.flatnonzero(keep)],
    )


def _moving_average(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or y.size == 0:
        return y.astype(float)
    w = min(int(window), int(y.size))
    kernel = np.ones(w, dtype=float) / float(w)
    return np.convolve(y.astype(float), kernel, mode="same")


def _corr_stats(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 3:
        return {
            "n_pairs": float(n),
            "pearson_r": float("nan"),
            "pearson_p": float("nan"),
            "spearman_rho": float("nan"),
            "spearman_p": float("nan"),
        }
    pr, pp = stats.pearsonr(x[mask], y[mask])
    sr, sp = stats.spearmanr(x[mask], y[mask])
    return {
        "n_pairs": float(n),
        "pearson_r": float(pr),
        "pearson_p": float(pp),
        "spearman_rho": float(sr),
        "spearman_p": float(sp),
    }


def _format_p(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.3f}"


def _plot_panels(
    df: pd.DataFrame,
    stats_rows: list[dict[str, Any]],
    out_path: Path,
    window_size: int,
    *,
    ncols: int = 5,
) -> None:
    """Landscape multi-panel chart (default 2×5 for 10 phenotypes)."""
    n = len(PHENOTYPES)
    ncols = max(1, int(ncols))
    nrows = int(np.ceil(n / ncols))
    # Wide landscape: ~3.4" per column, ~3.6" per row (+ title).
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.4 * ncols, 3.6 * nrows + 0.6),
        constrained_layout=True,
    )
    axes_flat = np.asarray(axes).ravel()
    stats_by_field = {row["field"]: row for row in stats_rows}

    for ax_i, (label, field) in enumerate(PHENOTYPES):
        ax = axes_flat[ax_i]
        col = f"Delta_{field}"
        sub = df[["Latent_Distance", col]].dropna().copy()
        sub = sub.sort_values("Latent_Distance").reset_index(drop=True)
        x = sub["Latent_Distance"].to_numpy(dtype=float)
        y = sub[col].to_numpy(dtype=float)

        ax.scatter(
            x,
            y,
            s=12,
            c=KCL_NAVY,
            alpha=0.12,
            linewidths=0,
            zorder=1,
        )
        if x.size >= 2:
            ax.plot(
                x,
                _moving_average(y, window_size),
                color=KCL_GOLD,
                linewidth=2.0,
                zorder=3,
                label=f"MA({window_size})",
            )
            sns.regplot(
                x=x,
                y=y,
                ax=ax,
                scatter=False,
                ci=None,
                line_kws={
                    "color": KCL_NAVY,
                    "linestyle": "--",
                    "linewidth": 1.5,
                    "zorder": 4,
                },
            )

        st = stats_by_field[field]
        box = (
            f"r = {st['pearson_r']:.3f} (p={_format_p(st['pearson_p'])})\n"
            f"ρ = {st['spearman_rho']:.3f} (p={_format_p(st['spearman_p'])})\n"
            f"n = {int(st['n_pairs'])}"
        )
        ax.text(
            0.03,
            0.97,
            box,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.5,
            family="DejaVu Sans",
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "white",
                "edgecolor": "#C8D0DA",
                "alpha": 0.92,
            },
            zorder=5,
        )
        ax.set_title(label, fontsize=11, color=KCL_NAVY, pad=6)
        ax.set_xlabel("‖z₁ − z₂‖₂", fontsize=9)
        ax.set_ylabel(f"|Δ {label}|", fontsize=9)
        ax.tick_params(axis="both", labelsize=8)
        ax.grid(True, alpha=0.25, linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for j in range(len(PHENOTYPES), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(
        "Pareto GNN latent distance vs twin comorbidity differences",
        fontsize=14,
        color=KCL_NAVY,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("Wrote %s", out_path)


def _print_table(stats_rows: list[dict[str, Any]]) -> None:
    print()
    print("Pareto latent-distance ↔ comorbidity Δ correlations")
    print(
        f"{'Phenotype':<24} {'n':>5} {'Pearson r':>10} {'p':>10} "
        f"{'Spearman ρ':>11} {'p':>10}"
    )
    print("-" * 76)
    for row in stats_rows:
        print(
            f"{row['phenotype']:<24} {int(row['n_pairs']):>5d} "
            f"{row['pearson_r']:>10.3f} {_format_p(row['pearson_p']):>10} "
            f"{row['spearman_rho']:>11.3f} {_format_p(row['spearman_p']):>10}"
        )
    print()


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    if args.window_size < 1:
        raise ValueError("--window-size must be >= 1")

    run_dir = args.run_dir.expanduser().resolve()
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    if args.replot_only:
        csv_path = plots_dir / "pareto_comorbidity_latent_deltas.csv"
        json_path = plots_dir / "pareto_comorbidity_distance_correlations.json"
        if not csv_path.is_file() or not json_path.is_file():
            logger.error(
                "--replot-only needs %s and %s",
                csv_path.name,
                json_path.name,
            )
            return 1
        df = pd.read_csv(csv_path)
        stats_rows = json.loads(json_path.read_text())
        png_path = plots_dir / "pareto_comorbidity_distance_correlation.png"
        _plot_panels(df, stats_rows, png_path, args.window_size, ncols=args.ncols)
        _print_table(stats_rows)
        return 0

    config_path = run_dir / "config.json"
    if not config_path.is_file():
        logger.error("Missing %s", config_path)
        return 1

    cfg = _load_train_config(config_path)
    set_seed(cfg.seed)
    device = get_device(args.device)
    data_root = (
        args.data_root.expanduser().resolve()
        if args.data_root is not None
        else Path(cfg.data_root)
    )
    pairs_csv = args.pairs_csv or cfg.pairs_csv
    batch_size = args.batch_size or cfg.batch_size
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    if cfg.registry_path is None:
        logger.error("Run config has no registry_path; cannot resolve comorbidities")
        return 1
    registry_index = load_registry_index(cfg.registry_path)

    dataset = _build_dataset(cfg, data_root, pairs_csv)
    pairs_df = pd.DataFrame(dataset.pairs)
    splits = list(
        family_stratified_kfold(
            pairs_df, n_splits=cfg.n_splits, shuffle=True, seed=cfg.seed
        )
    )
    logger.info(
        "Loaded %d pairs; device=%s; folds=%d; split=%s",
        len(pairs_df),
        device,
        len(splits),
        args.split,
    )

    records: list[dict[str, Any]] = []
    for fold, (train_idx, val_idx) in enumerate(splits):
        fold_dir = run_dir / f"fold_{fold:02d}"
        ckpt_path = _resolve_checkpoint(fold_dir)
        logger.info("[fold %d] Loading %s", fold, ckpt_path.name)

        if cfg.use_covariate_conditioning:
            dataset.covariate_normalizer = _fit_fold_covariate_normalizer(
                cfg, pairs_df, train_idx.tolist()
            )
        if cfg.resolved_comorb_mode() != "off":
            dataset.comorbidity_normalizer = _fit_fold_comorbidity_normalizer(
                cfg, pairs_df, train_idx.tolist()
            )
        dataset._cache.clear()

        model = build_siamese_model(cfg.to_siamese()).to(device)
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)

        use_idx = (
            np.concatenate([train_idx, val_idx])
            if args.split == "all"
            else np.asarray(val_idx)
        )
        loader = DataLoader(
            Subset(dataset, use_idx.tolist()),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=twin_collate,
            drop_last=False,
        )
        z_a, z_b, kept_idx, zygosities = _encode_pairs(
            model, loader, device, use_idx
        )
        distances = torch.norm(z_a - z_b, p=2, dim=-1).numpy()
        logger.info(
            "[fold %d] encoded %d MZ/DZ pairs (encoder_dim=%d)",
            fold,
            len(distances),
            int(z_a.shape[1]),
        )

        for i, pair_i in enumerate(kept_idx):
            rec = pairs_df.iloc[int(pair_i)]
            sid_a = str(rec["subject_a"])
            sid_b = str(rec["subject_b"])
            row_a = resolve_subject_registry_row(sid_a, registry_index)
            row_b = resolve_subject_registry_row(sid_b, registry_index)
            out: dict[str, Any] = {
                "fold": fold,
                "pair_index": int(pair_i),
                "family_id": rec.get("family_id"),
                "subject_a": sid_a,
                "subject_b": sid_b,
                "zygosity": zygosities[i],
                "Latent_Distance": float(distances[i]),
            }
            for _label, field in PHENOTYPES:
                out[f"Delta_{field}"] = _twin_abs_delta(row_a, row_b, field)
            records.append(out)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not records:
        logger.error("No MZ/DZ pairs collected; aborting")
        return 1

    df = pd.DataFrame.from_records(records)
    csv_path = plots_dir / "pareto_comorbidity_latent_deltas.csv"
    df.to_csv(csv_path, index=False)
    logger.info("Wrote %s (%d rows)", csv_path, len(df))

    stats_rows: list[dict[str, Any]] = []
    x_all = df["Latent_Distance"].to_numpy(dtype=float)
    for label, field in PHENOTYPES:
        y = df[f"Delta_{field}"].to_numpy(dtype=float)
        st = _corr_stats(x_all, y)
        stats_rows.append(
            {
                "phenotype": label,
                "field": field,
                "n_pairs": int(st["n_pairs"]),
                "pearson_r": st["pearson_r"],
                "pearson_p": st["pearson_p"],
                "spearman_rho": st["spearman_rho"],
                "spearman_p": st["spearman_p"],
            }
        )

    json_path = plots_dir / "pareto_comorbidity_distance_correlations.json"
    json_path.write_text(json.dumps(stats_rows, indent=2))
    png_path = plots_dir / "pareto_comorbidity_distance_correlation.png"
    _plot_panels(df, stats_rows, png_path, args.window_size, ncols=args.ncols)
    _print_table(stats_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
