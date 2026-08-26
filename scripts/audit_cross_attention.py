#!/usr/bin/env python
"""Audit Run 38 CrossModalAttentionBridge: attention maps + latent Δz.

Verifies that T1 cortical tokens (Q) actively attend to DWI tract tokens (K/V)
and that post-attention representations differ from pre-attention projections
(Δz > 0). Fusion is parallel to GNN encode (feeds DualTaskHeads via pair_fusion);
there is no residual rewrite of pooled GNN embeddings.

Usage
-----
    python scripts/audit_cross_attention.py \\
        --config configs/run38.yaml \\
        --checkpoint-kind classification \\
        --device cuda
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.analyze_edge_heritability import (  # noqa: E402
    attach_cross_attention_modules,
    load_train_config,
    load_yaml_config,
    resolve_fold_checkpoint,
    short_region_name,
)
from src.analysis.splits import family_stratified_kfold  # noqa: E402
from src.models.siamese_gnn import build_siamese_model  # noqa: E402
from src.preprocessing.desikan_atlas import DK_REGION_NAMES  # noqa: E402
from src.training.trainer import (  # noqa: E402
    _fit_fold_comorbidity_normalizer,
    _fit_fold_covariate_normalizer,
)
from training_routine.datasets import TwinBrainDataset, make_twin_collate_fn  # noqa: E402
from training_routine.utils import get_device, set_seed  # noqa: E402

logger = logging.getLogger(__name__)

DPI = 300
N_STRUCT = 68
N_TRACT = 48
TRACT_LABELS = [f"Tract_{i:02d}" for i in range(N_TRACT)]
STRUCT_LABELS = [short_region_name(n) for n in DK_REGION_NAMES]


def _resolve_repo_path(path: Path | str) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = (REPO_ROOT / p).resolve()
    else:
        p = p.resolve()
    return p


def cosine_distance_pooled(z_raw: torch.Tensor, z_fused: torch.Tensor) -> torch.Tensor:
    """Per-sample Δz = 1 − cos(mean_n Z_raw, mean_n Z_fused)."""
    a = F.normalize(z_raw.mean(dim=1), dim=-1, eps=1e-8)
    b = F.normalize(z_fused.mean(dim=1), dim=-1, eps=1e-8)
    return 1.0 - (a * b).sum(dim=-1)


@torch.no_grad()
def accumulate_fold_diagnostics(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    max_batches: Optional[int] = None,
) -> dict[str, Any]:
    """Accumulate attention maps and Δz over a validation loader."""
    bridge = getattr(model, "cross_attention_bridge", None)
    if bridge is None:
        raise RuntimeError("Model has no cross_attention_bridge")

    attn_sum: Optional[torch.Tensor] = None
    n_pairs = 0
    delta_vals: list[float] = []

    for batch_i, batch in enumerate(loader):
        if max_batches is not None and batch_i >= max_batches:
            break
        batch = batch.to(device)
        token_groups = [
            (getattr(batch, "struct_tokens", None), getattr(batch, "tract_tokens", None)),
            (
                getattr(batch, "struct_tokens_b", None),
                getattr(batch, "tract_tokens_b", None),
            ),
        ]
        for struct_t, tract_t in token_groups:
            if struct_t is None or tract_t is None:
                continue
            details = bridge(struct_t, tract_t, return_details=True)
            assert isinstance(details, dict)
            attn = details["attn_weights"].detach().float().cpu()
            q_proj = details["q_proj"].detach().float()
            attended = details["attended"].detach().float()
            deltas = cosine_distance_pooled(q_proj.cpu(), attended.cpu())
            delta_vals.extend(float(x) for x in deltas.tolist())
            bsz = int(attn.size(0))
            if attn_sum is None:
                attn_sum = attn.sum(dim=0)
            else:
                attn_sum = attn_sum + attn.sum(dim=0)
            n_pairs += bsz

    if attn_sum is None or n_pairs == 0:
        raise RuntimeError("No cross-attention pairs accumulated (missing tokens?)")

    attn_mean = (attn_sum / float(n_pairs)).numpy()
    deltas_arr = np.asarray(delta_vals, dtype=np.float64)
    return {
        "attn_mean": attn_mean,
        "n_pair_views": n_pairs,
        "delta_mean": float(np.mean(deltas_arr)),
        "delta_std": float(np.std(deltas_arr)),
        "delta_min": float(np.min(deltas_arr)),
        "delta_median": float(np.median(deltas_arr)),
        "n_delta_samples": int(deltas_arr.size),
        "frac_delta_positive": float(np.mean(deltas_arr > 1e-6)),
    }


def plot_attention_heatmap(
    attn_mean: np.ndarray,
    out_path: Path,
    *,
    top_k_nodes: int = 20,
    top_k_tracts: int = 15,
    dpi: int = DPI,
) -> tuple[list[str], list[str]]:
    """Top cortical nodes × top tracts attention heatmap."""
    if attn_mean.shape != (N_STRUCT, N_TRACT):
        raise ValueError(f"Expected attn ({N_STRUCT}, {N_TRACT}), got {attn_mean.shape}")

    row_scores = attn_mean.sum(axis=1)
    col_scores = attn_mean.sum(axis=0)
    row_idx = np.argsort(row_scores)[::-1][:top_k_nodes]
    col_idx = np.argsort(col_scores)[::-1][:top_k_tracts]
    # Keep display order by score descending
    sub = attn_mean[np.ix_(row_idx, col_idx)]
    y_labels = [STRUCT_LABELS[i] for i in row_idx]
    x_labels = [TRACT_LABELS[i] for i in col_idx]

    fig_h = max(5.5, 0.28 * len(y_labels) + 1.8)
    fig_w = max(7.0, 0.35 * len(x_labels) + 2.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    sns.heatmap(
        sub,
        ax=ax,
        cmap="viridis",
        xticklabels=x_labels,
        yticklabels=y_labels,
        linewidths=0.2,
        linecolor="white",
        cbar_kws={"label": "Mean attention weight"},
    )
    ax.set_xlabel("White-matter tracts (FA/MD tokens)")
    ax.set_ylabel("Cortical DK nodes (CT/SA queries)")
    ax.set_title("Cross-modal attention: T1 queries → DWI keys (Run 38)")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s", out_path)
    return y_labels, x_labels


def top_tracts_report(attn_mean: np.ndarray, *, top_k: int = 5) -> list[dict[str, Any]]:
    col_means = attn_mean.mean(axis=0)
    order = np.argsort(col_means)[::-1][:top_k]
    return [
        {
            "rank": i + 1,
            "tract": TRACT_LABELS[int(j)],
            "tract_index": int(j),
            "mean_attention": float(col_means[j]),
        }
        for i, j in enumerate(order)
    ]


def format_summary_text(summary: dict[str, Any]) -> str:
    lines = [
        "## Cross-modal attention audit (Run 38)",
        "",
        "Architecture: `CrossModalAttentionBridge` — Q = T1 struct tokens (68), "
        "K/V = DWI tract tokens (48). Pre-MHA LayerNorm; **no residual** on the "
        "bridge. Fusion is **parallel** to GNN `encode()` and mixes into "
        "`DualTaskHeads` via `pair_fusion`.",
        "",
        f"- Mean latent shift Δz (1 − cos): "
        f"**{summary['delta_z_mean']:.4f} ± {summary['delta_z_std']:.4f}**",
        f"- Median Δz: {summary['delta_z_median']:.4f}",
        f"- Fraction of samples with Δz > 1e-6: {summary['frac_delta_positive']:.3f}",
        f"- Folds audited: {summary['n_folds']}",
        f"- Pair-views accumulated: {summary['n_pair_views']}",
        "",
        "### Top 5 white-matter tracts by mean cross-attention",
        "",
    ]
    for row in summary["top_tracts"]:
        lines.append(
            f"{row['rank']}. `{row['tract']}` — mean attention = {row['mean_attention']:.4f}"
        )
    lines.append("")
    if summary.get("delta_z_all_positive"):
        lines.append(
            "Empirical check: **Δz > 0** across fold means "
            "(diffusion tokens alter cortical token geometry inside the bridge)."
        )
    else:
        lines.append(
            "WARNING: one or more fold-mean Δz values were ≤ 0 — inspect fold JSON."
        )
    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "run38.yaml",
    )
    p.add_argument(
        "--checkpoint_dir",
        "--checkpoint-dir",
        dest="checkpoint_dir",
        type=Path,
        default=None,
    )
    p.add_argument(
        "--checkpoint-kind",
        default="classification",
        choices=["embedding", "classification", "pareto", "heritability"],
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "cross_attention_audit",
    )
    p.add_argument(
        "--figure-out",
        type=Path,
        default=REPO_ROOT
        / "outputs"
        / "results_figures"
        / "fig4_10_cross_attention_matrix.png",
    )
    p.add_argument("--folds", type=str, default=None, help="Comma-separated fold indices.")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"])
    p.add_argument("--max-val-batches", type=int, default=None)
    p.add_argument("--top-k-nodes", type=int, default=20)
    p.add_argument("--top-k-tracts", type=int, default=15)
    p.add_argument("--dpi", type=int, default=DPI)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config_path = _resolve_repo_path(args.config)
    ycfg = load_yaml_config(config_path)
    train_config_path = _resolve_repo_path(
        ycfg.get("train_config", "runs/38_emb_auc_push/config.json")
    )
    train_cfg = load_train_config(train_config_path)
    if args.seed is not None:
        train_cfg.seed = int(args.seed)
    set_seed(train_cfg.seed)

    ckpt_raw = args.checkpoint_dir or ycfg.get("checkpoint_dir")
    if ckpt_raw is None:
        logger.error("checkpoint_dir not set")
        return 1
    checkpoint_dir = _resolve_repo_path(ckpt_raw)
    out_dir = _resolve_repo_path(args.out_dir)
    figure_out = _resolve_repo_path(args.figure_out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not bool(getattr(train_cfg, "enable_cross_attention", False)):
        logger.error("TrainConfig.enable_cross_attention is False — cannot audit bridge")
        return 1

    device = get_device(args.device)
    data_root = Path(train_cfg.data_root)
    struct_root = getattr(train_cfg, "structural_data_root", None) or data_root
    tract_root = getattr(train_cfg, "tract_data_root", None)
    if tract_root is None:
        logger.error("tract_data_root missing from train config")
        return 1

    ds = TwinBrainDataset(
        data_root,
        pairs_csv=train_cfg.pairs_csv,
        include_zygosities=set(train_cfg.include_zygosities),
        preload=False,
        registry_path=train_cfg.registry_path,
        clinical_codebook_path=train_cfg.clinical_codebook_path,
        covariate_fields=train_cfg.covariate_fields
        if train_cfg.use_covariate_conditioning
        else None,
        use_comorbidity_nodes=train_cfg.resolved_comorb_mode() == "graph_integrated",
        comorb_mode=train_cfg.resolved_comorb_mode(),  # type: ignore[arg-type]
        enable_cross_attention=True,
        structural_data_root=struct_root,
        tract_data_root=tract_root,
    )
    collate_fn = make_twin_collate_fn(
        enable_cross_attention=True,
        structural_subjects_dir=ds.structural_subjects_dir,
        tract_subjects_dir=ds.tract_subjects_dir,
    )
    pairs_df = pd.DataFrame(ds.pairs)
    splits = list(
        family_stratified_kfold(
            pairs_df,
            n_splits=train_cfg.n_splits,
            shuffle=True,
            seed=train_cfg.seed,
        )
    )
    if args.folds:
        fold_indices = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    else:
        fold_indices = list(range(len(splits)))

    fold_summaries: list[dict[str, Any]] = []
    attn_stack: list[np.ndarray] = []

    for fold in fold_indices:
        if fold < 0 or fold >= len(splits):
            logger.error("Fold %d out of range", fold)
            return 1
        ckpt = resolve_fold_checkpoint(checkpoint_dir, fold, args.checkpoint_kind)
        if not ckpt.is_file():
            # Fall back to best.pt for classification if needed
            alt = checkpoint_dir / f"fold_{fold:02d}" / "best.pt"
            if args.checkpoint_kind == "classification" and alt.is_file():
                ckpt = alt
            else:
                logger.warning("Skipping fold %d — missing %s", fold, ckpt)
                continue

        train_idx, val_idx = splits[fold]
        cache_dirty = False
        if train_cfg.use_covariate_conditioning:
            ds.covariate_normalizer = _fit_fold_covariate_normalizer(
                train_cfg, pairs_df, train_idx.tolist()
            )
            cache_dirty = True
        if train_cfg.resolved_comorb_mode() != "off":
            ds.comorbidity_normalizer = _fit_fold_comorbidity_normalizer(
                train_cfg, pairs_df, train_idx.tolist()
            )
            cache_dirty = True
        if cache_dirty:
            ds._cache.clear()

        logger.info("Fold %d: loading %s", fold, ckpt.name)
        model = build_siamese_model(train_cfg.to_siamese()).to(device)
        attach_cross_attention_modules(model, device)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        model.eval()

        val_loader = DataLoader(
            Subset(ds, val_idx.tolist()),
            batch_size=train_cfg.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            drop_last=False,
        )
        fold_diag = accumulate_fold_diagnostics(
            model,
            val_loader,
            device,
            max_batches=args.max_val_batches,
        )
        fold_summaries.append(
            {
                "fold": fold,
                "checkpoint": str(ckpt),
                "delta_mean": fold_diag["delta_mean"],
                "delta_std": fold_diag["delta_std"],
                "delta_min": fold_diag["delta_min"],
                "delta_median": fold_diag["delta_median"],
                "frac_delta_positive": fold_diag["frac_delta_positive"],
                "n_pair_views": fold_diag["n_pair_views"],
                "n_delta_samples": fold_diag["n_delta_samples"],
            }
        )
        attn_stack.append(fold_diag["attn_mean"])
        logger.info(
            "Fold %d: Δz=%.4f±%.4f  frac>0=%.3f  n_views=%d",
            fold,
            fold_diag["delta_mean"],
            fold_diag["delta_std"],
            fold_diag["frac_delta_positive"],
            fold_diag["n_pair_views"],
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not attn_stack:
        logger.error("No folds produced diagnostics")
        return 1

    attn_mean = np.mean(np.stack(attn_stack, axis=0), axis=0)
    fold_delta_means = np.asarray([f["delta_mean"] for f in fold_summaries], dtype=np.float64)
    top_tracts = top_tracts_report(attn_mean, top_k=5)
    summary = {
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_kind": args.checkpoint_kind,
        "architecture": {
            "module": "CrossModalAttentionBridge",
            "q": "struct_tokens (T1 CT/SA, 68)",
            "k_v": "tract_tokens (DWI FA/MD, 48)",
            "residual": False,
            "parallel_to_gnn_encode": True,
            "downstream": "pair_fusion → DualTaskHeads",
        },
        "n_folds": len(fold_summaries),
        "n_pair_views": int(sum(f["n_pair_views"] for f in fold_summaries)),
        "delta_z_mean": float(np.mean(fold_delta_means)),
        "delta_z_std": float(np.std(fold_delta_means)),
        "delta_z_median": float(np.median(fold_delta_means)),
        "frac_delta_positive": float(
            np.mean([f["frac_delta_positive"] for f in fold_summaries])
        ),
        "delta_z_all_positive": bool(np.all(fold_delta_means > 1e-6)),
        "top_tracts": top_tracts,
        "artifacts": {
            "attention_mean_npy": str(out_dir / "attention_mean.npy"),
            "attention_mean_csv": str(out_dir / "attention_mean.csv"),
            "latent_shift_per_fold": str(out_dir / "latent_shift_per_fold.json"),
            "figure": str(figure_out),
        },
    }

    np.save(out_dir / "attention_mean.npy", attn_mean)
    pd.DataFrame(attn_mean, index=STRUCT_LABELS, columns=TRACT_LABELS).to_csv(
        out_dir / "attention_mean.csv"
    )
    (out_dir / "latent_shift_per_fold.json").write_text(
        json.dumps({"folds": fold_summaries}, indent=2)
    )
    (out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2))

    plot_attention_heatmap(
        attn_mean,
        figure_out,
        top_k_nodes=args.top_k_nodes,
        top_k_tracts=args.top_k_tracts,
        dpi=args.dpi,
    )

    text = format_summary_text(summary)
    (out_dir / "audit_summary.md").write_text(text)
    print(text)

    if not summary["delta_z_all_positive"]:
        logger.warning("Δz was not strictly positive for all fold means")
        return 2
    logger.info("Audit complete. Mean Δz=%.4f", summary["delta_z_mean"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
