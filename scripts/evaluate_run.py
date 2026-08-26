#!/usr/bin/env python
"""Post-hoc MZ vs DZ classification metrics from a trained Siamese run.

Loads ``config.json`` and ``fold_XX/best.pt``, re-encodes the validation fold
with the same CV splits as training, and writes ROC curves, confusion matrices,
and sklearn classification metrics (precision, recall, F1).

Usage
-----
    python scripts/evaluate_run.py \\
        --run-dir runs/twinsuk_ct_sa_ragconv \\
        --output-dir runs/twinsuk_ct_sa_ragconv/eval
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    auc as sklearn_auc,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
)
from torch.utils.data import DataLoader, Subset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis.heritability import (  # noqa: E402
    falconer_h2,
    pair_similarities_from_embeddings,
    twin_separation_metrics,
)
from src.analysis.metrics_aggregate import aggregate_numeric  # noqa: E402
from src.analysis.splits import family_stratified_kfold  # noqa: E402
from src.models.siamese_gnn import build_siamese_model  # noqa: E402
from src.training import TrainConfig  # noqa: E402
from src.training.trainer import (  # noqa: E402
    _fit_fold_comorbidity_normalizer,
    _fit_fold_covariate_normalizer,
)
from training_routine.datasets import (  # noqa: E402
    TwinBrainDataset,
    make_twin_collate_fn,
    twin_collate,
)
from training_routine.utils import get_device, set_seed  # noqa: E402

logger = logging.getLogger(__name__)


def _load_train_config(path: Path) -> TrainConfig:
    raw: dict[str, Any] = json.loads(path.read_text())
    if raw.get("gcn_channel_dims") is not None:
        raw["gcn_channel_dims"] = tuple(raw["gcn_channel_dims"])
    if raw.get("modality_feature_dims") is not None:
        raw["modality_feature_dims"] = tuple(raw["modality_feature_dims"])
    if isinstance(raw.get("include_zygosities"), list):
        raw["include_zygosities"] = tuple(raw["include_zygosities"])
    if isinstance(raw.get("modality_names"), list):
        raw["modality_names"] = tuple(raw["modality_names"])
    if isinstance(raw.get("covariate_fields"), list):
        raw["covariate_fields"] = tuple(raw["covariate_fields"])
    for key in (
        "data_root",
        "output_dir",
        "h2_prior_mask_path",
        "registry_path",
        "clinical_codebook_path",
        "tract_data_root",
        "structural_data_root",
    ):
        if isinstance(raw.get(key), str):
            raw[key] = Path(raw[key])
    kwargs: dict[str, Any] = {}
    for field in TrainConfig.__dataclass_fields__:
        if field in raw:
            kwargs[field] = raw[field]
    return TrainConfig(**kwargs)


def _resolve_fold_checkpoint(run_dir: Path, fold: int, kind: str) -> Path:
    """Resolve fold checkpoint path for Pareto / classification / heritability."""
    if kind == "classification":
        return run_dir / f"fold_{fold:02d}_best_classification.pt"
    if kind == "heritability":
        return run_dir / f"fold_{fold:02d}_best_heritability.pt"
    # Default: joint Pareto (or legacy best.pt)
    pareto = run_dir / f"fold_{fold:02d}" / "best_pareto.pt"
    best = run_dir / f"fold_{fold:02d}" / "best.pt"
    if kind == "pareto" and pareto.is_file():
        return pareto
    return best


def _attach_cross_attention_modules(model: torch.nn.Module, device: torch.device) -> None:
    """Mirror trainer wiring so Run-30 checkpoints load cleanly."""
    from src.models.extensions.cross_attention import CrossModalAttentionBridge

    model.cross_attention_bridge = CrossModalAttentionBridge(
        embed_dim=model.fused_dim,
        struct_in_dim=2,
        tract_in_dim=2,
    ).to(device)
    if hasattr(model, "attach_cross_attention_pair_fusion"):
        model.attach_cross_attention_pair_fusion()
        model.pair_fusion = model.pair_fusion.to(device)  # type: ignore[union-attr]


def cosine_distances(z_a: torch.Tensor, z_b: torch.Tensor) -> np.ndarray:
    """Per-pair cosine distance in [0, 2] (lower = more similar)."""
    za = F.normalize(z_a, dim=-1, eps=1e-8)
    zb = F.normalize(z_b, dim=-1, eps=1e-8)
    return (1.0 - (za * zb).sum(dim=-1)).detach().cpu().numpy()


def mz_dz_arrays(
    distances: np.ndarray,
    zygosities: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mz_distances, dz_distances, y_true) for binary MZ/DZ classification."""
    zy = np.asarray(zygosities)
    mz_mask = zy == "MZ"
    dz_mask = zy == "DZ"
    mz_d = distances[mz_mask]
    dz_d = distances[dz_mask]
    if mz_d.size == 0 or dz_d.size == 0:
        raise ValueError(
            f"Need both MZ and DZ pairs in validation fold; got MZ={mz_d.size} DZ={dz_d.size}"
        )
    y_true = np.concatenate([np.ones(mz_d.size, dtype=int), np.zeros(dz_d.size, dtype=int)])
    return mz_d, dz_d, y_true


def midpoint_threshold(mz_d: np.ndarray, dz_d: np.ndarray) -> float:
    """Same rule as ``twin_separation_metrics`` pair_accuracy."""
    return 0.5 * (float(np.mean(mz_d)) + float(np.mean(dz_d)))


def youden_threshold(y_true: np.ndarray, distances: np.ndarray) -> float:
    """Distance threshold maximising TPR − FPR on the ROC (lower distance → MZ)."""
    fpr, tpr, thresholds = roc_curve(y_true, -distances)
    if thresholds.size == 0:
        return float("nan")
    finite = np.isfinite(thresholds)
    if not finite.any():
        return float("nan")
    fpr = fpr[finite]
    tpr = tpr[finite]
    thresholds = thresholds[finite]
    j = tpr - fpr
    best = int(np.argmax(j))
    return float(-thresholds[best])


def binary_metrics(
    y_true: np.ndarray,
    distances: np.ndarray,
    threshold: float,
) -> dict[str, float | int | list[list[int]]]:
    """Predict MZ when distance < threshold (closer embeddings)."""
    y_pred = (distances < threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


def roc_arrays(y_true: np.ndarray, distances: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """ROC for MZ=positive; higher score (-distance) means more MZ-like."""
    y_score = -distances
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    auc_val = float(sklearn_auc(fpr, tpr)) if fpr.size > 1 else float("nan")
    return fpr, tpr, thresholds, auc_val


# Re-export shared dual-head helpers (single source: src.analysis.dual_head_metrics).
from src.analysis.dual_head_metrics import (  # noqa: E402
    binary_score_auc,
    dual_head_metrics_from_logits,
)


def plot_roc_curve(
    fpr: np.ndarray,
    tpr: np.ndarray,
    auc_val: float,
    output: Path,
    *,
    dpi: int = 130,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5), dpi=dpi)
    ax.plot(fpr, tpr, lw=2, label=f"ROC (AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("MZ vs DZ — validation fold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    output: Path,
    *,
    title: str = "Confusion matrix (DZ=0, MZ=1)",
    dpi: int = 130,
) -> None:
    fig, ax = plt.subplots(figsize=(5, 4), dpi=dpi)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred DZ", "Pred MZ"])
    ax.set_yticklabels(["True DZ", "True MZ"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def encode_validation_fold(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[str], dict[str, float]]:
    """Encode validation pairs; returns encoder outputs + dual-head metrics."""
    model.eval()
    z_a_list: list[torch.Tensor] = []
    z_b_list: list[torch.Tensor] = []
    zygosities: list[str] = []
    zyg_logit_chunks: list[torch.Tensor] = []
    kin_logit_chunks: list[torch.Tensor] = []
    zyg_y_chunks: list[torch.Tensor] = []
    kin_y_chunks: list[torch.Tensor] = []
    for batch in val_loader:
        batch = batch.to(device)
        z_a = model.encode(batch.data_a, getattr(batch, "covariates_a", None))
        z_b = model.encode(batch.data_b, getattr(batch, "covariates_b", None))
        z_a_list.append(z_a.detach().cpu())
        z_b_list.append(z_b.detach().cpu())
        zygosities.extend(batch.zygosities)
        if hasattr(model, "classify_pair"):
            bridge = getattr(model, "cross_attention_bridge", None)
            struct_t = getattr(batch, "struct_tokens", None)
            tract_t = getattr(batch, "tract_tokens", None)
            struct_b = getattr(batch, "struct_tokens_b", None)
            tract_b = getattr(batch, "tract_tokens_b", None)
            if (
                bridge is not None
                and getattr(model, "pair_fusion", None) is not None
                and struct_t is not None
                and tract_t is not None
                and struct_b is not None
                and tract_b is not None
            ):
                cross_a = bridge(struct_t, tract_t)
                cross_b = bridge(struct_b, tract_b)
                zyg_logits, kin_logits = model.classify_pair(
                    z_a, z_b, cross_a=cross_a, cross_b=cross_b
                )
            else:
                zyg_logits, kin_logits = model.classify_pair(z_a, z_b)
            zyg_y = getattr(batch, "zygosity_label", None)
            kin_y = getattr(batch, "kinship_label", None)
            if (
                zyg_logits is not None
                and kin_logits is not None
                and zyg_y is not None
                and kin_y is not None
            ):
                zyg_logit_chunks.append(zyg_logits.detach().cpu())
                kin_logit_chunks.append(kin_logits.detach().cpu())
                zyg_y_chunks.append(zyg_y.detach().cpu())
                kin_y_chunks.append(kin_y.detach().cpu())
    if zyg_logit_chunks:
        head_metrics = dual_head_metrics_from_logits(
            torch.cat(zyg_logit_chunks, dim=0),
            torch.cat(kin_logit_chunks, dim=0),
            torch.cat(zyg_y_chunks, dim=0),
            torch.cat(kin_y_chunks, dim=0),
        )
    else:
        head_metrics = dual_head_metrics_from_logits(None, None, None, None)
    return (
        torch.cat(z_a_list, dim=0),
        torch.cat(z_b_list, dim=0),
        zygosities,
        head_metrics,
    )


def evaluate_fold(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    *,
    fold: int,
    output_dir: Path,
    dpi: int,
) -> dict[str, Any]:
    z_a, z_b, zygosities, head_metrics = encode_validation_fold(
        model, val_loader, device
    )
    distances = cosine_distances(z_a, z_b)
    sep = twin_separation_metrics(z_a, z_b, zygosities, distance_metric="cosine")

    mz_d, dz_d, y_true = mz_dz_arrays(distances, zygosities)
    all_d = np.concatenate([mz_d, dz_d])
    mid_t = midpoint_threshold(mz_d, dz_d)
    mid_metrics = binary_metrics(y_true, all_d, mid_t)

    fpr, tpr, _, auc_val = roc_arrays(y_true, all_d)
    youden_t = youden_threshold(y_true, all_d)
    youden_metrics = binary_metrics(y_true, all_d, youden_t)

    sims = pair_similarities_from_embeddings(z_a, z_b, zygosities, metric="cosine")
    h2_est = falconer_h2(
        sims.get("MZ", torch.empty(0)),
        sims.get("DZ", torch.empty(0)),
        bootstrap=1000,
        rng_seed=fold,
        method="cosine_encoder",
    )

    fold_tag = f"fold_{fold:02d}"
    plot_roc_curve(fpr, tpr, auc_val, output_dir / f"{fold_tag}_roc.png", dpi=dpi)
    cm_arr = np.asarray(mid_metrics["confusion_matrix"], dtype=int)
    plot_confusion_matrix(
        cm_arr,
        output_dir / f"{fold_tag}_confusion_matrix.png",
        title=f"Confusion matrix — {fold_tag} (midpoint threshold)",
        dpi=dpi,
    )

    return {
        "fold": fold,
        "n_val_pairs": int(len(zygosities)),
        "n_mz": int(mz_d.size),
        "n_dz": int(dz_d.size),
        "separation_metrics": sep,
        "heritability": h2_est.as_dict(),
        "auc": auc_val,
        "midpoint_threshold": mid_metrics,
        "youden_threshold": youden_metrics,
        "zygosity_accuracy": head_metrics["zygosity_accuracy"],
        "zygosity_auc": head_metrics["zygosity_auc"],
        "kinship_accuracy": head_metrics["kinship_accuracy"],
        "kinship_auc": head_metrics["kinship_auc"],
        "n_zygosity": head_metrics["n_zygosity"],
        "n_kinship": head_metrics["n_kinship"],
        "artifacts": {
            "roc_png": str(output_dir / f"{fold_tag}_roc.png"),
            "confusion_matrix_png": str(output_dir / f"{fold_tag}_confusion_matrix.png"),
        },
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True, help="Training run with config.json and fold_XX/best.pt")
    p.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Override TrainConfig.data_root (default: from config.json).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to write metrics and figures (default: {run-dir}/eval).",
    )
    p.add_argument(
        "--pairs-csv",
        type=str,
        default=None,
        help="Override pairs table filename under data-root (default: from config.json).",
    )
    p.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Evaluate a single fold only (default: all folds with checkpoints).",
    )
    p.add_argument(
        "--checkpoint-kind",
        default="best",
        choices=["best", "pareto", "classification", "heritability"],
        help=(
            "Which specialized checkpoint to evaluate. "
            "'classification' uses fold_XX_best_classification.pt (AUC-first)."
        ),
    )
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--dpi", type=int, default=130)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    run_dir = args.run_dir.expanduser().resolve()
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        logger.error("Missing %s", config_path)
        return 1

    cfg = _load_train_config(config_path)
    set_seed(cfg.seed)
    device = get_device(args.device)

    data_root = args.data_root.expanduser().resolve() if args.data_root else Path(cfg.data_root)
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else run_dir / "eval"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs_csv = args.pairs_csv if args.pairs_csv is not None else cfg.pairs_csv
    enable_xa = bool(getattr(cfg, "enable_cross_attention", False))
    struct_root = getattr(cfg, "structural_data_root", None) or data_root
    tract_root = getattr(cfg, "tract_data_root", None)
    if enable_xa and tract_root is None:
        logger.error(
            "enable_cross_attention=True in config but tract_data_root is missing"
        )
        return 1

    ds = TwinBrainDataset(
        data_root,
        pairs_csv=pairs_csv,
        include_zygosities=set(cfg.include_zygosities),
        preload=True,
        registry_path=cfg.registry_path
        if (cfg.use_covariate_conditioning or cfg.resolved_comorb_mode() != "off")
        else None,
        clinical_codebook_path=cfg.clinical_codebook_path,
        covariate_fields=cfg.covariate_fields if cfg.use_covariate_conditioning else None,
        use_comorbidity_nodes=cfg.resolved_comorb_mode() == "graph_integrated",
        comorb_mode=cfg.resolved_comorb_mode(),  # type: ignore[arg-type]
        enable_cross_attention=enable_xa,
        structural_data_root=struct_root if enable_xa else None,
        tract_data_root=tract_root if enable_xa else None,
    )
    collate_fn = (
        make_twin_collate_fn(
            enable_cross_attention=True,
            structural_subjects_dir=ds.structural_subjects_dir,
            tract_subjects_dir=ds.tract_subjects_dir,
        )
        if enable_xa
        else twin_collate
    )
    pairs_df = pd.DataFrame(ds.pairs)
    splits = list(
        family_stratified_kfold(
            pairs_df, n_splits=cfg.n_splits, shuffle=True, seed=cfg.seed
        )
    )
    if not splits:
        logger.error("No CV splits produced (empty pairs table?)")
        return 1

    fold_indices = (
        [args.fold]
        if args.fold is not None
        else list(range(len(splits)))
    )

    per_fold: list[dict[str, Any]] = []
    for fold in fold_indices:
        if fold < 0 or fold >= len(splits):
            logger.error("Fold %d out of range (n_splits=%d)", fold, len(splits))
            return 1
        ckpt = _resolve_fold_checkpoint(run_dir, fold, args.checkpoint_kind)
        if not ckpt.is_file():
            logger.warning("Skipping fold %d — missing checkpoint %s", fold, ckpt)
            continue

        train_idx, val_idx = splits[fold]
        cache_dirty = False
        if cfg.use_covariate_conditioning:
            ds.covariate_normalizer = _fit_fold_covariate_normalizer(
                cfg, pairs_df, train_idx.tolist()
            )
            cache_dirty = True
        if cfg.resolved_comorb_mode() != "off":
            ds.comorbidity_normalizer = _fit_fold_comorbidity_normalizer(
                cfg, pairs_df, train_idx.tolist()
            )
            cache_dirty = True
        if cache_dirty:
            ds._cache.clear()

        logger.info(
            "Evaluating fold %d from %s (checkpoint_kind=%s, cross_attn=%s)",
            fold,
            ckpt,
            args.checkpoint_kind,
            enable_xa,
        )
        model = build_siamese_model(cfg.to_siamese()).to(device)
        if enable_xa:
            _attach_cross_attention_modules(model, device)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        model.eval()

        val_loader = DataLoader(
            Subset(ds, val_idx.tolist()),
            batch_size=cfg.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            drop_last=False,
        )
        per_fold.append(
            evaluate_fold(
                model,
                val_loader,
                device,
                fold=fold,
                output_dir=output_dir,
                dpi=args.dpi,
            )
        )

    if not per_fold:
        logger.error("No folds evaluated — check that best.pt checkpoints exist.")
        return 1

    summary = {
        "run_dir": str(run_dir),
        "data_root": str(data_root),
        "checkpoint_kind": args.checkpoint_kind,
        "enable_cross_attention": enable_xa,
        "n_folds_evaluated": len(per_fold),
        "per_fold": per_fold,
        "aggregate": {
            "auc": aggregate_numeric(per_fold, ("auc",)),
            "pair_accuracy": aggregate_numeric(per_fold, ("separation_metrics", "pair_accuracy")),
            "distance_gap": aggregate_numeric(per_fold, ("separation_metrics", "distance_gap")),
            "h2": aggregate_numeric(per_fold, ("heritability", "h2")),
            "zygosity_accuracy": aggregate_numeric(per_fold, ("zygosity_accuracy",)),
            "zygosity_auc": aggregate_numeric(per_fold, ("zygosity_auc",)),
            "kinship_accuracy": aggregate_numeric(per_fold, ("kinship_accuracy",)),
            "kinship_auc": aggregate_numeric(per_fold, ("kinship_auc",)),
            "precision_midpoint": aggregate_numeric(per_fold, ("midpoint_threshold", "precision")),
            "recall_midpoint": aggregate_numeric(per_fold, ("midpoint_threshold", "recall")),
            "f1_midpoint": aggregate_numeric(per_fold, ("midpoint_threshold", "f1")),
            "precision_youden": aggregate_numeric(per_fold, ("youden_threshold", "precision")),
            "recall_youden": aggregate_numeric(per_fold, ("youden_threshold", "recall")),
            "f1_youden": aggregate_numeric(per_fold, ("youden_threshold", "f1")),
        },
    }

    summary_path = output_dir / "metrics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    logger.info("Wrote %s", summary_path)
    agg = summary["aggregate"]
    logger.info(
        "Mean AUC=%.3f  zygAUC=%.3f  kinAUC=%.3f  h²=%.3f",
        agg["auc"]["mean"],
        agg["zygosity_auc"]["mean"],
        agg["kinship_auc"]["mean"],
        agg["h2"]["mean"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
