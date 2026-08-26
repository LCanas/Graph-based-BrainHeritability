#!/usr/bin/env python
"""Post-hoc zygosity linear probing on frozen twin-graph embeddings.

For each original CV fold, this script:

1. recreates the family-stratified train/validation split,
2. loads that fold's ``best.pt`` and freezes the complete GNN,
3. extracts static graph embeddings for MZ/DZ pairs only,
4. trains a small MLP on the training-fold embeddings, and
5. saves the probe with the highest validation zygosity ROC-AUC.

UNREL pairs are excluded because they have no zygosity target. The encoder is
never optimized, and validation embeddings are never used to fit feature
normalization or probe weights.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from torch import Tensor
from torch.utils.data import DataLoader, Subset, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_run import _load_train_config  # noqa: E402
from src.analysis.splits import family_stratified_kfold  # noqa: E402
from src.models.siamese_gnn import build_siamese_model  # noqa: E402
from src.training.trainer import (  # noqa: E402
    _fit_fold_comorbidity_normalizer,
    _fit_fold_covariate_normalizer,
)
from training_routine.datasets import TwinBrainDataset, twin_collate  # noqa: E402
from training_routine.utils import get_device, set_seed  # noqa: E402

logger = logging.getLogger(__name__)


class ZygosityProbeMLP(nn.Module):
    """Two-hidden-layer binary classifier over concatenated twin embeddings."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, int] = (64, 32),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h2, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return one binary logit per pair; apply sigmoid for probabilities."""
        return self.net(x).squeeze(-1)


class BinaryFocalLoss(nn.Module):
    """Binary focal loss over logits."""

    def __init__(self, gamma: float = 2.0, alpha: float = 1.0) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError("gamma must be non-negative")
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.gamma = float(gamma)
        self.alpha = float(alpha)

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        return (self.alpha * (1.0 - pt).pow(self.gamma) * bce).mean()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-dir",
        type=Path,
        default=REPO_ROOT
        / "runs/twinsuk_comorb_graph_integrated_pareto_focal_dropedge",
        help="Upgraded run containing config.json and fold_XX/best.pt.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: {run-dir}/decoupled_probe).",
    )
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--pairs-csv", type=str, default=None)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--extract-batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--focal-alpha", type=float, default=1.0)
    p.add_argument(
        "--balanced-bce",
        action="store_true",
        help="Use positive-class-balanced BCE instead of focal loss.",
    )
    p.add_argument(
        "--reuse-embeddings",
        action="store_true",
        help="Reuse fold embeddings.pt files when present.",
    )
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def _safe_auc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    if labels.size < 2 or np.unique(labels).size < 2:
        return float("nan")
    return float(roc_auc_score(labels, probabilities))


def _pair_features(z_a: Tensor, z_b: Tensor) -> Tensor:
    """Concatenate Twin A/B embeddings, producing ``2 * encoder_dim`` inputs."""
    if z_a.shape != z_b.shape:
        raise ValueError(f"Twin embedding shapes differ: {z_a.shape} vs {z_b.shape}")
    return torch.cat([z_a, z_b], dim=-1)


@torch.no_grad()
def extract_pair_embeddings(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    pair_indices: np.ndarray,
) -> dict[str, Tensor]:
    """Extract frozen MZ/DZ pair embeddings in deterministic loader order."""
    model.eval()
    z_a_chunks: list[Tensor] = []
    z_b_chunks: list[Tensor] = []
    label_chunks: list[Tensor] = []
    for batch in loader:
        batch = batch.to(device)
        z_a = model.encode(batch.data_a, getattr(batch, "covariates_a", None))
        z_b = model.encode(batch.data_b, getattr(batch, "covariates_b", None))
        z_a_chunks.append(z_a.detach().cpu())
        z_b_chunks.append(z_b.detach().cpu())
        label_chunks.append(batch.zygosity_label.detach().cpu())

    if not z_a_chunks:
        raise RuntimeError("Embedding loader produced no batches")
    z_a_all = torch.cat(z_a_chunks)
    z_b_all = torch.cat(z_b_chunks)
    labels_all = torch.cat(label_chunks).long()
    if len(pair_indices) != labels_all.numel():
        raise RuntimeError(
            f"Pair-index/embedding count mismatch: {len(pair_indices)} vs "
            f"{labels_all.numel()}"
        )

    # Explicitly remove UNREL / unknown labels from the zygosity probe.
    valid = labels_all >= 0
    z_a = z_a_all[valid]
    z_b = z_b_all[valid]
    labels = labels_all[valid]
    indices = torch.as_tensor(pair_indices, dtype=torch.long)[valid]
    return {
        "z_a": z_a,
        "z_b": z_b,
        "features": _pair_features(z_a, z_b),
        "labels": labels,
        "pair_indices": indices,
    }


def _standardize_from_train(
    train_x: Tensor, val_x: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Fit standardization on train only, then transform train and validation."""
    mean = train_x.mean(dim=0)
    std = train_x.std(dim=0, unbiased=False).clamp_min(1e-6)
    return (train_x - mean) / std, (val_x - mean) / std, mean, std


@torch.no_grad()
def _probe_metrics(
    model: nn.Module, features: Tensor, labels: Tensor, device: torch.device
) -> tuple[float, float, np.ndarray]:
    model.eval()
    probabilities = torch.sigmoid(model(features.to(device))).cpu().numpy()
    targets = labels.cpu().numpy()
    auc = _safe_auc(targets, probabilities)
    accuracy = float(accuracy_score(targets, probabilities >= 0.5))
    return auc, accuracy, probabilities


def train_probe(
    train_features: Tensor,
    train_labels: Tensor,
    val_features: Tensor,
    val_labels: Tensor,
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    focal_gamma: float,
    focal_alpha: float,
    balanced_bce: bool,
    seed: int,
    fold: int,
) -> tuple[ZygosityProbeMLP, dict[str, Any]]:
    """Fit one probe and retain weights maximizing validation ROC-AUC."""
    set_seed(seed)
    probe = ZygosityProbeMLP(train_features.shape[1], dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(
        probe.parameters(), lr=lr, weight_decay=weight_decay
    )
    if balanced_bce:
        n_pos = float((train_labels == 1).sum())
        n_neg = float((train_labels == 0).sum())
        pos_weight = torch.tensor(
            [n_neg / max(n_pos, 1.0)], dtype=torch.float32, device=device
        )
        loss_fn: nn.Module = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        loss_name = "balanced_bce"
    else:
        loss_fn = BinaryFocalLoss(gamma=focal_gamma, alpha=focal_alpha)
        loss_name = "focal"

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(train_features, train_labels.float()),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    best_auc = float("-inf")
    best_accuracy = float("nan")
    best_epoch = -1
    best_state: dict[str, Tensor] | None = None
    history: list[dict[str, float | int]] = []

    for epoch in range(epochs):
        probe.train()
        train_loss_sum = 0.0
        n_train = 0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = probe(x_batch)
            loss = loss_fn(logits, y_batch)
            loss.backward()
            optimizer.step()
            n = y_batch.numel()
            train_loss_sum += float(loss.detach()) * n
            n_train += n

        probe.eval()
        with torch.no_grad():
            val_logits = probe(val_features.to(device))
            val_loss = float(loss_fn(val_logits, val_labels.float().to(device)))
        val_auc, val_accuracy, _ = _probe_metrics(
            probe, val_features, val_labels, device
        )
        train_loss = train_loss_sum / max(n_train, 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "val_auc": val_auc,
            }
        )

        improved = np.isfinite(val_auc) and val_auc > best_auc
        if improved:
            best_auc = val_auc
            best_accuracy = val_accuracy
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in probe.state_dict().items()
            }
        logger.info(
            "[fold %d] probe epoch %03d/%03d | train=%.5f val=%.5f "
            "acc=%.3f AUC=%.3f%s",
            fold,
            epoch + 1,
            epochs,
            train_loss,
            val_loss,
            val_accuracy,
            val_auc,
            " *" if improved else "",
        )

    if best_state is None:
        raise RuntimeError(f"Fold {fold}: validation AUC was undefined for all epochs")
    probe.load_state_dict(best_state)
    return probe, {
        "best_epoch": best_epoch,
        "best_val_auc": best_auc,
        "best_val_accuracy": best_accuracy,
        "loss": loss_name,
        "history": history,
    }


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


def _format_summary(per_fold: list[dict[str, Any]]) -> str:
    lines = [
        "",
        "Decoupled zygosity probe (frozen GNN)",
        "Fold | Best epoch | Val AUC | Val accuracy | Train N | Val N",
        "-----|------------|---------|--------------|---------|------",
    ]
    for row in per_fold:
        lines.append(
            f"{row['fold']:>4d} | {row['best_epoch'] + 1:>10d} | "
            f"{row['best_val_auc']:.3f}   | {row['best_val_accuracy']:.3f}        | "
            f"{row['n_train']:>7d} | {row['n_val']:>5d}"
        )
    aucs = np.asarray([r["best_val_auc"] for r in per_fold], dtype=float)
    accuracies = np.asarray(
        [r["best_val_accuracy"] for r in per_fold], dtype=float
    )
    lines.extend(
        [
            "-----|------------|---------|--------------|---------|------",
            f"Mean ± SD AUC:      {np.nanmean(aucs):.3f} ± {np.nanstd(aucs):.3f}",
            "Mean ± SD accuracy: "
            f"{np.nanmean(accuracies):.3f} ± {np.nanstd(accuracies):.3f}",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")

    run_dir = args.run_dir.expanduser().resolve()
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
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else run_dir / "decoupled_probe"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = _build_dataset(cfg, data_root, pairs_csv)
    pairs_df = pd.DataFrame(dataset.pairs)
    splits = list(
        family_stratified_kfold(
            pairs_df, n_splits=cfg.n_splits, shuffle=True, seed=cfg.seed
        )
    )
    logger.info(
        "Loaded %d pairs; frozen-probe device=%s; folds=%d",
        len(pairs_df),
        device,
        len(splits),
    )

    per_fold: list[dict[str, Any]] = []
    extract_batch_size = args.extract_batch_size or cfg.batch_size
    for fold, (train_idx, val_idx) in enumerate(splits):
        fold_dir = output_dir / f"fold_{fold:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        embedding_path = fold_dir / "embeddings.pt"
        checkpoint_path = run_dir / f"fold_{fold:02d}" / "best.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing fold checkpoint: {checkpoint_path}")

        if args.reuse_embeddings and embedding_path.is_file():
            logger.info("[fold %d] Reusing %s", fold, embedding_path)
            embedding_payload = torch.load(
                embedding_path, map_location="cpu", weights_only=False
            )
            train_emb = embedding_payload["train"]
            val_emb = embedding_payload["val"]
            encoder_dim = int(embedding_payload["encoder_dim"])
        else:
            # Refit all preprocessing exclusively on this fold's training rows,
            # matching the original training routine.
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
            state = torch.load(
                checkpoint_path, map_location=device, weights_only=False
            )
            model.load_state_dict(state["model_state_dict"])
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)

            train_loader = DataLoader(
                Subset(dataset, train_idx.tolist()),
                batch_size=extract_batch_size,
                shuffle=False,
                collate_fn=twin_collate,
                drop_last=False,
            )
            val_loader = DataLoader(
                Subset(dataset, val_idx.tolist()),
                batch_size=extract_batch_size,
                shuffle=False,
                collate_fn=twin_collate,
                drop_last=False,
            )
            logger.info("[fold %d] Extracting frozen train embeddings", fold)
            train_emb = extract_pair_embeddings(
                model, train_loader, device, train_idx
            )
            logger.info("[fold %d] Extracting frozen validation embeddings", fold)
            val_emb = extract_pair_embeddings(model, val_loader, device, val_idx)
            encoder_dim = int(train_emb["z_a"].shape[1])
            embedding_payload = {
                "fold": fold,
                "encoder_dim": encoder_dim,
                "pair_feature_dim": int(train_emb["features"].shape[1]),
                "pair_feature": "concat_z_a_z_b",
                "train": train_emb,
                "val": val_emb,
            }
            torch.save(embedding_payload, embedding_path)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        train_x, val_x, feature_mean, feature_std = _standardize_from_train(
            train_emb["features"].float(), val_emb["features"].float()
        )
        train_y = train_emb["labels"].long()
        val_y = val_emb["labels"].long()
        if torch.unique(train_y).numel() < 2 or torch.unique(val_y).numel() < 2:
            raise RuntimeError(f"Fold {fold}: MZ and DZ are both required")
        logger.info(
            "[fold %d] encoder_dim=%d probe_input_dim=%d train=%d val=%d",
            fold,
            encoder_dim,
            train_x.shape[1],
            train_y.numel(),
            val_y.numel(),
        )

        probe, metrics = train_probe(
            train_x,
            train_y,
            val_x,
            val_y,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            focal_gamma=args.focal_gamma,
            focal_alpha=args.focal_alpha,
            balanced_bce=args.balanced_bce,
            seed=cfg.seed + fold,
            fold=fold,
        )
        best_auc, best_accuracy, val_probabilities = _probe_metrics(
            probe, val_x, val_y, device
        )
        checkpoint = {
            "model_state_dict": {
                key: value.detach().cpu() for key, value in probe.state_dict().items()
            },
            "fold": fold,
            "input_dim": int(train_x.shape[1]),
            "encoder_dim": encoder_dim,
            "feature_mean": feature_mean,
            "feature_std": feature_std,
            "best_epoch": metrics["best_epoch"],
            "best_val_auc": best_auc,
            "best_val_accuracy": best_accuracy,
            "config": vars(args),
        }
        torch.save(checkpoint, fold_dir / "best_probe.pt")

        result = {
            "fold": fold,
            "best_epoch": int(metrics["best_epoch"]),
            "best_val_auc": best_auc,
            "best_val_accuracy": best_accuracy,
            "n_train": int(train_y.numel()),
            "n_val": int(val_y.numel()),
            "n_train_mz": int((train_y == 1).sum()),
            "n_train_dz": int((train_y == 0).sum()),
            "n_val_mz": int((val_y == 1).sum()),
            "n_val_dz": int((val_y == 0).sum()),
            "encoder_dim": encoder_dim,
            "probe_input_dim": int(train_x.shape[1]),
            "loss": metrics["loss"],
            "checkpoint": str(fold_dir / "best_probe.pt"),
            "embeddings": str(embedding_path),
            "history": metrics["history"],
            "val_pair_indices": val_emb["pair_indices"].tolist(),
            "val_labels": val_y.tolist(),
            "val_probabilities": val_probabilities.tolist(),
        }
        (fold_dir / "probe_result.json").write_text(
            json.dumps(result, indent=2, default=str)
        )
        per_fold.append(result)

    aucs = np.asarray([r["best_val_auc"] for r in per_fold], dtype=float)
    accuracies = np.asarray(
        [r["best_val_accuracy"] for r in per_fold], dtype=float
    )
    summary = {
        "run_dir": str(run_dir),
        "output_dir": str(output_dir),
        "n_folds": len(per_fold),
        "split_seed": cfg.seed,
        "split_method": "family_stratified_kfold",
        "encoder_frozen": True,
        "pair_feature": "concat_z_a_z_b",
        "probe_hidden_dims": [64, 32],
        "probe_dropout": args.dropout,
        "epochs": args.epochs,
        "loss": "balanced_bce" if args.balanced_bce else "focal",
        "focal_gamma": args.focal_gamma,
        "focal_alpha": args.focal_alpha,
        "mean_auc": float(np.nanmean(aucs)),
        "std_auc": float(np.nanstd(aucs)),
        "mean_accuracy": float(np.nanmean(accuracies)),
        "std_accuracy": float(np.nanstd(accuracies)),
        "per_fold": [
            {key: value for key, value in row.items() if key != "history"}
            for row in per_fold
        ],
        "source_train_config": asdict(cfg),
    }
    summary_path = output_dir / "probe_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    table = _format_summary(per_fold)
    print(table)
    logger.info("Wrote %s", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
