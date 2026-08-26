#!/usr/bin/env python
"""Publication-grade Chapter 4 results figures (NeuroImage / NHB style).

Generates seven 300 DPI PNG+PDF figures under ``outputs/results_figures/``.
OOF validation logits/embeddings are re-encoded from checkpoints and cached.

Usage
-----
    python analysis/generate_results_figures.py \\
        --runs_dir runs/ \\
        --edge_csv outputs/edge_analysis/edge_heritability.csv \\
        --out_dir outputs/results_figures \\
        --device cuda
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import auc as sk_auc  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.analyze_edge_heritability import (  # noqa: E402
    AGE_GROUP_LABELS,
    attach_cross_attention_modules,
    draw_anatomical_edge_network,
    landmark_edges_from_df,
    load_train_config,
    plot_mz_vs_dz_edge_networks,
    resolve_fold_checkpoint,
)
from analysis.sensitivity_odds_ratios import (  # noqa: E402
    ABSOLUTE_AXIS_MEMBERS,
    ABSOLUTE_AXIS_REFS,
    DISCORDANCE_AXIS_MEMBERS,
    DISCORDANCE_AXIS_REFS,
    _resolve_path,
    compute_odds_ratios_from_level_frames,
    compute_odds_ratios_from_master,
    _resolve_path,
)
from src.analysis.splits import family_stratified_kfold  # noqa: E402
from src.preprocessing.desikan_atlas import display_edge_id  # noqa: E402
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

DPI = 300

RUN_DIR_NAMES: dict[str, str] = {
    "30": "twinsuk_zygosity_prioritized_xattn64",
    "35": "diffusion_primary_multimodal_asym_focal",
    "36": "multimodal_mlp_sparsity_baseline",
    "37": "37_latent_heritability_regularized",
    "38": "38_emb_auc_push",
}

# Model names for figures — avoid "Run N" (reads as training epochs).
RUN_DISPLAY: dict[str, str] = {
    "30": "T1 + cross-attention",
    "35": "Diffusion GNN",
    "36": "MLP tabular baseline",
    "37": "Heritability-regularized GNN",
    "38": "Champion Siamese GNN",
}

ZYG_COLORS: dict[str, str] = {
    "MZ": "#E64B35",
    "DZ": "#4DBBD5",
    "UNREL": "#7E6148",
}

STRATUM_ORDER: tuple[str, ...] = (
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

STRATUM_LABELS: dict[str, str] = {
    "age_50_65": "Age 50–65",
    "age_65_80": "Age 65–80",
    "age_80_above": "Age ≥80",
    "edu_low": "Edu low",
    "edu_mid": "Edu mid",
    "edu_high": "Edu high",
    "bmi_healthy": "BMI healthy",
    "bmi_overweight": "BMI overweight",
    "bmi_obese_class_1_2": "BMI obese I–II",
    "activity_low": "Activity low",
    "activity_moderate": "Activity moderate",
    "activity_high": "Activity high",
}

DISCORDANCE_STRATUM_ORDER: tuple[str, ...] = (
    "edu_disc_low",
    "edu_disc_mid",
    "edu_disc_high",
    "bmi_disc_low",
    "bmi_disc_mid",
    "bmi_disc_high",
    "activity_disc_low",
    "activity_disc_mid",
    "activity_disc_high",
)

DISCORDANCE_STRATUM_LABELS: dict[str, str] = {
    "edu_disc_low": "Education Discordance: Low",
    "edu_disc_mid": "Education Discordance: Mid",
    "edu_disc_high": "Education Discordance: High",
    "bmi_disc_low": "BMI Discordance: Low",
    "bmi_disc_mid": "BMI Discordance: Mid",
    "bmi_disc_high": "BMI Discordance: High",
    "activity_disc_low": "Activity Discordance: Low",
    "activity_disc_mid": "Activity Discordance: Mid",
    "activity_disc_high": "Activity Discordance: High",
}

ZYG_AUC_COLOR = "#4C72B0"
H2_COLOR = "#DD8452"


# ---------------------------------------------------------------------------
# Style / IO
# ---------------------------------------------------------------------------


def apply_publication_style() -> None:
    """Sans-serif 8–10 pt, journal-safe for single-/dual-column shrink."""
    for style in ("seaborn-v0_8-paper", "seaborn-paper"):
        try:
            plt.style.use(style)
            break
        except OSError:
            continue
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica", "sans-serif"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.titlesize": 10,
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def resolve_repo_path(path: Path | str) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = (REPO_ROOT / p).resolve()
    else:
        p = p.resolve()
    return p


def save_figure(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s (+ PDF)", out_path)


def write_placeholder(out_path: Path, message: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 3), dpi=DPI)
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=9, wrap=True)
    save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# Checkpoint + OOF encode
# ---------------------------------------------------------------------------


def resolve_classification_checkpoint(run_dir: Path, fold: int) -> Path:
    """Classification preferred; fallback pareto/best if classification missing."""
    clf = resolve_fold_checkpoint(run_dir, fold, "classification")
    if clf.is_file():
        return clf
    logger.warning(
        "Missing %s — falling back to pareto/best for fold %d", clf.name, fold
    )
    return resolve_fold_checkpoint(run_dir, fold, "pareto")


def resolve_embedding_checkpoint_strict(run_dir: Path, fold: int) -> Path:
    """Run-38 geometry figs: require best_embedding.pt (no classification substitute)."""
    path = resolve_fold_checkpoint(run_dir, fold, "embedding")
    if not path.is_file():
        raise FileNotFoundError(
            f"Required embedding checkpoint missing: {path}. "
            "Figures 4.2/4.3 must use fold_*_best_embedding.pt "
            "(do not substitute best_classification.pt)."
        )
    return path


def build_dataset(
    cfg: TrainConfig,
    *,
    pairs_csv: Optional[Path | str] = None,
) -> tuple[TwinBrainDataset, Any, pd.DataFrame]:
    data_root = Path(cfg.data_root)
    pairs_file = str(pairs_csv) if pairs_csv is not None else cfg.pairs_csv
    enable_xa = bool(getattr(cfg, "enable_cross_attention", False))
    struct_root = getattr(cfg, "structural_data_root", None) or data_root
    tract_root = getattr(cfg, "tract_data_root", None)
    if enable_xa and tract_root is None:
        raise RuntimeError(f"enable_cross_attention=True but tract_data_root missing ({cfg})")

    ds = TwinBrainDataset(
        data_root,
        pairs_csv=pairs_file,
        include_zygosities=set(cfg.include_zygosities),
        preload=False,
        registry_path=cfg.registry_path,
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
    return ds, collate_fn, pd.DataFrame(ds.pairs)


def load_model_for_fold(
    cfg: TrainConfig,
    ckpt: Path,
    device: torch.device,
) -> torch.nn.Module:
    model = build_siamese_model(cfg.to_siamese()).to(device)
    if bool(getattr(cfg, "enable_cross_attention", False)) and cfg.model_type != "mlp":
        attach_cross_attention_modules(model, device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def encode_fold_batch(
    model: torch.nn.Module,
    batch: Any,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], list[str]]:
    """Return z_a, z_b, zygosity MZ-class probabilities (or None), zygosities."""
    batch = batch.to(device)
    struct_t = getattr(batch, "struct_tokens", None)
    tract_t = getattr(batch, "tract_tokens", None)
    struct_b = getattr(batch, "struct_tokens_b", None)
    tract_b = getattr(batch, "tract_tokens_b", None)

    # Multimodal MLP baseline encodes flattened CT/SA + FA/MD tokens.
    if hasattr(model, "encode_from_tokens") and struct_t is not None and tract_t is not None:
        z_a = model.encode_from_tokens(struct_t, tract_t)
        if struct_b is None or tract_b is None:
            raise RuntimeError("MLP encode requires struct_tokens_b / tract_tokens_b")
        z_b = model.encode_from_tokens(struct_b, tract_b)
    else:
        z_a = model.encode(batch.data_a, getattr(batch, "covariates_a", None))
        z_b = model.encode(batch.data_b, getattr(batch, "covariates_b", None))

    zyg_score: Optional[torch.Tensor] = None
    if hasattr(model, "classify_pair"):
        bridge = getattr(model, "cross_attention_bridge", None)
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
            zyg_logits, _ = model.classify_pair(z_a, z_b, cross_a=cross_a, cross_b=cross_b)
        else:
            zyg_logits, _ = model.classify_pair(z_a, z_b)
        if zyg_logits is not None:
            if zyg_logits.dim() == 2 and zyg_logits.size(-1) == 2:
                zyg_score = F.softmax(zyg_logits, dim=-1)[:, 1]
            else:
                zyg_score = torch.sigmoid(zyg_logits.view(-1))
    return z_a.cpu(), z_b.cpu(), zyg_score.cpu() if zyg_score is not None else None, list(batch.zygosities)


def oof_encode_run(
    run_dir: Path,
    *,
    kind: str,
    cache_dir: Path,
    device: torch.device,
    force: bool = False,
    strict_embedding: bool = False,
) -> list[dict[str, Any]]:
    """Encode all CV validation folds; return list of fold dicts (also cached)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_train_config(run_dir / "config.json")
    set_seed(cfg.seed)
    ds, collate_fn, pairs_df = build_dataset(cfg)
    splits = list(
        family_stratified_kfold(
            pairs_df, n_splits=cfg.n_splits, shuffle=True, seed=cfg.seed
        )
    )
    fold_payloads: list[dict[str, Any]] = []

    for fold, (train_idx, val_idx) in enumerate(splits):
        tag = f"{'emb' if kind == 'embedding' else 'clf'}_{run_dir.name}_fold{fold:02d}"
        cache_path = cache_dir / f"{tag}.npz"
        if cache_path.is_file() and not force:
            data = np.load(cache_path, allow_pickle=True)
            y_score = data["y_score"] if "y_score" in data.files else None
            y_true = data["y_true"] if "y_true" in data.files else None
            if y_score is not None and np.asarray(y_score).size == 0:
                y_score = None
            if y_true is not None and np.asarray(y_true).size == 0:
                y_true = None
            fold_payloads.append(
                {
                    "fold": fold,
                    "z_a": data["z_a"],
                    "z_b": data["z_b"],
                    "zygosities": data["zygosities"].tolist(),
                    "y_score": y_score,
                    "y_true": y_true,
                }
            )
            logger.info("Loaded cache %s", cache_path.name)
            continue

        if kind == "embedding" and strict_embedding:
            ckpt = resolve_embedding_checkpoint_strict(run_dir, fold)
        elif kind == "embedding":
            ckpt = resolve_fold_checkpoint(run_dir, fold, "embedding")
            if not ckpt.is_file():
                raise FileNotFoundError(ckpt)
        else:
            ckpt = resolve_classification_checkpoint(run_dir, fold)
            if not ckpt.is_file():
                logger.warning("Skip fold %d — no checkpoint under %s", fold, run_dir)
                continue

        if cfg.use_covariate_conditioning:
            ds.covariate_normalizer = _fit_fold_covariate_normalizer(
                cfg, pairs_df, train_idx.tolist()
            )
            ds._cache.clear()
        if cfg.resolved_comorb_mode() != "off":
            ds.comorbidity_normalizer = _fit_fold_comorbidity_normalizer(
                cfg, pairs_df, train_idx.tolist()
            )
            ds._cache.clear()

        logger.info("Encoding %s fold %d from %s", run_dir.name, fold, ckpt.name)
        model = load_model_for_fold(cfg, ckpt, device)
        loader = DataLoader(
            Subset(ds, val_idx.tolist()),
            batch_size=cfg.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            drop_last=False,
        )
        z_a_list: list[torch.Tensor] = []
        z_b_list: list[torch.Tensor] = []
        score_list: list[torch.Tensor] = []
        zyg_all: list[str] = []
        for batch in loader:
            za, zb, score, zygs = encode_fold_batch(model, batch, device)
            z_a_list.append(za)
            z_b_list.append(zb)
            zyg_all.extend(zygs)
            if score is not None:
                score_list.append(score)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        z_a = torch.cat(z_a_list, dim=0).numpy()
        z_b = torch.cat(z_b_list, dim=0).numpy()
        y_score: Optional[np.ndarray] = None
        y_true: Optional[np.ndarray] = None
        if score_list:
            scores = torch.cat(score_list, dim=0).numpy()
            zy = np.asarray(zyg_all)
            mask = (zy == "MZ") | (zy == "DZ")
            y_score = scores[mask]
            y_true = (zy[mask] == "MZ").astype(np.int32)

        np.savez_compressed(
            cache_path,
            z_a=z_a,
            z_b=z_b,
            zygosities=np.asarray(zyg_all, dtype=object),
            y_score=y_score if y_score is not None else np.array([]),
            y_true=y_true if y_true is not None else np.array([]),
        )
        fold_payloads.append(
            {
                "fold": fold,
                "z_a": z_a,
                "z_b": z_b,
                "zygosities": zyg_all,
                "y_score": y_score,
                "y_true": y_true,
            }
        )
    return fold_payloads


def oof_encode_pairs_csv(
    run_dir: Path,
    pairs_csv: Path,
    *,
    kind: str,
    cache_dir: Path,
    device: torch.device,
    stratum_key: str,
    force: bool = False,
) -> list[dict[str, Any]]:
    """OOF encode one stratum's pairs using population fold checkpoints."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_train_config(run_dir / "config.json")
    set_seed(cfg.seed)
    ds, collate_fn, pairs_df = build_dataset(cfg, pairs_csv=pairs_csv)
    splits = list(
        family_stratified_kfold(
            pairs_df, n_splits=cfg.n_splits, shuffle=True, seed=cfg.seed
        )
    )
    fold_payloads: list[dict[str, Any]] = []

    for fold, (train_idx, val_idx) in enumerate(splits):
        tag = (
            f"{'emb' if kind == 'embedding' else 'clf'}_{run_dir.name}_{stratum_key}_fold{fold:02d}"
        )
        cache_path = cache_dir / f"{tag}.npz"
        if cache_path.is_file() and not force:
            data = np.load(cache_path, allow_pickle=True)
            y_score = data["y_score"] if "y_score" in data.files else None
            if y_score is not None and np.asarray(y_score).size == 0:
                y_score = None
            fold_payloads.append(
                {
                    "fold": fold,
                    "z_a": data["z_a"],
                    "z_b": data["z_b"],
                    "zygosities": data["zygosities"].tolist(),
                    "y_score": y_score,
                }
            )
            logger.info("Loaded stratum cache %s", cache_path.name)
            continue

        ckpt = resolve_classification_checkpoint(run_dir, fold)
        if not ckpt.is_file():
            logger.warning(
                "Skip stratum %s fold %d — no classification checkpoint under %s",
                stratum_key,
                fold,
                run_dir,
            )
            continue

        if cfg.use_covariate_conditioning:
            ds.covariate_normalizer = _fit_fold_covariate_normalizer(
                cfg, pairs_df, train_idx.tolist()
            )
            ds._cache.clear()
        if cfg.resolved_comorb_mode() != "off":
            ds.comorbidity_normalizer = _fit_fold_comorbidity_normalizer(
                cfg, pairs_df, train_idx.tolist()
            )
            ds._cache.clear()

        logger.info(
            "Encoding stratum %s fold %d from %s",
            stratum_key,
            fold,
            ckpt.name,
        )
        model = load_model_for_fold(cfg, ckpt, device)
        loader = DataLoader(
            Subset(ds, val_idx.tolist()),
            batch_size=cfg.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            drop_last=False,
        )
        z_a_list: list[torch.Tensor] = []
        z_b_list: list[torch.Tensor] = []
        score_list: list[torch.Tensor] = []
        zyg_all: list[str] = []
        for batch in loader:
            za, zb, score, zygs = encode_fold_batch(model, batch, device)
            z_a_list.append(za)
            z_b_list.append(zb)
            zyg_all.extend(zygs)
            if score is not None:
                score_list.append(score)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        z_a = torch.cat(z_a_list, dim=0).numpy()
        z_b = torch.cat(z_b_list, dim=0).numpy()
        y_score: Optional[np.ndarray] = None
        if score_list:
            y_score = torch.cat(score_list, dim=0).numpy()

        np.savez_compressed(
            cache_path,
            z_a=z_a,
            z_b=z_b,
            zygosities=np.asarray(zyg_all, dtype=object),
            y_score=y_score if y_score is not None else np.array([]),
        )
        fold_payloads.append(
            {
                "fold": fold,
                "z_a": z_a,
                "z_b": z_b,
                "zygosities": zyg_all,
                "y_score": y_score,
            }
        )
    return fold_payloads


def _youden_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Threshold on higher-is-MZ scores (classifier P(MZ) or negative distance)."""
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    if thresholds.size == 0:
        return 0.5
    finite = np.isfinite(thresholds)
    if not finite.any():
        return 0.5
    j = tpr[finite] - fpr[finite]
    return float(thresholds[finite][int(np.argmax(j))])


def _predicted_mz_frame_from_folds(
    folds: list[dict[str, Any]],
    *,
    threshold: float,
) -> pd.DataFrame:
    """Build ``y_mz`` (predicted) for true MZ/DZ pairs from OOF fold payloads."""
    rows: list[dict[str, int]] = []
    for fp in folds:
        zygs = np.asarray(fp["zygosities"], dtype=object)
        scores = fp.get("y_score")
        if scores is not None and np.asarray(scores).size == len(zygs):
            pred_scores = np.asarray(scores, dtype=float)
            for zyg, score in zip(zygs, pred_scores):
                if str(zyg).upper() not in {"MZ", "DZ"}:
                    continue
                rows.append({"y_mz": int(float(score) >= threshold)})
        else:
            za = torch.as_tensor(fp["z_a"], dtype=torch.float32)
            zb = torch.as_tensor(fp["z_b"], dtype=torch.float32)
            za_n = F.normalize(za, dim=-1, eps=1e-8)
            zb_n = F.normalize(zb, dim=-1, eps=1e-8)
            dist = (1.0 - (za_n * zb_n).sum(dim=-1)).numpy()
            for zyg, d in zip(zygs, dist):
                if str(zyg).upper() not in {"MZ", "DZ"}:
                    continue
                rows.append({"y_mz": int(float(d) < threshold)})
    return pd.DataFrame(rows)


def _run_dir_from_master(master_json: Path) -> Optional[Path]:
    master = json.loads(Path(master_json).read_text())
    champ = master.get("champion_config") or {}
    raw = champ.get("population_run_dir")
    if raw:
        p = Path(str(raw))
        if p.is_dir():
            return p
        resolved = _resolve_path(raw, repo_root=REPO_ROOT)
        if resolved is not None and resolved.is_dir():
            return resolved
    for block in (master.get("strata") or {}).values():
        rd = (block.get("paths") or {}).get("run_dir")
        if not rd:
            continue
        p = Path(str(rd))
        if p.is_dir():
            return p
        resolved = _resolve_path(rd, repo_root=REPO_ROOT)
        if resolved is not None:
            cand = resolved if resolved.is_dir() else resolved.parent
            if cand.is_dir():
                return cand
    fallback = REPO_ROOT / "runs" / RUN_DIR_NAMES["38"]
    return fallback if fallback.is_dir() else None


def _pooled_oof_threshold(oof_by_key: dict[str, list[dict[str, Any]]]) -> tuple[float, bool]:
    """Return (Youden threshold, used_classifier). Distance threshold if classifier absent."""
    pooled_scores: list[float] = []
    pooled_true: list[int] = []
    use_classifier = True
    for folds in oof_by_key.values():
        for fp in folds:
            zygs = np.asarray(fp["zygosities"], dtype=object)
            scores = fp.get("y_score")
            if scores is None or np.asarray(scores).size != len(zygs):
                use_classifier = False
                break
            for zyg, score in zip(zygs, np.asarray(scores, dtype=float)):
                z = str(zyg).upper()
                if z not in {"MZ", "DZ"}:
                    continue
                pooled_scores.append(float(score))
                pooled_true.append(int(z == "MZ"))
        if not use_classifier:
            break

    if use_classifier and pooled_scores:
        return (
            _youden_threshold(
                np.asarray(pooled_true, dtype=int),
                np.asarray(pooled_scores, dtype=float),
            ),
            True,
        )

    neg_dist_scores: list[float] = []
    neg_dist_true: list[int] = []
    for folds in oof_by_key.values():
        for fp in folds:
            zygs = np.asarray(fp["zygosities"], dtype=object)
            za = torch.as_tensor(fp["z_a"], dtype=torch.float32)
            zb = torch.as_tensor(fp["z_b"], dtype=torch.float32)
            za_n = F.normalize(za, dim=-1, eps=1e-8)
            zb_n = F.normalize(zb, dim=-1, eps=1e-8)
            dist = (1.0 - (za_n * zb_n).sum(dim=-1)).numpy()
            for zyg, d in zip(zygs, dist):
                z = str(zyg).upper()
                if z not in {"MZ", "DZ"}:
                    continue
                neg_dist_scores.append(float(-d))
                neg_dist_true.append(int(z == "MZ"))
    if not neg_dist_scores:
        return 0.5, False
    return (
        -_youden_threshold(
            np.asarray(neg_dist_true, dtype=int),
            np.asarray(neg_dist_scores, dtype=float),
        ),
        False,
    )


def build_predicted_level_frames(
    master_json: Path,
    stratum_order: Sequence[str],
    *,
    run_dir: Path,
    cache_dir: Path,
    device: torch.device,
    force: bool = False,
    threshold: Optional[float] = None,
) -> tuple[dict[str, pd.DataFrame], float]:
    """OOF predicted-MZ frames keyed by stratum; returns (frames, threshold)."""
    master = json.loads(Path(master_json).read_text())
    strata = master.get("strata", {})
    oof_by_key: dict[str, list[dict[str, Any]]] = {}

    for key in stratum_order:
        block = strata.get(key) or {}
        if block.get("status") != "completed":
            continue
        pairs_path = _resolve_path(
            (block.get("paths") or {}).get("pairs_csv"), repo_root=REPO_ROOT
        )
        if pairs_path is None:
            logger.warning("Predicted OR: missing pairs_csv for %s", key)
            continue
        try:
            oof_by_key[key] = oof_encode_pairs_csv(
                run_dir,
                pairs_path,
                kind="classification",
                cache_dir=cache_dir,
                device=device,
                stratum_key=key,
                force=force,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Predicted OR: OOF failed for %s: %s", key, exc)

    if threshold is None:
        threshold, _ = _pooled_oof_threshold(oof_by_key)

    level_frames: dict[str, pd.DataFrame] = {}
    for key, folds in oof_by_key.items():
        frame = _predicted_mz_frame_from_folds(folds, threshold=threshold)
        if not frame.empty:
            level_frames[key] = frame
    return level_frames, float(threshold)


# ---------------------------------------------------------------------------
# Figure 4.1 ROC
# ---------------------------------------------------------------------------


def plot_fig4_1_roc(
    runs_dir: Path,
    out_path: Path,
    cache_dir: Path,
    device: torch.device,
    *,
    force: bool,
) -> None:
    fpr_grid = np.linspace(0.0, 1.0, 101)
    fig, ax = plt.subplots(figsize=(6.0, 5.8), dpi=DPI)

    # Plot order: comparisons first, MLP baseline, champion last (on top).
    run_order = ("30", "35", "37", "36", "38")
    palette = {
        "30": "#E69F00",
        "35": "#009E73",
        "37": "#56B4E9",
        "36": "#999999",
        "38": "#0072B2",
    }
    champion_id = "38"
    plotted = 0
    champion: Optional[dict[str, Any]] = None

    for run_id in run_order:
        run_dir = runs_dir / RUN_DIR_NAMES[run_id]
        if not (run_dir / "config.json").is_file():
            logger.warning("Fig4.1: missing run %s at %s", run_id, run_dir)
            continue
        try:
            folds = oof_encode_run(
                run_dir,
                kind="classification",
                cache_dir=cache_dir,
                device=device,
                force=force,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Fig4.1: encode failed for run %s: %s", run_id, exc)
            continue

        tprs: list[np.ndarray] = []
        aucs: list[float] = []
        for fp in folds:
            y_true = fp.get("y_true")
            y_score = fp.get("y_score")
            if y_true is None or y_score is None:
                continue
            y_true = np.asarray(y_true)
            y_score = np.asarray(y_score)
            if y_true.size < 2 or len(np.unique(y_true)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_true, y_score)
            tprs.append(np.interp(fpr_grid, fpr, tpr))
            tprs[-1][0] = 0.0
            aucs.append(float(sk_auc(fpr, tpr)))
        if not tprs:
            logger.warning("Fig4.1: no ROC data for run %s", run_id)
            continue
        mean_tpr = np.mean(tprs, axis=0)
        std_tpr = np.std(tprs, axis=0, ddof=1) if len(tprs) > 1 else np.zeros_like(mean_tpr)
        mean_auc = float(np.mean(aucs))
        std_auc = float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0
        color = palette[run_id]
        is_champ = run_id == champion_id
        lw = 2.6 if is_champ else (1.5 if run_id == "36" else 1.7)
        ls = "--" if run_id == "36" else "-"
        label = f"{RUN_DISPLAY[run_id]}: zygAUC = {mean_auc:.3f} ± {std_auc:.3f}"
        ax.plot(fpr_grid, mean_tpr, color=color, lw=lw, ls=ls, label=label, zorder=4 if is_champ else 2)
        ax.fill_between(
            fpr_grid,
            np.clip(mean_tpr - std_tpr, 0, 1),
            np.clip(mean_tpr + std_tpr, 0, 1),
            color=color,
            alpha=0.12 if is_champ else 0.08,
            linewidth=0,
            zorder=1,
        )
        if is_champ:
            champion = {
                "mean_tpr": mean_tpr,
                "mean_auc": mean_auc,
                "std_auc": std_auc,
                "color": color,
            }
        plotted += 1

    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1.0, zorder=0)
    ax.set_xlabel("1 - Specificity", labelpad=3)
    ax.set_ylabel("True positive rate", labelpad=4)
    ax.set_title("Out-of-fold Zygosity Head ROC Curves", fontweight="bold", pad=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_box_aspect(1)

    if plotted:
        champ_title = None
        if champion is not None:
            champ_title = (
                f"Champion: Siamese GNN  ·  zygAUC = {champion['mean_auc']:.3f} ± {champion['std_auc']:.3f}"
            )
        # Place the legend immediately under the x-label (no extra figure margin).
        leg = ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.10),
            frameon=True,
            fancybox=False,
            edgecolor="#CCCCCC",
            fontsize=8,
            ncol=1,
            borderpad=0.45,
            borderaxespad=0.0,
            handlelength=2.2,
            labelspacing=0.35,
            title=champ_title,
            title_fontsize=9,
        )
        if champ_title is not None:
            leg.get_title().set_fontweight("bold")
            leg.get_title().set_color(champion["color"])
        for text in leg.get_texts():
            if "Champion" in text.get_text():
                text.set_fontweight("bold")
    else:
        ax.text(0.5, 0.5, "No ROC data available", ha="center", va="center", fontsize=9)

    ax.grid(alpha=0.25, linewidth=0.5)
    fig.subplots_adjust(left=0.14, right=0.97, top=0.92, bottom=0.08)
    save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 4.2 t-SNE
# ---------------------------------------------------------------------------


def _stack_embeddings(folds: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    zs: list[np.ndarray] = []
    labs: list[str] = []
    for fp in folds:
        za = np.asarray(fp["z_a"])
        zb = np.asarray(fp["z_b"])
        zy = list(fp["zygosities"])
        zs.append(za)
        zs.append(zb)
        labs.extend(zy)
        labs.extend(zy)
    return np.concatenate(zs, axis=0), np.asarray(labs, dtype=object)


def _fit_tsne_2d(z: np.ndarray, *, perplexity: float = 30.0, random_state: int = 42) -> np.ndarray:
    """Independent 2D t-SNE; clamp perplexity only when n is too small for sklearn."""
    n = int(z.shape[0])
    # sklearn requires perplexity < n_samples.
    perp = float(min(perplexity, max(5.0, n - 1)))
    logger.info("Fitting independent t-SNE on %d points (perplexity=%.1f, seed=%d)…", n, perp, random_state)
    reducer = TSNE(
        n_components=2,
        perplexity=perp,
        random_state=random_state,
        init="pca",
        learning_rate="auto",
    )
    return reducer.fit_transform(z)


def _zygosity_counts(labs: np.ndarray) -> dict[str, int]:
    return {zyg: int(np.sum(labs == zyg)) for zyg in ("MZ", "DZ", "UNREL")}


def plot_fig4_2_tsne(
    runs_dir: Path,
    out_path: Path,
    cache_dir: Path,
    device: torch.device,
    *,
    force: bool,
) -> None:
    run30 = runs_dir / RUN_DIR_NAMES["30"]
    run38 = runs_dir / RUN_DIR_NAMES["38"]
    if not (run30 / "config.json").is_file():
        write_placeholder(out_path, "Fig 4.2: Run 30 directory missing")
        return
    if not (run38 / "config.json").is_file():
        write_placeholder(out_path, "Fig 4.2: Run 38 directory missing")
        return

    folds30 = oof_encode_run(
        run30, kind="classification", cache_dir=cache_dir, device=device, force=force
    )
    folds38 = oof_encode_run(
        run38,
        kind="embedding",
        cache_dir=cache_dir,
        device=device,
        force=force,
        strict_embedding=True,
    )
    z30, lab30 = _stack_embeddings(folds30)
    z38, lab38 = _stack_embeddings(folds38)

    # Sanity: catch accidental identical inputs (shared-cache / wrong ckpt bugs).
    n_align = min(z30.shape[0], z38.shape[0])
    a = z30[:n_align]
    b = z38[:n_align]
    a_n = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    b_n = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    mean_abs_cos = float(np.mean(np.abs((a_n * b_n).sum(axis=1)))) if n_align else float("nan")
    logger.info(
        "Fig 4.2 OOF latents: z30=%s counts=%s | z38=%s counts=%s | mean|cos|=%.4f",
        z30.shape,
        _zygosity_counts(lab30),
        z38.shape,
        _zygosity_counts(lab38),
        mean_abs_cos,
    )

    # Independent t-SNE per run (shared joint t-SNE made panels look identical).
    xy30 = _fit_tsne_2d(z30, perplexity=30.0, random_state=42)
    xy38 = _fit_tsne_2d(z38, perplexity=30.0, random_state=42)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.2), dpi=DPI)
    for ax, xy_i, labs, title in (
        (axes[0], xy30, lab30, "A  Run 30 (clf ckpt)"),
        (axes[1], xy38, lab38, "B  Run 38 (emb ckpt, embAUC≈0.639)"),
    ):
        for zyg in ("UNREL", "DZ", "MZ"):
            m = labs == zyg
            if not np.any(m):
                continue
            ax.scatter(
                xy_i[m, 0],
                xy_i[m, 1],
                s=6,
                alpha=0.55,
                c=ZYG_COLORS[zyg],
                label=zyg,
                linewidths=0,
                rasterized=True,
            )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("t-SNE 1", fontsize=9)
        ax.set_ylabel("t-SNE 2", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")
    axes[1].legend(loc="best", frameon=False, markerscale=2.0, fontsize=8)
    fig.suptitle("OOF latent manifolds (graph embeddings)", fontsize=10, y=1.02)
    fig.tight_layout()
    save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 4.3 distance violins
# ---------------------------------------------------------------------------


def plot_fig4_3_violins(
    runs_dir: Path,
    out_path: Path,
    cache_dir: Path,
    device: torch.device,
    *,
    force: bool,
) -> None:
    run38 = runs_dir / RUN_DIR_NAMES["38"]
    folds = oof_encode_run(
        run38,
        kind="embedding",
        cache_dir=cache_dir,
        device=device,
        force=force,
        strict_embedding=True,
    )
    rows: list[dict[str, Any]] = []
    for fp in folds:
        za = torch.as_tensor(fp["z_a"], dtype=torch.float32)
        zb = torch.as_tensor(fp["z_b"], dtype=torch.float32)
        za_n = F.normalize(za, dim=-1, eps=1e-8)
        zb_n = F.normalize(zb, dim=-1, eps=1e-8)
        dist = (1.0 - (za_n * zb_n).sum(dim=-1)).numpy()
        for d, z in zip(dist, fp["zygosities"]):
            if z in ZYG_COLORS:
                rows.append({"zygosity": z, "distance": float(d)})
    df = pd.DataFrame(rows)
    if df.empty:
        write_placeholder(out_path, "Fig 4.3: no pairwise distances")
        return

    order = ["MZ", "DZ", "UNREL"]
    tick_labels = {
        "MZ": "MZ (identical)",
        "DZ": "DZ (fraternal)",
        "UNREL": "UNREL (unrelated)",
    }
    means = {
        z: float(df.loc[df.zygosity == z, "distance"].mean())
        for z in order
        if (df.zygosity == z).any()
    }
    stds = {
        z: float(df.loc[df.zygosity == z, "distance"].std(ddof=1))
        for z in order
        if (df.zygosity == z).sum() > 1
    }

    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=DPI)
    sns.violinplot(
        data=df,
        x="zygosity",
        y="distance",
        order=order,
        palette=[ZYG_COLORS[z] for z in order],
        inner="box",
        cut=0,
        ax=ax,
        linewidth=0.8,
    )
    from matplotlib.patches import Patch

    # Place legend below the axes so it does not cover UNREL pairwise p-values.
    ax.legend(
        handles=[
            Patch(facecolor=ZYG_COLORS[z], edgecolor="#334155", label=tick_labels[z])
            for z in order
        ],
        title="Relationship class",
        fontsize=8,
        title_fontsize=8,
        frameon=True,
        fancybox=False,
        edgecolor="#CCCCCC",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        borderaxespad=0.0,
    )
    for i, z in enumerate(order):
        if z not in means:
            continue
        ax.hlines(
            means[z],
            i - 0.35,
            i + 0.35,
            colors="#0f172a",
            linestyles="--",
            linewidths=1.0,
        )
        sd = stds.get(z)
        label = f"μ={means[z]:.3f}" if sd is None else f"μ={means[z]:.3f}±{sd:.3f}"
        ax.text(
            i,
            means[z],
            f"  {label}",
            va="bottom",
            ha="left",
            fontsize=7.5,
            color="#0f172a",
        )

    # Kruskal–Wallis + pairwise Mann–Whitney with Holm correction.
    from scipy import stats as scipy_stats

    samples = [df.loc[df.zygosity == z, "distance"].to_numpy() for z in order]
    samples = [s for s in samples if s.size > 0]
    kw_p = float("nan")
    if len(samples) >= 2:
        try:
            kw_p = float(scipy_stats.kruskal(*samples).pvalue)
        except ValueError:
            kw_p = float("nan")

    pairs = [("MZ", "DZ"), ("MZ", "UNREL"), ("DZ", "UNREL")]
    raw_p: list[float] = []
    pair_idx: list[tuple[int, int, str, str]] = []
    for a, b in pairs:
        sa = df.loc[df.zygosity == a, "distance"].to_numpy()
        sb = df.loc[df.zygosity == b, "distance"].to_numpy()
        if sa.size < 2 or sb.size < 2:
            continue
        p = float(scipy_stats.mannwhitneyu(sa, sb, alternative="two-sided").pvalue)
        raw_p.append(p)
        pair_idx.append((order.index(a), order.index(b), a, b))

    # Holm step-down.
    adj_p: list[float] = []
    if raw_p:
        m = len(raw_p)
        order_p = np.argsort(raw_p)
        adj = np.empty(m, dtype=float)
        running = 0.0
        for rank, idx in enumerate(order_p):
            val = (m - rank) * raw_p[idx]
            running = max(running, val)
            adj[idx] = min(running, 1.0)
        adj_p = adj.tolist()

    def _stars(p: float) -> str:
        if not np.isfinite(p):
            return "n.s."
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return "n.s."

    y_max = float(df["distance"].max()) if len(df) else 1.0
    y_base = y_max * 1.05
    for j, ((ia, ib, _a, _b), p_adj) in enumerate(zip(pair_idx, adj_p)):
        y = y_base + j * 0.08 * max(y_max, 1.0)
        ax.plot([ia, ia, ib, ib], [y - 0.02, y, y, y - 0.02], color="#334155", lw=0.9)
        ax.text(
            0.5 * (ia + ib),
            y + 0.01,
            f"{_stars(p_adj)} (p={p_adj:.2g})",
            ha="center",
            va="bottom",
            fontsize=7,
            color="#334155",
        )
    if np.isfinite(kw_p):
        ax.text(
            0.02,
            0.98,
            f"Kruskal–Wallis p={kw_p:.2g}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            color="#334155",
        )

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([tick_labels[z] for z in order], fontsize=8)
    ax.set_xlabel("Relationship class")
    ax.set_ylabel("Cosine distance")
    ax.set_title("Run 38 pairwise distances (OOF, embedding ckpt)")
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 4.4 sensitivity forest
# ---------------------------------------------------------------------------


def _forest_rows_from_master(
    sensitivity_json: Path,
    stratum_order: tuple[str, ...],
    stratum_labels: dict[str, str],
    *,
    prefer_std: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Load completed strata into a forest-plot dataframe."""
    master = json.loads(sensitivity_json.read_text())
    strata = master.get("strata", {})
    champ = master.get("champion_config") or {}
    champ_label = str(
        champ.get("label")
        or champ.get("population_run_dir")
        or sensitivity_json.stem
    )
    rows: list[dict[str, Any]] = []
    for key in stratum_order:
        block = strata.get(key)
        if not block or block.get("status") != "completed":
            logger.warning("Forest: skip stratum %s", key)
            continue
        m = block.get("metrics") or {}
        zyg_mean = m.get("zygosity_auc")
        zyg_iqr = m.get("zygosity_auc_iqr")
        h2_mean = m.get("h2")
        h2_iqr = m.get("h2_iqr")
        zyg_err = float(zyg_iqr) / 2.0 if zyg_iqr is not None else 0.0
        h2_err = float(h2_iqr) / 2.0 if h2_iqr is not None else 0.0

        # Prefer explicit std from fold-filtered discordance metrics.
        if prefer_std and m.get("zygosity_auc_std") is not None:
            try:
                zyg_err = float(m["zygosity_auc_std"])
            except (TypeError, ValueError):
                pass
        if prefer_std and m.get("h2_std") is not None:
            try:
                h2_err = float(m["h2_std"])
            except (TypeError, ValueError):
                pass

        eval_json = (block.get("paths") or {}).get("eval_json")
        if eval_json and Path(eval_json).is_file():
            try:
                ev = json.loads(Path(eval_json).read_text())
                agg = ev.get("aggregate") or {}
                # Prefer fold-filtered values already on the master metrics when present.
                use_master_std = (
                    prefer_std
                    and m.get("zygosity_auc_std") is not None
                    and m.get("h2_std") is not None
                )
                if not use_master_std:
                    if "zygosity_auc" in agg and isinstance(agg["zygosity_auc"], dict):
                        zyg_mean = agg["zygosity_auc"].get("mean", zyg_mean)
                        zyg_err = float(agg["zygosity_auc"].get("std") or zyg_err)
                    if "h2" in agg and isinstance(agg["h2"], dict):
                        h2_mean = agg["h2"].get("mean", h2_mean)
                        h2_err = float(agg["h2"].get("std") or h2_err)
            except (OSError, json.JSONDecodeError, TypeError) as exc:
                logger.debug("Could not parse %s: %s", eval_json, exc)
        if zyg_mean is None or h2_mean is None:
            continue
        rows.append(
            {
                "stratum": key,
                "label": stratum_labels.get(key, key),
                "zyg": float(zyg_mean),
                "zyg_err": float(zyg_err),
                "h2": float(h2_mean),
                "h2_err": float(h2_err),
            }
        )
    return pd.DataFrame(rows), champ_label


def _draw_forest_pair(
    ax_zyg: Any,
    ax_h2: Any,
    df: pd.DataFrame,
    *,
    group_boundaries: tuple[float, ...] = (),
    show_ylabels: bool = True,
) -> None:
    """Draw zygAUC + Falconer h² forest panels for one cohort table."""
    y = np.arange(len(df))
    ax_zyg.errorbar(
        df["zyg"],
        y,
        xerr=df["zyg_err"],
        fmt="o",
        color=ZYG_AUC_COLOR,
        ecolor=ZYG_AUC_COLOR,
        elinewidth=1.0,
        capsize=2.5,
        markersize=4.5,
        alpha=0.9,
    )
    ax_zyg.set_xlabel("zygAUC")
    ax_zyg.set_title("Zygosity AUC", fontsize=10)
    ax_zyg.axvline(0.5, color="#94a3b8", ls="--", lw=0.8)
    ax_zyg.grid(axis="x", alpha=0.25, linewidth=0.5)

    ax_h2.errorbar(
        df["h2"],
        y,
        xerr=df["h2_err"],
        fmt="s",
        color=H2_COLOR,
        ecolor=H2_COLOR,
        elinewidth=1.0,
        capsize=2.5,
        markersize=4.5,
        alpha=0.9,
    )
    ax_h2.set_xlabel("Falconer h²")
    ax_h2.set_title("Heritability", fontsize=10)
    ax_h2.axvline(0.0, color="#94a3b8", ls="--", lw=0.8)
    ax_h2.grid(axis="x", alpha=0.25, linewidth=0.5)

    ax_zyg.set_yticks(y)
    if show_ylabels:
        ax_zyg.set_yticklabels(df["label"], fontsize=8)
    else:
        ax_zyg.set_yticklabels([])
    ax_h2.set_yticks(y)
    ax_h2.set_yticklabels([])

    for boundary in group_boundaries:
        if boundary < len(df):
            for ax in (ax_zyg, ax_h2):
                ax.axhline(boundary, color="#cbd5e1", lw=0.7)


def _share_xlim(ax_a: Any, ax_b: Any, *, nbins: int = 5) -> None:
    """Give two axes the same x-limits and a shared major-tick locator."""
    lo = min(ax_a.get_xlim()[0], ax_b.get_xlim()[0])
    hi = max(ax_a.get_xlim()[1], ax_b.get_xlim()[1])
    for ax in (ax_a, ax_b):
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10]))


def plot_fig4_4_forest(sensitivity_json: Path, out_path: Path) -> None:
    if not sensitivity_json.is_file():
        write_placeholder(out_path, f"Fig 4.4: missing {sensitivity_json}")
        return
    df, champ_label = _forest_rows_from_master(
        sensitivity_json, STRATUM_ORDER, STRATUM_LABELS
    )
    if df.empty:
        write_placeholder(out_path, "Fig 4.4: no completed strata")
        return

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 5.2), dpi=DPI, sharey=True)
    _draw_forest_pair(
        axes[0],
        axes[1],
        df,
        group_boundaries=(2.5, 5.5, 8.5),
    )
    fig.suptitle(
        f"Socio-environmental sensitivity ({champ_label})",
        fontsize=10,
        y=1.01,
    )
    fig.tight_layout()
    save_figure(fig, out_path)


def plot_fig4_4_discordance_comparison(
    absolute_json: Path,
    discordance_json: Path,
    out_path: Path,
) -> None:
    """Side-by-side absolute Twin-A strata vs pairwise environmental discordance."""
    if not absolute_json.is_file():
        write_placeholder(out_path, f"Fig 4.4d: missing absolute JSON {absolute_json}")
        return
    if not discordance_json.is_file():
        write_placeholder(
            out_path, f"Fig 4.4d: missing discordance JSON {discordance_json}"
        )
        return

    df_abs, champ_abs = _forest_rows_from_master(
        absolute_json, STRATUM_ORDER, STRATUM_LABELS
    )
    df_disc, champ_disc = _forest_rows_from_master(
        discordance_json,
        DISCORDANCE_STRATUM_ORDER,
        DISCORDANCE_STRATUM_LABELS,
        prefer_std=True,
    )
    if df_abs.empty and df_disc.empty:
        write_placeholder(out_path, "Fig 4.4d: no completed strata in either JSON")
        return

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(14.5, 5.8),
        dpi=DPI,
        gridspec_kw={"width_ratios": [1.15, 1.0, 1.35, 1.0]},
    )
    # Left column: absolute status
    if not df_abs.empty:
        _draw_forest_pair(
            axes[0],
            axes[1],
            df_abs,
            group_boundaries=(2.5, 5.5, 8.5),
            show_ylabels=True,
        )
    else:
        axes[0].axis("off")
        axes[1].axis("off")
        axes[0].text(0.5, 0.5, "Absolute strata unavailable", ha="center", va="center")

    # Right column: pairwise discordance
    if not df_disc.empty:
        _draw_forest_pair(
            axes[2],
            axes[3],
            df_disc,
            group_boundaries=(2.5, 5.5),
            show_ylabels=True,
        )
    else:
        axes[2].axis("off")
        axes[3].axis("off")
        axes[2].text(
            0.5, 0.5, "Discordance strata unavailable", ha="center", va="center"
        )

    axes[0].annotate(
        "A. Absolute status",
        xy=(0.0, 1.12),
        xycoords="axes fraction",
        fontsize=10,
        fontweight="bold",
        ha="left",
    )
    axes[2].annotate(
        "B. Pairwise environmental discordance",
        xy=(0.0, 1.12),
        xycoords="axes fraction",
        fontsize=10,
        fontweight="bold",
        ha="left",
    )

    champ = champ_abs or champ_disc
    fig.suptitle(
        f"Sensitivity: absolute vs discordance ({champ})",
        fontsize=11,
        y=1.04,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    if not df_abs.empty and not df_disc.empty:
        _share_xlim(axes[0], axes[2])  # zygAUC
        _share_xlim(axes[1], axes[3])  # Falconer h²
    save_figure(fig, out_path)


_OR_FOREST_TICKS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)


def _or_forest_shared_xlim(*dfs: pd.DataFrame) -> tuple[float, float]:
    """Log-scale x-limits spanning all OR point estimates and CIs."""
    chunks: list[np.ndarray] = []
    for df in dfs:
        if df.empty:
            continue
        for col in ("or", "or_lo", "or_hi"):
            if col not in df.columns:
                continue
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            chunks.append(vals[np.isfinite(vals) & (vals > 0)])
    if not chunks:
        return 0.25, 3.0
    finite_x = np.concatenate(chunks)
    xmin = max(float(np.min(finite_x)) * 0.85, 1e-3)
    xmax = float(np.max(finite_x)) * 1.15
    return xmin, xmax


def _set_or_forest_xaxis(ax: Any, xmin: float, xmax: float) -> None:
    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    ticks = [t for t in _OR_FOREST_TICKS if xmin <= t <= xmax]
    if 1.0 not in ticks:
        ticks.append(1.0)
    ticks = sorted(set(ticks))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks], fontsize=8)
    ax.minorticks_off()


def _draw_or_forest_panel(
    ax: Any,
    df: pd.DataFrame,
    stratum_order: tuple[str, ...],
    *,
    group_boundaries: tuple[float, ...] = (),
    title: str = "Odds ratio (MZ vs DZ)",
    xlim: Optional[tuple[float, float]] = None,
    xlabel: str = "Odds ratio (MZ vs DZ)",
) -> None:
    """Horizontal OR forest with reference OR=1 dashed line."""
    if df.empty:
        ax.text(0.5, 0.5, "No OR estimates", ha="center", va="center")
        ax.set_axis_off()
        return
    by_key = {str(r["stratum"]): r for _, r in df.iterrows()}
    keys = [k for k in stratum_order if k in by_key]
    if not keys:
        ax.text(0.5, 0.5, "No OR estimates", ha="center", va="center")
        ax.set_axis_off()
        return
    y = np.arange(len(keys))
    ors = np.asarray([float(by_key[k]["or"]) for k in keys], dtype=float)
    lo = np.asarray([float(by_key[k]["or_lo"]) for k in keys], dtype=float)
    hi = np.asarray([float(by_key[k]["or_hi"]) for k in keys], dtype=float)
    labels = [str(by_key[k]["label"]) for k in keys]
    xerr = np.vstack([ors - lo, hi - ors])
    ax.errorbar(
        ors,
        y,
        xerr=xerr,
        fmt="D",
        color="#2A9D8F",
        ecolor="#2A9D8F",
        elinewidth=1.0,
        capsize=2.5,
        markersize=4.5,
        alpha=0.9,
    )
    ax.axvline(1.0, color="#94a3b8", ls="--", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10)
    if xlim is not None:
        _set_or_forest_xaxis(ax, xlim[0], xlim[1])
    else:
        finite_x = np.concatenate([ors, lo, hi])
        finite_x = finite_x[np.isfinite(finite_x) & (finite_x > 0)]
        if finite_x.size:
            _set_or_forest_xaxis(
                ax,
                max(float(np.min(finite_x)) * 0.85, 1e-3),
                float(np.max(finite_x)) * 1.15,
            )
    ax.grid(axis="x", alpha=0.25, linewidth=0.5)
    for boundary in group_boundaries:
        if boundary < len(keys):
            ax.axhline(boundary, color="#cbd5e1", lw=0.7)


def plot_fig4_4_odds_ratio(
    absolute_json: Path,
    discordance_json: Path,
    out_path: Path,
    *,
    csv_out: Optional[Path] = None,
) -> None:
    """Companion OR forest: zygosity (MZ vs DZ) ~ absolute / discordance strata."""
    if not absolute_json.is_file() and not discordance_json.is_file():
        write_placeholder(out_path, "Fig 4.4or: missing absolute and discordance JSON")
        return

    df_abs = pd.DataFrame()
    df_disc = pd.DataFrame()
    if absolute_json.is_file():
        df_abs = compute_odds_ratios_from_master(
            absolute_json,
            STRATUM_ORDER,
            STRATUM_LABELS,
            axis_members=ABSOLUTE_AXIS_MEMBERS,
            axis_refs=ABSOLUTE_AXIS_REFS,
            repo_root=REPO_ROOT,
        )
        if not df_abs.empty:
            df_abs = df_abs.assign(panel="absolute")
    if discordance_json.is_file():
        df_disc = compute_odds_ratios_from_master(
            discordance_json,
            DISCORDANCE_STRATUM_ORDER,
            DISCORDANCE_STRATUM_LABELS,
            axis_members=DISCORDANCE_AXIS_MEMBERS,
            axis_refs=DISCORDANCE_AXIS_REFS,
            repo_root=REPO_ROOT,
        )
        if not df_disc.empty:
            df_disc = df_disc.assign(panel="discordance")

    combined = pd.concat([df_abs, df_disc], ignore_index=True) if len(df_abs) or len(df_disc) else pd.DataFrame()
    if combined.empty:
        write_placeholder(out_path, "Fig 4.4or: no OR estimates computed")
        return

    csv_path = csv_out or out_path.with_name("fig4_4_odds_ratios.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(csv_path, index=False)
    logger.info("Wrote %s", csv_path)

    shared_xlim = _or_forest_shared_xlim(df_abs, df_disc)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.8), dpi=DPI)
    _draw_or_forest_panel(
        axes[0],
        df_abs,
        STRATUM_ORDER,
        group_boundaries=(2.5, 5.5, 8.5),
        title="A. Absolute status",
        xlim=shared_xlim,
    )
    _draw_or_forest_panel(
        axes[1],
        df_disc,
        DISCORDANCE_STRATUM_ORDER,
        group_boundaries=(2.5, 5.5),
        title="B. Pairwise environmental discordance",
        xlim=shared_xlim,
    )
    fig.suptitle(
        "Socio-environmental odds ratios for MZ vs DZ membership (pair-level logit)",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_figure(fig, out_path)


def plot_fig4_4_predicted_odds_ratio(
    absolute_json: Path,
    discordance_json: Path,
    out_path: Path,
    *,
    runs_dir: Path,
    cache_dir: Path,
    device: torch.device,
    csv_out: Optional[Path] = None,
    force: bool = False,
) -> None:
    """OR forest on OOF **predicted** zygosity (classifier) by stratum."""
    if not absolute_json.is_file() and not discordance_json.is_file():
        write_placeholder(out_path, "Fig 4.4orp: missing absolute and discordance JSON")
        return

    run_dir = _run_dir_from_master(
        absolute_json if absolute_json.is_file() else discordance_json
    )
    if run_dir is None or not run_dir.is_dir():
        write_placeholder(out_path, "Fig 4.4orp: champion run_dir not found")
        return

    df_abs = pd.DataFrame()
    df_disc = pd.DataFrame()
    abs_frames: dict[str, pd.DataFrame] = {}
    disc_frames: dict[str, pd.DataFrame] = {}
    threshold = float("nan")

    abs_cache = cache_dir / "predicted_or_absolute"
    disc_cache = cache_dir / "predicted_or_discordance"

    if absolute_json.is_file():
        abs_frames, threshold = build_predicted_level_frames(
            absolute_json,
            STRATUM_ORDER,
            run_dir=run_dir,
            cache_dir=abs_cache,
            device=device,
            force=force,
        )
        df_abs = compute_odds_ratios_from_level_frames(
            abs_frames,
            STRATUM_LABELS,
            axis_members=ABSOLUTE_AXIS_MEMBERS,
            axis_refs=ABSOLUTE_AXIS_REFS,
        )
        if not df_abs.empty:
            df_abs = df_abs.assign(panel="absolute")

    if discordance_json.is_file():
        disc_frames, disc_threshold = build_predicted_level_frames(
            discordance_json,
            DISCORDANCE_STRATUM_ORDER,
            run_dir=run_dir,
            cache_dir=disc_cache,
            device=device,
            force=force,
            threshold=threshold if np.isfinite(threshold) else None,
        )
        if not np.isfinite(threshold):
            threshold = disc_threshold
        df_disc = compute_odds_ratios_from_level_frames(
            disc_frames,
            DISCORDANCE_STRATUM_LABELS,
            axis_members=DISCORDANCE_AXIS_MEMBERS,
            axis_refs=DISCORDANCE_AXIS_REFS,
        )
        if not df_disc.empty:
            df_disc = df_disc.assign(panel="discordance")

    combined = (
        pd.concat([df_abs, df_disc], ignore_index=True)
        if len(df_abs) or len(df_disc)
        else pd.DataFrame()
    )
    if combined.empty:
        write_placeholder(out_path, "Fig 4.4orp: no predicted OR estimates computed")
        return

    csv_path = csv_out or out_path.with_name("fig4_4_predicted_odds_ratios.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    meta = combined.assign(prediction_threshold=threshold)
    meta.to_csv(csv_path, index=False)
    logger.info("Wrote %s (Youden threshold=%.4f)", csv_path, threshold)

    shared_xlim = _or_forest_shared_xlim(df_abs, df_disc)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.8), dpi=DPI)
    _draw_or_forest_panel(
        axes[0],
        df_abs,
        STRATUM_ORDER,
        group_boundaries=(2.5, 5.5, 8.5),
        title="A. Absolute status",
        xlim=shared_xlim,
        xlabel="Odds ratio (predicted MZ vs DZ)",
    )
    _draw_or_forest_panel(
        axes[1],
        df_disc,
        DISCORDANCE_STRATUM_ORDER,
        group_boundaries=(2.5, 5.5),
        title="B. Pairwise environmental discordance",
        xlim=shared_xlim,
        xlabel="Odds ratio (predicted MZ vs DZ)",
    )
    fig.suptitle(
        "Predicted zygosity odds ratios by socio-environmental stratum "
        f"(OOF classifier, Youden threshold={threshold:.3f})",
        fontsize=10,
        y=1.03,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 4.5 edge networks
# ---------------------------------------------------------------------------


def plot_fig4_5_edge_networks(edge_csv: Path, out_path: Path) -> None:
    if not edge_csv.is_file():
        write_placeholder(out_path, f"Fig 4.5: missing {edge_csv}")
        return
    df = pd.read_csv(edge_csv)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8), dpi=DPI, facecolor="white")
    panel_letters = ("A", "B", "C")
    for i, (ax, age_group, letter) in enumerate(
        zip(axes, AGE_GROUP_LABELS, panel_letters)
    ):
        ax.set_facecolor("white")
        df_age = df[df["age_group"] == age_group]
        nodes, edges = landmark_edges_from_df(df_age, weight_col="h2_edge")
        draw_anatomical_edge_network(
            ax,
            edges,
            nodes=nodes,
            top_k=25,
            show_legend=(i == 0),
            title=f"{letter}  {age_group}",
            font_size=7,
            node_size=160.0,
        )
    fig.suptitle(
        "Landmark edge heritability across aging (Run 38, glass-brain axial)",
        fontsize=10,
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 4.6 heatmap
# ---------------------------------------------------------------------------


def plot_fig4_6_heatmap(edge_csv: Path, out_path: Path, *, top_k: int = 25) -> None:
    if not edge_csv.is_file():
        write_placeholder(out_path, f"Fig 4.6: missing {edge_csv}")
        return
    df = pd.read_csv(edge_csv)
    pivot = df.pivot_table(
        index="edge_id", columns="age_group", values="h2_edge", aggfunc="first"
    )
    cols = [c for c in AGE_GROUP_LABELS if c in pivot.columns]
    pivot = pivot.reindex(columns=cols)
    eligible = pivot.loc[pivot.notna().sum(axis=1) >= 2]
    if eligible.empty:
        write_placeholder(out_path, "Fig 4.6: no evolving edges")
        return
    variances = eligible.var(axis=1, skipna=True)
    mat = eligible.loc[variances.sort_values(ascending=False).head(top_k).index]
    mat = mat.rename(index=lambda eid: display_edge_id(str(eid)))
    fig_h = max(4.5, 0.32 * len(mat) + 1.8)
    fig, ax = plt.subplots(figsize=(7.2, fig_h), dpi=DPI)
    sns.heatmap(
        mat,
        ax=ax,
        cmap="viridis",
        annot=True,
        fmt=".2f",
        annot_kws={"size": 8},
        linewidths=0.3,
        linecolor="white",
        cbar_kws={"label": "mean h²_edge"},
    )
    ax.set_title(f"Top {len(mat)} evolving edges (variance of h² across age)", fontsize=10)
    ax.set_xlabel("Age group", fontsize=9)
    ax.set_ylabel("Edge", fontsize=9)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# Figure 4.6b MZ vs DZ edge networks
# ---------------------------------------------------------------------------


def plot_fig4_6b_mz_vs_dz(edge_csv: Path, out_path: Path) -> None:
    if not edge_csv.is_file():
        write_placeholder(out_path, f"Fig 4.6b: missing {edge_csv}")
        return
    df = pd.read_csv(edge_csv)
    plot_mz_vs_dz_edge_networks(df, out_path, top_k=25, dpi=DPI)


# ---------------------------------------------------------------------------
# Figure 4.7b strata / discordance edge highlights + supplementary
# ---------------------------------------------------------------------------


STRATA_EDGE_HIGHLIGHTS: tuple[tuple[str, str], ...] = (
    ("bmi_healthy", "BMI Healthy"),
    ("bmi_obese_class_1_2", "BMI Obese I–II"),
    ("activity_disc_low", "Activity Discordance: Low"),
    ("activity_disc_high", "Activity Discordance: High"),
)

ABSOLUTE_EDGE_STRATA: tuple[str, ...] = (
    "bmi_healthy",
    "bmi_overweight",
    "bmi_obese_class_1_2",
    "activity_low",
    "activity_moderate",
    "activity_high",
    "edu_low",
    "edu_mid",
    "edu_high",
)

DISCORDANCE_EDGE_STRATA: tuple[str, ...] = (
    "activity_disc_low",
    "activity_disc_mid",
    "activity_disc_high",
    "bmi_disc_low",
    "bmi_disc_mid",
    "bmi_disc_high",
    "edu_disc_low",
    "edu_disc_mid",
    "edu_disc_high",
)

STRATUM_EDGE_LABELS: dict[str, str] = {
    "bmi_healthy": "BMI Healthy",
    "bmi_overweight": "BMI Overweight",
    "bmi_obese_class_1_2": "BMI Obese I–II",
    "activity_low": "Activity Low",
    "activity_moderate": "Activity Moderate",
    "activity_high": "Activity High",
    "edu_low": "Education Low",
    "edu_mid": "Education Mid",
    "edu_high": "Education High",
    "activity_disc_low": "Activity Discordance: Low",
    "activity_disc_mid": "Activity Discordance: Mid",
    "activity_disc_high": "Activity Discordance: High",
    "bmi_disc_low": "BMI Discordance: Low",
    "bmi_disc_mid": "BMI Discordance: Mid",
    "bmi_disc_high": "BMI Discordance: High",
    "edu_disc_low": "Education Discordance: Low",
    "edu_disc_mid": "Education Discordance: Mid",
    "edu_disc_high": "Education Discordance: High",
}


def _stratum_edge_csv(strata_root: Path, name: str) -> Path:
    return strata_root / name / "edge_heritability.csv"


def plot_fig4_7b_strata_edge_highlights(
    strata_root: Path,
    out_path: Path,
    *,
    supplementary_dir: Path,
    top_k: int = 20,
) -> None:
    """2×2 highlight panel + dump remaining stratum networks to supplementary."""
    strata_root = Path(strata_root)
    supplementary_dir = Path(supplementary_dir)
    supplementary_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 12.0), dpi=DPI, facecolor="white")
    axes_flat = axes.ravel()
    for ax, (key, label) in zip(axes_flat, STRATA_EDGE_HIGHLIGHTS):
        ax.set_facecolor("white")
        csv_path = _stratum_edge_csv(strata_root, key)
        if not csv_path.is_file():
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                f"Missing\n{key}",
                ha="center",
                va="center",
                fontsize=9,
            )
            ax.set_title(label, fontsize=10)
            continue
        df = pd.read_csv(csv_path)
        nodes, edges = landmark_edges_from_df(df, weight_col="h2_edge")
        draw_anatomical_edge_network(
            ax,
            edges,
            nodes=nodes,
            top_k=top_k,
            show_legend=(key == STRATA_EDGE_HIGHLIGHTS[0][0]),
            title=label,
            font_size=7,
            node_size=160.0,
        )

    fig.suptitle(
        f"Strata edge heritability highlights (top {top_k} h² edges, glass-brain axial)",
        fontsize=11,
        y=1.01,
    )
    fig.tight_layout()
    save_figure(fig, out_path)

    # Dump every absolute + discordance stratum (including 2×2 highlight keys)
    # so S1–S6 supplementary panels are complete.
    all_strata = list(ABSOLUTE_EDGE_STRATA) + list(DISCORDANCE_EDGE_STRATA)
    for key in all_strata:
        csv_path = _stratum_edge_csv(strata_root, key)
        out_supp = supplementary_dir / f"supp_edge_net_{key}.png"
        if not csv_path.is_file():
            write_placeholder(out_supp, f"Missing stratum edge CSV: {key}")
            continue
        df = pd.read_csv(csv_path)
        nodes, edges = landmark_edges_from_df(df, weight_col="h2_edge")
        fig_s, ax_s = plt.subplots(figsize=(7.0, 6.2), dpi=DPI, facecolor="white")
        ax_s.set_facecolor("white")
        draw_anatomical_edge_network(
            ax_s,
            edges,
            nodes=nodes,
            top_k=top_k,
            show_legend=True,
            title=STRATUM_EDGE_LABELS.get(key, key),
            font_size=7,
            node_size=160.0,
        )
        fig_s.tight_layout()
        save_figure(fig_s, out_supp)
        # Caption alias used in the thesis supplementary list.
        if key == "bmi_obese_class_1_2":
            alias = supplementary_dir / "supp_edge_net_bmi_obese.png"
            shutil.copy2(out_supp, alias)
            pdf_src = out_supp.with_suffix(".pdf")
            if pdf_src.is_file():
                shutil.copy2(pdf_src, alias.with_suffix(".pdf"))
            logger.info("Wrote alias %s", alias)


# ---------------------------------------------------------------------------
# Figure 4.7 surface atlas
# ---------------------------------------------------------------------------


def plot_fig4_7_atlas(atlas_dir: Path, out_path: Path) -> None:
    atlas_dir = atlas_dir.expanduser().resolve()
    nii = atlas_dir / "heritability_atlas_3d.nii.gz"
    existing_png = atlas_dir / "heritability_surface_2x2.png"

    if nii.is_file():
        try:
            # Import plotting helper from scripts/
            scripts_dir = REPO_ROOT / "scripts"
            if str(scripts_dir) not in sys.path:
                sys.path.insert(0, str(scripts_dir))
            from plot_heritability_surface import plot_surface_2x2  # type: ignore

            plot_surface_2x2(
                nii,
                out_path,
                threshold=0.15,
                cmap="cold_hot",
                dpi=DPI,
                mni_resolution=2,
                title="Regional heritability Hᵢ  ·  Champion Siamese GNN  (display H ≥ 0.15)",
                vmax=None,
            )
            logger.info("Wrote %s", out_path)
            return
        except Exception as exc:  # noqa: BLE001
            logger.warning("Fig4.7 nilearn surface failed: %s — trying PNG fallback", exc)

    if existing_png.is_file():
        img = plt.imread(existing_png)
        fig, ax = plt.subplots(figsize=(10, 8), dpi=DPI)
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(
            f"3D heritability atlas (pre-rendered)\n(source: {atlas_dir.name})",
            fontsize=10,
        )
        save_figure(fig, out_path)
        # Also copy PDF if sibling exists
        sibling_pdf = existing_png.with_suffix(".pdf")
        if sibling_pdf.is_file():
            shutil.copy2(sibling_pdf, out_path.with_suffix(".pdf"))
        return

    write_placeholder(
        out_path,
        f"Fig 4.7: no atlas NIfTI or surface PNG under {atlas_dir}",
    )


CHAMPION_ATLAS_DIR = REPO_ROOT / "results" / "maps" / "38_emb_auc_push"


def _resolve_mz_dz_atlas_dir(primary: Path) -> Optional[Path]:
    """Find a map directory containing ``heritability_atlas_3d_{mz,dz}.nii.gz``."""
    candidates = [
        primary.expanduser().resolve(),
        CHAMPION_ATLAS_DIR.resolve(),
        (REPO_ROOT / "results" / "maps" / RUN_DIR_NAMES["38"]).resolve(),
    ]
    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if (cand / "heritability_atlas_3d_mz.nii.gz").is_file() and (
            cand / "heritability_atlas_3d_dz.nii.gz"
        ).is_file():
            return cand
    return None


def plot_fig4_7c_mz_dz_saliency(
    atlas_dir: Path,
    out_path: Path,
    *,
    mz_dz_atlas_dir: Optional[Path] = None,
) -> None:
    """MZ vs DZ saliency surfaces (same 2×2 views + sulc background as Fig 4.7)."""
    resolved = _resolve_mz_dz_atlas_dir(mz_dz_atlas_dir or atlas_dir)
    if resolved is None:
        write_placeholder(
            out_path,
            "Fig 4.7c: missing MZ/DZ NIfTI — expected under "
            f"{CHAMPION_ATLAS_DIR} (or pass --mz-dz-atlas-dir)",
        )
        return
    atlas_dir = resolved
    mz_nii = atlas_dir / "heritability_atlas_3d_mz.nii.gz"
    dz_nii = atlas_dir / "heritability_atlas_3d_dz.nii.gz"
    try:
        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from plot_heritability_surface import (  # type: ignore
            _n_obs_from_summary,
            plot_mz_vs_dz_dual_panel,
        )

        mz_sum = atlas_dir / "heritability_regions_summary_mz.json"
        dz_sum = atlas_dir / "heritability_regions_summary_dz.json"
        plot_mz_vs_dz_dual_panel(
            mz_nii,
            dz_nii,
            out_path,
            threshold=0.08,
            cmap="cold_hot",
            dpi=DPI,
            mni_resolution=2,
            mz_title=f"Mean MZ saliency  (n={_n_obs_from_summary(mz_sum)})",
            dz_title=f"Mean DZ saliency  (n={_n_obs_from_summary(dz_sum)})",
            vmax=None,
            colorbar_label="Regional saliency (unitless; display ≥ threshold)",
        )
        logger.info("Wrote %s", out_path)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Fig 4.7c failed: %s", exc)
        write_placeholder(out_path, f"Fig 4.7c failed: {exc}")


# ---------------------------------------------------------------------------
# Figure 4.10 cross-attention matrix
# ---------------------------------------------------------------------------


def plot_fig4_10_cross_attention(audit_dir: Path, out_path: Path) -> None:
    """Render fig4_10 from ``outputs/cross_attention_audit/attention_mean.npy``.

    Generate the npy via ``scripts/audit_cross_attention.py`` first.
    """
    import importlib.util

    audit_dir = Path(audit_dir)
    npy = audit_dir / "attention_mean.npy"
    if not npy.is_file():
        write_placeholder(
            out_path,
            f"Fig 4.10: missing {npy}\n"
            "Run: python scripts/audit_cross_attention.py",
        )
        return
    attn = np.load(npy)
    mod_path = REPO_ROOT / "scripts" / "audit_cross_attention.py"
    spec = importlib.util.spec_from_file_location("audit_cross_attention", mod_path)
    if spec is None or spec.loader is None:
        write_placeholder(out_path, "Fig 4.10: could not load audit_cross_attention.py")
        return
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.plot_attention_heatmap(attn, out_path, dpi=DPI)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_figures(raw: str) -> set[str]:
    raw = raw.strip().lower()
    if raw in {"all", ""}:
        return {
            "4.1",
            "4.2",
            "4.3",
            "4.4",
            "4.4d",
            "4.4or",
            "4.4orp",
            "4.5",
            "4.6",
            "4.6b",
            "4.7",
            "4.7b",
            "4.7c",
            "4.10",
        }
    parts = {p.strip().lstrip("fig") for p in raw.split(",") if p.strip()}
    out: set[str] = set()
    for p in parts:
        if p in {"4.4d", "4.4disc", "44d"}:
            out.add("4.4d")
            continue
        if p in {"4.4or", "4.4odds", "44or"}:
            out.add("4.4or")
            continue
        if p in {"4.4orp", "4.4or-pred", "44orp"}:
            out.add("4.4orp")
            continue
        if p in {"4.6b", "46b"}:
            out.add("4.6b")
            continue
        if p in {"4.7b", "47b"}:
            out.add("4.7b")
            continue
        if p in {"4.7c", "47c"}:
            out.add("4.7c")
            continue
        if p in {"4.10", "410"}:
            out.add("4.10")
            continue
        if p.startswith("4.") or p.startswith("4"):
            if "." not in p and len(p) == 2:
                out.add(f"{p[0]}.{p[1]}")
            else:
                out.add(p if p.startswith("4.") else f"4.{p[-1]}")
        else:
            out.add(p)
    return out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--runs_dir", "--runs-dir", dest="runs_dir", type=Path, default=REPO_ROOT / "runs")
    p.add_argument(
        "--edge_csv",
        "--edge-csv",
        dest="edge_csv",
        type=Path,
        default=REPO_ROOT / "outputs" / "edge_analysis" / "edge_heritability.csv",
    )
    p.add_argument(
        "--sensitivity_json",
        "--sensitivity-json",
        dest="sensitivity_json",
        type=Path,
        default=REPO_ROOT
        / "results"
        / "sensitivity_eval_only_zygosity_prioritized_master.json",
    )
    p.add_argument(
        "--discordance_json",
        "--discordance-json",
        dest="discordance_json",
        type=Path,
        default=REPO_ROOT
        / "results"
        / "sensitivity_eval_only_run38_emb_auc_push_discordance_master.json",
    )
    p.add_argument(
        "--atlas_dir",
        "--atlas-dir",
        dest="atlas_dir",
        type=Path,
        default=REPO_ROOT / "results" / "maps" / "zygosity_prioritized_xattn64",
    )
    p.add_argument(
        "--mz_dz_atlas_dir",
        "--mz-dz-atlas-dir",
        dest="mz_dz_atlas_dir",
        type=Path,
        default=CHAMPION_ATLAS_DIR,
        help="Directory with heritability_atlas_3d_mz/dz.nii.gz (default: Run 38 champion maps).",
    )
    p.add_argument(
        "--out_dir",
        "--out-dir",
        dest="out_dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "results_figures",
    )
    p.add_argument(
        "--strata_edge_dir",
        "--strata-edge-dir",
        dest="strata_edge_dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "edge_analysis" / "strata",
        help="Root directory of per-stratum edge_heritability.csv folders.",
    )
    p.add_argument(
        "--supplementary_dir",
        "--supplementary-dir",
        dest="supplementary_dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "supplementary_figures",
    )
    p.add_argument(
        "--cross_attention_audit_dir",
        "--cross-attention-audit-dir",
        dest="cross_attention_audit_dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "cross_attention_audit",
        help="Directory with attention_mean.npy from scripts/audit_cross_attention.py",
    )
    p.add_argument("--cache_dir", "--cache-dir", dest="cache_dir", type=Path, default=None)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"])
    p.add_argument("--figures", default="all", help="all or comma list e.g. 4.1,4.5,4.6")
    p.add_argument("--force-reencode", action="store_true")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib.font_manager").setLevel(logging.WARNING)
    apply_publication_style()

    runs_dir = resolve_repo_path(args.runs_dir)
    out_dir = resolve_repo_path(args.out_dir)
    cache_dir = resolve_repo_path(args.cache_dir) if args.cache_dir else out_dir / "cache"
    edge_csv = resolve_repo_path(args.edge_csv)
    sensitivity_json = resolve_repo_path(args.sensitivity_json)
    discordance_json = resolve_repo_path(args.discordance_json)
    atlas_dir = resolve_repo_path(args.atlas_dir)
    mz_dz_atlas_dir = resolve_repo_path(args.mz_dz_atlas_dir)
    strata_edge_dir = resolve_repo_path(args.strata_edge_dir)
    supplementary_dir = resolve_repo_path(args.supplementary_dir)
    cross_attention_audit_dir = resolve_repo_path(args.cross_attention_audit_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = get_device(args.device)
    figures = parse_figures(args.figures)
    force = bool(args.force_reencode)
    errors = 0

    logger.info("Figures requested: %s", sorted(figures))
    logger.info("Device: %s", device)

    if "4.1" in figures:
        try:
            plot_fig4_1_roc(
                runs_dir, out_dir / "fig4_1_roc_curves.png", cache_dir, device, force=force
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fig 4.1 failed: %s", exc)
            errors += 1

    if "4.2" in figures:
        try:
            plot_fig4_2_tsne(
                runs_dir, out_dir / "fig4_2_latent_tsne.png", cache_dir, device, force=force
            )
        except FileNotFoundError as exc:
            logger.error("Fig 4.2: %s", exc)
            write_placeholder(out_dir / "fig4_2_latent_tsne.png", str(exc))
            errors += 1
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fig 4.2 failed: %s", exc)
            errors += 1

    if "4.3" in figures:
        try:
            plot_fig4_3_violins(
                runs_dir,
                out_dir / "fig4_3_distance_violins.png",
                cache_dir,
                device,
                force=force,
            )
        except FileNotFoundError as exc:
            logger.error("Fig 4.3: %s", exc)
            write_placeholder(out_dir / "fig4_3_distance_violins.png", str(exc))
            errors += 1
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fig 4.3 failed: %s", exc)
            errors += 1

    if "4.4" in figures:
        try:
            plot_fig4_4_forest(sensitivity_json, out_dir / "fig4_4_sensitivity_forest.png")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fig 4.4 failed: %s", exc)
            errors += 1

    if "4.4d" in figures:
        try:
            plot_fig4_4_discordance_comparison(
                sensitivity_json,
                discordance_json,
                out_dir / "fig4_4_sensitivity_forest_discordance_comparison.png",
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fig 4.4d failed: %s", exc)
            errors += 1

    if "4.4or" in figures:
        try:
            plot_fig4_4_odds_ratio(
                sensitivity_json,
                discordance_json,
                out_dir / "fig4_4_sensitivity_odds_ratio_forest.png",
                csv_out=out_dir / "fig4_4_odds_ratios.csv",
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fig 4.4or failed: %s", exc)
            errors += 1

    if "4.4orp" in figures:
        try:
            plot_fig4_4_predicted_odds_ratio(
                sensitivity_json,
                discordance_json,
                out_dir / "fig4_4_predicted_odds_ratio_forest.png",
                runs_dir=runs_dir,
                cache_dir=cache_dir,
                device=device,
                csv_out=out_dir / "fig4_4_predicted_odds_ratios.csv",
                force=args.force,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fig 4.4orp failed: %s", exc)
            errors += 1

    if "4.5" in figures:
        try:
            plot_fig4_5_edge_networks(
                edge_csv, out_dir / "fig4_5_edge_network_evolution.png"
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fig 4.5 failed: %s", exc)
            errors += 1

    if "4.6" in figures:
        try:
            plot_fig4_6_heatmap(edge_csv, out_dir / "fig4_6_top_evolving_edges.png")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fig 4.6 failed: %s", exc)
            errors += 1

    if "4.6b" in figures:
        try:
            plot_fig4_6b_mz_vs_dz(
                edge_csv,
                out_dir / "fig4_6_mz_vs_dz_edge_networks.png",
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fig 4.6b failed: %s", exc)
            errors += 1

    if "4.7" in figures:
        try:
            plot_fig4_7_atlas(atlas_dir, out_dir / "fig4_7_3d_heritability_atlas.png")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fig 4.7 failed: %s", exc)
            errors += 1

    if "4.7b" in figures:
        try:
            plot_fig4_7b_strata_edge_highlights(
                strata_edge_dir,
                out_dir / "fig4_7_strata_edge_highlights.png",
                supplementary_dir=supplementary_dir,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fig 4.7b failed: %s", exc)
            errors += 1

    if "4.7c" in figures:
        try:
            plot_fig4_7c_mz_dz_saliency(
                atlas_dir,
                out_dir / "fig4_7c_mz_vs_dz_saliency_atlas.png",
                mz_dz_atlas_dir=mz_dz_atlas_dir,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fig 4.7c failed: %s", exc)
            errors += 1

    if "4.10" in figures:
        try:
            plot_fig4_10_cross_attention(
                cross_attention_audit_dir,
                out_dir / "fig4_10_cross_attention_matrix.png",
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fig 4.10 failed: %s", exc)
            errors += 1

    # Manifest
    manifest = {
        "out_dir": str(out_dir),
        "figures": sorted(figures),
        "errors": errors,
        "artifacts": sorted(str(p.name) for p in out_dir.glob("fig4_*.png")),
    }
    (out_dir / "figures_manifest.json").write_text(json.dumps(manifest, indent=2))
    logger.info("Done. errors=%d artifacts=%s", errors, manifest["artifacts"])
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
