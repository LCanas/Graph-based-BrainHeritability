#!/usr/bin/env python
"""Cohort heritability atlas from TopK pool scores and node-feature IG (CT+SA).

Each twin pair is attributed only with the checkpoint from the fold where that
pair was in the validation split (leakage-free CV, same splits as training).

Usage
-----
    python scripts/generate_heritability_atlas.py \\
        --checkpoints-dir runs/twinsuk_ct_sa_ragconv \\
        --data-root data/structural/twinsuk_cohort_ct_sa \\
        --no-preload

    # Also write zygosity-split atlases (Option B dual-panel):
    #   heritability_atlas_3d_mz.nii.gz / heritability_atlas_3d_dz.nii.gz
    python scripts/generate_heritability_atlas.py ... --zygosity-split
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.gnn_predictor import SiameseBrainNet  # noqa: E402
from src.analysis.aging_clock import (  # noqa: E402
    build_aging_clock_summary,
    isolate_structural_attribution,
    landmark_region_indices,
    twin_landmark_discordance,
)
from src.analysis.splits import family_stratified_kfold  # noqa: E402
from src.models.siamese_gnn import build_siamese_model  # noqa: E402
from src.preprocessing.desikan_atlas import DK_LABEL_IDS, DK_REGION_NAMES  # noqa: E402
from src.preprocessing.structural_manifest import (  # noqa: E402
    _find_single_match,
    _resolve_twinsuk_subject_dir,
)
from src.training import TrainConfig  # noqa: E402
from src.training.trainer import _fit_fold_covariate_normalizer  # noqa: E402
from src.utils.saliency import (  # noqa: E402
    capture_edge_attention,
    integrated_gradients_edge_attr,
    integrated_gradients_node_l2_norm,
)
from src.utils.visualization import paint_dk_regions_to_volume  # noqa: E402
from training_routine.datasets import TwinBrainDataset  # noqa: E402
from training_routine.utils import get_device, set_seed  # noqa: E402

logger = logging.getLogger(__name__)

DK_PATTERNS = ("BrainUKBB_*/FreeSurfer_mri/*aparc+aseg.mgz",)
N_REGIONS = len(DK_LABEL_IDS)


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
    for key in ("data_root", "output_dir", "h2_prior_mask_path", "registry_path", "clinical_codebook_path"):
        if isinstance(raw.get(key), str):
            raw[key] = Path(raw[key])
    kwargs: dict[str, Any] = {}
    for field in TrainConfig.__dataclass_fields__:
        if field in raw:
            kwargs[field] = raw[field]
    return TrainConfig(**kwargs)


def _resolve_fold_checkpoint(run_dir: Path, fold: int, kind: str) -> Path:
    """Resolve fold checkpoint for atlas attribution."""
    if kind == "classification":
        return run_dir / f"fold_{fold:02d}_best_classification.pt"
    if kind == "heritability":
        return run_dir / f"fold_{fold:02d}_best_heritability.pt"
    pareto = run_dir / f"fold_{fold:02d}" / "best_pareto.pt"
    best = run_dir / f"fold_{fold:02d}" / "best.pt"
    if kind == "pareto" and pareto.is_file():
        return pareto
    return best


def minmax_scale(H_raw: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Scale a 68-vector to [0, 1]; constant input → all zeros."""
    raw_min = float(np.min(H_raw))
    raw_max = float(np.max(H_raw))
    stats = {"raw_min": raw_min, "raw_max": raw_max}
    if raw_max == raw_min:
        logger.warning("H_raw has zero variance; returning zeros for H")
        return np.zeros_like(H_raw, dtype=np.float32), stats
    H = (H_raw - raw_min) / (raw_max - raw_min + 1e-8)
    return H.astype(np.float32), stats


def _normalize_zygosity(zyg: Any) -> Optional[str]:
    """Map dataset zygosity to MZ / DZ (TwinsUK uses strings, not 1/2)."""
    if zyg is None:
        return None
    z = str(zyg).strip().upper()
    if z in {"MZ", "1", "MONOZYGOTIC"}:
        return "MZ"
    if z in {"DZ", "2", "DIZYGOTIC"}:
        return "DZ"
    return None


def _fuse_cohort_maps(
    s_sum: np.ndarray,
    g_sum: np.ndarray,
    count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Mean pool/IG vectors → min-max scaled H."""
    s_bar = (s_sum / count).astype(np.float32)
    g_bar = (g_sum / count).astype(np.float32)
    H_raw = s_bar * g_bar
    H, minmax = minmax_scale(H_raw)
    return s_bar, g_bar, H, minmax


def _structural_node_count(data) -> int:
    """Return DK structural node count when comorbidity nodes are appended."""
    from src.preprocessing.comorbidity_graph import scalar_graph_int_attr

    n = scalar_graph_int_attr(getattr(data, "num_structural", None))
    if n is not None:
        return n
    return N_REGIONS


def _structural_edge_values(
    values: np.ndarray | torch.Tensor | None,
    data,
    *,
    n_struct: int | None = None,
) -> np.ndarray | None:
    """Keep values on structural↔structural edges; None if length cannot be aligned.

    Learnabled edge gates / TopK may yield a weight vector whose length no longer
    matches ``data.edge_type`` (e.g. 1770 vs 1788). Prefer ``edge_type==0`` when
    lengths agree; otherwise filter by endpoint nodes; otherwise skip.
    """
    if values is None:
        return None
    if torch.is_tensor(values):
        w = values.detach().float().cpu().numpy().reshape(-1)
    else:
        w = np.asarray(values, dtype=np.float64).reshape(-1)

    n_s = int(n_struct if n_struct is not None else _structural_node_count(data))
    et = getattr(data, "edge_type", None)
    if et is not None:
        et_np = et.detach().cpu().numpy().reshape(-1) if torch.is_tensor(et) else np.asarray(et).reshape(-1)
        if w.shape[0] == et_np.shape[0]:
            return w[et_np == 0].astype(np.float64)

    ei = data.edge_index
    if w.shape[0] == ei.size(1):
        src = ei[0].detach().cpu().numpy()
        dst = ei[1].detach().cpu().numpy()
        mask = (src < n_s) & (dst < n_s)
        return w[mask].astype(np.float64)

    logger.debug(
        "Skip edge values: len=%d, edge_index=%d, edge_type=%s",
        w.shape[0],
        int(ei.size(1)),
        None if et is None else int(et.numel() if torch.is_tensor(et) else len(et)),
    )
    return None


def extract_topk_pool_scores(
    encoder: torch.nn.Module,
    data,
    device: torch.device,
) -> np.ndarray:
    """Per-node z-scored TopK pool scores from the GNN encoder (structural nodes only)."""
    data = data.to(device)
    (
        x,
        edge_index,
        edge_weight,
        batch,
        image_volumes,
        dk_label,
        _cov,
        edge_type,
        node_kind,
        num_structural,
    ) = SiameseBrainNet._extract(data)

    from src.preprocessing.desikan_atlas import DK_LABEL_IDS as _DK_IDS

    _, scores = encoder(
        x,
        edge_index,
        edge_weight,
        batch,
        return_pool_scores=True,
        image_volumes=image_volumes,
        dk_label_volume=dk_label,
        dk_label_ids=list(_DK_IDS),
        covariates=_cov,
        edge_type=edge_type,
        node_kind=node_kind,
        num_structural=num_structural,
    )
    n_struct = _structural_node_count(data)
    scores_np = scores.detach().cpu().numpy().astype(np.float32)
    return isolate_structural_attribution(scores_np, n_structural=n_struct)


def _sanitize_vector(vec: np.ndarray, *, name: str) -> tuple[np.ndarray, int]:
    """Replace NaN/Inf with 0; return (cleaned, n_bad)."""
    out = np.asarray(vec, dtype=np.float32).copy()
    bad = ~np.isfinite(out)
    n_bad = int(bad.sum())
    if n_bad:
        out[bad] = 0.0
        logger.debug("%s: zeroed %d non-finite values", name, n_bad)
    return out, n_bad


def resolve_template_atlas(
    *,
    template_atlas: Optional[Path],
    data_root: Path,
    twinsuk_root: Path,
) -> Path:
    """Resolve native-space aparc+aseg for DK painting."""
    if template_atlas is not None:
        p = template_atlas.expanduser().resolve()
        if p.is_file():
            logger.info("Using explicit template atlas: %s", p)
            return p
        raise FileNotFoundError(f"--template-atlas not found: {p}")

    subjects_dir = data_root / "subjects"
    pt_files = sorted(subjects_dir.glob("*.pt"))
    if not pt_files:
        raise FileNotFoundError(f"No subject .pt files under {subjects_dir}")

    first = torch.load(pt_files[0], map_location="cpu", weights_only=False)
    subject_id = str(getattr(first, "subject_id", pt_files[0].stem))
    logger.info("Auto-resolving template atlas from subject_id=%s", subject_id)

    sub_dir = _resolve_twinsuk_subject_dir(twinsuk_root, subject_id)
    dk_path = _find_single_match(
        sub_dir, DK_PATTERNS, label="aparc+aseg", subject_id=subject_id
    )
    logger.info(
        "Resolved native subject-space template: %s (not MNI152)", dk_path
    )
    return dk_path.resolve()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=Path("runs/twinsuk_ct_sa_ragconv"),
        help="Run dir with config.json and fold_XX/best.pt",
    )
    p.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/structural/twinsuk_cohort_ct_sa"),
        help="Morphology cohort root",
    )
    p.add_argument(
        "--pairs-csv",
        type=str,
        default="pairs_valid.csv",
        help="Pairs table under data-root",
    )
    p.add_argument(
        "--template-atlas",
        type=Path,
        default=None,
        help="Optional explicit aparc+aseg path (.mgz or .nii.gz)",
    )
    p.add_argument(
        "--twinsuk-root",
        type=Path,
        default=Path("/scratch/users/k22030155/TwinsUK_T1"),
        help="TwinsUK root for dynamic atlas resolution",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/maps"),
        help="Directory for JSON + NIfTI outputs",
    )
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--ig-steps", type=int, default=16, help="IG Riemann steps")
    p.add_argument(
        "--checkpoint-kind",
        default="best",
        choices=["best", "pareto", "classification", "heritability"],
        help=(
            "Which specialized checkpoint to load per fold. "
            "Use 'heritability' for genetic/environmental region maps."
        ),
    )
    p.add_argument(
        "--preload",
        action="store_true",
        help="Preload all subject graphs into RAM",
    )
    p.add_argument(
        "--no-preload",
        dest="preload",
        action="store_false",
        help="Load subjects on demand (default; avoids OOM)",
    )
    p.set_defaults(preload=False)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    p.add_argument("--export-edge-saliency", action="store_true")
    p.add_argument(
        "--edge-saliency-mode",
        default="both",
        choices=["learnable_attention", "edge_attr_ig", "both"],
    )
    p.add_argument(
        "--zygosity-split",
        action="store_true",
        help=(
            "Also accumulate separate MZ / DZ saliency atlases in the same pass "
            "(writes heritability_atlas_3d_mz.nii.gz and _dz.nii.gz)."
        ),
    )
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    checkpoints_dir = args.checkpoints_dir.expanduser().resolve()
    config_path = checkpoints_dir / "config.json"
    if not config_path.is_file():
        logger.error("Missing %s", config_path)
        return 1

    cfg = _load_train_config(config_path)
    set_seed(cfg.seed)
    device = get_device(args.device)

    data_root = args.data_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    template_path = resolve_template_atlas(
        template_atlas=args.template_atlas,
        data_root=data_root,
        twinsuk_root=args.twinsuk_root.expanduser().resolve(),
    )

    preload = args.preload
    comorb_mode = cfg.resolved_comorb_mode() if hasattr(cfg, "resolved_comorb_mode") else (
        "graph_integrated" if cfg.use_comorbidity_nodes else "off"
    )
    ds = TwinBrainDataset(
        data_root,
        pairs_csv=args.pairs_csv,
        include_zygosities=set(cfg.include_zygosities),
        preload=preload,
        registry_path=cfg.registry_path
        if (cfg.use_covariate_conditioning or comorb_mode != "off")
        else None,
        clinical_codebook_path=cfg.clinical_codebook_path,
        covariate_fields=cfg.covariate_fields if cfg.use_covariate_conditioning else None,
        use_comorbidity_nodes=comorb_mode == "graph_integrated",
        comorb_mode=comorb_mode,  # type: ignore[arg-type]
    )
    pairs_df = pd.DataFrame(ds.pairs)
    splits = list(
        family_stratified_kfold(
            pairs_df, n_splits=cfg.n_splits, shuffle=True, seed=cfg.seed
        )
    )
    if not splits:
        logger.error("No CV splits produced")
        return 1

    use_topk = cfg.pooling == "topk"
    if not use_topk:
        logger.warning(
            "Checkpoint pooling=%r (not topk); using ones for pool scores",
            cfg.pooling,
        )

    s_sum = np.zeros(N_REGIONS, dtype=np.float64)
    g_sum = np.zeros(N_REGIONS, dtype=np.float64)
    count = 0
    # Optional zygosity-stratified saliency (Option B dual-panel atlases).
    s_sum_mz = np.zeros(N_REGIONS, dtype=np.float64)
    g_sum_mz = np.zeros(N_REGIONS, dtype=np.float64)
    count_mz = 0
    s_sum_dz = np.zeros(N_REGIONS, dtype=np.float64)
    g_sum_dz = np.zeros(N_REGIONS, dtype=np.float64)
    count_dz = 0
    nan_pool_total = 0
    nan_ig_total = 0
    folds_used = 0
    edge_index_ref: Optional[np.ndarray] = None
    e_attn_sum: Optional[np.ndarray] = None
    e_ig_sum: Optional[np.ndarray] = None
    n_edge_obs = 0
    aging_pair_rows: list[dict[str, Any]] = []
    aging_mz_rows: list[dict[str, Any]] = []
    aging_dz_rows: list[dict[str, Any]] = []
    landmark_idx = landmark_region_indices()

    for fold, (train_idx, val_idx) in enumerate(splits):
        ckpt = _resolve_fold_checkpoint(
            checkpoints_dir, fold, args.checkpoint_kind
        )
        if not ckpt.is_file():
            logger.warning("Skipping fold %d — missing %s", fold, ckpt)
            continue

        if cfg.use_covariate_conditioning:
            ds.covariate_normalizer = _fit_fold_covariate_normalizer(
                cfg, pairs_df, train_idx.tolist()
            )
            ds._cache.clear()

        logger.info(
            "Fold %d: loading %s (checkpoint_kind=%s)",
            fold,
            ckpt,
            args.checkpoint_kind,
        )
        model = build_siamese_model(cfg.to_siamese()).to(device)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        # Run-30 checkpoints may include cross_attention_bridge / pair_fusion;
        # atlas only needs the encoder trunk, so allow unexpected keys.
        missing, unexpected = model.load_state_dict(
            state["model_state_dict"], strict=False
        )
        if unexpected:
            logger.info(
                "Fold %d: ignoring %d unexpected checkpoint keys (e.g. bridge/pair_fusion)",
                fold,
                len(unexpected),
            )
        if missing:
            logger.warning("Fold %d: missing %d keys when loading atlas model", fold, len(missing))
        model.eval()
        encoder = model.encoder
        folds_used += 1

        val_indices = val_idx.tolist()
        logger.info("Fold %d: attributing %d validation pairs", fold, len(val_indices))

        for pair_i, idx in enumerate(val_indices):
            data_a, data_b, meta = ds[idx]
            label = torch.tensor([float(meta["label"])], dtype=torch.float32)

            # Biological Aging Clock: morphological discordance on genetic landmarks.
            feat_a = data_a.x.detach().cpu().numpy()
            feat_b = data_b.x.detach().cpu().numpy()
            n_struct_pair = min(
                _structural_node_count(data_a),
                _structural_node_count(data_b),
                feat_a.shape[0],
                feat_b.shape[0],
            )
            # Mean across feature channels (CT/SA) for structural nodes only.
            morph_a = feat_a[:n_struct_pair].mean(axis=-1)
            morph_b = feat_b[:n_struct_pair].mean(axis=-1)
            disc = twin_landmark_discordance(morph_a, morph_b, landmark_idx)
            zyg_norm = _normalize_zygosity(meta.get("zygosity"))
            aging_row = {
                "fold": fold,
                "pair_index": idx,
                "family_id": meta.get("family_id"),
                "subject_a": meta.get("subject_a"),
                "subject_b": meta.get("subject_b"),
                "zygosity": meta.get("zygosity"),
                "mean_landmark_discordance": disc["mean_landmark_discordance"],
                "landmark_regions": disc["regions"],
            }
            aging_pair_rows.append(aging_row)
            if zyg_norm == "MZ":
                aging_mz_rows.append(aging_row)
            elif zyg_norm == "DZ":
                aging_dz_rows.append(aging_row)

            for twin_name, data_twin in (("a", data_a), ("b", data_b)):
                attn_for_twin: np.ndarray | None = None
                if use_topk:
                    s_i, n_bad_s = _sanitize_vector(
                        extract_topk_pool_scores(encoder, data_twin, device),
                        name=f"fold{fold}_pair{idx}_twin{twin_name}_pool",
                    )
                    # Capture immediately — IG / subsequent forwards overwrite last_edge_weights.
                    if args.export_edge_saliency and args.edge_saliency_mode in (
                        "learnable_attention",
                        "both",
                    ):
                        attn_for_twin = capture_edge_attention(encoder)
                else:
                    s_i = np.ones(N_REGIONS, dtype=np.float32)
                    n_bad_s = 0

                g_i, n_bad_g = _sanitize_vector(
                    integrated_gradients_node_l2_norm(
                        model,
                        data_a,
                        data_b,
                        label,
                        device,
                        twin=twin_name,  # type: ignore[arg-type]
                        n_steps=args.ig_steps,
                    ),
                    name=f"fold{fold}_pair{idx}_twin{twin_name}_ig",
                )
                n_struct = _structural_node_count(data_twin)
                g_i = isolate_structural_attribution(g_i, n_structural=n_struct)
                s_i = isolate_structural_attribution(s_i, n_structural=n_struct)
                nan_pool_total += n_bad_s
                nan_ig_total += n_bad_g

                if s_i.shape[0] != N_REGIONS or g_i.shape[0] != N_REGIONS:
                    logger.warning(
                        "Fold %d pair %d twin %s: unexpected shapes s=%s g=%s",
                        fold,
                        idx,
                        twin_name,
                        s_i.shape,
                        g_i.shape,
                    )
                    continue

                s_sum += s_i
                g_sum += g_i
                count += 1
                if args.zygosity_split:
                    if zyg_norm == "MZ":
                        s_sum_mz += s_i
                        g_sum_mz += g_i
                        count_mz += 1
                    elif zyg_norm == "DZ":
                        s_sum_dz += s_i
                        g_sum_dz += g_i
                        count_dz += 1

                if args.export_edge_saliency:
                    if edge_index_ref is None:
                        # Structural edges only — drop virtual comorbidity links.
                        ei = data_twin.edge_index.cpu().numpy()
                        if hasattr(data_twin, "edge_type") and data_twin.edge_type is not None:
                            et = data_twin.edge_type.cpu().numpy().reshape(-1)
                            if et.shape[0] == ei.shape[1]:
                                edge_index_ref = ei[:, et == 0]
                            else:
                                src, dst = ei[0], ei[1]
                                struct_mask = (src < N_REGIONS) & (dst < N_REGIONS)
                                edge_index_ref = ei[:, struct_mask]
                        else:
                            src, dst = ei[0], ei[1]
                            struct_mask = (src < N_REGIONS) & (dst < N_REGIONS)
                            edge_index_ref = ei[:, struct_mask]
                        n_edges = edge_index_ref.shape[1]
                        e_attn_sum = np.zeros(n_edges, dtype=np.float64)
                        e_ig_sum = np.zeros(n_edges, dtype=np.float64)
                    if e_attn_sum is not None and args.edge_saliency_mode in (
                        "learnable_attention",
                        "both",
                    ):
                        attn_s = _structural_edge_values(
                            attn_for_twin, data_twin, n_struct=N_REGIONS
                        )
                        if attn_s is not None and attn_s.shape[0] == e_attn_sum.shape[0]:
                            e_attn_sum += attn_s
                            n_edge_obs += 1
                    if e_ig_sum is not None and args.edge_saliency_mode in (
                        "edge_attr_ig",
                        "both",
                    ):
                        eig = integrated_gradients_edge_attr(
                            model,
                            data_a,
                            data_b,
                            label,
                            device,
                            n_steps=args.ig_steps,
                        )
                        eig_s = _structural_edge_values(
                            eig, data_a, n_struct=N_REGIONS
                        )
                        if eig_s is not None and eig_s.shape[0] == e_ig_sum.shape[0]:
                            e_ig_sum += np.abs(eig_s)
                            if args.edge_saliency_mode == "edge_attr_ig":
                                n_edge_obs += 1

            if (pair_i + 1) % 50 == 0 or pair_i + 1 == len(val_indices):
                logger.info(
                    "Fold %d: processed %d/%d pairs (%d twin observations total)",
                    fold,
                    pair_i + 1,
                    len(val_indices),
                    count,
                )

    if count == 0:
        logger.error("No twin observations accumulated — check checkpoints and pairs")
        return 1

    s_bar, g_bar, H, minmax = _fuse_cohort_maps(s_sum, g_sum, count)

    logger.info(
        "Cohort fusion: n_observations=%d folds_used=%d nan_pool=%d nan_ig=%d "
        "H mean=%.4f std=%.4f",
        count,
        folds_used,
        nan_pool_total,
        nan_ig_total,
        float(H.mean()),
        float(H.std()),
    )
    if args.zygosity_split:
        logger.info(
            "Zygosity split: MZ observations=%d | DZ observations=%d",
            count_mz,
            count_dz,
        )

    common_meta: dict[str, Any] = {
        "attribution_scope": "held_out_val_pairs_only",
        "structural_nodes_only": True,
        "n_structural": N_REGIONS,
        "comorb_mode": comorb_mode,
        "checkpoints_dir": str(checkpoints_dir),
        "data_root": str(data_root),
        "pairs_csv": args.pairs_csv,
        "template_atlas": str(template_path),
        "space": "native_subject_aparc+aseg",
        "ig_steps": args.ig_steps,
        "pooling": cfg.pooling,
        "checkpoint_kind": args.checkpoint_kind,
        "nan_sanitized": {"pool_scores": nan_pool_total, "ig_l2": nan_ig_total},
        "zygosity_filter": "all",
    }

    regions = [
        {
            "index": i,
            "name": DK_REGION_NAMES[i],
            "fs_label_id": int(DK_LABEL_IDS[i]),
            "H": float(H[i]),
            "s_bar": float(s_bar[i]),
            "g_bar": float(g_bar[i]),
        }
        for i in range(N_REGIONS)
    ]

    summary: dict[str, Any] = {
        **common_meta,
        "n_observations": count,
        "n_folds": folds_used,
        "regions": regions,
        "H_vector": H.tolist(),
        "s_bar_vector": s_bar.tolist(),
        "g_bar_vector": g_bar.tolist(),
        "minmax": minmax,
        "biological_aging_clock": build_aging_clock_summary(
            H=H,
            pair_discordance_rows=aging_pair_rows,
            n_structural=N_REGIONS,
        ),
    }

    if args.export_edge_saliency and edge_index_ref is not None and n_edge_obs > 0:
        e_attn_bar = (
            (e_attn_sum / n_edge_obs).astype(np.float32)
            if e_attn_sum is not None
            else None
        )
        e_ig_bar = (
            (e_ig_sum / n_edge_obs).astype(np.float32) if e_ig_sum is not None else None
        )
        edges_out = []
        src, dst = edge_index_ref[0], edge_index_ref[1]
        for e_idx in range(edge_index_ref.shape[1]):
            si, di = int(src[e_idx]), int(dst[e_idx])
            entry: dict[str, Any] = {
                "edge_index": e_idx,
                "src_index": si,
                "dst_index": di,
                "src_region": DK_REGION_NAMES[si] if si < N_REGIONS else f"node_{si}",
                "dst_region": DK_REGION_NAMES[di] if di < N_REGIONS else f"node_{di}",
                "edge_kind": "structural"
                if si < N_REGIONS and di < N_REGIONS
                else "virtual",
            }
            if e_attn_bar is not None:
                entry["e_bar"] = float(e_attn_bar[e_idx])
            if e_ig_bar is not None:
                entry["ig_bar"] = float(e_ig_bar[e_idx])
            edges_out.append(entry)
        summary["edge_export_mode"] = args.edge_saliency_mode
        summary["edges"] = edges_out
        if e_attn_bar is not None:
            summary["e_bar_vector"] = e_attn_bar.tolist()
        if e_ig_bar is not None:
            summary["ig_bar_vector"] = e_ig_bar.tolist()
        summary["n_edge_observations"] = n_edge_obs

    # Keep legacy filenames for the pooled (all-zygosity) atlas.
    json_path = output_dir / "heritability_regions_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))
    logger.info("Wrote %s", json_path)

    nii_path = output_dir / "heritability_atlas_3d.nii.gz"
    paint_dk_regions_to_volume(H, template_path, nii_path, fill_background=0.0)
    logger.info("Wrote %s", nii_path)

    if args.zygosity_split:
        for zyg_label, s_z, g_z, n_z, aging_z in (
            ("MZ", s_sum_mz, g_sum_mz, count_mz, aging_mz_rows),
            ("DZ", s_sum_dz, g_sum_dz, count_dz, aging_dz_rows),
        ):
            if n_z <= 0:
                logger.warning(
                    "Zygosity split: no %s observations — skipping %s atlas",
                    zyg_label,
                    zyg_label,
                )
                continue
            s_bar_z, g_bar_z, H_z, mm_z = _fuse_cohort_maps(s_z, g_z, n_z)
            tag = zyg_label.lower()
            regions_z = [
                {
                    "index": i,
                    "name": DK_REGION_NAMES[i],
                    "fs_label_id": int(DK_LABEL_IDS[i]),
                    "H": float(H_z[i]),
                    "s_bar": float(s_bar_z[i]),
                    "g_bar": float(g_bar_z[i]),
                }
                for i in range(N_REGIONS)
            ]
            summary_z: dict[str, Any] = {
                **common_meta,
                "zygosity_filter": zyg_label,
                "n_observations": n_z,
                "n_folds": folds_used,
                "regions": regions_z,
                "H_vector": H_z.tolist(),
                "s_bar_vector": s_bar_z.tolist(),
                "g_bar_vector": g_bar_z.tolist(),
                "minmax": mm_z,
                "biological_aging_clock": build_aging_clock_summary(
                    H=H_z,
                    pair_discordance_rows=aging_z,
                    n_structural=N_REGIONS,
                ),
            }
            json_z = output_dir / f"heritability_regions_summary_{tag}.json"
            json_z.write_text(json.dumps(summary_z, indent=2))
            nii_z = output_dir / f"heritability_atlas_3d_{tag}.nii.gz"
            paint_dk_regions_to_volume(H_z, template_path, nii_z, fill_background=0.0)
            logger.info(
                "Wrote %s atlas: %s / %s (n=%d, H mean=%.4f)",
                zyg_label,
                json_z,
                nii_z,
                n_z,
                float(H_z.mean()),
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
