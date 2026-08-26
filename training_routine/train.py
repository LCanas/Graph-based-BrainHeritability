#!/usr/bin/env python
"""Train the Siamese BrainGNN with family-stratified K-fold cross-validation.

Example (BrainWeb structural test bench)
----------------------------------------
    python training_routine/train.py \\
        --data-root data/brainweb_synthetic/cohort \\
        --output-dir runs/brainweb_synthetic \\
        --in-channels 6 --modality-parts 2 \\
        --use-image-domain-attention --use-triplet-loss \\
        --include-zygosities MZ DZ UNREL \\
        --gcn-channel-dims 64 32 16 --num-layers 3 \\
        --max-epochs 10 --batch-size 2 --n-splits 3 \\
        --device mps
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.covariates import covariate_dim
from src.training import TrainConfig, run_cross_validation  

_MODEL_VARIANTS: dict[str, tuple[bool, bool]] = {
    "graph_only_concat": (False, False),
    "attention_node_mlp_no_gcn": (True, True),
    "full_mha_gcn": (True, False),
    "graph_comorbidities_nodes": (False, False),
}


def _split_in_channels(n: int, m: int) -> tuple[int, ...]:
    if n % m != 0:
        raise SystemExit(
            f"--in-channels {n} must be divisible by --modality-parts {m}"
        )
    k = n // m
    return tuple([k] * m)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument(
        "--pairs-csv",
        type=str,
        default=None,
        help="Pairs file under --data-root (default: pairs_valid.csv if present, else pairs.csv).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Run directory (default: runs/twinsuk_multimodal_complete when "
             "--complete-cases-only, else required).",
    )
    p.add_argument(
        "--complete-cases-only",
        action="store_true",
        default=False,
        help="Drop twin pairs where either subject has zero-padded diffusion (cols 2–5).",
    )
    p.add_argument("--include-zygosities", nargs="+", default=["MZ", "DZ"])
    p.add_argument(
        "--no-preload",
        action="store_true",
        help="Load subject graphs from disk per batch instead of preloading all into RAM.",
    )

    p.add_argument("--in-channels", type=int, default=100)
    p.add_argument(
        "--num-structural",
        type=int,
        default=68,
        help="Number of structural nodes before any clinical descriptor nodes.",
    )
    p.add_argument("--hidden-channels", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--projection-dim", type=int, default=32)
    p.add_argument("--projection-hidden", type=int, default=64)
    p.add_argument("--pooling", default="topk",
                   choices=["mean", "add", "mean+add", "topk"])
    p.add_argument("--topk-ratio", type=float, default=0.5,
                   help="TopKPooling ratio when --pooling topk.")
    p.add_argument("--num-communities", type=int, default=4,
                   help="Soft community bases for RegionAwareConv.")
    p.add_argument("--no-region-aware-conv", action="store_true",
                   help="Use legacy GCNConv instead of RegionAwareConv.")
    p.add_argument("--no-edge-weight", action="store_true")
    p.add_argument("--no-normalize", action="store_true")

    p.add_argument("--contrastive-margin", type=float, default=1.0)
    p.add_argument("--contrastive-metric", default="cosine",
                   choices=["cosine", "euclidean"])
    p.add_argument("--use-triplet-loss", action="store_true")
    p.add_argument("--triplet-margin", type=float, default=0.5)
    p.add_argument(
        "--triplet-margin-dz",
        type=float,
        default=0.3,
        help="Triplet margin for DZ positive pairs (default 0.3).",
    )
    p.add_argument(
        "--triplet-margin-unrel",
        type=float,
        default=0.7,
        help="Triplet margin for MZ positive pairs vs UNREL negatives (default 0.7).",
    )
    p.add_argument("--falconer-loss-weight", type=float, default=0.1)
    p.add_argument("--h2-prior-weight", type=float, default=0.0)
    p.add_argument("--h2-prior-mask", type=Path, default=None)
    p.add_argument(
        "--weight-herit-reg",
        type=float,
        default=0.5,
        help=(
            "Weight for latent cosine-sim heritability regularizer "
            "(MZ→1, DZ→0.5, UNREL→0); set 0 to disable (default 0.5)."
        ),
    )

    p.add_argument("--heritability-aux-weight", type=float, default=0.0)
    p.add_argument("--heritability-aux-target", type=float, default=None)

    p.add_argument("--prs-dim", type=int, default=0)
    p.add_argument("--prs-hidden", type=int, default=64)
    p.add_argument("--prs-embed-dim", type=int, default=64)
    p.add_argument("--prs-dropout", type=float, default=0.1)
    p.add_argument("--prs-fusion", default="concat", choices=["concat", "gated"])
    p.add_argument("--genetics-mlp-num-hidden-blocks", type=int, default=2)
    p.add_argument(
        "--model-type",
        default="auto",
        choices=["auto", "graph", "multimodal", "fused", "genetics_only", "mlp"],
    )
    p.add_argument("--model-variant", choices=sorted(_MODEL_VARIANTS), default=None)
    p.add_argument("--modality-parts", type=int, default=None)
    p.add_argument("--modality-feature-dims", type=int, nargs="+", default=None)
    p.add_argument("--modality-names", nargs="*", default=[])
    p.add_argument("--use-cross-modal-attention", action="store_true")
    p.add_argument("--use-image-domain-attention", action="store_true")
    p.add_argument("--skip-graph-conv", action="store_true")
    p.add_argument("--cross-modal-d-model", type=int, default=64)
    p.add_argument("--cross-modal-num-heads", type=int, default=4)
    p.add_argument("--gcn-channel-dims", type=int, nargs="+", default=None)

    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-epochs", type=int, default=50)
    p.add_argument("--lr-min-ratio", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Deprecated/ignored: early stopping is disabled; training always runs --max-epochs.",
    )
    p.add_argument("--min-delta", type=float, default=1e-4)
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--no-tensorboard", action="store_true")
    p.add_argument("--no-checkpoints", action="store_true")
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "mps", "cuda", "cpu"],
        help="Torch device preference (see training_routine.utils.get_device).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    p.add_argument(
        "--modality",
        default="structural",
        choices=["structural", "diffusion", "tract_diffusion"],
        help=(
            "structural (CT+SA), cortical diffusion (FA/MD/AD/RD), or "
            "prebuilt 48-tract diffusion (FA/MD)."
        ),
    )
    p.add_argument(
        "--age-matched-triplets",
        action="store_true",
        help="Match triplet negatives by registry age (±2 years).",
    )
    p.add_argument(
        "--registry-path",
        type=Path,
        default=REPO_ROOT / "data" / "twinsuk_registry.csv",
        help="Per-subject phenotypes CSV (age, sex, education, …).",
    )
    p.add_argument(
        "--clinical-codebook",
        type=Path,
        default=REPO_ROOT / "data" / "clinical_data_20260513.json",
        help="Categorical decode schema for registry columns.",
    )
    p.add_argument(
        "--age-conditional",
        action="store_true",
        help="Enable covariate conditioning with Age only (from registry).",
    )
    p.add_argument(
        "--covariate-conditioning",
        action="store_true",
        help="Enable demographic conditioning (Age, Sex, Education by default).",
    )
    p.add_argument(
        "--covariate-fields",
        nargs="+",
        default=["Age", "Sex", "Education"],
        help="Codebook field names for demographic conditioning.",
    )
    p.add_argument(
        "--conditioning-mode",
        default="concat",
        choices=["concat", "ragconv_alpha"],
    )
    p.add_argument("--line-graph-mode", action="store_true")
    p.add_argument("--learnable-edges", action="store_true")
    p.add_argument("--line-graph-hidden", type=int, default=32)
    p.add_argument(
        "--comorb-mode",
        default="off",
        choices=["off", "late_fusion", "graph_integrated"],
        help="Clinical comorbidity ingestion: off (default 68-node), "
             "late_fusion (64+10 concat), or graph_integrated (78-node).",
    )
    p.add_argument(
        "--preintegrated-clinical-nodes",
        action="store_true",
        help=(
            "Graph files already contain clinical nodes; enable heterogeneous "
            "node projection without appending registry nodes again."
        ),
    )
    p.add_argument(
        "--use-multitask-heads",
        action="store_true",
        help="Enable dual zygosity + kinship classification heads.",
    )
    p.add_argument(
        "--weight-zygosity",
        type=float,
        default=1.0,
        help="γ₁ scale for zygosity CE loss (requires --use-multitask-heads).",
    )
    p.add_argument(
        "--weight-kinship",
        type=float,
        default=1.0,
        help="γ₂ scale for kinship CE loss (requires --use-multitask-heads).",
    )
    p.add_argument(
        "--weight-graph-reg",
        type=float,
        default=1.0,
        help="λ scale for contrastive/triplet graph regularisation in multitask loss.",
    )
    p.add_argument(
        "--use-pareto-selection",
        action="store_true",
        help=(
            "Checkpoint joint backup on max Pareto score instead of min val loss "
            "(see --pareto-mode)."
        ),
    )
    p.add_argument(
        "--pareto-mode",
        default="zyg_h2",
        choices=["zyg_h2", "zyg_emb"],
        help=(
            "Pareto joint score composition when --use-pareto-selection is set: "
            "zyg_h2 = zygAUC+h² (default); zyg_emb = zygAUC+embAUC."
        ),
    )
    p.add_argument(
        "--use-focal-loss",
        action="store_true",
        help="Use Focal Loss for zygosity/kinship heads (requires --use-multitask-heads).",
    )
    p.add_argument(
        "--focal-gamma",
        type=float,
        default=2.0,
        help="Focal Loss focusing parameter γ (default 2.0).",
    )
    p.add_argument(
        "--focal-alpha",
        type=float,
        default=1.0,
        help="Focal Loss global α multiplier (default 1.0).",
    )
    p.add_argument(
        "--focal-alpha-dz",
        type=float,
        default=1.0,
        help="Zygosity Focal/CE class weight for DZ (label 0); e.g. 2.0 upweights DZ.",
    )
    p.add_argument(
        "--focal-alpha-mz",
        type=float,
        default=1.0,
        help="Zygosity Focal/CE class weight for MZ (label 1); default 1.0.",
    )
    p.add_argument(
        "--weight-sparsity",
        type=float,
        default=1e-4,
        help=(
            "L1 penalty weight on MLP first-layer weights "
            "(--model-type mlp only; default 1e-4)."
        ),
    )
    p.add_argument(
        "--dropedge-prob",
        type=float,
        default=0.0,
        help="DropEdge probability during training (0.0=off; recommended 0.15).",
    )

    # Experimental extensions (default off — baseline path unchanged)
    p.add_argument(
        "--enable-gmae",
        action="store_true",
        help="Enable SiblingGMAE auxiliary MZ reconstruction loss.",
    )
    p.add_argument(
        "--gmae-loss-weight",
        type=float,
        default=0.1,
        help="λ weight for GMAE reconstruction loss (default 0.1).",
    )
    p.add_argument(
        "--gmae-mask-ratio",
        type=float,
        default=0.3,
        help="Fraction of MZ sibling node features masked for GMAE (default 0.3).",
    )
    p.add_argument(
        "--enable-cross-attention",
        action="store_true",
        help=(
            "Enable CrossModalAttentionBridge with dual-modality struct/tract "
            "tokens (requires --tract-data-root)."
        ),
    )
    p.add_argument(
        "--tract-data-root",
        type=Path,
        default=None,
        help=(
            "Root of diffusion pipeline graphs (subjects/). Required when "
            "--enable-cross-attention is set. Defaults to "
            "data/processed/diffusion_pipeline when the flag is enabled."
        ),
    )
    p.add_argument(
        "--structural-data-root",
        type=Path,
        default=None,
        help=(
            "Root of structural CT/SA graphs for cross-attention tokens. "
            "Defaults to --data-root when unset."
        ),
    )
    p.add_argument(
        "--enable-line-graph",
        action="store_true",
        help=(
            "Enable higher-order line-graph residual with covariance node "
            "features (separate from --line-graph-mode)."
        ),
    )
    p.add_argument(
        "--enable-ace-loss",
        action="store_true",
        help="Enable differentiable A/C/E variance regulariser on MZ/DZ distances.",
    )
    p.add_argument(
        "--ace-loss-weight",
        type=float,
        default=0.1,
        help="λ weight for ACE regularisation loss (default 0.1).",
    )

    return p.parse_args()


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.complete_cases_only:
        if args.in_channels == 100:
            args.in_channels = 6
        if args.modality_parts is None:
            args.modality_parts = 2
        if not args.modality_names:
            args.modality_names = ["morphology", "diffusion"]
        if args.output_dir is None:
            args.output_dir = REPO_ROOT / "runs" / "twinsuk_multimodal_complete"
    elif args.modality == "diffusion":
        args.complete_cases_only = True
        args.in_channels = 4
        args.modality_parts = None
        args.modality_feature_dims = [4]
        args.modality_names = ["FA", "MD", "AD", "RD"]
        if args.output_dir is None:
            args.output_dir = REPO_ROOT / "runs" / "twinsuk_diffusion_ragconv"
    elif args.modality == "tract_diffusion":
        args.in_channels = 2
        args.num_structural = 48
        args.complete_cases_only = False
        args.modality_parts = None
        args.modality_feature_dims = [2]
        args.modality_names = ["FA", "MD"]
        if args.output_dir is None:
            args.output_dir = REPO_ROOT / "runs" / "twinsuk_tract_diffusion"
    elif args.modality == "structural" and args.in_channels == 100:
        args.in_channels = 2
        if args.output_dir is None:
            args.output_dir = REPO_ROOT / "runs" / "twinsuk_ct_sa_ragconv"
    elif args.output_dir is None:
        raise SystemExit("--output-dir is required unless --complete-cases-only or --modality is set")

    if args.pairs_csv is not None:
        pairs_csv = args.pairs_csv
    else:
        valid_path = args.data_root / "pairs_valid.csv"
        pairs_csv = "pairs_valid.csv" if valid_path.is_file() else "pairs.csv"

    use_mha = args.use_cross_modal_attention
    skip_gcn = args.skip_graph_conv
    comorb_mode = args.comorb_mode
    use_comorbidity_nodes = comorb_mode == "graph_integrated"
    if args.model_variant is not None:
        use_mha, skip_gcn = _MODEL_VARIANTS[args.model_variant]
        if args.model_variant == "graph_comorbidities_nodes":
            use_comorbidity_nodes = True
            if comorb_mode == "off":
                comorb_mode = "graph_integrated"

    modality_dims: tuple[int, ...] | None
    if args.modality_feature_dims:
        modality_dims = tuple(args.modality_feature_dims)
        if sum(modality_dims) != args.in_channels:
            raise SystemExit(
                "--modality-feature-dims must sum to --in-channels "
                f"({sum(modality_dims)} != {args.in_channels})"
            )
    elif args.modality_parts is not None:
        modality_dims = _split_in_channels(args.in_channels, args.modality_parts)
    else:
        modality_dims = None

    if args.model_variant is not None and modality_dims is None:
        raise SystemExit(
            f"--model-variant {args.model_variant!r} requires "
            "--modality-parts or --modality-feature-dims"
        )

    m = len(modality_dims) if modality_dims else 0
    if len(args.modality_names) >= m and m > 0:
        modality_names: tuple[str, ...] = tuple(
            args.modality_names[i] for i in range(m)
        )
    elif m > 0:
        modality_names = tuple(f"M{i + 1}" for i in range(m))
    else:
        modality_names = ()

    model_type = args.model_type
    if args.model_variant is not None and model_type == "auto":
        model_type = "graph"

    gcn_dims: tuple[int, ...] | None
    if args.gcn_channel_dims:
        gcn_dims = tuple(args.gcn_channel_dims)
        if len(gcn_dims) != args.num_layers:
            raise SystemExit(
                f"--gcn-channel-dims length {len(gcn_dims)} must match "
                f"--num-layers {args.num_layers}"
            )
    else:
        gcn_dims = None

    if args.age_conditional and args.covariate_conditioning:
        raise SystemExit("Use only one of --age-conditional or --covariate-conditioning")
    if args.age_conditional:
        covariate_fields = ("Age",)
        use_covariate_conditioning = True
    elif args.covariate_conditioning:
        covariate_fields = tuple(args.covariate_fields)
        use_covariate_conditioning = True
    else:
        covariate_fields = tuple(args.covariate_fields)
        use_covariate_conditioning = False
    conditioning_dim = covariate_dim(covariate_fields) if use_covariate_conditioning else 0

    if (use_comorbidity_nodes or comorb_mode != "off") and args.registry_path is None:
        raise SystemExit("--comorb-mode / graph_comorbidities_nodes requires --registry-path")

    if args.line_graph_mode and args.learnable_edges:
        raise SystemExit("--line-graph-mode and --learnable-edges are mutually exclusive")

    cfg = TrainConfig(
        data_root=args.data_root,
        pairs_csv=pairs_csv,
        output_dir=args.output_dir,
        include_zygosities=tuple(args.include_zygosities),
        preload=not args.no_preload,
        in_channels=args.in_channels,
        num_structural=args.num_structural,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        dropout=args.dropout,
        projection_dim=args.projection_dim,
        projection_hidden=args.projection_hidden,
        use_edge_weight=not args.no_edge_weight,
        pooling=args.pooling,
        topk_ratio=args.topk_ratio,
        num_communities=args.num_communities,
        use_region_aware_conv=not args.no_region_aware_conv,
        normalize_embeddings=not args.no_normalize,
        contrastive_margin=args.contrastive_margin,
        contrastive_metric=args.contrastive_metric,
        use_triplet_loss=args.use_triplet_loss,
        triplet_margin=args.triplet_margin,
        triplet_margin_dz=args.triplet_margin_dz,
        triplet_margin_unrel=args.triplet_margin_unrel,
        falconer_loss_weight=args.falconer_loss_weight,
        h2_prior_weight=args.h2_prior_weight,
        h2_prior_mask_path=args.h2_prior_mask,
        weight_herit_reg=args.weight_herit_reg,
        gcn_channel_dims=gcn_dims,
        heritability_aux_weight=args.heritability_aux_weight,
        heritability_aux_target=args.heritability_aux_target,
        prs_dim=args.prs_dim,
        prs_hidden=args.prs_hidden,
        prs_embed_dim=args.prs_embed_dim,
        prs_dropout=args.prs_dropout,
        prs_fusion=args.prs_fusion,
        genetics_mlp_num_hidden_blocks=args.genetics_mlp_num_hidden_blocks,
        model_type=model_type,
        modality_feature_dims=modality_dims,
        modality_names=modality_names,
        use_cross_modal_attention=use_mha,
        use_image_domain_attention=args.use_image_domain_attention or use_mha,
        skip_graph_conv=skip_gcn,
        cross_modal_d_model=args.cross_modal_d_model,
        cross_modal_num_heads=args.cross_modal_num_heads,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        lr_min_ratio=args.lr_min_ratio,
        grad_clip=args.grad_clip,
        patience=args.patience,
        min_delta=args.min_delta,
        n_splits=args.n_splits,
        complete_cases_only=args.complete_cases_only,
        modality=args.modality,
        registry_path=args.registry_path
        if (use_covariate_conditioning or comorb_mode != "off")
        else None,
        clinical_codebook_path=args.clinical_codebook if use_covariate_conditioning else None,
        age_matched_triplets=args.age_matched_triplets,
        use_covariate_conditioning=use_covariate_conditioning,
        conditioning_mode=args.conditioning_mode,
        covariate_fields=covariate_fields,
        conditioning_dim=conditioning_dim,
        use_line_graph=args.line_graph_mode,
        learnable_edges=args.learnable_edges,
        line_graph_hidden=args.line_graph_hidden,
        enable_line_graph=args.enable_line_graph,
        comorb_mode=comorb_mode,
        use_comorbidity_nodes=use_comorbidity_nodes,
        preintegrated_clinical_nodes=args.preintegrated_clinical_nodes,
        use_multitask_heads=args.use_multitask_heads,
        weight_zygosity=args.weight_zygosity,
        weight_kinship=args.weight_kinship,
        weight_graph_reg=args.weight_graph_reg,
        use_pareto_selection=args.use_pareto_selection,
        pareto_mode=args.pareto_mode,
        use_focal_loss=args.use_focal_loss,
        focal_gamma=args.focal_gamma,
        focal_alpha=args.focal_alpha,
        focal_alpha_mz=args.focal_alpha_mz,
        focal_alpha_dz=args.focal_alpha_dz,
        weight_sparsity=args.weight_sparsity,
        dropedge_prob=args.dropedge_prob,
        enable_gmae=args.enable_gmae,
        gmae_loss_weight=args.gmae_loss_weight,
        gmae_mask_ratio=args.gmae_mask_ratio,
        enable_cross_attention=args.enable_cross_attention,
        tract_data_root=(
            args.tract_data_root
            if args.tract_data_root is not None
            else (
                REPO_ROOT / "data" / "processed" / "diffusion_pipeline"
                if args.enable_cross_attention
                else None
            )
        ),
        structural_data_root=args.structural_data_root,
        enable_ace_loss=args.enable_ace_loss,
        ace_loss_weight=args.ace_loss_weight,
        tensorboard=not args.no_tensorboard,
        save_checkpoints=not args.no_checkpoints,
        seed=args.seed,
        device_preference=args.device,
    )
    summary = run_cross_validation(cfg)
    log = logging.getLogger("train")
    log.info(
        "Final h^2 = %.3f +/- %.3f  |  AUC = %.3f",
        summary["mean_h2"],
        summary["std_h2"],
        summary["mean_auc"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
