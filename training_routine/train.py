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

from src.training import TrainConfig, run_cross_validation  

_MODEL_VARIANTS: dict[str, tuple[bool, bool]] = {
    "graph_only_concat": (False, False),
    "attention_node_mlp_no_gcn": (True, True),
    "full_mha_gcn": (True, False),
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
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--include-zygosities", nargs="+", default=["MZ", "DZ"])

    p.add_argument("--in-channels", type=int, default=100)
    p.add_argument("--hidden-channels", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--projection-dim", type=int, default=32)
    p.add_argument("--projection-hidden", type=int, default=64)
    p.add_argument("--pooling", default="mean+add",
                   choices=["mean", "add", "mean+add"])
    p.add_argument("--no-edge-weight", action="store_true")
    p.add_argument("--no-normalize", action="store_true")

    p.add_argument("--contrastive-margin", type=float, default=1.0)
    p.add_argument("--contrastive-metric", default="cosine",
                   choices=["cosine", "euclidean"])
    p.add_argument("--use-triplet-loss", action="store_true")
    p.add_argument("--triplet-margin", type=float, default=0.5)
    p.add_argument("--falconer-loss-weight", type=float, default=0.1)
    p.add_argument("--h2-prior-weight", type=float, default=0.0)
    p.add_argument("--h2-prior-mask", type=Path, default=None)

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
        choices=["auto", "graph", "multimodal", "fused", "genetics_only"],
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
    p.add_argument("--max-epochs", type=int, default=60)
    p.add_argument("--lr-min-ratio", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=15)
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

    return p.parse_args()


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    use_mha = args.use_cross_modal_attention
    skip_gcn = args.skip_graph_conv
    if args.model_variant is not None:
        use_mha, skip_gcn = _MODEL_VARIANTS[args.model_variant]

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

    cfg = TrainConfig(
        data_root=args.data_root,
        output_dir=args.output_dir,
        include_zygosities=tuple(args.include_zygosities),
        in_channels=args.in_channels,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        dropout=args.dropout,
        projection_dim=args.projection_dim,
        projection_hidden=args.projection_hidden,
        use_edge_weight=not args.no_edge_weight,
        pooling=args.pooling,
        normalize_embeddings=not args.no_normalize,
        contrastive_margin=args.contrastive_margin,
        contrastive_metric=args.contrastive_metric,
        use_triplet_loss=args.use_triplet_loss,
        triplet_margin=args.triplet_margin,
        falconer_loss_weight=args.falconer_loss_weight,
        h2_prior_weight=args.h2_prior_weight,
        h2_prior_mask_path=args.h2_prior_mask,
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
