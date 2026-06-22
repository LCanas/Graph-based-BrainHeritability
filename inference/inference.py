#!/usr/bin/env python
"""Score a twin pair from saved checkpoints and preprocessed graph ``.pt`` files.

Loads a serialised encoder from ``model_trained/checkpoints/``, embeds two Desikan–Killiany graphs, and returns cosine distance plus a simulated zygosity label (MZ vs DZ) from a configurable similarity threshold.

Usage
-----
    python inference/inference.py \\
        --checkpoint model_trained/checkpoints/best.pt \\
        --graph-a data/brainweb_synthetic/cohort/subjects/sub-B001a.pt \\
        --graph-b data/brainweb_synthetic/cohort/subjects/sub-B001b.pt \\
        --in-channels 6 --modality-parts 2 \\
        --use-image-domain-attention \\
        --gcn-channel-dims 64 32 16 --num-layers 3 \\
        --device mps
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.data import Batch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.gnn_predictor import SiameseConfig, build_siamese_model  
from training_routine.utils import get_device 

logger = logging.getLogger(__name__)


def _split_in_channels(n: int, m: int) -> tuple[int, ...]:
    k = n // m
    return tuple([k] * m)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "model_trained" / "checkpoints" / "best.pt",
        help="Path to ``best.pt`` saved by training_routine/train.py",
    )
    p.add_argument("--graph-a", type=Path, required=True, help="Twin A graph .pt")
    p.add_argument("--graph-b", type=Path, required=True, help="Twin B graph .pt")

    p.add_argument("--in-channels", type=int, default=6)
    p.add_argument("--hidden-channels", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--projection-dim", type=int, default=32)
    p.add_argument("--projection-hidden", type=int, default=64)
    p.add_argument("--pooling", default="mean+add", choices=["mean", "add", "mean+add"])
    p.add_argument("--no-edge-weight", action="store_true")
    p.add_argument("--no-normalize", action="store_true")
    p.add_argument("--modality-parts", type=int, default=2)
    p.add_argument("--modality-feature-dims", type=int, nargs="+", default=None)
    p.add_argument("--use-image-domain-attention", action="store_true")
    p.add_argument("--use-cross-modal-attention", action="store_true")
    p.add_argument("--skip-graph-conv", action="store_true")
    p.add_argument("--cross-modal-d-model", type=int, default=64)
    p.add_argument("--cross-modal-num-heads", type=int, default=4)
    p.add_argument("--gcn-channel-dims", type=int, nargs="+", default=None)
    p.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.5,
        help="Cosine similarity above this value → predicted MZ (more alike).",
    )
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "mps", "cuda", "cpu"],
    )
    p.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    return p.parse_args()


def _build_config(args: argparse.Namespace) -> SiameseConfig:
    if args.modality_feature_dims:
        modality_dims = tuple(args.modality_feature_dims)
    elif args.modality_parts:
        modality_dims = _split_in_channels(args.in_channels, args.modality_parts)
    else:
        modality_dims = None

    gcn_dims = tuple(args.gcn_channel_dims) if args.gcn_channel_dims else None

    return SiameseConfig(
        in_channels=args.in_channels,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        gcn_channel_dims=gcn_dims,
        dropout=args.dropout,
        projection_dim=args.projection_dim,
        projection_hidden=args.projection_hidden,
        use_edge_weight=not args.no_edge_weight,
        pooling=args.pooling,
        normalize_embeddings=not args.no_normalize,
        modality_feature_dims=modality_dims,
        use_cross_modal_attention=args.use_cross_modal_attention,
        use_image_domain_attention=args.use_image_domain_attention or args.use_cross_modal_attention,
        skip_graph_conv=args.skip_graph_conv,
        cross_modal_d_model=args.cross_modal_d_model,
        cross_modal_num_heads=args.cross_modal_num_heads,
    )


@torch.no_grad()
def embed_pair(
    model: torch.nn.Module,
    graph_a_path: Path,
    graph_b_path: Path,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Return embeddings, cosine similarity, and cosine distance."""
    data_a = torch.load(graph_a_path, weights_only=False, map_location="cpu")
    data_b = torch.load(graph_b_path, weights_only=False, map_location="cpu")
    batch_a = Batch.from_data_list([data_a]).to(device)
    batch_b = Batch.from_data_list([data_b]).to(device)

    z_a, z_b = model(batch_a, batch_b)
    sim = F.cosine_similarity(z_a, z_b, dim=-1).item()
    dist = 1.0 - sim
    return z_a, z_b, sim, dist


def predict_zygosity(cosine_similarity: float, threshold: float) -> str:
    """Simulated zygosity from embedding cosine similarity."""
    return "MZ" if cosine_similarity >= threshold else "DZ"


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not args.checkpoint.exists():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
    for path in (args.graph_a, args.graph_b):
        if not path.exists():
            raise SystemExit(f"Graph file not found: {path}")

    device = get_device(args.device)
    cfg = _build_config(args)
    model = build_siamese_model(cfg).to(device)

    ckpt = torch.load(args.checkpoint, weights_only=False, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    try:
        model.load_state_dict(state)
    except RuntimeError as exc:
        logger.warning(
            "Strict load failed (%s); retrying with strict=False "
            "(MONAI vs Conv3d fallback key mismatch).",
            exc,
        )
        model.load_state_dict(state, strict=False)
    model.eval()

    z_a, z_b, sim, dist = embed_pair(model, args.graph_a, args.graph_b, device)
    pred = predict_zygosity(sim, args.similarity_threshold)

    result = {
        "graph_a": str(args.graph_a),
        "graph_b": str(args.graph_b),
        "checkpoint": str(args.checkpoint),
        "cosine_similarity": sim,
        "cosine_distance": dist,
        "predicted_zygosity": pred,
        "similarity_threshold": args.similarity_threshold,
        "embedding_dim": int(z_a.shape[-1]),
    }

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        logger.info("Cosine similarity: %.4f  |  distance: %.4f", sim, dist)
        logger.info("Predicted zygosity: %s (threshold=%.2f)", pred, args.similarity_threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
