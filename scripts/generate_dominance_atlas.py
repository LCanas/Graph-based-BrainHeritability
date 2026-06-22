#!/usr/bin/env python
"""Desikan–Killiany heritability dominance atlas via IG on structural volumes (P65).

Runs integrated gradients through the MONAI image-domain cross-modal attention
path from the Falconer heritability / triplet embedding objective back onto raw
multi-sequence structural MRI volumes, then projects voxel saliency into the
**68 gyral/sulcal** Desikan–Killiany regions.

Example::

    python scripts/generate_dominance_atlas.py \\
        --run-dir runs/p65_structural \\
        --subject-id sub-01234 \\
        --data-root /path/to/cohort \\
        --dk-labels derivatives/freesurfer/sub-01234/aparc+aseg.nii.gz \\
        --output-dir runs/p65_structural/heritability_atlas \\
        --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis.splits import family_stratified_kfold
from src.models.siamese_gnn import build_siamese_model
from src.preprocessing.desikan_atlas import DK_REGION_NAMES, load_desikan_label_volume
from src.training import TrainConfig
from src.utils import TwinBrainDataset, get_device, set_seed
from src.utils.structural_saliency import (
    integrated_gradients_image_volumes,
    project_image_gradients_to_dk_regions,
)
from src.utils.visualization import (
    map_nodes_to_volume,
    plot_dominance_atlas_orthogonal,
)


def _load_train_config(path: Path) -> TrainConfig:
    raw: dict[str, Any] = json.loads(path.read_text())
    if raw.get("modality_feature_dims") is not None:
        raw["modality_feature_dims"] = tuple(raw["modality_feature_dims"])
    if raw.get("gcn_channel_dims") is not None:
        raw["gcn_channel_dims"] = tuple(raw["gcn_channel_dims"])
    if isinstance(raw.get("include_zygosities"), list):
        raw["include_zygosities"] = tuple(raw["include_zygosities"])
    if isinstance(raw.get("modality_names"), list):
        raw["modality_names"] = tuple(raw["modality_names"])
    for key in ("data_root", "output_dir", "h2_prior_mask_path"):
        if isinstance(raw.get(key), str):
            raw[key] = Path(raw[key])
    kwargs: dict[str, Any] = {}
    for f in TrainConfig.__dataclass_fields__:
        if f in raw:
            kwargs[f] = raw[f]
    return TrainConfig(**kwargs)


def _subject_id_variants(s: str) -> set[str]:
    x = str(s).strip()
    o: set[str] = {x}
    if x.lower().startswith("sub-"):
        o.add(x[4:])
    else:
        o.add("sub-" + x)
    return o


def _ids_match(s_id: str, target: str) -> bool:
    return not _subject_id_variants(s_id).isdisjoint(_subject_id_variants(target))


def _find_any_pair_for_subject(ds: TwinBrainDataset, target: str) -> tuple[int, str]:
    for j in range(len(ds)):
        rec = ds.pairs[j]
        a_id, b_id = str(rec["subject_a"]), str(rec["subject_b"])
        if _ids_match(a_id, target):
            return j, "a"
        if _ids_match(b_id, target):
            return j, "b"
    raise KeyError(target)


def _resolve_dk_label_nifti(
    data_root: Path,
    subject_id: str,
    explicit: Optional[Path],
    deriv_subdir: str = "derivatives/freesurfer",
) -> Path:
    if explicit is not None and str(explicit).strip():
        p = Path(explicit).expanduser()
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"DK label file not found: {p}")

    subdir = (data_root / deriv_subdir).resolve()
    s = str(subject_id).strip()
    short = s[4:] if s.lower().startswith("sub-") else s
    for stem in (s, f"sub-{short}", short):
        for suffix in (".nii.gz", ".nii"):
            for name in (f"{stem}/mri/aparc+aseg{suffix}", f"{stem}_aparc+aseg{suffix}"):
                cand = subdir / name
                if cand.is_file():
                    return cand.resolve()
    raise FileNotFoundError(
        f"Could not find DK label NIfTI for {subject_id!r} under {subdir}. "
        "Pass --dk-labels explicitly."
    )


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--subject-id", type=str, required=True)
    p.add_argument(
        "--dk-labels",
        type=Path,
        default=None,
        help="Desikan–Killiany label NIfTI (aparc+aseg or cortical mask).",
    )
    p.add_argument(
        "--deriv-dk-subdir",
        type=str,
        default="derivatives/freesurfer",
    )
    p.add_argument("--twin", choices=["a", "b", "auto"], default="auto")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p.add_argument("--ig-steps", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    out = args.output_dir or (args.run_dir / "heritability_dominance_atlas")
    out.mkdir(parents=True, exist_ok=True)

    cfg = _load_train_config(args.run_dir / "config.json")
    data_root = args.data_root or cfg.data_root
    s_cfg = cfg.to_siamese()

    model = build_siamese_model(s_cfg).to(device)
    ckpt = args.run_dir / f"fold_{args.fold:02d}" / "best.pt"
    if not ckpt.is_file():
        print(f"Missing checkpoint: {ckpt}", file=sys.stderr)
        return 1
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    ds = TwinBrainDataset(
        data_root,
        include_zygosities=set(cfg.include_zygosities),
        preload=True,
    )
    try:
        pi, side = _find_any_pair_for_subject(ds, args.subject_id)
    except KeyError:
        print(f"Subject {args.subject_id!r} not found in cohort.", file=sys.stderr)
        return 3

    data_a, data_b, meta = ds[pi]
    if args.twin == "auto":
        data = data_a if side == "a" else data_b
        other = data_b if side == "a" else data_a
    else:
        data = data_a if args.twin == "a" else data_b
        other = data_b if args.twin == "a" else data_a

    subj = str(getattr(data, "subject_id", args.subject_id))
    dk_path = _resolve_dk_label_nifti(
        Path(data_root), subj, args.dk_labels, args.deriv_dk_subdir
    )
    dk_vol = load_desikan_label_volume(dk_path)

    if not hasattr(data, "image_volumes"):
        print(
            "Graph has no image_volumes; rebuild cohort with store_image_volumes=True.",
            file=sys.stderr,
        )
        return 4

    label = torch.tensor([meta["label"]], dtype=torch.float32)
    twin_side = "a" if data is data_a else "b"
    ig = integrated_gradients_image_volumes(
        model,
        data_a,
        data_b,
        label,
        device,
        twin=twin_side,
        n_steps=args.ig_steps,
    )
    region_scores = project_image_gradients_to_dk_regions(ig, dk_vol)

    np.save(out / "dk_region_saliency.npy", region_scores)
    pd.DataFrame({
        "region": list(DK_REGION_NAMES),
        "saliency": region_scores,
    }).to_csv(out / "dk_region_saliency.csv", index=False)

    # Paint 68-region scores onto the DK label volume for 3D visualisation.
    nii_out = out / "heritability_dominance_atlas.nii.gz"
    map_nodes_to_volume(region_scores, dk_path, nii_out, fill_background=0.0)

    names = list(s_cfg.modality_names) if s_cfg.modality_names else ["morphology", "diffusion"]
    png = out / "heritability_dominance_preview.png"
    plot_dominance_atlas_orthogonal(nii_out, png, modality_names=names)

    print("Wrote", nii_out)
    print("Wrote", out / "dk_region_saliency.csv")
    print("Wrote", png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
