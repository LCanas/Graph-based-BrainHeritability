#!/usr/bin/env python
"""Batch-preprocess twin structural MRI into Desikan–Killiany PyG graphs.

Builds the on-disk layout expected by ``scripts/train.py`` and
``TwinBrainDataset``:

    {output_dir}/subjects/{subject_id}.pt
    {output_dir}/pairs.csv
    {output_dir}/preprocess_report.csv
    {output_dir}/config.json

Each ``.pt`` file contains a ``torch_geometric.data.Data`` with:
    x                 [68, 6]  CT, SA, FA, MD, AD, RD per DK region
    edge_index        anatomical adjacency
    image_volumes     [2, D, H, W] morphology + diffusion composite (optional)
    dk_label_volume   3D DK label map for image MHA / saliency
    prs               [1, P] optional polygenic risk scores

Usage — explicit manifest CSV
-----------------------------
    python scripts/preprocess_structural_twins.py \\
        --manifest data/structural_manifest.csv \\
        --output-dir data/p65_structural/cohort \\
        --n-jobs 4

Manifest columns (header row required)
--------------------------------------
Required:
    subject_id, family_id, twin_id, zygosity, dk_labels

Morphology (one of):
    lh_aparc_stats + rh_aparc_stats   FreeSurfer ``stats/?h.aparc.stats``
    ct + sa                           cortical thickness / surface-area maps

Diffusion (required):
    fa, md

Optional:
    t1, t2_flair, ad, rd

Usage — BIDS auto-discovery
---------------------------
    python scripts/preprocess_structural_twins.py \\
        --bids-root /path/to/bids \\
        --twin-manifest data/twin_metadata.csv \\
        --output-dir data/p65_structural/cohort \\
        --freesurfer-subdir derivatives/freesurfer

``twin_metadata.csv`` columns: subject_id, family_id, twin_id, zygosity

Optional PRS attachment
-----------------------
    --prs-csv data/prs_scores.csv --prs-id-col IID --prs-cols SCZ PRS_BMI ...
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from joblib import Parallel, delayed  # noqa: E402

from src.preprocessing.graph import GraphBuildConfig, StructuralFeatureConfig  # noqa: E402
from src.preprocessing.structural_manifest import (  # noqa: E402
    build_structural_manifest_from_bids,
    build_structural_twin_pairs,
    load_structural_manifest,
    pairs_to_dataframe,
)
from src.preprocessing.structural_pipeline import (  # noqa: E402
    StructuralPreprocessConfig,
    load_prs_table,
    preprocess_structural_subject,
)
from src.utils.seeds import set_seed  # noqa: E402


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--manifest",
        type=Path,
        help="CSV with per-subject structural paths + twin metadata",
    )
    src.add_argument(
        "--bids-root",
        type=Path,
        help="BIDS root; combine with --twin-manifest for auto path discovery",
    )

    p.add_argument(
        "--twin-manifest",
        type=Path,
        default=None,
        help="Twin metadata CSV (required with --bids-root)",
    )
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument(
        "--freesurfer-subdir",
        type=str,
        default="derivatives/freesurfer",
        help="Under bids-root: FreeSurfer subjects tree",
    )
    p.add_argument(
        "--subject-prefix",
        type=str,
        default="sub-",
        help="BIDS subject folder prefix",
    )

    # Graph
    p.add_argument(
        "--no-zscore-nodes",
        action="store_true",
        help="Disable per-subject z-scoring of DK node features",
    )
    p.add_argument(
        "--no-image-volumes",
        action="store_true",
        help="Do not store 2-channel image_volumes on Data (disables image MHA)",
    )
    p.add_argument(
        "--image-volume-size",
        type=int,
        nargs=3,
        metavar=("D", "H", "W"),
        default=None,
        help="Downsample stored image_volumes/dk_label_volume for MHA (e.g. 64 64 64). "
        "Required for full-resolution BrainWeb (181³) on laptop GPU.",
    )

    # Registration / resampling
    p.add_argument(
        "--registration-method",
        choices=["nilearn_resample", "sitk_rigid", "sitk_affine"],
        default="nilearn_resample",
    )
    p.add_argument("--cache-dir", type=Path, default=None)

    # PRS
    p.add_argument("--prs-csv", type=Path, default=None)
    p.add_argument("--prs-id-col", type=str, default="subject_id")
    p.add_argument("--prs-cols", nargs="+", default=None)
    p.add_argument(
        "--prs-id-strip",
        type=str,
        default="sub-",
        help="Strip prefix from PRS id column before matching subject_id",
    )

    # Twin pairs
    p.add_argument("--include-unrelated", action="store_true")
    p.add_argument("--unrelated-per-subject", type=int, default=1)

    # Execution
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return p.parse_args()


def _load_records(args: argparse.Namespace):
    if args.manifest is not None:
        return load_structural_manifest(args.manifest)
    if args.twin_manifest is None:
        raise SystemExit("--bids-root requires --twin-manifest")
    return build_structural_manifest_from_bids(
        args.bids_root,
        args.twin_manifest,
        subject_prefix=args.subject_prefix,
        freesurfer_subdir=args.freesurfer_subdir,
    )


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    log = logging.getLogger("preprocess_structural_twins")

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    graph_config = GraphBuildConfig(
        sparsify_strategy="anatomical",
        node_feature_mode="structural",
        structural=StructuralFeatureConfig(
            zscore_per_subject=not args.no_zscore_nodes,
        ),
    )
    prs_map = None
    if args.prs_csv is not None:
        prs_map = load_prs_table(
            args.prs_csv,
            id_column=args.prs_id_col,
            value_columns=args.prs_cols,
            strip_prefix=args.prs_id_strip,
        )
        log.info("Loaded PRS for %d subjects from %s", len(prs_map), args.prs_csv)

    pp_config = StructuralPreprocessConfig(
        output_dir=args.output_dir,
        graph_config=graph_config,
        cache_dir=args.cache_dir,
        overwrite=args.overwrite,
        store_image_volumes=not args.no_image_volumes,
        image_volume_size=tuple(args.image_volume_size)
        if args.image_volume_size is not None
        else None,
        registration_method=args.registration_method,
        prs_by_subject=prs_map,
    )

    config_snapshot = {
        "pipeline": "structural_desikan_killiany_68",
        "graph_config": {
            "sparsify_strategy": graph_config.sparsify_strategy,
            "node_feature_mode": graph_config.node_feature_mode,
            "structural": asdict(graph_config.structural),
        },
        "cli": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(config_snapshot, indent=2, default=str)
    )

    records = _load_records(args)
    pairs = build_structural_twin_pairs(
        records,
        include_unrelated=args.include_unrelated,
        unrelated_per_subject=args.unrelated_per_subject,
        rng_seed=args.seed,
    )
    pairs_df = pairs_to_dataframe(pairs)
    pairs_df.to_csv(args.output_dir / "pairs.csv", index=False)
    log.info("Wrote %d pairs to %s", len(pairs_df), args.output_dir / "pairs.csv")

    log.info("Preprocessing %d subjects (n_jobs=%d)", len(records), args.n_jobs)
    results = Parallel(n_jobs=args.n_jobs, backend="loky", verbose=10)(
        delayed(preprocess_structural_subject)(rec, pp_config) for rec in records
    )

    report_df = pd.DataFrame(results)
    report_path = args.output_dir / "preprocess_report.csv"
    report_df.to_csv(report_path, index=False)
    log.info("Wrote preprocessing report to %s", report_path)

    n_ok = int((report_df["status"] == "ok").sum())
    n_skip = int((report_df["status"] == "skipped").sum())
    n_err = int((report_df["status"] == "error").sum())
    log.info("Summary: ok=%d  skipped=%d  error=%d", n_ok, n_skip, n_err)

    if n_ok + n_skip == 0:
        return 1
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
