#!/usr/bin/env python
"""Classical Falconer h² on structural DK node phenotypes (CT, SA, FA, MD, AD, RD).

Computes **ground-truth phenotypic h²** directly from processed PyG graphs
(``subjects/*.pt`` → ``data.x`` shape ``[68, 6]``), independent of GNN embeddings.

Twin pairs are taken from the structural manifest (MZ/DZ families only; UNREL
singletons excluded).  For each modality channel, Falconer h² is estimated per
DK region via :func:`src.analysis.heritability.per_feature_falconer_h2`, then
averaged across the 68 regions.

Usage
-----
    python scripts/baseline_structural_heritability.py \\
        --cohort-root data/brainweb_synthetic/cohort \\
        --manifest data/structural_manifest.csv

    python scripts/baseline_structural_heritability.py \\
        --cohort-root data/brainweb_synthetic/cohort \\
        --pairs-csv data/brainweb_synthetic/cohort/pairs.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis.heritability import per_feature_falconer_h2  # noqa: E402
from src.preprocessing.structural_manifest import (  # noqa: E402
    build_structural_twin_pairs,
    load_structural_manifest,
    pairs_to_dataframe,
)

STRUCTURAL_CHANNELS: tuple[str, ...] = ("CT", "SA", "FA", "MD", "AD", "RD")
N_DK_REGIONS = 68


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--cohort-root",
        type=Path,
        default=REPO_ROOT / "data" / "brainweb_synthetic" / "cohort",
        help="Processed cohort with subjects/*.pt (default: data/brainweb_synthetic/cohort).",
    )
    p.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "data" / "structural_manifest.csv",
        help="Structural manifest CSV (used when --pairs-csv is not set).",
    )
    p.add_argument(
        "--pairs-csv",
        type=Path,
        default=None,
        help="Optional pairs.csv; if set, overrides manifest pair building.",
    )
    p.add_argument(
        "--subjects-subdir",
        type=str,
        default="subjects",
        help="Subdirectory under cohort-root containing {subject_id}.pt files.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="If set, write baseline_structural_h2.json and per-channel .npy maps.",
    )
    return p.parse_args()


def _load_node_features(subjects_dir: Path, subject_id: str) -> np.ndarray:
    path = subjects_dir / f"{subject_id}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing processed graph: {path}")
    data = torch.load(path, map_location="cpu", weights_only=False)
    x = getattr(data, "x", None)
    if x is None:
        raise ValueError(f"{path} has no node feature tensor 'x'")
    arr = np.asarray(x.cpu().numpy() if hasattr(x, "cpu") else x, dtype=np.float32)
    if arr.shape != (N_DK_REGIONS, len(STRUCTURAL_CHANNELS)):
        raise ValueError(
            f"{path}: expected x shape ({N_DK_REGIONS}, {len(STRUCTURAL_CHANNELS)}), got {arr.shape}"
        )
    return arr


def _twin_pair_rows(manifest_path: Path, pairs_csv: Path | None) -> list[dict]:
    if pairs_csv is not None and pairs_csv.is_file():
        df = pd.read_csv(pairs_csv)
        df = df[df["zygosity"].isin(["MZ", "DZ"])].reset_index(drop=True)
        return df.to_dict(orient="records")

    records = load_structural_manifest(manifest_path)
    pairs = build_structural_twin_pairs(records, include_unrelated=False)
    df = pairs_to_dataframe(pairs)
    return df.to_dict(orient="records")


def _stack_channel(
    pair_rows: list[dict],
    features: dict[str, np.ndarray],
    channel_idx: int,
    zygosity: str,
) -> tuple[np.ndarray, np.ndarray]:
    twin_a: list[np.ndarray] = []
    twin_b: list[np.ndarray] = []
    for row in pair_rows:
        if str(row["zygosity"]) != zygosity:
            continue
        sa, sb = str(row["subject_a"]), str(row["subject_b"])
        twin_a.append(features[sa][:, channel_idx])
        twin_b.append(features[sb][:, channel_idx])
    if not twin_a:
        return np.empty((0, N_DK_REGIONS), dtype=np.float32), np.empty(
            (0, N_DK_REGIONS), dtype=np.float32
        )
    return np.stack(twin_a, axis=0), np.stack(twin_b, axis=0)


def compute_baseline_structural_h2(
    cohort_root: Path,
    pair_rows: list[dict],
    *,
    subjects_subdir: str = "subjects",
) -> dict[str, object]:
    subjects_dir = cohort_root / subjects_subdir
    if not subjects_dir.is_dir():
        raise FileNotFoundError(f"Subjects directory not found: {subjects_dir}")

    subject_ids = {
        sid
        for row in pair_rows
        for sid in (str(row["subject_a"]), str(row["subject_b"]))
    }
    features: dict[str, np.ndarray] = {}
    for sid in sorted(subject_ids):
        features[sid] = _load_node_features(subjects_dir, sid)

    n_mz = sum(1 for r in pair_rows if str(r["zygosity"]) == "MZ")
    n_dz = sum(1 for r in pair_rows if str(r["zygosity"]) == "DZ")
    if n_mz < 2 or n_dz < 2:
        raise ValueError(
            f"Need at least 2 MZ and 2 DZ pairs for Falconer; got MZ={n_mz} DZ={n_dz}"
        )

    per_channel: dict[str, dict[str, float]] = {}
    h2_maps: dict[str, np.ndarray] = {}

    for ch_idx, ch_name in enumerate(STRUCTURAL_CHANNELS):
        a_mz, b_mz = _stack_channel(pair_rows, features, ch_idx, "MZ")
        a_dz, b_dz = _stack_channel(pair_rows, features, ch_idx, "DZ")
        h2_region = per_feature_falconer_h2(a_mz, b_mz, a_dz, b_dz)
        h2_maps[ch_name] = h2_region
        per_channel[ch_name] = {
            "mean_h2": float(np.mean(h2_region)),
            "std_h2": float(np.std(h2_region)),
            "median_h2": float(np.median(h2_region)),
            "min_h2": float(np.min(h2_region)),
            "max_h2": float(np.max(h2_region)),
        }

    all_h2 = np.concatenate([h2_maps[ch] for ch in STRUCTURAL_CHANNELS])
    return {
        "n_mz_pairs": n_mz,
        "n_dz_pairs": n_dz,
        "n_subjects": len(features),
        "per_channel": per_channel,
        "global_mean_h2": float(np.mean(all_h2)),
        "global_std_h2": float(np.std(all_h2)),
        "h2_maps": h2_maps,
    }


def main() -> int:
    args = _parse_args()
    cohort_root = args.cohort_root.expanduser().resolve()
    manifest = args.manifest.expanduser().resolve()
    pairs_csv = args.pairs_csv.expanduser().resolve() if args.pairs_csv else None

    if pairs_csv is None and not manifest.is_file():
        print(f"Missing manifest: {manifest}", file=sys.stderr)
        return 1

    try:
        pair_rows = _twin_pair_rows(manifest, pairs_csv)
        result = compute_baseline_structural_h2(
            cohort_root,
            pair_rows,
            subjects_subdir=args.subjects_subdir,
        )
    except Exception as exc:
        print(f"baseline_structural_heritability failed: {exc}", file=sys.stderr)
        return 1

    print("=== Classical structural phenotype h² (Falconer on data.x) ===")
    print(f"Cohort: {cohort_root}")
    print(f"Twin pairs: MZ={result['n_mz_pairs']}  DZ={result['n_dz_pairs']}  "
          f"subjects={result['n_subjects']}")
    print()
    print(f"{'Channel':<8} {'mean h²':>10} {'std':>10} {'median':>10}")
    print("-" * 42)
    for ch in STRUCTURAL_CHANNELS:
        stats = result["per_channel"][ch]
        print(
            f"{ch:<8} {stats['mean_h2']:>10.4f} {stats['std_h2']:>10.4f} "
            f"{stats['median_h2']:>10.4f}"
        )
    print("-" * 42)
    print(
        f"{'ALL':<8} {result['global_mean_h2']:>10.4f} {result['global_std_h2']:>10.4f}"
    )
    print()
    print(
        "Use per-channel mean h² as baseline targets when comparing to GNN embedding h² "
        "from train.py / cv_summary.json."
    )

    if args.output_dir is not None:
        out = args.output_dir.expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        summary = {
            k: v for k, v in result.items() if k != "h2_maps"
        }
        (out / "baseline_structural_h2.json").write_text(
            json.dumps(summary, indent=2)
        )
        for ch, arr in result["h2_maps"].items():
            np.save(out / f"baseline_h2_{ch.lower()}.npy", arr)
        print(f"Wrote baseline artifacts → {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
