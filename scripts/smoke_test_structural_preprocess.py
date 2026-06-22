#!/usr/bin/env python
"""Generate mock structural fixtures and run the Desikan–Killiany preprocess pipeline.

Creates ``data/structural_smoke/`` (gitignored) with 8 subjects (2 MZ + 2 DZ pairs),
writes NIfTIs + aparc.stats, copies ``structural_manifest.example.csv`` paths, and
runs ``preprocess_structural_twins`` logic end-to-end.

Safe to run without real TwinsUK / FreeSurfer data.
"""

from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.desikan_atlas import DK_LABEL_IDS, DK_REGION_NAMES  # noqa: E402
from src.preprocessing.graph import GraphBuildConfig, StructuralFeatureConfig  # noqa: E402
from src.preprocessing.structural_manifest import (  # noqa: E402
    build_structural_twin_pairs,
    load_structural_manifest,
    pairs_to_dataframe,
)
from src.preprocessing.structural_pipeline import (  # noqa: E402
    StructuralPreprocessConfig,
    preprocess_structural_subject,
)


def _write_nifti(path: Path, data: np.ndarray) -> None:
    import nibabel as nib

    path.parent.mkdir(parents=True, exist_ok=True)
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    nib.save(nib.Nifti1Image(data.astype(np.float32), affine), str(path))


def _dk_label_volume(shape: tuple[int, int, int], rng: np.random.Generator) -> np.ndarray:
    """Paint a 3D grid with DK label IDs; 4×4×4 partition yields face-adjacent regions."""
    vol = np.zeros(shape, dtype=np.int64)
    nx, ny, nz = shape
    gx = gy = gz = 4  # 64 grid cells; remaining 4 labels get corner voxels
    idx = 0
    for ix in range(gx):
        for iy in range(gy):
            for iz in range(gz):
                if idx >= len(DK_LABEL_IDS):
                    break
                lab = int(DK_LABEL_IDS[idx])
                x0, x1 = ix * nx // gx, (ix + 1) * nx // gx
                y0, y1 = iy * ny // gy, (iy + 1) * ny // gy
                z0, z1 = iz * nz // gz, (iz + 1) * nz // gz
                vol[x0:x1, y0:y1, z0:z1] = lab
                idx += 1
    for j in range(idx, len(DK_LABEL_IDS)):
        lab = int(DK_LABEL_IDS[j])
        vol[j % nx, (j * 2) % ny, (j * 3) % nz] = lab
    return vol


def _write_aparc_stats(path: Path, hemisphere: str, rng: np.random.Generator) -> None:
    """Write minimal FreeSurfer ``?h.aparc.stats`` for DK cortical regions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# FreeSurfer mock stats for NeuroSpectral-GNN smoke test",
        "# ColHeaders StructName NumVert SurfArea GrayVol ThickAvg ThickStd "
        "MeanCurv GausCurv FoldInd CurvInd",
    ]
    for name in DK_REGION_NAMES:
        if hemisphere == "lh" and not name.startswith("ctx-lh-"):
            continue
        if hemisphere == "rh" and not name.startswith("ctx-rh-"):
            continue
        struct = name.split("-", maxsplit=2)[-1]
        nv = int(rng.integers(800, 2500))
        sa = float(rng.uniform(400.0, 1200.0))
        gv = float(rng.uniform(1500.0, 4500.0))
        ct = float(rng.uniform(1.5, 3.2))
        lines.append(
            f"{struct} {nv} {sa:.4f} {gv:.4f} {ct:.4f} 0.15 0.02 0.01 1.2 0.8"
        )
    path.write_text("\n".join(lines) + "\n")


def _generate_subject_fixtures(
    root: Path,
    subject_id: str,
    rng: np.random.Generator,
    *,
    shape: tuple[int, int, int] = (32, 32, 32),
) -> None:
    sub = root / subject_id
    labels = _dk_label_volume(shape, rng)
    t1 = rng.standard_normal(shape).astype(np.float32) * 0.1 + 1.0
    flair = t1 + rng.standard_normal(shape).astype(np.float32) * 0.05
    fa = np.clip(rng.random(shape).astype(np.float32) * 0.5 + 0.3, 0.0, 1.0)
    md = np.clip(rng.random(shape).astype(np.float32) * 0.0005 + 0.0007, 0.0, None)
    ad = fa * md * 1.1
    rd = md * (1.0 - fa * 0.3)

    _write_nifti(sub / "anat" / "aparc+aseg.nii.gz", labels.astype(np.float32))
    _write_nifti(sub / "anat" / "T1w.nii.gz", t1)
    _write_nifti(sub / "anat" / "FLAIR.nii.gz", flair)
    _write_nifti(sub / "dwi" / "FA.nii.gz", fa)
    _write_nifti(sub / "dwi" / "MD.nii.gz", md)
    _write_nifti(sub / "dwi" / "AD.nii.gz", ad)
    _write_nifti(sub / "dwi" / "RD.nii.gz", rd)
    _write_aparc_stats(sub / "stats" / "lh.aparc.stats", "lh", rng)
    _write_aparc_stats(sub / "stats" / "rh.aparc.stats", "rh", rng)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    log = logging.getLogger("smoke_test_structural")

    smoke_root = REPO_ROOT / "data" / "structural_smoke"
    example_manifest = REPO_ROOT / "data" / "structural_manifest.example.csv"
    if not example_manifest.is_file():
        log.error("Missing %s — run from repo root", example_manifest)
        return 1

    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    smoke_root.mkdir(parents=True)

    rng = np.random.default_rng(42)
    subject_ids = [f"sub-smoke-{i:03d}" for i in range(1, 9)]
    log.info("Generating mock NIfTIs for %d subjects under %s", len(subject_ids), smoke_root)
    for sid in subject_ids:
        _generate_subject_fixtures(smoke_root, sid, rng)

    manifest_path = smoke_root / "manifest.csv"
    shutil.copy(example_manifest, manifest_path)
    log.info("Using manifest %s", manifest_path)

    out_dir = smoke_root / "cohort"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_structural_manifest(manifest_path)
    graph_config = GraphBuildConfig(
        sparsify_strategy="anatomical",
        node_feature_mode="structural",
        structural=StructuralFeatureConfig(zscore_per_subject=True),
    )
    pp_config = StructuralPreprocessConfig(
        output_dir=out_dir,
        graph_config=graph_config,
        cache_dir=smoke_root / "cache",
        overwrite=True,
        store_image_volumes=True,
        registration_method="nilearn_resample",
    )

    pairs = build_structural_twin_pairs(records, rng_seed=42)
    pairs_df = pairs_to_dataframe(pairs)
    assert len(pairs_df) == 4, f"expected 4 twin pairs, got {len(pairs_df)}"
    assert (pairs_df["zygosity"] == "MZ").sum() == 2
    assert (pairs_df["zygosity"] == "DZ").sum() == 2
    pairs_df.to_csv(out_dir / "pairs.csv", index=False)
    log.info("Wrote %d pairs (2 MZ + 2 DZ) for n_splits=2 CV", len(pairs_df))

    results = []
    for rec in records:
        results.append(preprocess_structural_subject(rec, pp_config))

    report = pd.DataFrame(results)
    report.to_csv(out_dir / "preprocess_report.csv", index=False)
    n_err = int((report["status"] == "error").sum())
    log.info("Preprocess report:\n%s", report.to_string(index=False))

    # Validate one output graph.
    sample_pt = out_dir / "subjects" / f"{subject_ids[0]}.pt"
    data = torch.load(sample_pt, weights_only=False, map_location="cpu")
    assert data.x.shape == (68, 6), f"expected (68, 6) node features, got {data.x.shape}"
    assert data.num_nodes == 68
    assert hasattr(data, "image_volumes") and data.image_volumes.shape[0] == 2
    assert hasattr(data, "dk_label_volume")
    log.info(
        "Validated %s: nodes=%d edges=%d image_volumes=%s",
        sample_pt.name,
        data.num_nodes,
        data.edge_index.size(1),
        tuple(data.image_volumes.shape),
    )

    log.info("Smoke test OK → cohort at %s", out_dir)
    return 1 if n_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
