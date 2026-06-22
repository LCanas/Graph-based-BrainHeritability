#!/usr/bin/env python
"""Generate a BrainWeb-based structural twin cohort with tunable twin genetics.

Starts from a single base T1 volume (``sub-brainweb_T1w.nii.gz``, 181×217×181) and
writes a BIDS-like layout under ``synthetic_data/data/brainweb_synthetic_bids/`` plus
``synthetic_data/data/structural_manifest.csv`` for ``scripts/preprocess_structural_twins.py``.

Usage
-----
    python synthetic_data/generate_synthetic.py

    python synthetic_data/generate_synthetic.py \\
        --base-t1 sub-brainweb_T1w.nii.gz \\
        --output-root synthetic_data/data/brainweb_synthetic_bids \\
        --manifest synthetic_data/data/structural_manifest.csv \\
        --seed 42

Then preprocess, baseline h², and train::

    python scripts/preprocess_structural_twins.py \\
        --manifest synthetic_data/data/structural_manifest.csv \\
        --output-dir synthetic_data/data/cohort \\
        --include-unrelated --overwrite \\
        --image-volume-size 64 64 64

    python scripts/baseline_structural_heritability.py \\
        --cohort-root synthetic_data/data/cohort \\
        --manifest synthetic_data/data/structural_manifest.csv

    python training_routine/train.py \\
        --data-root synthetic_data/data/cohort \\
        --output-dir runs/brainweb_synthetic \\
        --in-channels 6 --modality-parts 2 \\
        --use-image-domain-attention \\
        --use-triplet-loss \\
        --n-splits 3 --batch-size 2
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTH_DATA_ROOT = REPO_ROOT / "synthetic_data" / "data"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.desikan_atlas import (  
    DK_LABEL_IDS,
    DK_REGION_NAMES,
)
from src.preprocessing.structural_manifest import (  
    build_structural_twin_pairs,
    load_structural_manifest,
    pairs_to_dataframe,
)

BRAINWEB_SHAPE = (181, 217, 181)
FamilyKind = Literal["MZ", "DZ", "UNREL"]


@dataclass(frozen=True)
class SubjectSpec:
    subject_id: str
    family_id: str
    twin_id: str
    zygosity: FamilyKind
    family_index: int  # 1..7


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--base-t1",
        type=Path,
        default=REPO_ROOT / "sub-brainweb_T1w.nii.gz",
        help="BrainWeb base T1 NIfTI (181×217×181).",
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=SYNTH_DATA_ROOT / "brainweb_synthetic_bids",
        help="BIDS-like root for generated subjects + FreeSurfer derivatives.",
    )
    p.add_argument(
        "--manifest",
        type=Path,
        default=SYNTH_DATA_ROOT / "structural_manifest.csv",
        help="Output structural manifest CSV for preprocess_structural_twins.py.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove existing output-root before generation.",
    )
    p.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip load_structural_manifest validation after writing.",
    )
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    return p.parse_args()


def _write_nifti(path: Path, data: np.ndarray, affine: np.ndarray) -> None:
    import nibabel as nib

    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data.astype(np.float32), affine), str(path))


def _load_base_t1(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import nibabel as nib

    if not path.is_file():
        raise FileNotFoundError(
            f"Base T1 not found: {path}\n"
            "Run scripts/convert_brainweb.py first or pass --base-t1."
        )
    img = nib.load(str(path))
    data = np.asarray(img.dataobj, dtype=np.float32)
    data = np.squeeze(data)
    if data.shape != BRAINWEB_SHAPE:
        raise ValueError(
            f"Expected base T1 shape {BRAINWEB_SHAPE}, got {data.shape} from {path}"
        )
    affine = np.asarray(img.affine, dtype=np.float64)
    # Normalize intensities for stable scaling / noise.
    lo, hi = np.percentile(data[data > 0], [1, 99]) if np.any(data > 0) else (0.0, 1.0)
    if hi <= lo:
        hi = float(data.max()) or 1.0
        lo = float(data.min())
    norm = np.clip((data - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    return norm, affine


def _dk_label_volume(shape: tuple[int, int, int]) -> np.ndarray:
    """Block parcellation assigning all 68 Desikan–Killiany cortical label IDs."""
    vol = np.zeros(shape, dtype=np.int32)
    nx, ny, nz = shape
    gx = gy = 4
    gz = 5  # 4×4×5 = 80 cells; use first 68 for DK regions.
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


def _apply_intensity_scale(vol: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(vol.astype(np.float32) * float(scale), 0.0, None)


def _apply_sensor_noise(
    vol: np.ndarray,
    rng: np.random.Generator,
    *,
    relative_std: float = 0.03,
) -> np.ndarray:
    noise = rng.normal(0.0, relative_std, size=vol.shape).astype(np.float32)
    return np.clip(vol * (1.0 + noise), 0.0, None)


def _apply_spatial_scale(
    vol: np.ndarray,
    zoom_factors: tuple[float, float, float],
) -> np.ndarray:
    from scipy.ndimage import zoom

    zf = np.asarray(zoom_factors, dtype=np.float64)
    out = zoom(vol, zf, order=1, mode="nearest")
    # Crop or pad back to original shape (center-aligned).
    target = np.array(vol.shape)
    out_shape = np.array(out.shape)
    result = np.zeros(vol.shape, dtype=np.float32)
    starts_out = np.maximum((out_shape - target) // 2, 0)
    starts_tgt = np.maximum((target - out_shape) // 2, 0)
    slices_out = tuple(
        slice(s, s + min(target[i], out_shape[i] - starts_out[i]))
        for i, s in enumerate(starts_out)
    )
    slices_tgt = tuple(
        slice(s, s + min(target[i], out_shape[i] - starts_out[i]))
        for i, s in enumerate(starts_tgt)
    )
    result[slices_tgt] = out[slices_out]
    return result


def _regional_means(
    vol: np.ndarray,
    labels: np.ndarray,
) -> dict[int, float]:
    out: dict[int, float] = {}
    for lab in DK_LABEL_IDS:
        mask = labels == lab
        if mask.any():
            out[int(lab)] = float(vol[mask].mean())
        else:
            out[int(lab)] = float("nan")
    return out


def _write_aparc_stats(
    path: Path,
    hemisphere: Literal["lh", "rh"],
    thickness_means: dict[int, float],
    surfarea_means: dict[int, float],
    rng: np.random.Generator,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# FreeSurfer mock aparc.stats — BrainWeb synthetic twin generator",
        "# ColHeaders StructName NumVert SurfArea GrayVol ThickAvg ThickStd "
        "MeanCurv GausCurv FoldInd CurvInd",
    ]
    prefix = "ctx-lh-" if hemisphere == "lh" else "ctx-rh-"
    for name in DK_REGION_NAMES:
        if not name.startswith(prefix):
            continue
        struct = name.split("-", maxsplit=2)[-1]
        idx = DK_REGION_NAMES.index(name)
        fs_lab = int(DK_LABEL_IDS[idx])
        ct = thickness_means.get(fs_lab, np.nan)
        sa = surfarea_means.get(fs_lab, np.nan)
        if np.isnan(ct):
            ct = float(rng.uniform(1.8, 2.8))
        if np.isnan(sa):
            sa = float(rng.uniform(400.0, 1100.0))
        gv = sa * ct * float(rng.uniform(2.5, 4.0))
        nv = int(rng.integers(900, 2800))
        lines.append(
            f"{struct} {nv} {sa:.4f} {gv:.4f} {ct:.4f} 0.15 0.02 0.01 1.2 0.8"
        )
    path.write_text("\n".join(lines) + "\n")


def _derive_modality_volumes(
    t1: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    *,
    thickness_scale: float,
    diffusion_scale: float,
) -> dict[str, np.ndarray]:
    from scipy.ndimage import gaussian_filter, sobel

    grad = np.sqrt(
        sobel(t1, axis=0) ** 2 + sobel(t1, axis=1) ** 2 + sobel(t1, axis=2) ** 2
    )
    thickness = gaussian_filter(grad, sigma=1.5) * 2.5 * thickness_scale + 1.5
    surfarea = gaussian_filter(np.abs(sobel(t1, axis=0)), sigma=1.0) * 800.0 * thickness_scale + 200.0

    fa_base = gaussian_filter(t1, sigma=2.0)
    fa = np.clip(fa_base * 0.35 * diffusion_scale + rng.uniform(0.15, 0.25), 0.0, 1.0)
    md = np.clip(
        (1.0 - fa) * 0.0012 * diffusion_scale + rng.normal(0, 0.00005, t1.shape),
        1e-4,
        None,
    ).astype(np.float32)
    ad = (fa * md * 1.05).astype(np.float32)
    rd = (md * (1.0 - fa * 0.35)).astype(np.float32)

    # Paint region-constant thickness / SA inside each DK parcel (FreeSurfer-like).
    for lab in DK_LABEL_IDS:
        mask = labels == lab
        if mask.any():
            thickness[mask] = float(thickness[mask].mean())
            surfarea[mask] = float(surfarea[mask].mean())

    return {
        "T1w": t1.astype(np.float32),
        "thickness": thickness.astype(np.float32),
        "surfarea": surfarea.astype(np.float32),
        "fa": fa.astype(np.float32),
        "md": md.astype(np.float32),
        "ad": ad.astype(np.float32),
        "rd": rd.astype(np.float32),
    }


@dataclass
class TwinGeneticsParams:
    intensity_scale: float
    spatial_zoom: tuple[float, float, float]
    sensor_noise_std: float
    thickness_scale: float
    diffusion_scale: float


def _sample_twin_params(
    kind: FamilyKind,
    rng: np.random.Generator,
    *,
    shared_scale: Optional[float] = None,
) -> TwinGeneticsParams:
    if kind == "MZ":
        base = shared_scale if shared_scale is not None else 1.0 + rng.uniform(-0.02, 0.02)
        intensity = base + rng.uniform(-0.02, 0.02)
        spatial = (1.0 + rng.uniform(-0.005, 0.005),) * 3
        noise = 0.03
    elif kind == "DZ":
        base = shared_scale if shared_scale is not None else 1.0 + rng.uniform(-0.04, 0.04)
        intensity = base + rng.uniform(-0.09, 0.09)
        spatial = (1.0 + rng.uniform(-0.015, 0.015),) * 3
        noise = 0.03
    else:  # UNREL singleton outsider
        intensity = 1.0 + rng.uniform(-0.12, 0.12)
        spatial = (
            1.0 + rng.uniform(-0.06, 0.06),
            1.0 + rng.uniform(-0.06, 0.06),
            1.0 + rng.uniform(-0.06, 0.06),
        )
        noise = 0.05
    return TwinGeneticsParams(
        intensity_scale=float(intensity),
        spatial_zoom=spatial,
        sensor_noise_std=noise,
        thickness_scale=float(intensity),
        diffusion_scale=float(intensity),
    )


def _build_subject_roster() -> list[SubjectSpec]:
    specs: list[SubjectSpec] = []
    for fam_idx in range(1, 6):
        fam = f"FAM{fam_idx:03d}"
        prefix = f"sub-B{fam_idx:03d}"
        specs.append(SubjectSpec(f"{prefix}a", fam, "a", "MZ", fam_idx))
        specs.append(SubjectSpec(f"{prefix}b", fam, "b", "MZ", fam_idx))
    for fam_idx in range(6, 11):
        fam = f"FAM{fam_idx:03d}"
        prefix = f"sub-B{fam_idx:03d}"
        specs.append(SubjectSpec(f"{prefix}a", fam, "a", "DZ", fam_idx))
        specs.append(SubjectSpec(f"{prefix}b", fam, "b", "DZ", fam_idx))
    specs.append(SubjectSpec("sub-B011singleton", "FAM011", "S", "UNREL", 11))
    specs.append(SubjectSpec("sub-B012singleton", "FAM012", "S", "UNREL", 12))
    return specs


def _subject_paths(output_root: Path, subject_id: str) -> dict[str, Path]:
    sub = output_root / subject_id
    fs = output_root / "derivatives" / "freesurfer" / subject_id
    return {
        "mri_dir": sub / "mri",
        "dwi_dir": sub / "dwi",
        "fs_stats_dir": fs / "stats",
        "fs_mri_dir": fs / "mri",
        "t1": sub / "mri" / "T1w.nii.gz",
        "thickness": sub / "mri" / "thickness.nii.gz",
        "surfarea": sub / "mri" / "surfarea.nii.gz",
        "dk_labels_mri": sub / "mri" / "aparc+aseg.nii.gz",
        "dk_labels_fs": fs / "mri" / "aparc+aseg.nii.gz",
        "fa": sub / "dwi" / "fa.nii.gz",
        "md": sub / "dwi" / "md.nii.gz",
        "ad": sub / "dwi" / "ad.nii.gz",
        "rd": sub / "dwi" / "rd.nii.gz",
        "lh_stats": fs / "stats" / "lh.aparc.stats",
        "rh_stats": fs / "stats" / "rh.aparc.stats",
    }


def _generate_subject_volumes(
    base_t1: np.ndarray,
    labels: np.ndarray,
    params: TwinGeneticsParams,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    t1 = _apply_intensity_scale(base_t1, params.intensity_scale)
    if any(abs(z - 1.0) > 1e-4 for z in params.spatial_zoom):
        t1 = _apply_spatial_scale(t1, params.spatial_zoom)
    t1 = _apply_sensor_noise(t1, rng, relative_std=params.sensor_noise_std)
    return _derive_modality_volumes(
        t1,
        labels,
        rng,
        thickness_scale=params.thickness_scale,
        diffusion_scale=params.diffusion_scale,
    )


def _write_subject(
    output_root: Path,
    spec: SubjectSpec,
    vols: dict[str, np.ndarray],
    labels: np.ndarray,
    affine: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, str]:
    paths = _subject_paths(output_root, spec.subject_id)
    _write_nifti(paths["t1"], vols["T1w"], affine)
    _write_nifti(paths["thickness"], vols["thickness"], affine)
    _write_nifti(paths["surfarea"], vols["surfarea"], affine)
    _write_nifti(paths["fa"], vols["fa"], affine)
    _write_nifti(paths["md"], vols["md"], affine)
    _write_nifti(paths["ad"], vols["ad"], affine)
    _write_nifti(paths["rd"], vols["rd"], affine)
    label_f = labels.astype(np.float32)
    _write_nifti(paths["dk_labels_mri"], label_f, affine)
    _write_nifti(paths["dk_labels_fs"], label_f, affine)

    thick_means = _regional_means(vols["thickness"], labels)
    sa_means = _regional_means(vols["surfarea"], labels)
    _write_aparc_stats(paths["lh_stats"], "lh", thick_means, sa_means, rng)
    _write_aparc_stats(paths["rh_stats"], "rh", thick_means, sa_means, rng)

    rel = lambda p: str(p.relative_to(REPO_ROOT))
    return {
        "subject_id": spec.subject_id,
        "family_id": spec.family_id,
        "twin_id": spec.twin_id,
        "zygosity": spec.zygosity,
        "dk_labels": rel(paths["dk_labels_mri"]),
        "t1": rel(paths["t1"]),
        "fa": rel(paths["fa"]),
        "md": rel(paths["md"]),
        "ad": rel(paths["ad"]),
        "rd": rel(paths["rd"]),
        "lh_aparc_stats": rel(paths["lh_stats"]),
        "rh_aparc_stats": rel(paths["rh_stats"]),
    }


def generate_cohort(
    base_t1_path: Path,
    output_root: Path,
    manifest_path: Path,
    *,
    seed: int = 42,
    overwrite: bool = False,
    validate: bool = True,
) -> pd.DataFrame:
    log = logging.getLogger("generate_synthetic")
    rng = np.random.default_rng(seed)

    if overwrite and output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    base_t1, affine = _load_base_t1(base_t1_path)
    labels = _dk_label_volume(BRAINWEB_SHAPE)
    log.info(
        "Loaded base T1 %s shape=%s; DK label volume covers %d / %d IDs",
        base_t1_path,
        base_t1.shape,
        len({int(v) for v in np.unique(labels) if v in DK_LABEL_IDS}),
        len(DK_LABEL_IDS),
    )

    roster = _build_subject_roster()
    manifest_rows: list[dict[str, str]] = []
    family_shared: dict[str, float] = {}

    for spec in roster:
        if spec.zygosity in ("MZ", "DZ"):
            if spec.family_id not in family_shared:
                family_shared[spec.family_id] = 1.0 + rng.uniform(-0.02, 0.02)
            params = _sample_twin_params(
                spec.zygosity,
                rng,
                shared_scale=family_shared[spec.family_id],
            )
        else:
            params = _sample_twin_params("UNREL", rng)

        vols = _generate_subject_volumes(base_t1, labels, params, rng)
        row = _write_subject(output_root, spec, vols, labels, affine, rng)
        manifest_rows.append(row)
        log.info(
            "[%s] %s family=%s zyg=%s intensity_scale=%.4f spatial=%s",
            spec.subject_id,
            spec.twin_id,
            spec.family_id,
            spec.zygosity,
            params.intensity_scale,
            tuple(round(z, 4) for z in params.spatial_zoom),
        )

    manifest_df = pd.DataFrame(manifest_rows)
    col_order = [
        "subject_id",
        "family_id",
        "twin_id",
        "zygosity",
        "dk_labels",
        "t1",
        "fa",
        "md",
        "ad",
        "rd",
        "lh_aparc_stats",
        "rh_aparc_stats",
    ]
    manifest_df = manifest_df[col_order]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(manifest_path, index=False)
    log.info("Wrote manifest (%d subjects) → %s", len(manifest_df), manifest_path)

    # Preview pair table for triplet training (use --include-unrelated in preprocess).
    records = load_structural_manifest(manifest_path) if validate else None
    if records is not None:
        pairs = build_structural_twin_pairs(
            records,
            include_unrelated=True,
            unrelated_per_subject=1,
            rng_seed=seed,
        )
        pairs_df = pairs_to_dataframe(pairs)
        preview_path = output_root / "pairs_preview.csv"
        pairs_df.to_csv(preview_path, index=False)
        log.info(
            "Pair preview (twin + UNREL negatives): %d rows → %s",
            len(pairs_df),
            preview_path,
        )
        log.info(
            "  MZ=%d DZ=%d UNREL=%d",
            (pairs_df["zygosity"] == "MZ").sum(),
            (pairs_df["zygosity"] == "DZ").sum(),
            (pairs_df["zygosity"] == "UNREL").sum(),
        )

    twin_meta_path = output_root / "twin_metadata.csv"
    manifest_df[["subject_id", "family_id", "twin_id", "zygosity"]].to_csv(
        twin_meta_path, index=False
    )
    log.info("Wrote twin metadata → %s", twin_meta_path)
    return manifest_df


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    try:
        generate_cohort(
            args.base_t1.expanduser().resolve(),
            args.output_root.expanduser().resolve(),
            args.manifest.expanduser().resolve(),
            seed=args.seed,
            overwrite=args.overwrite,
            validate=not args.no_validate,
        )
    except Exception:
        logging.getLogger("generate_synthetic").exception("Generation failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
