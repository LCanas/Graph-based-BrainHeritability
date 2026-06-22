"""Per-subject structural preprocessing: multi-sequence MRI → Desikan–Killiany PyG graph."""

from __future__ import annotations

import logging
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.preprocessing.desikan_atlas import (
    DK_LABEL_IDS,
    DK_REGION_NAMES,
    load_desikan_label_volume,
)
from src.preprocessing.graph import (
    GraphBuildConfig,
    build_desikan_adjacency,
    extract_structural_node_features,
    structural_to_pyg_data,
)
from src.preprocessing.registration import align_modalities
from src.preprocessing.structural_manifest import StructuralSubjectRecord

logger = logging.getLogger(__name__)


def _dk_stats_suffix(dk_region_name: str) -> str:
    """``ctx-lh-bankssts`` → ``bankssts`` for FreeSurfer aparc.stats lookup."""
    return dk_region_name.split("-", maxsplit=2)[-1]


def load_aparc_stats_morphology(
    lh_stats: Path,
    rh_stats: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Read CT (ThickAvg) and SA (SurfArea) for 68 DK regions from aparc.stats."""

    def _parse(path: Path) -> dict[str, tuple[float, float]]:
        out: dict[str, tuple[float, float]] = {}
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            name = parts[0]
            surf_area = float(parts[2])
            thick_avg = float(parts[4])
            out[name] = (thick_avg, surf_area)
        return out

    lh = _parse(lh_stats)
    rh = _parse(rh_stats)
    ct = np.zeros(len(DK_REGION_NAMES), dtype=np.float32)
    sa = np.zeros(len(DK_REGION_NAMES), dtype=np.float32)
    for i, dk_name in enumerate(DK_REGION_NAMES):
        hemi_map = lh if dk_name.startswith("ctx-lh-") else rh
        key = _dk_stats_suffix(dk_name)
        if key in hemi_map:
            ct[i], sa[i] = hemi_map[key]
    return ct, sa


def _load_nifti_volume(path: Path) -> np.ndarray:
    try:
        import nibabel as nib
    except ImportError as e:
        raise ImportError("nibabel is required for structural preprocessing") from e

    p = Path(path)
    if p.suffix == ".mgz" or p.name.endswith(".mgz"):
        img = nib.load(str(p))
        data = np.asarray(img.get_fdata(), dtype=np.float32)
    else:
        img = nib.load(str(p))
        data = np.asarray(img.dataobj, dtype=np.float32)
    return np.squeeze(data)


def _resample_to_reference(
    moving: Path,
    reference: Path,
    cache_dir: Optional[Path],
    *,
    method: str = "nilearn_resample",
) -> np.ndarray:
    """Resample ``moving`` NIfTI into the voxel grid of ``reference``."""
    if moving.resolve() == reference.resolve():
        return _load_nifti_volume(moving)

    cache_dir = cache_dir or Path(tempfile.gettempdir()) / "neuro_gnn_structural"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{moving.stem}_resampled_to_{reference.stem}.nii.gz"
    if not out.exists() or out.stat().st_mtime < moving.stat().st_mtime:
        align_modalities(moving, reference, out, method=method)  # type: ignore[arg-type]
    return _load_nifti_volume(out)


def _downsample_3d(
    vol: np.ndarray,
    target_shape: tuple[int, int, int],
    *,
    order: int = 1,
) -> np.ndarray:
    """Resize a 3D volume to ``target_shape`` (D, H, W)."""
    from scipy.ndimage import zoom

    vol = np.squeeze(vol)
    if vol.shape == target_shape:
        return vol.astype(np.float32)
    factors = tuple(t / s for t, s in zip(target_shape, vol.shape))
    out = zoom(vol.astype(np.float64), factors, order=order, mode="nearest")
    # ``zoom`` can be off by ±1 voxel; crop/pad to exact target.
    result = np.zeros(target_shape, dtype=np.float32)
    slices_src = tuple(slice(0, min(target_shape[i], out.shape[i])) for i in range(3))
    slices_dst = tuple(slice(0, min(target_shape[i], out.shape[i])) for i in range(3))
    result[slices_dst] = out[slices_src].astype(np.float32)
    return result


def _composite_image_volumes(
    t1: Optional[np.ndarray],
    flair: Optional[np.ndarray],
    fa: np.ndarray,
    md: np.ndarray,
    ad: Optional[np.ndarray],
    rd: Optional[np.ndarray],
) -> np.ndarray:
    """Build ``[2, D, H, W]`` tensor for image-domain cross-modal attention."""
    morph = t1.astype(np.float32) if t1 is not None else np.zeros_like(fa, dtype=np.float32)
    if flair is not None:
        morph = 0.5 * (morph + flair.astype(np.float32))
    ad_arr = ad if ad is not None else fa
    rd_arr = rd if rd is not None else md
    diff = 0.25 * (fa + md + ad_arr + rd_arr)
    return np.stack([morph, diff], axis=0).astype(np.float32)


@dataclass
class StructuralPreprocessConfig:
    """Orchestration config for :func:`preprocess_structural_subject`."""

    output_dir: Path
    graph_config: GraphBuildConfig = field(default_factory=GraphBuildConfig)
    cache_dir: Optional[Path] = None
    overwrite: bool = False
    store_image_volumes: bool = True
    # Downsample stored image_volumes / dk_label_volume for image-domain MHA (e.g. 64³).
    # Node features are still aggregated from full-resolution ``label_vol``.
    image_volume_size: Optional[tuple[int, int, int]] = None
    registration_method: str = "nilearn_resample"
    prs_by_subject: Optional[dict[str, np.ndarray]] = None


def _subject_output_path(config: StructuralPreprocessConfig, subject_id: str) -> Path:
    subjects_dir = config.output_dir / "subjects"
    subjects_dir.mkdir(parents=True, exist_ok=True)
    return subjects_dir / f"{subject_id}.pt"


def preprocess_structural_subject(
    record: StructuralSubjectRecord,
    config: StructuralPreprocessConfig,
) -> dict:
    """Build one Desikan–Killiany PyG ``Data`` object and save ``subjects/{id}.pt``."""
    t0 = time.perf_counter()
    out_path = _subject_output_path(config, record.subject_id)

    if out_path.exists() and not config.overwrite:
        return {
            "subject_id": record.subject_id,
            "status": "skipped",
            "output_path": str(out_path),
            "elapsed_s": 0.0,
            "n_nodes": None,
            "n_edges": None,
        }

    try:
        label_vol = load_desikan_label_volume(record.dk_labels)
        ref_path = record.t1 if record.t1 is not None else record.dk_labels

        volumes: dict[str, np.ndarray] = {}

        if record.has_morphology_stats():
            ct_vec, sa_vec = load_aparc_stats_morphology(
                record.lh_aparc_stats,  # type: ignore[arg-type]
                record.rh_aparc_stats,  # type: ignore[arg-type]
            )
            # Inject as pseudo-volumes: constant per region via label map aggregation
            # by writing region-wise maps (faster than full 3D for stats-only path).
            ct_map = np.zeros_like(label_vol, dtype=np.float32)
            sa_map = np.zeros_like(label_vol, dtype=np.float32)
            id_to_idx = {int(lab): i for i, lab in enumerate(DK_LABEL_IDS)}
            for lab_id, idx in id_to_idx.items():
                mask = label_vol == lab_id
                if mask.any():
                    ct_map[mask] = ct_vec[idx]
                    sa_map[mask] = sa_vec[idx]
            volumes["ct"] = ct_map
            volumes["sa"] = sa_map
        else:
            volumes["ct"] = _resample_to_reference(
                record.ct, ref_path, config.cache_dir, method=config.registration_method  # type: ignore[arg-type]
            )
            volumes["sa"] = _resample_to_reference(
                record.sa, ref_path, config.cache_dir, method=config.registration_method  # type: ignore[arg-type]
            )

        fa_vol = _resample_to_reference(
            record.fa, ref_path, config.cache_dir, method=config.registration_method  # type: ignore[arg-type]
        )
        md_vol = _resample_to_reference(
            record.md, ref_path, config.cache_dir, method=config.registration_method  # type: ignore[arg-type]
        )
        volumes["fa"] = fa_vol
        volumes["md"] = md_vol

        ad_vol: Optional[np.ndarray] = None
        rd_vol: Optional[np.ndarray] = None
        if record.ad is not None:
            ad_vol = _resample_to_reference(
                record.ad, ref_path, config.cache_dir, method=config.registration_method
            )
            volumes["ad"] = ad_vol
        else:
            volumes["ad"] = fa_vol.copy()
            logger.warning("[%s] ad missing; using FA as placeholder", record.subject_id)
        if record.rd is not None:
            rd_vol = _resample_to_reference(
                record.rd, ref_path, config.cache_dir, method=config.registration_method
            )
            volumes["rd"] = rd_vol
        else:
            volumes["rd"] = md_vol.copy()
            logger.warning("[%s] rd missing; using MD as placeholder", record.subject_id)

        if record.t1 is not None:
            volumes["t1"] = _resample_to_reference(
                record.t1, ref_path, config.cache_dir, method=config.registration_method
            )
        if record.t2_flair is not None:
            volumes["t2_flair"] = _resample_to_reference(
                record.t2_flair, ref_path, config.cache_dir, method=config.registration_method
            )

        node_feats = extract_structural_node_features(
            volumes, label_vol, config.graph_config.structural
        )
        adjacency = build_desikan_adjacency(label_vol)

        image_volumes: Optional[dict[str, np.ndarray]] = None
        if config.store_image_volumes:
            t1_arr = volumes.get("t1")
            flair_arr = volumes.get("t2_flair")
            stacked = _composite_image_volumes(
                t1_arr, flair_arr, fa_vol, md_vol, ad_vol, rd_vol
            )
            image_volumes = {"stacked": stacked}

        data = structural_to_pyg_data(
            node_feats,
            adjacency,
            config.graph_config,
            metadata={
                "subject_id": record.subject_id,
                "family_id": record.family_id,
                "twin_id": record.twin_id,
                "zygosity": record.zygosity,
                "atlas_name": "DesikanKilliany68",
            },
            image_volumes=None,
        )
        # Override with 2-channel composite for image-domain MHA (morphology + diffusion).
        label_for_mha = label_vol.astype(np.int64)
        if config.store_image_volumes and image_volumes is not None:
            stacked = image_volumes["stacked"]
            if config.image_volume_size is not None:
                tgt = config.image_volume_size
                stacked = np.stack(
                    [
                        _downsample_3d(stacked[i], tgt, order=1)
                        for i in range(stacked.shape[0])
                    ],
                    axis=0,
                )
                label_for_mha = _downsample_3d(
                    label_for_mha.astype(np.float32), tgt, order=0
                ).astype(np.int64)
                logger.debug(
                    "[%s] downsampled image_volumes → %s for MHA",
                    record.subject_id,
                    stacked.shape,
                )
            data.image_volumes = torch.from_numpy(stacked)
        data.dk_label_volume = torch.from_numpy(label_for_mha)

        if config.prs_by_subject and record.subject_id in config.prs_by_subject:
            prs = config.prs_by_subject[record.subject_id]
            data.prs = torch.from_numpy(np.asarray(prs, dtype=np.float32)).view(1, -1)

        torch.save(data, out_path)
        elapsed = time.perf_counter() - t0
        n_edges = int(data.edge_index.size(1))
        logger.info(
            "[%s] ok | nodes=%d edges=%d t=%.2fs",
            record.subject_id,
            data.num_nodes,
            n_edges,
            elapsed,
        )
        return {
            "subject_id": record.subject_id,
            "status": "ok",
            "output_path": str(out_path),
            "elapsed_s": elapsed,
            "n_nodes": int(data.num_nodes),
            "n_edges": n_edges,
        }
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        logger.exception(
            "[%s] structural preprocessing failed after %.2fs",
            record.subject_id,
            elapsed,
        )
        return {
            "subject_id": record.subject_id,
            "status": "error",
            "output_path": str(out_path),
            "elapsed_s": elapsed,
            "n_nodes": None,
            "n_edges": None,
            "error": repr(exc),
        }


def load_prs_table(
    prs_csv: Path,
    *,
    id_column: str = "subject_id",
    value_columns: Optional[list[str]] = None,
    strip_prefix: str = "",
) -> dict[str, np.ndarray]:
    """Load PRS vectors keyed by ``subject_id`` for attachment to ``Data.prs``."""
    import pandas as pd

    df = pd.read_csv(prs_csv, sep=None, engine="python")
    if id_column not in df.columns:
        raise KeyError(f"PRS file missing id column {id_column!r}")
    if value_columns is None:
        value_columns = [
            c
            for c in df.columns
            if c != id_column and pd.api.types.is_numeric_dtype(df[c])
        ]
    if not value_columns:
        raise ValueError("No numeric PRS columns found")

    out: dict[str, np.ndarray] = {}
    for _, row in df.iterrows():
        sid = str(row[id_column]).strip()
        if strip_prefix and sid.startswith(strip_prefix):
            sid = sid[len(strip_prefix) :]
        vec = row[value_columns].to_numpy(dtype=np.float32)
        out[sid] = vec
    return out
