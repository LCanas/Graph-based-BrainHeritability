"""FreeSurfer Desikan–Killiany cortical parcellation (68 gyral/sulcal nodes).

The Desikan–Killiany atlas divides each hemisphere's pial surface into 34
anatomically named regions (``?h.aparc.annot``).  Together, left + right yield
**68 cortical nodes** — the standard structural connectomics resolution for
heritability mapping in twin cohorts (Blokland et al., 2012; Rimol et al., 2010).

Unlike functional Schaefer parcels (defined by resting-state co-activation),
DK regions follow **sulcal/gyral geometry** anchored to individual anatomy
after FreeSurfer surface reconstruction, preserving subject-specific cortical
shape dynamics that thickness and area metrics encode directly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# FreeSurfer aparc label IDs for the 34 cortical regions per hemisphere.
# Even IDs 1000–1034 (lh) and 2000–2034 (rh); see FreeSurferColorLUT.txt.
DK_NUM_CORTICAL_REGIONS = 68
DK_NUM_HEMISPHERE_REGIONS = 34

# Canonical region order: left hemisphere (34) then right (34).
DK_REGION_NAMES: tuple[str, ...] = (
    "ctx-lh-bankssts",
    "ctx-lh-caudalanteriorcingulate",
    "ctx-lh-caudalmiddlefrontal",
    "ctx-lh-cuneus",
    "ctx-lh-entorhinal",
    "ctx-lh-fusiform",
    "ctx-lh-inferiorparietal",
    "ctx-lh-inferiortemporal",
    "ctx-lh-isthmuscingulate",
    "ctx-lh-lateraloccipital",
    "ctx-lh-lateralorbitofrontal",
    "ctx-lh-lingual",
    "ctx-lh-medialorbitofrontal",
    "ctx-lh-middletemporal",
    "ctx-lh-parahippocampal",
    "ctx-lh-paracentral",
    "ctx-lh-parsopercularis",
    "ctx-lh-parsorbitalis",
    "ctx-lh-parstriangularis",
    "ctx-lh-pericalcarine",
    "ctx-lh-postcentral",
    "ctx-lh-posteriorcingulate",
    "ctx-lh-precentral",
    "ctx-lh-precuneus",
    "ctx-lh-rostralanteriorcingulate",
    "ctx-lh-rostralmiddlefrontal",
    "ctx-lh-superiorfrontal",
    "ctx-lh-superiorparietal",
    "ctx-lh-superiortemporal",
    "ctx-lh-supramarginal",
    "ctx-lh-frontalpole",
    "ctx-lh-temporalpole",
    "ctx-lh-transversetemporal",
    "ctx-lh-insula",
    "ctx-rh-bankssts",
    "ctx-rh-caudalanteriorcingulate",
    "ctx-rh-caudalmiddlefrontal",
    "ctx-rh-cuneus",
    "ctx-rh-entorhinal",
    "ctx-rh-fusiform",
    "ctx-rh-inferiorparietal",
    "ctx-rh-inferiortemporal",
    "ctx-rh-isthmuscingulate",
    "ctx-rh-lateraloccipital",
    "ctx-rh-lateralorbitofrontal",
    "ctx-rh-lingual",
    "ctx-rh-medialorbitofrontal",
    "ctx-rh-middletemporal",
    "ctx-rh-parahippocampal",
    "ctx-rh-paracentral",
    "ctx-rh-parsopercularis",
    "ctx-rh-parsorbitalis",
    "ctx-rh-parstriangularis",
    "ctx-rh-pericalcarine",
    "ctx-rh-postcentral",
    "ctx-rh-posteriorcingulate",
    "ctx-rh-precentral",
    "ctx-rh-precuneus",
    "ctx-rh-rostralanteriorcingulate",
    "ctx-rh-rostralmiddlefrontal",
    "ctx-rh-superiorfrontal",
    "ctx-rh-superiorparietal",
    "ctx-rh-superiortemporal",
    "ctx-rh-supramarginal",
    "ctx-rh-frontalpole",
    "ctx-rh-temporalpole",
    "ctx-rh-transversetemporal",
    "ctx-rh-insula",
)

# FreeSurfer lookup-table IDs for the 68 cortical labels (lh 1001–1035, rh 2001–2035).
DK_LABEL_IDS: tuple[int, ...] = tuple(
    list(range(1001, 1035)) + list(range(2001, 2035))
)


@dataclass(frozen=True)
class DesikanAtlasBundle:
    """Loaded Desikan–Killiany parcellation resources for one subject."""

    subject_id: str
    label_ids: tuple[int, ...] = DK_LABEL_IDS
    region_names: tuple[str, ...] = DK_REGION_NAMES
    n_regions: int = DK_NUM_CORTICAL_REGIONS
    # Optional: 3D integer label volume in MNI152 / subject space [D, H, W].
    label_volume_path: Optional[Path] = None
    # Optional: precomputed N×N anatomical adjacency (shared across subjects).
    adjacency: Optional[np.ndarray] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if len(self.region_names) != self.n_regions:
            raise ValueError(
                f"Expected {self.n_regions} region names, got {len(self.region_names)}"
            )


def load_desikan_aparc_annot(
    freesurfer_subjects_dir: Path,
    subject_id: str,
    hemisphere: Literal["lh", "rh"] = "lh",
) -> tuple[np.ndarray, list[str]]:
    """Load vertex-wise labels from FreeSurfer ``?h.aparc.annot``.

    Requires ``nibabel.freesurfer`` (ships with nibabel ≥ 3.2).

    Returns
    -------
    labels : int array, shape (n_vertices,)
    names : list of region name strings (includes 'unknown')
    """
    try:
        from nibabel.freesurfer.io import read_annot
    except ImportError as e:
        raise ImportError(
            "nibabel with FreeSurfer I/O is required for aparc.annot loading"
        ) from e

    surf_dir = Path(freesurfer_subjects_dir) / subject_id / "surf"
    annot_path = surf_dir / f"{hemisphere}.aparc.annot"
    if not annot_path.is_file():
        raise FileNotFoundError(f"Missing FreeSurfer annotation: {annot_path}")

    labels, _, names = read_annot(str(annot_path))
    return np.asarray(labels, dtype=np.int64), list(names)


def load_desikan_label_volume(
    label_nifti: Path,
    *,
    label_ids: Sequence[int] = DK_LABEL_IDS,
) -> np.ndarray:
    """Load a 3D NIfTI where voxel values are FreeSurfer DK label IDs."""
    try:
        import nibabel as nib
    except ImportError as e:
        raise ImportError("nibabel is required for NIfTI label loading") from e

    img = nib.load(str(label_nifti))
    vol = np.rint(np.asarray(img.dataobj)).astype(np.int64)
    present = set(np.unique(vol)) & set(label_ids)
    if len(present) < len(label_ids) // 2:
        logger.warning(
            "Label volume %s contains only %d / %d expected DK IDs",
            label_nifti,
            len(present),
            len(label_ids),
        )
    return vol


def build_desikan_adjacency(
    label_volume: np.ndarray,
    label_ids: Sequence[int] = DK_LABEL_IDS,
) -> np.ndarray:
    """Build symmetric N×N adjacency from shared voxel faces between DK regions.

    Two regions are adjacent if they share at least one voxel face in the 3D grid.
    This yields a **anatomically grounded** graph topology (unlike correlation
    thresholding on functional data).
    """
    n = len(label_ids)
    id_to_idx = {int(lab): i for i, lab in enumerate(label_ids)}
    adj = np.zeros((n, n), dtype=np.float32)

    # 6-connectivity face neighbours along each axis.
    shifts = [
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
    ]
    for dz, dy, dx in shifts:
        rolled = np.roll(label_volume, shift=(dz, dy, dx), axis=(0, 1, 2))
        mask = label_volume != rolled
        mask &= label_volume > 0
        mask &= rolled > 0
        for lab_a, lab_b in zip(label_volume[mask].ravel(), rolled[mask].ravel()):
            ia = id_to_idx.get(int(lab_a))
            ib = id_to_idx.get(int(lab_b))
            if ia is not None and ib is not None and ia != ib:
                adj[ia, ib] = 1.0
                adj[ib, ia] = 1.0

    np.fill_diagonal(adj, 0.0)
    return adj


def load_desikan_atlas(
    subject_id: str,
    *,
    label_nifti: Optional[Path] = None,
    freesurfer_subjects_dir: Optional[Path] = None,
    build_adjacency: bool = True,
) -> DesikanAtlasBundle:
    """Load Desikan–Killiany resources for structural graph construction.

    Prefer ``label_nifti`` (aparc+aseg or DK cortical mask in MNI152).  If only
    FreeSurfer surfaces are available, pass ``freesurfer_subjects_dir`` and build
    the label volume offline with ``mri_surf2vol`` or similar.
    """
    adjacency: Optional[np.ndarray] = None
    label_path: Optional[Path] = None

    if label_nifti is not None:
        label_path = Path(label_nifti).expanduser().resolve()
        if build_adjacency:
            vol = load_desikan_label_volume(label_path)
            adjacency = build_desikan_adjacency(vol)

    if freesurfer_subjects_dir is not None:
        fs_dir = Path(freesurfer_subjects_dir).expanduser()
        for hemi in ("lh", "rh"):
            surf = fs_dir / subject_id / "surf" / f"{hemi}.aparc.annot"
            if surf.is_file():
                logger.debug("Found %s for subject %s", surf, subject_id)

    return DesikanAtlasBundle(
        subject_id=subject_id,
        label_volume_path=label_path,
        adjacency=adjacency,
    )
