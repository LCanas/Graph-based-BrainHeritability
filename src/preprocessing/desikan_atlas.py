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

# Anatomical lobe membership for each of the 34 DK stems (hemisphere-agnostic).
DK_LOBE_FRONTAL = "frontal"
DK_LOBE_TEMPORAL = "temporal"
DK_LOBE_PARIETAL = "parietal"
DK_LOBE_OCCIPITAL = "occipital"
DK_LOBE_CINGULATE_INSULA = "cingulate_insula"

DK_LOBE_LABELS: dict[str, str] = {
    DK_LOBE_FRONTAL: "Frontal",
    DK_LOBE_TEMPORAL: "Temporal",
    DK_LOBE_PARIETAL: "Parietal",
    DK_LOBE_OCCIPITAL: "Occipital",
    DK_LOBE_CINGULATE_INSULA: "Cingulate / Insula",
}

DK_LOBE_COLORS: dict[str, str] = {
    DK_LOBE_FRONTAL: "#4C72B0",
    DK_LOBE_TEMPORAL: "#55A868",
    DK_LOBE_PARIETAL: "#DD8452",
    DK_LOBE_OCCIPITAL: "#8172B3",
    DK_LOBE_CINGULATE_INSULA: "#C44E52",
}

DK_STEM_TO_LOBE: dict[str, str] = {
    # Frontal
    "superiorfrontal": DK_LOBE_FRONTAL,
    "rostralmiddlefrontal": DK_LOBE_FRONTAL,
    "caudalmiddlefrontal": DK_LOBE_FRONTAL,
    "parsopercularis": DK_LOBE_FRONTAL,
    "parstriangularis": DK_LOBE_FRONTAL,
    "parsorbitalis": DK_LOBE_FRONTAL,
    "lateralorbitofrontal": DK_LOBE_FRONTAL,
    "medialorbitofrontal": DK_LOBE_FRONTAL,
    "precentral": DK_LOBE_FRONTAL,
    "paracentral": DK_LOBE_FRONTAL,
    "frontalpole": DK_LOBE_FRONTAL,
    # Temporal
    "superiortemporal": DK_LOBE_TEMPORAL,
    "middletemporal": DK_LOBE_TEMPORAL,
    "inferiortemporal": DK_LOBE_TEMPORAL,
    "bankssts": DK_LOBE_TEMPORAL,
    "fusiform": DK_LOBE_TEMPORAL,
    "transversetemporal": DK_LOBE_TEMPORAL,
    "entorhinal": DK_LOBE_TEMPORAL,
    "parahippocampal": DK_LOBE_TEMPORAL,
    "temporalpole": DK_LOBE_TEMPORAL,
    # Parietal
    "superiorparietal": DK_LOBE_PARIETAL,
    "inferiorparietal": DK_LOBE_PARIETAL,
    "supramarginal": DK_LOBE_PARIETAL,
    "postcentral": DK_LOBE_PARIETAL,
    "precuneus": DK_LOBE_PARIETAL,
    # Occipital
    "lateraloccipital": DK_LOBE_OCCIPITAL,
    "lingual": DK_LOBE_OCCIPITAL,
    "cuneus": DK_LOBE_OCCIPITAL,
    "pericalcarine": DK_LOBE_OCCIPITAL,
    # Cingulate / Insula
    "rostralanteriorcingulate": DK_LOBE_CINGULATE_INSULA,
    "caudalanteriorcingulate": DK_LOBE_CINGULATE_INSULA,
    "posteriorcingulate": DK_LOBE_CINGULATE_INSULA,
    "isthmuscingulate": DK_LOBE_CINGULATE_INSULA,
    "insula": DK_LOBE_CINGULATE_INSULA,
}

# Human-readable Desikan–Killiany labels (hemisphere-agnostic stems).
DK_STEM_DISPLAY: dict[str, str] = {
    "bankssts": "banks superior temporal sulcus",
    "caudalanteriorcingulate": "caudal anterior cingulate",
    "caudalmiddlefrontal": "caudal middle frontal",
    "cuneus": "cuneus",
    "entorhinal": "entorhinal",
    "fusiform": "fusiform",
    "inferiorparietal": "inferior parietal",
    "inferiortemporal": "inferior temporal",
    "isthmuscingulate": "isthmus cingulate",
    "lateraloccipital": "lateral occipital",
    "lateralorbitofrontal": "lateral orbitofrontal",
    "lingual": "lingual",
    "medialorbitofrontal": "medial orbitofrontal",
    "middletemporal": "middle temporal",
    "parahippocampal": "parahippocampal",
    "paracentral": "paracentral",
    "parsopercularis": "pars opercularis",
    "parsorbitalis": "pars orbitalis",
    "parstriangularis": "pars triangularis",
    "pericalcarine": "pericalcarine",
    "postcentral": "postcentral",
    "posteriorcingulate": "posterior cingulate",
    "precentral": "precentral",
    "precuneus": "precuneus",
    "rostralanteriorcingulate": "rostral anterior cingulate",
    "rostralmiddlefrontal": "rostral middle frontal",
    "superiorfrontal": "superior frontal",
    "superiorparietal": "superior parietal",
    "superiortemporal": "superior temporal",
    "supramarginal": "supramarginal",
    "frontalpole": "frontal pole",
    "temporalpole": "temporal pole",
    "transversetemporal": "transverse temporal",
    "insula": "insula",
}


def display_short_region_name(label: str) -> str:
    """``lh-superiorparietal`` → ``Left superior parietal``."""
    raw = str(label).strip()
    if raw.startswith("lh-"):
        hemi, stem = "Left", raw[3:]
    elif raw.startswith("rh-"):
        hemi, stem = "Right", raw[3:]
    elif raw.startswith("ctx-lh-"):
        hemi, stem = "Left", raw[len("ctx-lh-") :]
    elif raw.startswith("ctx-rh-"):
        hemi, stem = "Right", raw[len("ctx-rh-") :]
    else:
        stem = dk_stem_from_name(raw) or raw
        return DK_STEM_DISPLAY.get(stem, stem.replace("_", " "))
    pretty = DK_STEM_DISPLAY.get(stem, stem.replace("_", " "))
    return f"{hemi} {pretty}"


def display_edge_id(edge_id: str) -> str:
    """``lh-cuneus–rh-insula`` → ``Left cuneus – Right insula``."""
    sep = "–" if "–" in edge_id else "—" if "—" in edge_id else "-"
    parts = edge_id.split(sep)
    if len(parts) == 2:
        return f"{display_short_region_name(parts[0])} – {display_short_region_name(parts[1])}"
    return edge_id


def dk_stem_from_name(name: str) -> str | None:
    """Extract the hemisphere-agnostic stem from a DK region / short label."""
    raw = str(name).strip().lower()
    if raw.startswith("ctx-lh-"):
        return raw[len("ctx-lh-") :]
    if raw.startswith("ctx-rh-"):
        return raw[len("ctx-rh-") :]
    if raw.startswith("lh-"):
        return raw[len("lh-") :]
    if raw.startswith("rh-"):
        return raw[len("rh-") :]
    # Already a stem
    if raw in DK_STEM_TO_LOBE:
        return raw
    return None


def dk_lobe_for_region(name: str) -> str | None:
    """Map a DK full name, short label, or stem to its anatomical lobe key."""
    stem = dk_stem_from_name(name)
    if stem is None:
        return None
    return DK_STEM_TO_LOBE.get(stem)


def dk_lobe_color_for_region(name: str, *, default: str = "#94a3b8") -> str:
    """Return the lobe color for a DK region name; ``default`` if unmapped."""
    lobe = dk_lobe_for_region(name)
    if lobe is None:
        return default
    return DK_LOBE_COLORS.get(lobe, default)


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
