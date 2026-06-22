"""Manifest parsing for structural Desikan–Killiany twin preprocessing."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from src.preprocessing.manifest import (
    ZYGOSITY_TO_LABEL,
    TwinPair,
    build_twin_pairs,
    pairs_to_dataframe,
)

logger = logging.getLogger(__name__)

# Twin metadata + DK label map (no fMRI ``nii_path``).
STRUCTURAL_REQUIRED = frozenset(
    {"subject_id", "family_id", "twin_id", "zygosity", "dk_labels"}
)

# At least one morphology path set OR FreeSurfer aparc.stats pair.
MORPHOLOGY_VOLUME_COLS = ("ct", "sa")
MORPHOLOGY_STATS_COLS = ("lh_aparc_stats", "rh_aparc_stats")
DIFFUSION_COLS = ("fa", "md", "ad", "rd")
IMAGE_COLS = ("t1", "t2_flair")
OPTIONAL_PATH_COLS = (
    *IMAGE_COLS,
    *MORPHOLOGY_VOLUME_COLS,
    *MORPHOLOGY_STATS_COLS,
    *DIFFUSION_COLS,
)


@dataclass(frozen=True)
class StructuralSubjectRecord:
    """One subject's structural imaging paths + twin metadata."""

    subject_id: str
    family_id: str
    twin_id: str
    zygosity: str
    dk_labels: Path
    t1: Optional[Path] = None
    t2_flair: Optional[Path] = None
    ct: Optional[Path] = None
    sa: Optional[Path] = None
    fa: Optional[Path] = None
    md: Optional[Path] = None
    ad: Optional[Path] = None
    rd: Optional[Path] = None
    lh_aparc_stats: Optional[Path] = None
    rh_aparc_stats: Optional[Path] = None

    def has_morphology_stats(self) -> bool:
        return self.lh_aparc_stats is not None and self.rh_aparc_stats is not None

    def has_morphology_volumes(self) -> bool:
        return self.ct is not None and self.sa is not None

    def validate(self) -> None:
        if not self.dk_labels.is_file():
            raise FileNotFoundError(f"[{self.subject_id}] dk_labels missing: {self.dk_labels}")
        if not self.has_morphology_stats() and not self.has_morphology_volumes():
            raise ValueError(
                f"[{self.subject_id}] need lh_aparc_stats+rh_aparc_stats or ct+sa maps"
            )
        for name in ("fa", "md"):
            p = getattr(self, name)
            if p is None or not p.is_file():
                raise FileNotFoundError(f"[{self.subject_id}] required diffusion map {name} missing")


def _optional_path(row: pd.Series, col: str) -> Optional[Path]:
    val = row.get(col)
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    if not s:
        return None
    return Path(s).expanduser()


def load_structural_manifest(manifest_csv: str | Path) -> list[StructuralSubjectRecord]:
    """Load and validate a structural cohort manifest CSV."""
    manifest_csv = Path(manifest_csv).expanduser()
    df = pd.read_csv(manifest_csv)

    missing = STRUCTURAL_REQUIRED - set(df.columns)
    if missing:
        raise ValueError(
            f"Manifest {manifest_csv} missing required columns: {sorted(missing)}"
        )

    df["zygosity"] = df["zygosity"].astype(str).str.upper().str.strip()
    bad_zyg = set(df["zygosity"]) - set(ZYGOSITY_TO_LABEL)
    if bad_zyg:
        raise ValueError(f"Unknown zygosity values: {sorted(bad_zyg)}")

    records: list[StructuralSubjectRecord] = []
    for _, row in df.iterrows():
        rec = StructuralSubjectRecord(
            subject_id=str(row["subject_id"]),
            family_id=str(row["family_id"]),
            twin_id=str(row["twin_id"]),
            zygosity=str(row["zygosity"]),
            dk_labels=_optional_path(row, "dk_labels"),  # type: ignore[arg-type]
            t1=_optional_path(row, "t1"),
            t2_flair=_optional_path(row, "t2_flair"),
            ct=_optional_path(row, "ct"),
            sa=_optional_path(row, "sa"),
            fa=_optional_path(row, "fa"),
            md=_optional_path(row, "md"),
            ad=_optional_path(row, "ad"),
            rd=_optional_path(row, "rd"),
            lh_aparc_stats=_optional_path(row, "lh_aparc_stats"),
            rh_aparc_stats=_optional_path(row, "rh_aparc_stats"),
        )
        rec.validate()
        records.append(rec)

    logger.info("Loaded %d structural records from %s", len(records), manifest_csv)
    return records


def build_structural_manifest_from_bids(
    bids_root: Path,
    twin_manifest: Path,
    *,
    subject_prefix: str = "sub-",
    freesurfer_subdir: str = "derivatives/freesurfer",
) -> list[StructuralSubjectRecord]:
    """Auto-fill structural paths from BIDS + FreeSurfer layout + twin metadata CSV.

    ``twin_manifest`` must contain ``subject_id, family_id, twin_id, zygosity``.
    Imaging paths are resolved under ``bids_root/sub-XXX/`` and
    ``bids_root/{freesurfer_subdir}/sub-XXX/``.
    """
    from src.preprocessing.bids_validator import CohortFileSpec, _scan_subject

    twin_manifest = Path(twin_manifest).expanduser()
    bids_root = Path(bids_root).expanduser()
    meta = pd.read_csv(twin_manifest)
    need = {"subject_id", "family_id", "twin_id", "zygosity"}
    if not need.issubset(meta.columns):
        raise ValueError(f"twin_manifest needs columns {need}")

    spec = CohortFileSpec(
        patterns={
            **CohortFileSpec().patterns,
            "dwi_AD": ["*AD*.nii*", "*ad*.nii*"],
            "dwi_RD": ["*RD*.nii*", "*rd*.nii*"],
        }
    )

    records: list[StructuralSubjectRecord] = []
    for _, row in meta.iterrows():
        sid = str(row["subject_id"]).strip()
        sub_dir = bids_root / sid
        if not sub_dir.is_dir() and subject_prefix and not sid.startswith(subject_prefix):
            sub_dir = bids_root / f"{subject_prefix}{sid}"
        if not sub_dir.is_dir():
            raise FileNotFoundError(f"Subject directory not found: {sub_dir}")

        scan = _scan_subject(sub_dir, spec)
        fs_name = sid if sid.startswith(subject_prefix) else f"{subject_prefix}{sid}"
        fs_dir = bids_root / freesurfer_subdir / fs_name

        dk = fs_dir / "mri" / "aparc+aseg.mgz"
        if not dk.is_file():
            for cand in (
                fs_dir / "mri" / "aparc+aseg.nii.gz",
                sub_dir / "anat" / f"{sid}_desc-aparcDK_dseg.nii.gz",
            ):
                if cand.is_file():
                    dk = cand
                    break

        lh_stats = fs_dir / "stats" / "lh.aparc.stats"
        rh_stats = fs_dir / "stats" / "rh.aparc.stats"

        from src.preprocessing.bids_validator import _find_first_match

        ad = _find_first_match(sub_dir, spec.patterns.get("dwi_AD", ["*AD*.nii*"]))
        rd = _find_first_match(sub_dir, spec.patterns.get("dwi_RD", ["*RD*.nii*"]))

        rec = StructuralSubjectRecord(
            subject_id=sid,
            family_id=str(row["family_id"]),
            twin_id=str(row["twin_id"]),
            zygosity=str(row["zygosity"]).upper(),
            dk_labels=dk,
            t1=scan.get("T1w"),
            t2_flair=scan.get("FLAIR_t2"),
            fa=scan.get("dwi_FA"),
            md=scan.get("dwi_MD"),
            ad=ad,
            rd=rd,
            lh_aparc_stats=lh_stats if lh_stats.is_file() else None,
            rh_aparc_stats=rh_stats if rh_stats.is_file() else None,
        )
        rec.validate()
        records.append(rec)

    logger.info("Built %d structural records from BIDS root %s", len(records), bids_root)
    return records


def build_structural_twin_pairs(
    records: list[StructuralSubjectRecord],
    *,
    include_unrelated: bool = False,
    unrelated_per_subject: int = 1,
    rng_seed: int = 42,
) -> list[TwinPair]:
    """Build twin pairs from structural records (reuses manifest pair logic)."""
    from src.preprocessing.manifest import SubjectRecord

    pseudo = [
        SubjectRecord(
            subject_id=r.subject_id,
            nii_path=r.dk_labels,
            family_id=r.family_id,
            twin_id=r.twin_id,
            zygosity=r.zygosity,
        )
        for r in records
    ]
    return build_twin_pairs(
        pseudo,
        include_unrelated=include_unrelated,
        unrelated_per_subject=unrelated_per_subject,
        rng_seed=rng_seed,
    )


__all__ = [
    "StructuralSubjectRecord",
    "build_structural_manifest_from_bids",
    "build_structural_twin_pairs",
    "build_twin_pairs",
    "load_structural_manifest",
    "pairs_to_dataframe",
]
