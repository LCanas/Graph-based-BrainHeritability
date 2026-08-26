"""TwinBrainDataset loader and triplet collator for Desikan–Killiany structural graphs.

Usage
-----
    from training_routine.datasets import TwinBrainDataset, make_triplet_collate_fn

    ds = TwinBrainDataset("data/brainweb_synthetic/cohort", include_zygosities={"MZ", "DZ"})
    collate = make_triplet_collate_fn(ds, train_indices=list(range(len(ds))))
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Callable, Literal, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

from model.gnn_predictor import TwinBatch
from src.analysis.splits import TripletNegativeSampler
from src.data.clinical_codebook import ClinicalCodebook, load_clinical_codebook
from src.data.covariates import (
    CovariateNormalizer,
    attach_covariates_to_data,
    build_covariate_vector,
    covariate_dim,
)
from src.data.registry import resolve_subject_registry_row, load_registry_index
from src.preprocessing.comorbidity_graph import (
    ComorbidityNormalizer,
    apply_comorbidity_mode,
)
from src.data.triplet_sampler import AgeMatchedTripletNegativeSampler

logger = logging.getLogger(__name__)

ComorbMode = Literal["off", "late_fusion", "graph_integrated"]


def _load_modality_x(subjects_dir: str | Path, subject_id: str) -> Tensor:
    """Load a subject's PyG ``Data.x`` from ``subjects_dir/{subject_id}.pt``."""
    path = Path(subjects_dir) / f"{subject_id}.pt"
    if not path.is_file():
        raise RuntimeError(
            f"Missing modality graph for subject_id={subject_id!r} under {subjects_dir}"
        )
    data = torch.load(path, map_location="cpu", weights_only=False)
    if not hasattr(data, "x") or data.x is None:
        raise RuntimeError(f"Graph at {path} has no node feature tensor x")
    return data.x.detach().float().cpu()


def _stack_pair_tokens(
    ids: Sequence[str],
    struct_dir: str | Path,
    tract_dir: str | Path,
    num_struct: int = 68,
    num_tract: int = 48,
) -> tuple[Tensor, Tensor]:
    """Stack per-subject structural and tract node features into ``[B, N, F]``.

    Structural tensors are sliced to the first ``num_struct`` nodes (CT/SA);
    tract tensors to the first ``num_tract`` nodes (FA/MD) so comorbidity
    clinical nodes never enter the cross-attention sequence.
    """
    struct_dir = Path(struct_dir)
    tract_dir = Path(tract_dir)
    struct_list: list[Tensor] = []
    tract_list: list[Tensor] = []
    for sid in ids:
        sx = _load_modality_x(struct_dir, sid)
        tx = _load_modality_x(tract_dir, sid)
        if sx.size(0) < num_struct:
            raise RuntimeError(
                f"Structural graph for {sid!r} has {sx.size(0)} nodes; "
                f"need >= {num_struct}"
            )
        if tx.size(0) < num_tract:
            raise RuntimeError(
                f"Tract graph for {sid!r} has {tx.size(0)} nodes; "
                f"need >= {num_tract}"
            )
        struct_list.append(sx[:num_struct].contiguous())
        tract_list.append(tx[:num_tract].contiguous())
    return torch.stack(struct_list, dim=0), torch.stack(tract_list, dim=0)


def zygosity_class_label(zygosity: str) -> int:
    """MZ → 1, DZ → 0, else −1 (ignore in CE)."""
    z = str(zygosity).upper()
    if z == "MZ":
        return 1
    if z == "DZ":
        return 0
    return -1


def kinship_class_label(zygosity: str) -> int:
    """Real twin (MZ/DZ) → 1, shuffled UNREL → 0."""
    z = str(zygosity).upper()
    if z == "UNREL":
        return 0
    if z in {"MZ", "DZ"}:
        return 1
    return -1


class TwinBrainDataset(Dataset):
    """Serves (Twin A graph, Twin B graph, label, metadata) tuples."""

    def __init__(
        self,
        root: str | Path,
        pairs_csv: str = "pairs.csv",
        subject_subdir: str = "subjects",
        include_zygosities: Optional[set[str]] = None,
        preload: bool = True,
        pairs_df: Optional[pd.DataFrame] = None,
        *,
        channel_slice: Optional[slice] = None,
        registry_path: Optional[Path | str] = None,
        clinical_codebook_path: Optional[Path | str] = None,
        covariate_fields: Optional[tuple[str, ...]] = None,
        covariate_normalizer: Optional[CovariateNormalizer] = None,
        use_comorbidity_nodes: bool = False,
        comorb_mode: ComorbMode = "off",
        comorbidity_normalizer: Optional[ComorbidityNormalizer] = None,
        enable_cross_attention: bool = False,
        structural_data_root: Optional[Path | str] = None,
        tract_data_root: Optional[Path | str] = None,
    ):
        super().__init__()
        self.root = Path(root).expanduser()
        self.subjects_dir = self.root / subject_subdir
        self.channel_slice = channel_slice
        self.covariate_fields = covariate_fields
        self.covariate_normalizer = covariate_normalizer
        self.comorbidity_normalizer = comorbidity_normalizer
        self.enable_cross_attention = bool(enable_cross_attention)
        # Resolve mode: legacy flag maps to graph_integrated.
        mode: ComorbMode = comorb_mode
        if use_comorbidity_nodes and mode == "off":
            mode = "graph_integrated"
        self.comorb_mode: ComorbMode = mode
        self.use_comorbidity_nodes = mode == "graph_integrated"
        self._registry_index: dict[str, pd.Series] | None = None
        self._codebook: ClinicalCodebook | None = None
        needs_registry = bool(
            (covariate_fields and registry_path is not None) or mode != "off"
        )
        if needs_registry:
            if registry_path is None:
                raise ValueError(f"comorb_mode={mode!r} requires registry_path")
            self._registry_index = load_registry_index(registry_path)
            if clinical_codebook_path is not None and covariate_fields:
                self._codebook = load_clinical_codebook(clinical_codebook_path)

        if pairs_df is not None:
            df = pairs_df.copy()
        else:
            pairs_path = self.root / pairs_csv
            if not pairs_path.exists():
                raise FileNotFoundError(f"Pairs file not found: {pairs_path}")
            df = pd.read_csv(pairs_path)
        # Diffusion staging files use the explicit subj_1/subj_2 schema. Map
        # aliases into the canonical in-memory contract used below.
        if "subject_a" not in df.columns and "subj_1" in df.columns:
            df["subject_a"] = df["subj_1"]
        if "subject_b" not in df.columns and "subj_2" in df.columns:
            df["subject_b"] = df["subj_2"]
        if "label" not in df.columns and "zygosity" in df.columns:
            zyg = df["zygosity"].astype(str).str.upper()
            df["label"] = np.where(zyg == "MZ", 0, 1)
        required_pair_columns = {
            "family_id",
            "subject_a",
            "subject_b",
            "zygosity",
            "label",
        }
        missing_pair_columns = required_pair_columns - set(df.columns)
        if missing_pair_columns:
            raise ValueError(
                f"Pairs table missing required columns: {sorted(missing_pair_columns)}"
            )
        if not self.subjects_dir.is_dir():
            raise FileNotFoundError(f"Subjects dir not found: {self.subjects_dir}")
        if include_zygosities is not None:
            df = df[df["zygosity"].isin(include_zygosities)].reset_index(drop=True)
        n_before = len(df)
        df = self._drop_pairs_missing_subjects(df, self.subjects_dir)
        if len(df) < n_before:
            logger.warning(
                "Dropped %d pairs with missing subject .pt files (%d remaining)",
                n_before - len(df),
                len(df),
            )

        # Dual-modality overlap filter (skipped entirely when flag is False).
        self.structural_subjects_dir: Path | None = None
        self.tract_subjects_dir: Path | None = None
        if self.enable_cross_attention:
            if structural_data_root is None or tract_data_root is None:
                raise ValueError(
                    "enable_cross_attention=True requires both "
                    "structural_data_root and tract_data_root"
                )
            struct_root = Path(structural_data_root).expanduser()
            tract_root = Path(tract_data_root).expanduser()
            self.structural_subjects_dir = struct_root / subject_subdir
            self.tract_subjects_dir = tract_root / subject_subdir
            if not self.structural_subjects_dir.is_dir():
                raise FileNotFoundError(
                    f"Structural subjects dir not found: {self.structural_subjects_dir}"
                )
            if not self.tract_subjects_dir.is_dir():
                raise FileNotFoundError(
                    f"Tract subjects dir not found: {self.tract_subjects_dir}"
                )
            n_before_xa = len(df)
            df = self._drop_pairs_missing_dual_modality(
                df, self.structural_subjects_dir, self.tract_subjects_dir
            )
            n_dropped_xa = n_before_xa - len(df)
            logger.info(
                "Cross-attention overlap filter: excluded %d pairs "
                "(%d remaining with both modalities)",
                n_dropped_xa,
                len(df),
            )

        if mode != "off" and self._registry_index is not None:
            n_before_reg = len(df)
            df = self._drop_pairs_missing_registry(df, self._registry_index)
            if len(df) < n_before_reg:
                logger.warning(
                    "Dropped %d pairs with subjects missing from clinical registry "
                    "(comorb_mode=%s; %d remaining)",
                    n_before_reg - len(df),
                    mode,
                    len(df),
                )
        self.pairs_df = df
        self.pairs = df.to_dict(orient="records")

        self._cache: dict[str, Data] = {}
        self.active_fold: int | None = None
        if preload:
            logger.info("Preloading %d pairs into RAM", len(self.pairs))
            for record in self.pairs:
                for sid in (record["subject_a"], record["subject_b"]):
                    if sid not in self._cache:
                        self._cache[sid] = self._load_subject(sid)

        logger.info(
            "TwinBrainDataset initialised: root=%s, n_pairs=%d, preload=%s, "
            "comorb_mode=%s, enable_cross_attention=%s",
            self.root,
            len(self.pairs),
            preload,
            self.comorb_mode,
            self.enable_cross_attention,
        )

    @staticmethod
    def _drop_pairs_missing_subjects(
        df: pd.DataFrame,
        subjects_dir: Path,
    ) -> pd.DataFrame:
        """Remove pairs where either twin has no on-disk graph file."""

        def _both_present(row: pd.Series) -> bool:
            for col in ("subject_a", "subject_b"):
                path = subjects_dir / f"{row[col]}.pt"
                if not path.is_file() or path.stat().st_size < 1:
                    return False
            return True

        mask = df.apply(_both_present, axis=1)
        return df.loc[mask].reset_index(drop=True)

    @staticmethod
    def _drop_pairs_missing_dual_modality(
        df: pd.DataFrame,
        structural_subjects_dir: Path,
        tract_subjects_dir: Path,
    ) -> pd.DataFrame:
        """Keep pairs whose twins exist in *both* structural and tract subject dirs."""

        def _both_modalities(row: pd.Series) -> bool:
            for col in ("subject_a", "subject_b"):
                sid = row[col]
                sp = structural_subjects_dir / f"{sid}.pt"
                tp = tract_subjects_dir / f"{sid}.pt"
                if not sp.is_file() or sp.stat().st_size < 1:
                    return False
                if not tp.is_file() or tp.stat().st_size < 1:
                    return False
            return True

        mask = df.apply(_both_modalities, axis=1)
        return df.loc[mask].reset_index(drop=True)

    @staticmethod
    def _drop_pairs_missing_registry(
        df: pd.DataFrame,
        registry_index: dict[str, pd.Series],
    ) -> pd.DataFrame:
        """Remove pairs where either subject has no clinical registry phenotype row.

        Prefer dropping incomplete UNREL/controls over zero-filling comorbidities
        (unknown must not be treated as absence of disease).
        """

        def _both_in_registry(row: pd.Series) -> bool:
            for col in ("subject_a", "subject_b"):
                if resolve_subject_registry_row(str(row[col]), registry_index) is None:
                    return False
            return True

        mask = df.apply(_both_in_registry, axis=1)
        return df.loc[mask].reset_index(drop=True)

    def _apply_channel_slice(self, data: Data) -> Data:
        if self.channel_slice is not None and hasattr(data, "x") and data.x is not None:
            data = data.clone()
            data.x = data.x[:, self.channel_slice].clone()
        return data

    def _attach_covariates(self, data: Data, subject_id: str) -> Data:
        if (
            self.covariate_fields is None
            or self._registry_index is None
            or self._codebook is None
        ):
            return data
        row = resolve_subject_registry_row(subject_id, self._registry_index)
        if row is None:
            dim = covariate_dim(self.covariate_fields)
            vec = np.zeros(dim, dtype=np.float32)
        else:
            raw = build_covariate_vector(row, self._codebook, self.covariate_fields)
            if self.covariate_normalizer is not None:
                raw = self.covariate_normalizer.transform(raw)
            else:
                raw = np.nan_to_num(raw, nan=0.0).astype(np.float32)
            vec = raw
        return attach_covariates_to_data(data, vec)

    def _apply_comorbidity_if_enabled(self, data: Data, subject_id: str) -> Data:
        if self.comorb_mode == "off":
            return data
        if self._registry_index is None:
            raise RuntimeError(
                f"comorb_mode={self.comorb_mode!r} but registry index is missing"
            )
        row = resolve_subject_registry_row(subject_id, self._registry_index)
        if row is None:
            # Dataset construction should have dropped these pairs already.
            raise ValueError(
                f"No registry row for subject {subject_id}; "
                "pairs missing clinical phenotypes must be filtered before load"
            )
        return apply_comorbidity_mode(
            data, row, self.comorb_mode, normalizer=self.comorbidity_normalizer
        )

    # Backward-compatible alias used by older call sites / tests.
    def _append_comorbidity_if_enabled(self, data: Data, subject_id: str) -> Data:
        return self._apply_comorbidity_if_enabled(data, subject_id)

    def _load_subject(self, subject_id: str) -> Data:
        path = self.subjects_dir / f"{subject_id}.pt"
        if not path.exists():
            raise FileNotFoundError(f"Subject file missing: {path}")
        data = torch.load(path, weights_only=False, map_location="cpu")
        if self.active_fold is not None and hasattr(data, "x_by_fold"):
            if not 0 <= self.active_fold < int(data.x_by_fold.shape[0]):
                raise ValueError(
                    f"active_fold={self.active_fold} outside graph x_by_fold "
                    f"range [0, {data.x_by_fold.shape[0]})"
                )
            data = data.clone()
            data.x = data.x_by_fold[self.active_fold].clone()
        data = self._apply_channel_slice(data)
        data = self._apply_comorbidity_if_enabled(data, subject_id)
        data = self._attach_covariates(data, subject_id)
        return data

    def set_active_fold(self, fold: int | None) -> None:
        """Select fold-specific graph features and invalidate preloaded graphs."""
        if fold is not None and fold < 0:
            raise ValueError("fold must be non-negative or None")
        if fold != self.active_fold:
            self.active_fold = fold
            self._cache.clear()

    def get_subject(self, subject_id: str) -> Data:
        if subject_id in self._cache:
            return self._cache[subject_id]
        data = self._load_subject(subject_id)
        self._cache[subject_id] = data
        return data

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[Data, Data, dict]:
        rec = self.pairs[idx]
        a_id, b_id = rec["subject_a"], rec["subject_b"]
        data_a = self.get_subject(a_id)
        data_b = self.get_subject(b_id)
        zyg = rec["zygosity"]

        meta = {
            "family_id": rec["family_id"],
            "zygosity": zyg,
            "label": int(rec["label"]),
            "zygosity_label": zygosity_class_label(zyg),
            "kinship_label": kinship_class_label(zyg),
            "subject_a": a_id,
            "subject_b": b_id,
            "pair_index": idx,
        }
        return data_a, data_b, meta


def _extract_covariates_batch(data_list: list[Data]) -> Optional[torch.Tensor]:
    if not data_list or not hasattr(data_list[0], "covariates"):
        return None
    if data_list[0].covariates is None:
        return None
    return torch.stack([d.covariates for d in data_list], dim=0)


def twin_collate(
    samples: list[tuple[Data, Data, dict]],
    *,
    triplet_sampler: Optional[TripletNegativeSampler] = None,
    enable_cross_attention: bool = False,
    structural_subjects_dir: Optional[Path | str] = None,
    tract_subjects_dir: Optional[Path | str] = None,
    num_struct: int = 68,
    num_tract: int = 48,
) -> TwinBatch:
    """Batch Twin A/B graphs; optionally attach unrelated negative outsiders.

    When ``enable_cross_attention`` is False (default), no secondary disk I/O
    occurs and token fields remain ``None`` (single-modality baseline path).
    """
    data_a_list = [s[0] for s in samples]
    data_b_list = [s[1] for s in samples]
    metas = [s[2] for s in samples]

    batch_a = Batch.from_data_list(data_a_list)
    batch_b = Batch.from_data_list(data_b_list)
    labels = torch.tensor([m["label"] for m in metas], dtype=torch.float32)
    zygosity_labels = torch.tensor(
        [m.get("zygosity_label", zygosity_class_label(m["zygosity"])) for m in metas],
        dtype=torch.long,
    )
    kinship_labels = torch.tensor(
        [m.get("kinship_label", kinship_class_label(m["zygosity"])) for m in metas],
        dtype=torch.long,
    )

    data_neg = None
    covariates_neg = None
    neg_subject_ids: list[str] = []
    if triplet_sampler is not None:
        families = [m["family_id"] for m in metas]
        anchor_subjects = [m["subject_a"] for m in metas]
        if hasattr(triplet_sampler, "sample_batch_negatives"):
            try:
                neg_specs = triplet_sampler.sample_batch_negatives(
                    families, anchor_subjects
                )
            except TypeError:
                neg_specs = triplet_sampler.sample_batch_negatives(families)
        else:
            neg_specs = triplet_sampler.sample_batch_negatives(families)
        dataset_ref = getattr(triplet_sampler, "_dataset", None)
        neg_list: list[Data] = []
        for _row_idx, subj_id in neg_specs:
            neg_subject_ids.append(str(subj_id))
            if dataset_ref is not None:
                neg_list.append(dataset_ref.get_subject(subj_id))
            else:
                raise RuntimeError(
                    "TripletNegativeSampler requires _dataset reference; "
                    "use make_triplet_collate_fn factory."
                )
        data_neg = Batch.from_data_list(neg_list)
        covariates_neg = _extract_covariates_batch(neg_list)

    struct_tokens = tract_tokens = struct_tokens_b = tract_tokens_b = None
    struct_tokens_neg = tract_tokens_neg = None
    if enable_cross_attention:
        if structural_subjects_dir is None or tract_subjects_dir is None:
            raise RuntimeError(
                "enable_cross_attention=True requires structural_subjects_dir "
                "and tract_subjects_dir in twin_collate"
            )
        ids_a = [m["subject_a"] for m in metas]
        ids_b = [m["subject_b"] for m in metas]
        struct_tokens, tract_tokens = _stack_pair_tokens(
            ids_a,
            structural_subjects_dir,
            tract_subjects_dir,
            num_struct=num_struct,
            num_tract=num_tract,
        )
        struct_tokens_b, tract_tokens_b = _stack_pair_tokens(
            ids_b,
            structural_subjects_dir,
            tract_subjects_dir,
            num_struct=num_struct,
            num_tract=num_tract,
        )
        if neg_subject_ids:
            struct_tokens_neg, tract_tokens_neg = _stack_pair_tokens(
                neg_subject_ids,
                structural_subjects_dir,
                tract_subjects_dir,
                num_struct=num_struct,
                num_tract=num_tract,
            )

    return TwinBatch(
        data_a=batch_a,
        data_b=batch_b,
        label=labels,
        family_ids=[m["family_id"] for m in metas],
        zygosities=[m["zygosity"] for m in metas],
        data_neg=data_neg,
        covariates_a=_extract_covariates_batch(data_a_list),
        covariates_b=_extract_covariates_batch(data_b_list),
        covariates_neg=covariates_neg,
        zygosity_label=zygosity_labels,
        kinship_label=kinship_labels,
        struct_tokens=struct_tokens,
        tract_tokens=tract_tokens,
        struct_tokens_b=struct_tokens_b,
        tract_tokens_b=tract_tokens_b,
        struct_tokens_neg=struct_tokens_neg,
        tract_tokens_neg=tract_tokens_neg,
    )


def make_twin_collate_fn(
    *,
    enable_cross_attention: bool = False,
    structural_subjects_dir: Optional[Path | str] = None,
    tract_subjects_dir: Optional[Path | str] = None,
    num_struct: int = 68,
    num_tract: int = 48,
    triplet_sampler: Optional[TripletNegativeSampler] = None,
) -> Callable[[list[tuple[Data, Data, dict]]], TwinBatch]:
    """Factory returning a DataLoader-compatible collate with frozen kwargs."""
    return functools.partial(
        twin_collate,
        triplet_sampler=triplet_sampler,
        enable_cross_attention=enable_cross_attention,
        structural_subjects_dir=structural_subjects_dir,
        tract_subjects_dir=tract_subjects_dir,
        num_struct=num_struct,
        num_tract=num_tract,
    )


def make_triplet_collate_fn(
    dataset: TwinBrainDataset,
    train_indices: list[int],
    *,
    seed: int = 42,
    age_matched: bool = False,
    registry_path: Optional[Path | str] = None,
    age_tolerance_years: float = 2.0,
    enable_cross_attention: bool = False,
    structural_subjects_dir: Optional[Path | str] = None,
    tract_subjects_dir: Optional[Path | str] = None,
    num_struct: int = 68,
    num_tract: int = 48,
):
    """Collate fn that samples unrelated negatives per minibatch."""
    if age_matched:
        if registry_path is None:
            raise ValueError("age_matched=True requires registry_path")
        sampler: TripletNegativeSampler = AgeMatchedTripletNegativeSampler.from_registry(
            dataset.pairs_df,
            train_indices,
            registry_path,
            age_tolerance_years=age_tolerance_years,
            seed=seed,
        )
    else:
        sampler = TripletNegativeSampler(
            dataset.pairs_df,
            train_indices,
            seed=seed,
        )
    sampler._dataset = dataset  # type: ignore[attr-defined]

    # Prefer dataset-resolved dual-modality dirs when the flag is on.
    if enable_cross_attention:
        if structural_subjects_dir is None:
            structural_subjects_dir = getattr(dataset, "structural_subjects_dir", None)
        if tract_subjects_dir is None:
            tract_subjects_dir = getattr(dataset, "tract_subjects_dir", None)

    return make_twin_collate_fn(
        enable_cross_attention=enable_cross_attention,
        structural_subjects_dir=structural_subjects_dir,
        tract_subjects_dir=tract_subjects_dir,
        num_struct=num_struct,
        num_tract=num_tract,
        triplet_sampler=sampler,
    )


__all__ = [
    "TwinBrainDataset",
    "kinship_class_label",
    "make_triplet_collate_fn",
    "make_twin_collate_fn",
    "twin_collate",
    "zygosity_class_label",
]
