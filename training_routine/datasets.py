"""TwinBrainDataset loader and triplet collator for Desikan–Killiany structural graphs.

Usage
-----
    from training_routine.datasets import TwinBrainDataset, make_triplet_collate_fn

    ds = TwinBrainDataset("data/brainweb_synthetic/cohort", include_zygosities={"MZ", "DZ"})
    collate = make_triplet_collate_fn(ds, train_indices=list(range(len(ds))))
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

from model.gnn_predictor import TwinBatch
from src.analysis.splits import TripletNegativeSampler

logger = logging.getLogger(__name__)


class TwinBrainDataset(Dataset):
    """Serves (Twin A graph, Twin B graph, label, metadata) tuples."""

    def __init__(
        self,
        root: str | Path,
        pairs_csv: str = "pairs.csv",
        subject_subdir: str = "subjects",
        include_zygosities: Optional[set[str]] = None,
        preload: bool = True,
    ):
        super().__init__()
        self.root = Path(root).expanduser()
        self.subjects_dir = self.root / subject_subdir
        pairs_path = self.root / pairs_csv
        if not pairs_path.exists():
            raise FileNotFoundError(f"Pairs file not found: {pairs_path}")
        if not self.subjects_dir.is_dir():
            raise FileNotFoundError(f"Subjects dir not found: {self.subjects_dir}")

        df = pd.read_csv(pairs_path)
        if include_zygosities is not None:
            df = df[df["zygosity"].isin(include_zygosities)].reset_index(drop=True)
        self.pairs_df = df
        self.pairs = df.to_dict(orient="records")

        self._cache: dict[str, Data] = {}
        if preload:
            logger.info("Preloading %d pairs into RAM", len(self.pairs))
            for record in self.pairs:
                for sid in (record["subject_a"], record["subject_b"]):
                    if sid not in self._cache:
                        self._cache[sid] = self._load_subject(sid)

        logger.info(
            "TwinBrainDataset initialised: root=%s, n_pairs=%d, preload=%s",
            self.root,
            len(self.pairs),
            preload,
        )

    def _load_subject(self, subject_id: str) -> Data:
        path = self.subjects_dir / f"{subject_id}.pt"
        if not path.exists():
            raise FileNotFoundError(f"Subject file missing: {path}")
        return torch.load(path, weights_only=False, map_location="cpu")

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

        meta = {
            "family_id": rec["family_id"],
            "zygosity": rec["zygosity"],
            "label": int(rec["label"]),
            "subject_a": a_id,
            "subject_b": b_id,
            "pair_index": idx,
        }
        return data_a, data_b, meta


def twin_collate(
    samples: list[tuple[Data, Data, dict]],
    *,
    triplet_sampler: Optional[TripletNegativeSampler] = None,
) -> TwinBatch:
    """Batch Twin A/B graphs; optionally attach unrelated negative outsiders."""
    data_a_list = [s[0] for s in samples]
    data_b_list = [s[1] for s in samples]
    metas = [s[2] for s in samples]

    batch_a = Batch.from_data_list(data_a_list)
    batch_b = Batch.from_data_list(data_b_list)
    labels = torch.tensor([m["label"] for m in metas], dtype=torch.float32)

    data_neg = None
    if triplet_sampler is not None:
        families = [m["family_id"] for m in metas]
        neg_specs = triplet_sampler.sample_batch_negatives(families)
        dataset_ref = getattr(triplet_sampler, "_dataset", None)
        neg_list: list[Data] = []
        for _row_idx, subj_id in neg_specs:
            if dataset_ref is not None:
                neg_list.append(dataset_ref.get_subject(subj_id))
            else:
                raise RuntimeError(
                    "TripletNegativeSampler requires _dataset reference; "
                    "use make_triplet_collate_fn factory."
                )
        data_neg = Batch.from_data_list(neg_list)

    return TwinBatch(
        data_a=batch_a,
        data_b=batch_b,
        label=labels,
        family_ids=[m["family_id"] for m in metas],
        zygosities=[m["zygosity"] for m in metas],
        data_neg=data_neg,
    )


def make_triplet_collate_fn(
    dataset: TwinBrainDataset,
    train_indices: list[int],
    *,
    seed: int = 42,
):
    """Collate fn that samples unrelated negatives per minibatch."""
    sampler = TripletNegativeSampler(
        dataset.pairs_df,
        train_indices,
        seed=seed,
    )
    sampler._dataset = dataset 

    def _collate(samples: list[tuple[Data, Data, dict]]) -> TwinBatch:
        return twin_collate(samples, triplet_sampler=sampler)

    return _collate


__all__ = ["TwinBrainDataset", "make_triplet_collate_fn", "twin_collate"]
