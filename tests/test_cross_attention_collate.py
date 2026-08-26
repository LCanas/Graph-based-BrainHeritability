"""Unit tests for non-destructive cross-attention collate / token stacking."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch_geometric.data import Data

from training_routine.datasets import (
    _stack_pair_tokens,
    make_twin_collate_fn,
    twin_collate,
)


def _write_graph(path: Path, n_nodes: int, feat: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = Data(
        x=torch.randn(n_nodes, feat),
        edge_index=torch.tensor([[0], [min(1, n_nodes - 1)]], dtype=torch.long),
    )
    torch.save(data, path)


def _toy_sample(sid_a: str, sid_b: str, n: int = 4, f: int = 2):
    da = Data(x=torch.randn(n, f), edge_index=torch.tensor([[0], [1]], dtype=torch.long))
    db = Data(x=torch.randn(n, f), edge_index=torch.tensor([[0], [1]], dtype=torch.long))
    meta = {
        "family_id": "F1",
        "zygosity": "MZ",
        "label": 0,
        "zygosity_label": 1,
        "kinship_label": 1,
        "subject_a": sid_a,
        "subject_b": sid_b,
        "pair_index": 0,
    }
    return da, db, meta


def test_collate_flag_false_tokens_none():
    samples = [_toy_sample("a1", "b1"), _toy_sample("a2", "b2")]
    batch = twin_collate(samples)  # default enable_cross_attention=False
    assert batch.struct_tokens is None
    assert batch.tract_tokens is None
    assert batch.struct_tokens_b is None
    assert batch.tract_tokens_b is None
    assert batch.label.shape == (2,)
    assert batch.data_a.num_graphs == 2


def test_collate_flag_true_shapes(tmp_path: Path):
    struct_dir = tmp_path / "struct" / "subjects"
    tract_dir = tmp_path / "tract" / "subjects"
    for sid in ("sA", "sB", "tA", "tB"):
        _write_graph(struct_dir / f"{sid}.pt", n_nodes=70, feat=2)
        _write_graph(tract_dir / f"{sid}.pt", n_nodes=50, feat=2)

    samples = [_toy_sample("sA", "sB"), _toy_sample("tA", "tB")]
    collate = make_twin_collate_fn(
        enable_cross_attention=True,
        structural_subjects_dir=struct_dir,
        tract_subjects_dir=tract_dir,
        num_struct=68,
        num_tract=48,
    )
    batch = collate(samples)
    assert batch.struct_tokens is not None
    assert batch.tract_tokens is not None
    assert batch.struct_tokens.shape == (2, 68, 2)
    assert batch.tract_tokens.shape == (2, 48, 2)
    assert batch.struct_tokens_b.shape == (2, 68, 2)
    assert batch.tract_tokens_b.shape == (2, 48, 2)


def test_collate_missing_subject_raises(tmp_path: Path):
    struct_dir = tmp_path / "struct" / "subjects"
    tract_dir = tmp_path / "tract" / "subjects"
    _write_graph(struct_dir / "onlyA.pt", n_nodes=68)
    _write_graph(tract_dir / "onlyA.pt", n_nodes=48)
    # Twin B missing from tract dir
    _write_graph(struct_dir / "onlyB.pt", n_nodes=68)

    samples = [_toy_sample("onlyA", "onlyB")]
    with pytest.raises(RuntimeError, match="Missing modality graph"):
        twin_collate(
            samples,
            enable_cross_attention=True,
            structural_subjects_dir=struct_dir,
            tract_subjects_dir=tract_dir,
        )


def test_stack_pair_tokens_truncates(tmp_path: Path):
    struct_dir = tmp_path / "struct"
    tract_dir = tmp_path / "tract"
    _write_graph(struct_dir / "x.pt", n_nodes=80, feat=2)
    _write_graph(tract_dir / "x.pt", n_nodes=60, feat=2)
    s, t = _stack_pair_tokens(["x"], struct_dir, tract_dir, num_struct=68, num_tract=48)
    assert s.shape == (1, 68, 2)
    assert t.shape == (1, 48, 2)
