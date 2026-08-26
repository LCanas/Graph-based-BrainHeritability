"""Unit tests for heritability atlas helpers and script utilities."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from scripts.generate_heritability_atlas import (
    _fuse_cohort_maps,
    _normalize_zygosity,
    extract_topk_pool_scores,
    minmax_scale,
)
from src.models.siamese_gnn import SiameseBrainNet, SiameseConfig
from src.preprocessing.desikan_atlas import DK_LABEL_IDS
from src.utils import get_device
from src.utils.saliency import integrated_gradients_node_l2_norm
from src.utils.visualization import paint_dk_regions_to_volume


def test_minmax_scale_normal():
    raw = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    H, stats = minmax_scale(raw)
    assert H.tolist() == pytest.approx([0.0, 0.5, 1.0])
    assert stats["raw_min"] == 0.0
    assert stats["raw_max"] == 1.0


def test_minmax_scale_constant():
    raw = np.full(68, 2.5, dtype=np.float32)
    H, stats = minmax_scale(raw)
    assert np.allclose(H, 0.0)
    assert stats["raw_min"] == stats["raw_max"] == 2.5


def test_paint_dk_regions_to_volume():
    nib = pytest.importorskip("nibabel")
    labels = np.zeros((8, 8, 8), dtype=np.int16)
    labels[1:4, 1:4, 1:4] = DK_LABEL_IDS[0]
    labels[5:7, 5:7, 5:7] = DK_LABEL_IDS[1]
    values = np.zeros(68, dtype=np.float32)
    values[0] = 0.25
    values[1] = 0.75

    with tempfile.TemporaryDirectory() as td:
        lab_p = Path(td) / "aparc.nii.gz"
        out_p = Path(td) / "heritability.nii.gz"
        nib.save(nib.Nifti1Image(labels, np.eye(4)), str(lab_p))
        paint_dk_regions_to_volume(values, lab_p, out_p, fill_background=0.0)
        painted = np.asarray(nib.load(str(out_p)).dataobj, dtype=np.float32)
        assert painted[labels == DK_LABEL_IDS[0]].mean() == pytest.approx(0.25, abs=1e-4)
        assert painted[labels == DK_LABEL_IDS[1]].mean() == pytest.approx(0.75, abs=1e-4)
        assert painted[labels == 0].mean() == pytest.approx(0.0, abs=1e-4)


def test_extract_topk_pool_scores_full_node_shape():
    n = 68
    cfg = SiameseConfig(
        in_channels=2,
        hidden_channels=8,
        num_layers=1,
        pooling="topk",
        topk_ratio=0.5,
    )
    enc = SiameseBrainNet(cfg).encoder.eval()
    x = torch.randn(n, 2)
    edge_index = torch.tensor(
        [[i, (i + 1) % n] for i in range(n)],
        dtype=torch.long,
    ).T
    data = Data(x=x, edge_index=edge_index, edge_attr=torch.ones(edge_index.size(1)))
    dev = get_device("cpu", verbose=False)
    scores = extract_topk_pool_scores(enc, data, dev)
    assert scores.shape == (n,)
    assert int(np.count_nonzero(scores)) == int(n * cfg.topk_ratio)


def test_integrated_gradients_node_l2_norm_shape():
    n = 68
    cfg = SiameseConfig(
        in_channels=2,
        hidden_channels=8,
        num_layers=1,
        pooling="topk",
        topk_ratio=0.5,
    )
    model = SiameseBrainNet(cfg).eval()
    x = torch.randn(n, 2)
    edges = torch.stack(
        [
            torch.arange(n - 1, dtype=torch.long),
            torch.arange(1, n, dtype=torch.long),
        ],
        dim=0,
    )
    edge_index = torch.cat([edges, edges.flip(0)], dim=1)
    a = Data(x=x, edge_index=edge_index, edge_attr=torch.zeros(edge_index.size(1)))
    b = a.clone()
    dev = get_device("cpu", verbose=False)
    lab = torch.tensor([0.0], dtype=torch.float32)
    norms = integrated_gradients_node_l2_norm(
        model, a, b, lab, dev, n_steps=2, twin="a"
    )
    assert norms.shape == (n,)
    assert norms.dtype == np.float32
    assert np.all(norms >= 0.0)


def test_normalize_zygosity_strings_and_legacy_ints():
    assert _normalize_zygosity("MZ") == "MZ"
    assert _normalize_zygosity("mz") == "MZ"
    assert _normalize_zygosity("DZ") == "DZ"
    assert _normalize_zygosity(1) == "MZ"
    assert _normalize_zygosity(2) == "DZ"
    assert _normalize_zygosity("1") == "MZ"
    assert _normalize_zygosity("2") == "DZ"
    assert _normalize_zygosity(None) is None
    assert _normalize_zygosity("SIB") is None


def test_fuse_cohort_maps_scales_to_unit_interval():
    s = np.arange(68, dtype=np.float64)
    g = np.ones(68, dtype=np.float64)
    s_bar, g_bar, H, mm = _fuse_cohort_maps(s, g, count=1)
    assert s_bar.shape == (68,)
    assert g_bar.shape == (68,)
    assert H.shape == (68,)
    assert float(H.min()) == 0.0
    assert float(H.max()) == 1.0
    assert mm["raw_min"] <= mm["raw_max"]
