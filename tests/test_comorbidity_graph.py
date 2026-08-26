"""Tests for comorbidity graph extension, normalization, and virtual edge gating."""

from __future__ import annotations

import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from model.graph_modes import LearnableEdgeWeight
from model.gnn_predictor import SiameseConfig, build_siamese_model, resolve_comorb_mode
from src.analysis.sensitivity_strata import assign_activity_stratum, raw_ipaq_category
from src.preprocessing.comorbidity_graph import (
    N_COMORBIDITY,
    N_STRUCTURAL,
    ComorbidityNormalizer,
    append_comorbidity_nodes,
    attach_comorbidity_vector,
    clean_comorbidity_scalar,
    comorbidity_vector_from_registry_row,
)


def _minimal_structural_graph() -> Data:
    x = torch.randn(N_STRUCTURAL, 2)
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    edge_attr = torch.ones(2)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def _registry_row(**overrides) -> pd.Series:
    base = {
        "ipaqscore": 2.0,
        "smoking_years": 5.0,
        "nmorb": 1.0,
        "AnxietyStress": 0,
        "Depression": 1,
        "Migraine": 0,
        "Colonic": 0,
        "Esophagus_Stomach_Duodenum": 0,
        "Hypertension": 1,
        "CVD": 0,
    }
    base.update(overrides)
    return pd.Series(base)


def test_append_comorbidity_nodes_shape_and_virtual_edges():
    data = _minimal_structural_graph()
    out = append_comorbidity_nodes(data, _registry_row())
    assert out.x.shape[0] == N_STRUCTURAL + N_COMORBIDITY
    assert int(out.num_nodes) == N_STRUCTURAL + N_COMORBIDITY
    assert out.x.shape[1] == 2
    n_struct_edges = data.edge_index.size(1)
    n_virtual = N_COMORBIDITY * N_STRUCTURAL * 2
    assert n_virtual == 1360
    assert out.edge_index.size(1) == n_struct_edges + n_virtual
    assert int(out.edge_type.sum().item()) == n_virtual
    assert int(out.num_structural) == N_STRUCTURAL


def test_comorbidity_zscore_and_binary_cast():
    rows = [
        _registry_row(ipaqscore=1.0, smoking_years=0.0, nmorb=0.0),
        _registry_row(ipaqscore=3.0, smoking_years=10.0, nmorb=2.0),
    ]
    norm = ComorbidityNormalizer().fit(rows)
    vec = comorbidity_vector_from_registry_row(rows[0], normalizer=norm)
    assert vec.shape == (10,)
    assert float(vec[3]) in (0.0, 1.0)  # AnxietyStress
    assert float(vec[4]) in (0.0, 1.0)  # Depression
    assert clean_comorbidity_scalar(None, "Depression") == 0.0
    assert clean_comorbidity_scalar(None, "ipaqscore") == 0.0
    # Cohort z-score: mean of the two ipaq scores is 2.0 → first sample → negative.
    assert float(vec[0]) < 0.0


def test_late_fusion_attach_vector():
    data = _minimal_structural_graph()
    out = attach_comorbidity_vector(data, _registry_row())
    assert out.x.shape[0] == N_STRUCTURAL
    assert out.x_comorb.shape == (1, N_COMORBIDITY)


def test_drop_pairs_missing_registry():
    from training_routine.datasets import TwinBrainDataset

    idx = {
        "1": _registry_row(),
        "2": _registry_row(Depression=0),
    }
    df = pd.DataFrame(
        [
            {
                "family_id": "a",
                "subject_a": "1_neuro1-brain",
                "subject_b": "2_neuro1-brain",
                "zygosity": "MZ",
                "label": 0,
            },
            {
                "family_id": "b",
                "subject_a": "1_neuro1-brain",
                "subject_b": "999_neuro1-brain",
                "zygosity": "UNREL",
                "label": 1,
            },
        ]
    )
    kept = TwinBrainDataset._drop_pairs_missing_registry(df, idx)
    assert len(kept) == 1
    assert kept.iloc[0]["family_id"] == "a"


def test_late_fusion_encode_dim():
    cfg = SiameseConfig(
        in_channels=2,
        num_layers=1,
        gcn_channel_dims=(64,),
        pooling="mean",
        comorb_mode="late_fusion",
        normalize_embeddings=False,
    )
    assert resolve_comorb_mode(cfg) == "late_fusion"
    model = build_siamese_model(cfg)
    data = attach_comorbidity_vector(_minimal_structural_graph(), _registry_row())
    z = model.encode(data)
    assert z.shape[-1] == 74  # 64 + 10


def test_graph_integrated_heterogeneous_encode():
    cfg = SiameseConfig(
        in_channels=2,
        num_layers=1,
        gcn_channel_dims=(64,),
        pooling="mean",
        comorb_mode="graph_integrated",
        use_comorbidity_nodes=True,
        learnable_edges=True,
        normalize_embeddings=False,
    )
    model = build_siamese_model(cfg)
    data = append_comorbidity_nodes(_minimal_structural_graph(), _registry_row())
    z = model.encode(data)
    assert z.shape[-1] == 64


def test_dual_heads_multitask():
    cfg = SiameseConfig(
        in_channels=2,
        num_layers=1,
        gcn_channel_dims=(8,),
        pooling="mean",
        use_multitask_heads=True,
        normalize_embeddings=False,
    )
    model = build_siamese_model(cfg)
    assert model.dual_heads is not None
    assert model.dual_heads.zygosity_head.out_features == 2
    assert model.dual_heads.kinship_head.out_features == 2
    data = _minimal_structural_graph()
    z_a = model.encode(data)
    z_b = model.encode(data)
    zyg, kin = model.classify_pair(z_a, z_b)
    assert zyg.shape == (1, 2)
    assert kin.shape == (1, 2)


def test_missing_ipaq_graph_fill_not_activity_low():
    graph_val = clean_comorbidity_scalar(None, "ipaqscore")
    assert graph_val == 0.0
    assert raw_ipaq_category(None) is None
    assert assign_activity_stratum(raw_ipaq_category(None)) is None


@pytest.mark.parametrize(
    "raw,expected",
    [
        (1, "activity_low"),
        (2, "activity_moderate"),
        (3, "activity_high"),
        (None, None),
        (0, None),
        (999911.0, None),
    ],
)
def test_ipaq_stratum_mapping(raw, expected):
    assert assign_activity_stratum(raw_ipaq_category(raw)) == expected


def test_batched_comorbidity_graph_batch_vector_length():
    from torch_geometric.data import Batch

    data = _minimal_structural_graph()
    row = _registry_row(smoking_years=0.0, nmorb=0.0, Depression=0, Hypertension=0)
    graphs = [append_comorbidity_nodes(data, row) for _ in range(3)]
    batch = Batch.from_data_list(graphs)
    assert batch.x.size(0) == 3 * (N_STRUCTURAL + N_COMORBIDITY)
    assert batch.batch.size(0) == batch.x.size(0)


def test_scalar_graph_int_attr_batched_tensor():
    from src.preprocessing.comorbidity_graph import scalar_graph_int_attr

    assert scalar_graph_int_attr(torch.tensor([68, 68, 68])) == 68
    assert scalar_graph_int_attr(68) == 68
    assert scalar_graph_int_attr(None) is None


def test_virtual_edge_weights_feature_only():
    mod = LearnableEdgeWeight(
        node_dim=8, use_static_edge_attr=True, support_virtual_edges=True
    )
    x = torch.randn(78, 8)
    edge_index = torch.tensor([[0, 68], [68, 0]], dtype=torch.long)
    edge_type = torch.tensor([1, 1], dtype=torch.long)
    weights = mod(x, edge_index, edge_attr=None, edge_type=edge_type)
    assert weights.shape == (2,)
    assert torch.isfinite(weights).all()
    assert ((weights > 0) & (weights < 1)).all()


def test_virtual_edge_init_near_neutral():
    mod = LearnableEdgeWeight(
        node_dim=16, use_static_edge_attr=True, support_virtual_edges=True
    )
    x = torch.randn(78, 16)
    src = torch.arange(68)
    dst = torch.full((68,), 68)
    edge_index = torch.stack([src, dst], dim=0)
    edge_type = torch.ones(68, dtype=torch.long)
    with torch.no_grad():
        weights = mod(x, edge_index, edge_type=edge_type)
    assert weights.mean().item() == pytest.approx(0.5, abs=0.15)
