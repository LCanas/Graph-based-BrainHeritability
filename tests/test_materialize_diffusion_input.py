from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import Data

from model.gnn_predictor import SiameseConfig, build_siamese_model
from src.data.materialize_diffusion_input import materialize
from training_routine.datasets import TwinBrainDataset


def _graph(subject_id: str, family_id: str) -> Data:
    x_by_fold = torch.stack(
        (
            torch.ones(62, 2),
            torch.full((62, 2), 2.0),
        )
    )
    graph = Data(
        x=x_by_fold[0].clone(),
        x_by_fold=x_by_fold,
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        edge_attr=torch.ones(2),
        edge_type=torch.zeros(2, dtype=torch.long),
        node_kind=torch.cat(
            (torch.zeros(48, dtype=torch.long), torch.ones(14, dtype=torch.long))
        ),
    )
    graph.subject_id = subject_id
    graph.family_id = family_id
    graph.num_structural = 48
    graph.tract_names = [f"tract_{i}" for i in range(48)]
    graph.clinical_node_names = [f"clinical_{i}" for i in range(14)]
    return graph


def test_materialize_and_loader_fold_selection(tmp_path: Path) -> None:
    artifact = tmp_path / "dataset.pt"
    graph_a = _graph("000011_neuro1-brain", "1")
    graph_b = _graph("000012_neuro1-brain", "1")
    torch.save([graph_a, graph_b], artifact)
    pairs_source = tmp_path / "dataset_pairs.csv"
    pd.DataFrame(
        {
            "family_id": ["1"],
            "subject_a": [graph_a.subject_id],
            "subject_b": [graph_b.subject_id],
            "zygosity": ["mz"],
            "label": [0],
            "fold": [1],
        }
    ).to_csv(pairs_source, index=False)

    target = tmp_path / "pipeline"
    config = materialize(
        artifact=artifact,
        pairs_source=pairs_source,
        target_dir=target,
        num_structural=48,
        in_channels=2,
        clean=True,
    )
    assert config["num_subjects"] == 2
    assert list(pd.read_csv(target / "pairs.csv").columns) == [
        "pair_id",
        "family_id",
        "subj_1",
        "subj_2",
        "zygosity",
        "fold",
    ]

    dataset = TwinBrainDataset(target, pairs_csv="pairs.csv", preload=False)
    dataset.set_active_fold(1)
    data_a, data_b, metadata = dataset[0]
    assert torch.all(data_a.x == 2)
    assert torch.all(data_b.x == 2)
    assert metadata["zygosity"] == "MZ"


def test_preintegrated_encoder_uses_48_structural_nodes() -> None:
    cfg = SiameseConfig(
        in_channels=2,
        num_layers=1,
        gcn_channel_dims=(8,),
        pooling="mean",
        use_region_aware_conv=False,
        preintegrated_clinical_nodes=True,
        num_structural=48,
        normalize_embeddings=False,
    )
    model = build_siamese_model(cfg)
    assert model.encoder.heterogeneous_encoder is not None
    assert model.encoder.heterogeneous_encoder.num_structural == 48

    graph = _graph("000011_neuro1-brain", "1")
    graph.batch = torch.zeros(62, dtype=torch.long)
    embedding = model.encode(graph)
    assert embedding.shape == (1, 8)
