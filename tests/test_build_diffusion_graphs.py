from pathlib import Path

import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from src.data.build_diffusion_graphs import (
    CLINICAL_FIELDS,
    N_TRACTS,
    anatomical_fallback_edges,
    bidirectional_edge_index,
    build_pair_and_singleton_tables,
    canonical_subject_id,
    discover_tract_columns,
    graphs_for_fold,
)


def _tract_names() -> list[str]:
    names: list[str] = []
    for index in range(21):
        names.extend((f"Tract {index} (left)", f"Tract {index} (right)"))
    names.extend(
        [
            "Body of corpus callosum on FA skeleton",
            "Fornix on FA skeleton",
            "Genu of corpus callosum",
            "Middle cerebellar peduncle on FA skeleton",
            "Pontine crossing tract on FA skeleton",
            "Splenium of corpus callosum on FA skeleton",
        ]
    )
    assert len(names) == N_TRACTS
    return names


def test_discover_tract_columns_aligns_fa_and_md() -> None:
    names = _tract_names()
    columns = ["subj_id", *[f"FA: {n}" for n in names], *[f"MD: {n}" for n in names]]
    found, fa_columns, md_columns = discover_tract_columns(columns)
    assert found == names
    assert fa_columns[0] == f"FA: {names[0]}"
    assert md_columns[-1] == f"MD: {names[-1]}"


def test_discover_tract_columns_rejects_mismatch() -> None:
    names = _tract_names()
    columns = [*[f"FA: {n}" for n in names], *[f"MD: {n}" for n in names[:-1]]]
    with pytest.raises(ValueError, match="FA/MD tract mismatch"):
        discover_tract_columns(columns)


def test_fallback_topology_and_virtual_edges_are_bidirectional() -> None:
    structural = anatomical_fallback_edges(_tract_names())
    edge_index, edge_type, edge_attr = bidirectional_edge_index(
        structural, len(CLINICAL_FIELDS)
    )
    expected_virtual = 2 * N_TRACTS * len(CLINICAL_FIELDS)
    assert int((edge_type == 1).sum()) == expected_virtual
    assert edge_index.shape[1] == 2 * len(structural) + expected_virtual
    assert torch.all(edge_attr == 1)
    directed = set(map(tuple, edge_index.t().tolist()))
    assert all((target, source) in directed for source, target in directed)


def test_pair_assignment_keeps_family_together(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "subj_id": [11, 12, 21, 22, 31],
            "family": [1, 1, 2, 2, 3],
        }
    )
    reference = tmp_path / "pairs.csv"
    pd.DataFrame(
        {
            "subject_a": [
                canonical_subject_id(11),
                canonical_subject_id(21),
            ],
            "subject_b": [
                canonical_subject_id(12),
                canonical_subject_id(22),
            ],
            "zygosity": ["MZ", "DZ"],
        }
    ).to_csv(reference, index=False)
    pairs, singletons, membership = build_pair_and_singleton_tables(
        frame, reference, n_splits=2, seed=42
    )
    assert len(pairs) == 2
    assert len(singletons) == 1
    assert set(pairs["zygosity"]) == {"MZ", "DZ"}
    assert membership.groupby("family_id")["fold"].nunique().max() == 1


def test_graphs_for_fold_selects_active_imputation() -> None:
    graph = Data(
        x=torch.zeros(3, 2),
        x_by_fold=torch.stack(
            (torch.ones(3, 2), torch.full((3, 2), 2.0))
        ),
    )
    selected = graphs_for_fold([graph], 1)
    assert torch.all(selected[0].x == 2)
    assert torch.all(graph.x == 0)
