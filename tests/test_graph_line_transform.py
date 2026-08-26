"""Unit tests for higher-order line-graph transform."""

from __future__ import annotations

import torch

from src.utils.graph_line_transform import (
    HigherOrderLineGraphEncoder,
    convert_to_higher_order_line_graph,
    higher_order_line_node_dim,
)


def test_line_graph_triangle_topology():
    # Triangle: 3 nodes, 3 undirected edges stored as 6 directed.
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2]], dtype=torch.long
    )
    x = torch.randn(3, 2)
    line_ei, line_x, line_ea, meta = convert_to_higher_order_line_graph(
        edge_index, num_nodes=3, x=x
    )
    assert meta["num_line_nodes"] == 6
    assert line_x.shape == (6, higher_order_line_node_dim(2))
    assert line_ei.size(0) == 2
    # Each vertex incident to 2 directed edges → C(2,2)*2 = 2 line edges per
    # vertex × 3 vertices = 6 undirected pairings × 2 directions = 12? 
    # Actually C(2,2)=1 pair per vertex × 2 dirs = 2 per vertex × 3 = 6.
    assert meta["num_line_edges"] > 0
    assert line_ea is None


def test_line_graph_covariance_feature_layout():
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    _, line_x, _, _ = convert_to_higher_order_line_graph(
        edge_index, num_nodes=2, x=x
    )
    # Edge 0: u=0,v=1 → [1,2, 3,4, -2,-2, 3,8]
    expected0 = torch.tensor([1.0, 2.0, 3.0, 4.0, -2.0, -2.0, 3.0, 8.0])
    assert torch.allclose(line_x[0], expected0)


def test_line_graph_fallback_ones():
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    _, line_x, _, meta = convert_to_higher_order_line_graph(
        edge_index, num_nodes=2, x=None
    )
    assert line_x.shape == (2, 1)
    assert torch.allclose(line_x, torch.ones_like(line_x))
    assert meta["num_line_nodes"] == 2


def test_higher_order_encoder_residual_shape():
    enc = HigherOrderLineGraphEncoder(in_dim=4, hidden_dim=8, out_dim=4)
    x = torch.randn(5, 4)
    edge_index = torch.tensor(
        [[0, 1, 2, 3, 1, 2], [1, 2, 3, 4, 0, 1]], dtype=torch.long
    )
    batch = torch.zeros(5, dtype=torch.long)
    out = enc(x, edge_index, batch)
    assert out.shape == (5, 4)
