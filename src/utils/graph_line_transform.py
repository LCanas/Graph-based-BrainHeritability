"""Higher-order line-graph dual with morphological covariance node features."""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.utils import scatter


def higher_order_line_node_dim(node_feat_dim: int) -> int:
    """Feature width of ``line_x`` when ``x`` has ``node_feat_dim`` channels.

    Layout: ``[x_u, x_v, x_u - x_v, x_u * x_v]`` → ``4 * F``.
    """
    return 4 * int(node_feat_dim)


def convert_to_higher_order_line_graph(
    edge_index: Tensor,
    edge_attr: Optional[Tensor] = None,
    num_nodes: Optional[int] = None,
    x: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor, Optional[Tensor], dict[str, Any]]:
    """Transform spatial graph ``G`` into its line-graph dual ``L(G)``.

    Original edges become line-nodes; two line-nodes are adjacent when the
    corresponding edges share an endpoint vertex. Line-node features encode
    *relational* morphology between endpoints rather than absolute local values.

    Returns
    -------
    line_edge_index
        ``[2, E_line]`` adjacency of the line graph.
    line_x
        ``[E, F_line]`` features for each original edge (line-node).
    line_edge_attr
        Optional attributes on line edges (mean of incident original attrs), or
        ``None``.
    meta
        Dictionary with ``num_line_nodes``, ``num_line_edges``, ``orig_edge_index``.
    """
    if edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError(f"edge_index must be [2, E], got {tuple(edge_index.shape)}")

    src, dst = edge_index[0], edge_index[1]
    n_edges = int(edge_index.size(1))
    if num_nodes is None:
        if n_edges == 0:
            num_nodes = 0 if x is None else int(x.size(0))
        else:
            num_nodes = int(max(int(src.max().item()), int(dst.max().item())) + 1)
            if x is not None:
                num_nodes = max(num_nodes, int(x.size(0)))

    device = edge_index.device
    meta: dict[str, Any] = {
        "num_line_nodes": n_edges,
        "num_line_edges": 0,
        "orig_edge_index": edge_index,
        "num_nodes": num_nodes,
    }

    if n_edges == 0:
        feat_dim = higher_order_line_node_dim(x.size(-1)) if x is not None else 1
        empty_x = (
            x.new_zeros(0, feat_dim)
            if x is not None
            else torch.ones(0, 1, device=device)
        )
        return edge_index.new_zeros(2, 0), empty_x, None, meta

    # --- line-node features -------------------------------------------------
    if x is not None:
        xu = x[src]
        xv = x[dst]
        line_x = torch.cat([xu, xv, xu - xv, xu * xv], dim=-1)
    elif edge_attr is not None:
        ea = edge_attr
        if ea.dim() == 1:
            ea = ea.view(-1, 1)
        line_x = ea.to(dtype=torch.get_default_dtype())
    else:
        line_x = torch.ones(n_edges, 1, device=device, dtype=torch.get_default_dtype())

    # --- line-graph topology (shared endpoints) -----------------------------
    # Build incidence lists; vectorised pairing within each vertex neighbourhood.
    node_to_edges: list[list[int]] = [[] for _ in range(num_nodes)]
    src_list = src.tolist()
    dst_list = dst.tolist()
    for e_idx, (u, v) in enumerate(zip(src_list, dst_list)):
        node_to_edges[u].append(e_idx)
        if v != u:
            node_to_edges[v].append(e_idx)

    line_src: list[int] = []
    line_dst: list[int] = []
    for edges_at_node in node_to_edges:
        if len(edges_at_node) < 2:
            continue
        for i, e1 in enumerate(edges_at_node):
            for e2 in edges_at_node[i + 1 :]:
                line_src.extend([e1, e2])
                line_dst.extend([e2, e1])

    if not line_src:
        line_edge_index = edge_index.new_zeros(2, 0)
        line_edge_attr: Optional[Tensor] = None
    else:
        line_edge_index = torch.tensor(
            [line_src, line_dst], dtype=torch.long, device=device
        )
        if edge_attr is not None:
            ea = edge_attr.view(n_edges, -1).to(dtype=line_x.dtype)
            # Line-edge attr = mean of the two original edge attrs.
            line_edge_attr = 0.5 * (ea[line_edge_index[0]] + ea[line_edge_index[1]])
        else:
            line_edge_attr = None

    meta["num_line_edges"] = int(line_edge_index.size(1))
    return line_edge_index, line_x, line_edge_attr, meta


class HigherOrderLineGraphEncoder(nn.Module):
    """Residual line-graph branch using covariance-style edge features."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        line_in = higher_order_line_node_dim(in_dim)
        self.lin1 = nn.Linear(line_in, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: Tensor, edge_index: Tensor, batch: Tensor) -> Tensor:
        num_nodes = x.size(0)
        line_ei, line_x, _, meta = convert_to_higher_order_line_graph(
            edge_index, num_nodes=num_nodes, x=x
        )
        if meta["num_line_nodes"] == 0:
            return x.new_zeros(num_nodes, self.lin2.out_features)

        h = F.relu(self.lin1(line_x))
        if line_ei.size(1) > 0:
            row, col = line_ei
            agg = scatter(h[col], row, dim=0, dim_size=h.size(0), reduce="mean")
            h = h + agg
        h = self.lin2(h)

        orig = meta["orig_edge_index"]
        src, dst = orig[0], orig[1]
        out = scatter(h, src, dim=0, dim_size=num_nodes, reduce="mean")
        out = out + scatter(h, dst, dim=0, dim_size=num_nodes, reduce="mean")
        return out * 0.5
