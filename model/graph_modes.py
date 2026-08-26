"""Optional graph transforms: line-graph branch and learnable edge weights."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import scatter


def build_line_graph(
    edge_index: Tensor,
    num_nodes: int,
) -> tuple[Tensor, Tensor]:
    """Build line graph L(G): nodes = original edges, edges = shared endpoints.

    Returns
    -------
    line_edge_index
        [2, E_line]
    orig_edge_index
        [2, E] mapping line-node id -> (src, dst) in original graph
    """
    src, dst = edge_index[0], edge_index[1]
    n_edges = edge_index.size(1)
    if n_edges == 0:
        return edge_index.new_zeros(2, 0), edge_index

    # Adjacency list of edges incident to each node.
    node_to_edges: list[list[int]] = [[] for _ in range(num_nodes)]
    for e_idx in range(n_edges):
        u, v = int(src[e_idx].item()), int(dst[e_idx].item())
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
        return edge_index.new_zeros(2, 0), edge_index
    line_edge_index = torch.tensor([line_src, line_dst], dtype=torch.long, device=edge_index.device)
    return line_edge_index, edge_index


class LineGraphEncoder(nn.Module):
    """Message passing on line-graph nodes, scatter-mean back to region nodes."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Tensor,
    ) -> Tensor:
        num_nodes = x.size(0)
        line_ei, orig_ei = build_line_graph(edge_index, num_nodes)
        if line_ei.size(1) == 0:
            return x.new_zeros(num_nodes, self.lin2.out_features)

        src, dst = orig_ei[0], orig_ei[1]
        edge_feat = (x[src] + x[dst]) * 0.5
        h = F.relu(self.lin1(edge_feat))
        if line_ei.size(1) > 0:
            row, col = line_ei
            agg = scatter(h[col], row, dim=0, dim_size=edge_feat.size(0), reduce="mean")
            h = h + agg
        h = self.lin2(h)
        out = scatter(h, src, dim=0, dim_size=num_nodes, reduce="mean")
        out = out + scatter(h, dst, dim=0, dim_size=num_nodes, reduce="mean")
        return out * 0.5


class LearnableEdgeWeight(nn.Module):
    """Compute per-edge scalar weights from node features (+ optional static attr)."""

    def __init__(
        self,
        node_dim: int,
        use_static_edge_attr: bool = True,
        *,
        support_virtual_edges: bool = False,
    ):
        super().__init__()
        struct_in = node_dim * 2 + (1 if use_static_edge_attr else 0)
        self.mlp = nn.Sequential(
            nn.Linear(struct_in, node_dim),
            nn.ReLU(),
            nn.Linear(node_dim, 1),
        )
        self.virtual_mlp: Optional[nn.Sequential] = None
        if support_virtual_edges:
            virtual_in = node_dim * 2
            self.virtual_mlp = nn.Sequential(
                nn.Linear(virtual_in, node_dim),
                nn.ReLU(),
                nn.Linear(node_dim, 1),
            )
            # Neutral Xavier layout so sigmoid(logit) ≈ 0.5 early in training;
            # virtual (non-spatial) links must not dominate structural gradients.
            self._init_virtual_neutral()
        self.use_static_edge_attr = use_static_edge_attr
        self.last_edge_weights: Optional[Tensor] = None

    def _init_virtual_neutral(self) -> None:
        if self.virtual_mlp is None:
            return
        for mod in self.virtual_mlp:
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        # Zero the final projection so initial logits ≈ 0 → sigmoid ≈ 0.5.
        last = self.virtual_mlp[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            if last.bias is not None:
                nn.init.zeros_(last.bias)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        edge_type: Optional[Tensor] = None,
    ) -> Tensor:
        src, dst = edge_index[0], edge_index[1]
        n_edges = edge_index.size(1)
        weights = torch.zeros(n_edges, device=x.device, dtype=x.dtype)

        if edge_type is None:
            parts = [x[src], x[dst]]
            if self.use_static_edge_attr:
                if edge_attr is None:
                    static = torch.ones(n_edges, 1, device=x.device, dtype=x.dtype)
                else:
                    static = edge_attr.view(-1, 1).to(dtype=x.dtype, device=x.device)
                parts.append(static)
            logits = self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)
            weights = torch.sigmoid(logits)
            if edge_attr is not None:
                weights = weights * edge_attr.view(-1).abs()
            self.last_edge_weights = weights.detach()
            return weights

        struct_mask = edge_type == 0
        virtual_mask = edge_type == 1

        if struct_mask.any():
            idx = struct_mask.nonzero(as_tuple=False).view(-1)
            parts = [x[src[idx]], x[dst[idx]]]
            if self.use_static_edge_attr:
                if edge_attr is None:
                    static = torch.ones(idx.size(0), 1, device=x.device, dtype=x.dtype)
                else:
                    static = edge_attr[idx].view(-1, 1).to(dtype=x.dtype, device=x.device)
                parts.append(static)
            logits = self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)
            w = torch.sigmoid(logits)
            if edge_attr is not None:
                w = w * edge_attr[idx].view(-1).abs()
            weights[idx] = w

        if virtual_mask.any():
            if self.virtual_mlp is None:
                idx = virtual_mask.nonzero(as_tuple=False).view(-1)
                parts = [x[src[idx]], x[dst[idx]]]
                if self.use_static_edge_attr:
                    if edge_attr is None:
                        static = torch.ones(idx.size(0), 1, device=x.device, dtype=x.dtype)
                    else:
                        static = edge_attr[idx].view(-1, 1).to(dtype=x.dtype, device=x.device)
                    parts.append(static)
                logits = self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)
                weights[idx] = torch.sigmoid(logits)
            else:
                idx = virtual_mask.nonzero(as_tuple=False).view(-1)
                feat = torch.cat([x[src[idx]], x[dst[idx]]], dim=-1)
                logits = self.virtual_mlp(feat).squeeze(-1)
                weights[idx] = torch.sigmoid(logits)

        self.last_edge_weights = weights.detach()
        return weights


class LearnableEdgeConv(MessagePassing):
    """Message passing with learnable edge weights (wraps scalar edge gating)."""

    def __init__(self, in_channels: int, out_channels: int, use_static_edge_attr: bool = True):
        super().__init__(aggr="add")
        self.lin = nn.Linear(in_channels, out_channels)
        self.edge_weight_module = LearnableEdgeWeight(in_channels, use_static_edge_attr)
        self.last_edge_weights: Optional[Tensor] = None

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        x = self.lin(x)
        ew = self.edge_weight_module(x, edge_index, edge_weight)
        self.last_edge_weights = self.edge_weight_module.last_edge_weights
        return self.propagate(edge_index, x=x, edge_weight=ew)

    def message(self, x_j: Tensor, edge_weight: Tensor) -> Tensor:
        return edge_weight.view(-1, 1) * x_j
