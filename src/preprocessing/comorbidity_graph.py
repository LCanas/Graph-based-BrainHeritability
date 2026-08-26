"""Clinical comorbidity features for late-fusion and graph-integrated modes.

Supports two ingestion tracks (toggled via ``comorb_mode``):
  * ``late_fusion`` — 10-D standardized vector attached as ``data.x_comorb``
  * ``graph_integrated`` — append 10 clinical nodes (68 + 10 = 78) with virtual
    bipartite edges to every structural region (1,360 directed links)
"""

from __future__ import annotations

from typing import Any, Literal, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

COMORBIDITY_CONTINUOUS = ("ipaqscore", "smoking_years", "nmorb")
COMORBIDITY_BINARY = (
    "AnxietyStress",
    "Depression",
    "Migraine",
    "Colonic",
    "Esophagus_Stomach_Duodenum",
    "Hypertension",
    "CVD",
)
COMORBIDITY_NODE_NAMES = COMORBIDITY_CONTINUOUS + COMORBIDITY_BINARY
N_STRUCTURAL = 68
N_COMORBIDITY = 10
SMOKING_SENTINELS = {999911.0, 999906.0}

ComorbMode = Literal["off", "late_fusion", "graph_integrated"]
EPS = 1e-8


def scalar_graph_int_attr(val: Any) -> int | None:
    """Coerce a per-graph int attr to scalar (PyG Batch stacks them as tensors)."""
    if val is None:
        return None
    if isinstance(val, torch.Tensor):
        if val.numel() == 0:
            return None
        return int(val.view(-1)[0].item())
    return int(val)


def _is_missing(raw: Any) -> bool:
    if raw is None:
        return True
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return True
    return not np.isfinite(val)


def clean_comorbidity_scalar(raw: Any, field: str) -> float:
    """Defensive fill: missing continuous/binary → 0.0; binary → {0.0, 1.0}."""
    if field in COMORBIDITY_BINARY:
        if _is_missing(raw):
            return 0.0
        return float(1.0 if float(raw) >= 0.5 else 0.0)
    if field == "smoking_years":
        if _is_missing(raw) or float(raw) in SMOKING_SENTINELS:
            return 0.0
        return float(raw)
    if field == "ipaqscore":
        if _is_missing(raw) or float(raw) in SMOKING_SENTINELS:
            return 0.0
        return float(raw)
    if field == "nmorb":
        if _is_missing(raw):
            return 0.0
        return float(raw)
    raise ValueError(f"Unknown comorbidity field: {field}")


class ComorbidityNormalizer:
    """Cohort-wide z-score for continuous comorbidity fields.

    Continuous: ``x_tilde = (x - mean) / (std + epsilon)``
    Binary columns are left as {0.0, 1.0}. Fit on training-fold subjects only.
    """

    def __init__(
        self,
        continuous: Sequence[str] = COMORBIDITY_CONTINUOUS,
        binary: Sequence[str] = COMORBIDITY_BINARY,
        eps: float = EPS,
    ):
        self.continuous = tuple(continuous)
        self.binary = tuple(binary)
        self.field_names = self.continuous + self.binary
        self.eps = float(eps)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    @property
    def n_features(self) -> int:
        return len(self.field_names)

    def _raw_matrix(self, rows: Sequence[pd.Series]) -> np.ndarray:
        mat = np.zeros((len(rows), self.n_features), dtype=np.float64)
        for i, row in enumerate(rows):
            for j, field in enumerate(self.field_names):
                raw = row[field] if field in row.index else None
                mat[i, j] = clean_comorbidity_scalar(raw, field)
        return mat

    def fit(self, rows: Sequence[pd.Series]) -> "ComorbidityNormalizer":
        if not rows:
            self.mean_ = np.zeros(self.n_features, dtype=np.float64)
            self.std_ = np.ones(self.n_features, dtype=np.float64)
            return self
        mat = self._raw_matrix(rows)
        n_cont = len(self.continuous)
        mean = np.zeros(self.n_features, dtype=np.float64)
        std = np.ones(self.n_features, dtype=np.float64)
        if n_cont > 0:
            cont = mat[:, :n_cont]
            mean[:n_cont] = np.nanmean(cont, axis=0)
            std[:n_cont] = np.nanstd(cont, axis=0)
            mean = np.where(np.isnan(mean), 0.0, mean)
            std = np.where(~np.isfinite(std) | (std < 1e-8), 1.0, std)
        self.mean_ = mean
        self.std_ = std
        return self

    def transform_vector(self, raw_vec: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("ComorbidityNormalizer.fit must be called first")
        out = np.asarray(raw_vec, dtype=np.float64).copy()
        n_cont = len(self.continuous)
        if n_cont > 0:
            out[:n_cont] = (out[:n_cont] - self.mean_[:n_cont]) / (
                self.std_[:n_cont] + self.eps
            )
        # Binary already {0,1}; continuous missing already filled with 0 before z-score.
        return out.astype(np.float32)

    def transform_row(self, row: pd.Series) -> np.ndarray:
        raw = comorbidity_vector_from_registry_row(row, normalize=False)
        return self.transform_vector(raw)


def comorbidity_vector_from_registry_row(
    row: pd.Series,
    *,
    normalize: bool = False,
    normalizer: Optional[ComorbidityNormalizer] = None,
) -> np.ndarray:
    """Build [10] feature vector for comorbidity nodes / late-fusion concat."""
    vals: list[float] = []
    for field in COMORBIDITY_NODE_NAMES:
        raw = row[field] if field in row.index else None
        vals.append(clean_comorbidity_scalar(raw, field))
    vec = np.asarray(vals, dtype=np.float32)
    if normalize:
        if normalizer is None:
            raise ValueError("normalize=True requires a fitted ComorbidityNormalizer")
        return normalizer.transform_vector(vec)
    if normalizer is not None:
        return normalizer.transform_vector(vec)
    return vec


def attach_comorbidity_vector(
    data: Data,
    registry_row: pd.Series,
    normalizer: Optional[ComorbidityNormalizer] = None,
) -> Data:
    """Late-fusion path: store standardized 10-D vector as graph-level ``x_comorb``."""
    comorb = comorbidity_vector_from_registry_row(registry_row, normalizer=normalizer)
    out = data.clone()
    # Shape [1, 10] so PyG Batch stacks to [B, 10].
    out.x_comorb = torch.from_numpy(comorb).view(1, N_COMORBIDITY)
    out.num_structural = N_STRUCTURAL
    out.comorbidity_node_names = list(COMORBIDITY_NODE_NAMES)
    return out


def append_comorbidity_nodes(
    data: Data,
    registry_row: pd.Series,
    normalizer: Optional[ComorbidityNormalizer] = None,
) -> Data:
    """Extend a 68-node structural graph with 10 comorbidity nodes and virtual edges.

    Builds an Nc×Nr bipartite scaffold: every structural node ↔ every clinical
    node (bidirectional) → exactly ``10 * 68 * 2 = 1360`` directed virtual edges.
    Structural edges get ``edge_type=0``; virtual comorbidity edges get ``edge_type=1``.
    """
    n_struct = int(data.x.size(0))
    if n_struct != N_STRUCTURAL:
        raise ValueError(f"Expected {N_STRUCTURAL} structural nodes, got {n_struct}")

    comorb = comorbidity_vector_from_registry_row(registry_row, normalizer=normalizer)
    comorb_x = torch.from_numpy(comorb).view(N_COMORBIDITY, 1)
    # Pad to 2 channels so PyG batching matches structural node width.
    comorb_x = torch.cat([comorb_x, torch.zeros(N_COMORBIDITY, 1)], dim=1)
    x = torch.cat([data.x, comorb_x], dim=0)

    edge_index = data.edge_index.clone()
    edge_attr = data.edge_attr.clone() if data.edge_attr is not None else None

    virtual_edges: list[list[int]] = []
    for c_idx in range(N_COMORBIDITY):
        node = N_STRUCTURAL + c_idx
        for s_idx in range(N_STRUCTURAL):
            virtual_edges.append([s_idx, node])
            virtual_edges.append([node, s_idx])

    if virtual_edges:
        v_ei = torch.tensor(virtual_edges, dtype=torch.long).t().contiguous()
        edge_index = torch.cat([edge_index, v_ei], dim=1)
        if edge_attr is not None:
            v_attr = torch.ones(v_ei.size(1), dtype=edge_attr.dtype, device=edge_attr.device)
            edge_attr = torch.cat([edge_attr, v_attr], dim=0)

    n_edges = edge_index.size(1)
    edge_type = torch.zeros(n_edges, dtype=torch.long)
    n_struct_edges = data.edge_index.size(1)
    edge_type[n_struct_edges:] = 1

    out = data.clone()
    out.x = x
    out.edge_index = edge_index
    out.num_nodes = N_STRUCTURAL + N_COMORBIDITY
    if edge_attr is not None:
        out.edge_attr = edge_attr
    out.edge_type = edge_type
    out.node_kind = torch.cat(
        [
            torch.zeros(N_STRUCTURAL, dtype=torch.long),
            torch.ones(N_COMORBIDITY, dtype=torch.long),
        ]
    )
    out.num_structural = N_STRUCTURAL
    out.comorbidity_node_names = list(COMORBIDITY_NODE_NAMES)
    # Also expose the flat vector for diagnostics / dual-path tooling.
    out.x_comorb = torch.from_numpy(comorb).view(1, N_COMORBIDITY)
    return out


def apply_comorbidity_mode(
    data: Data,
    registry_row: pd.Series,
    mode: ComorbMode,
    normalizer: Optional[ComorbidityNormalizer] = None,
) -> Data:
    """Dispatch late-fusion vs graph-integrated comorbidity ingestion."""
    if mode == "off" or mode is None:
        return data
    if mode == "late_fusion":
        return attach_comorbidity_vector(data, registry_row, normalizer=normalizer)
    if mode == "graph_integrated":
        return append_comorbidity_nodes(data, registry_row, normalizer=normalizer)
    raise ValueError(f"Unknown comorb_mode: {mode!r}")
