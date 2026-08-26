#!/usr/bin/env python
"""Edge-wise Falconer heritability across aging cohorts (DK-68).

Extracts per-node GNN latents from Run-38-style checkpoints, forms L2-normalized
pairwise edge representations, computes age-stratified
``h²_edge = max(0, 2·(r_MZ − r_DZ))`` **per CV fold**, then reports 5-fold
mean ± std (Table 4.1–consistent). Visualizes landmark networks (L/R distinct
by default) and a top-evolving-edges heatmap.

Usage
-----
    python analysis/analyze_edge_heritability.py \\
        --config configs/run38.yaml \\
        --checkpoint_dir runs/38_emb_auc_push \\
        --out_dir outputs/edge_analysis
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis.splits import family_stratified_kfold  # noqa: E402
from src.data.registry import load_subject_ages  # noqa: E402
from src.models.siamese_gnn import SiameseBrainNet, build_siamese_model  # noqa: E402
from src.preprocessing.desikan_atlas import (  # noqa: E402
    DK_LOBE_COLORS,
    DK_LOBE_LABELS,
    DK_NUM_CORTICAL_REGIONS,
    DK_REGION_NAMES,
    dk_lobe_color_for_region,
    dk_lobe_for_region,
)
from src.training import TrainConfig  # noqa: E402
from src.training.trainer import (  # noqa: E402
    _fit_fold_comorbidity_normalizer,
    _fit_fold_covariate_normalizer,
)
from training_routine.datasets import (  # noqa: E402
    TwinBrainDataset,
    make_twin_collate_fn,
    twin_collate,
)
from training_routine.utils import get_device, set_seed  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_LANDMARK_STEMS: tuple[str, ...] = (
    "cuneus",
    "insula",
    "superiorfrontal",
    "precuneus",
    "transversetemporal",
)

AGE_GROUP_LABELS: tuple[str, ...] = (
    "50–65 years",
    "65–80 years",
    ">=80 years",
)

# Half-open cutpoints matching src.analysis.sensitivity_strata.AGE_STRATA.
_AGE_CUTS: tuple[tuple[str, float, float | None], ...] = (
    ("50–65 years", 50.0, 65.0),
    ("65–80 years", 65.0, 80.0),
    (">=80 years", 80.0, None),
)

N_STRUCT = DK_NUM_CORTICAL_REGIONS  # 68


# ---------------------------------------------------------------------------
# Config / checkpoint helpers
# ---------------------------------------------------------------------------


def _resolve_repo_path(path: Path | str) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = (REPO_ROOT / p).resolve()
    else:
        p = p.resolve()
    return p


def load_yaml_config(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyYAML is required to read --config") from exc
    raw = yaml.safe_load(path.read_text())
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config YAML must be a mapping: {path}")
    return raw


def load_train_config(path: Path) -> TrainConfig:
    """Load TrainConfig from a training-run ``config.json`` (evaluate_run style)."""
    raw: dict[str, Any] = json.loads(path.read_text())
    if raw.get("gcn_channel_dims") is not None:
        raw["gcn_channel_dims"] = tuple(raw["gcn_channel_dims"])
    if raw.get("modality_feature_dims") is not None:
        raw["modality_feature_dims"] = tuple(raw["modality_feature_dims"])
    if isinstance(raw.get("include_zygosities"), list):
        raw["include_zygosities"] = tuple(raw["include_zygosities"])
    if isinstance(raw.get("modality_names"), list):
        raw["modality_names"] = tuple(raw["modality_names"])
    if isinstance(raw.get("covariate_fields"), list):
        raw["covariate_fields"] = tuple(raw["covariate_fields"])
    for key in (
        "data_root",
        "output_dir",
        "h2_prior_mask_path",
        "registry_path",
        "clinical_codebook_path",
        "tract_data_root",
        "structural_data_root",
    ):
        if isinstance(raw.get(key), str):
            raw[key] = Path(raw[key])
    kwargs: dict[str, Any] = {}
    for field in TrainConfig.__dataclass_fields__:
        if field in raw:
            kwargs[field] = raw[field]
    return TrainConfig(**kwargs)


def resolve_fold_checkpoint(checkpoint_dir: Path, fold: int, kind: str) -> Path:
    """Resolve specialized or Pareto fold checkpoint under ``checkpoint_dir``."""
    kind = kind.lower().strip()
    if kind == "classification":
        return checkpoint_dir / f"fold_{fold:02d}_best_classification.pt"
    if kind == "heritability":
        return checkpoint_dir / f"fold_{fold:02d}_best_heritability.pt"
    if kind == "embedding":
        return checkpoint_dir / f"fold_{fold:02d}_best_embedding.pt"
    if kind == "pareto":
        pareto = checkpoint_dir / f"fold_{fold:02d}" / "best_pareto.pt"
        if pareto.is_file():
            return pareto
        return checkpoint_dir / f"fold_{fold:02d}" / "best.pt"
    raise ValueError(
        f"Unknown checkpoint kind {kind!r}; "
        "expected embedding|classification|pareto|heritability"
    )


def attach_cross_attention_modules(model: torch.nn.Module, device: torch.device) -> None:
    """Mirror trainer wiring so Run-38 checkpoints load cleanly."""
    from src.models.extensions.cross_attention import CrossModalAttentionBridge

    model.cross_attention_bridge = CrossModalAttentionBridge(
        embed_dim=model.fused_dim,
        struct_in_dim=2,
        tract_in_dim=2,
    ).to(device)
    if hasattr(model, "attach_cross_attention_pair_fusion"):
        model.attach_cross_attention_pair_fusion()
        model.pair_fusion = model.pair_fusion.to(device)  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# DK naming / landmarks
# ---------------------------------------------------------------------------


def short_region_name(full_name: str) -> str:
    """``ctx-lh-cuneus`` → ``lh-cuneus``."""
    if full_name.startswith("ctx-"):
        return full_name[len("ctx-") :]
    return full_name


def region_stem_and_hemi(full_name: str) -> tuple[str, str] | None:
    """Return ``(hemi, stem)`` for ``ctx-{lh|rh}-*`` names, else None."""
    if full_name.startswith("ctx-lh-"):
        return "lh", full_name[len("ctx-lh-") :]
    if full_name.startswith("ctx-rh-"):
        return "rh", full_name[len("ctx-rh-") :]
    return None


def match_landmark_nodes(
    stems: Sequence[str],
    region_names: Sequence[str] = DK_REGION_NAMES,
) -> list[tuple[int, str, str]]:
    """Match both hemispheres for each stem.

    Returns list of ``(node_index, full_dk_name, short_label)`` where
    ``short_label`` is e.g. ``lh-cuneus`` / ``rh-cuneus``.
    """
    stem_set = {s.strip().lower() for s in stems if s.strip()}
    matched: list[tuple[int, str, str]] = []
    for i, name in enumerate(region_names):
        parsed = region_stem_and_hemi(name)
        if parsed is None:
            continue
        hemi, stem = parsed
        if stem.lower() in stem_set:
            matched.append((i, name, f"{hemi}-{stem}"))
    return matched


def age_group_for(age: float | None) -> str | None:
    """Map Twin-A age (years) to a display age-group label, or None if OOR/missing."""
    if age is None or not np.isfinite(age):
        return None
    for label, lo, hi in _AGE_CUTS:
        if hi is None:
            if age >= lo:
                return label
        elif lo <= age < hi:
            return label
    return None


def edge_id_for(node_u: str, node_v: str) -> str:
    return f"{short_region_name(node_u)}–{short_region_name(node_v)}"


# ---------------------------------------------------------------------------
# Circular / anatomical network drawing (lobe-colored)
# ---------------------------------------------------------------------------

# Approximate MNI152 centroids (mm) for landmark short labels (axial glass-brain).
LANDMARK_MNI_XYZ: dict[str, tuple[float, float, float]] = {
    "lh-superiorfrontal": (-11.0, 28.0, 48.0),
    "rh-superiorfrontal": (11.0, 28.0, 48.0),
    "lh-precuneus": (-8.0, -58.0, 40.0),
    "rh-precuneus": (8.0, -58.0, 40.0),
    "lh-cuneus": (-6.0, -82.0, 20.0),
    "rh-cuneus": (6.0, -82.0, 20.0),
    "lh-insula": (-36.0, 2.0, 4.0),
    "rh-insula": (36.0, 2.0, 4.0),
    "lh-transversetemporal": (-48.0, -24.0, 10.0),
    "rh-transversetemporal": (48.0, -24.0, 10.0),
}


def select_top_edges(
    edges: Sequence[tuple[str, str, float]],
    *,
    top_k: int | None,
) -> list[tuple[str, str, float]]:
    """Return edges sorted by weight descending, optionally truncated to ``top_k``."""
    finite = [(u, v, float(w)) for u, v, w in edges if np.isfinite(w)]
    finite.sort(key=lambda t: t[2], reverse=True)
    if top_k is None:
        return finite
    return finite[: max(0, int(top_k))]


def strongest_interlobe_edge(
    edges: Sequence[tuple[str, str, float]],
) -> tuple[str, str, float] | None:
    """Pick the highest-weight edge whose endpoints lie in different DK lobes."""
    inter: list[tuple[str, str, float]] = []
    for u, v, w in edges:
        lu, lv = dk_lobe_for_region(u), dk_lobe_for_region(v)
        if lu is not None and lv is not None and lu != lv:
            inter.append((u, v, float(w)))
    if inter:
        return max(inter, key=lambda t: t[2])
    if edges:
        return max(((u, v, float(w)) for u, v, w in edges), key=lambda t: t[2])
    return None


def _mni_axial_background(ax: Any, *, alpha: float = 0.70) -> tuple[float, float, float, float]:
    """Draw an MNI152 axial mid-slice under the network; return data extent (mm)."""
    try:
        from nilearn import datasets
        from scipy.ndimage import zoom
    except ImportError as exc:  # pragma: no cover
        raise ImportError("nilearn is required for anatomical edge networks") from exc

    # Prefer 1 mm for a sharper glass brain; fall back to 2 mm if unavailable.
    try:
        img = datasets.load_mni152_template(resolution=1)
    except Exception:  # noqa: BLE001
        img = datasets.load_mni152_template(resolution=2)
    data = np.asarray(img.dataobj, dtype=np.float64)
    aff = np.asarray(img.affine, dtype=np.float64)
    # Slice nearest z = 0 mm.
    z_idx = int(np.round((0.0 - aff[2, 3]) / aff[2, 2]))
    z_idx = int(np.clip(z_idx, 0, data.shape[2] - 1))
    sl = data[:, :, z_idx]
    # Contrast-stretch for readability under semi-transparent overlay.
    finite = sl[np.isfinite(sl)]
    if finite.size:
        lo, hi = np.percentile(finite, [1, 99])
        if hi > lo:
            sl = np.clip((sl - lo) / (hi - lo), 0.0, 1.0)
    # Upsample before display so cortical edges stay crisp at figure DPI.
    up = 2.0
    sl = zoom(sl, up, order=1)
    nx_, ny_ = sl.shape
    dx = float(aff[0, 0]) / up
    dy = float(aff[1, 1]) / up
    xmin = float(aff[0, 3])
    ymin = float(aff[1, 3])
    xmax = xmin + dx * nx_
    ymax = ymin + dy * ny_
    # Transpose so x is horizontal, y vertical (origin lower-left).
    ax.imshow(
        sl.T,
        cmap="gray",
        alpha=float(alpha),
        origin="lower",
        extent=(min(xmin, xmax), max(xmin, xmax), min(ymin, ymax), max(ymin, ymax)),
        aspect="equal",
        zorder=0,
        interpolation="bilinear",
        vmin=0.0,
        vmax=1.0,
    )
    return xmin, xmax, ymin, ymax


# Short display names for crowded axial labels (full names stay in data/CSV).
_NODE_LABEL_DISPLAY: dict[str, str] = {
    "lh-superiorfrontal": "L SFG",
    "rh-superiorfrontal": "R SFG",
    "lh-transversetemporal": "L TTG",
    "rh-transversetemporal": "R TTG",
    "lh-precuneus": "L PCun",
    "rh-precuneus": "R PCun",
    "lh-cuneus": "L Cun",
    "rh-cuneus": "R Cun",
}


def _node_label_xy(name: str, xy: np.ndarray) -> tuple[float, float, str, str]:
    """Return (x, y, display_text, ha) with outward offsets for midline pairs.

    Medial landmarks (SFG, precuneus, cuneus) are staggered left/right so
    hemisphere label boxes do not clip along the midline.
    """
    text = _NODE_LABEL_DISPLAY.get(name, name)
    x, y = float(xy[0]), float(xy[1])
    # Anterior midline: SFG
    if name == "lh-superiorfrontal":
        return x - 14.0, y + 12.0, text, "right"
    if name == "rh-superiorfrontal":
        return x + 14.0, y + 12.0, text, "left"
    # Posterior midline: nudge L left / R right and stagger in y
    if name == "lh-precuneus":
        return x - 16.0, y + 9.0, text, "right"
    if name == "rh-precuneus":
        return x + 16.0, y - 2.0, text, "left"
    if name == "lh-cuneus":
        return x - 16.0, y + 2.0, text, "right"
    if name == "rh-cuneus":
        return x + 16.0, y - 9.0, text, "left"
    return x, y + 4.5, text, "center"


def add_lobe_legend(ax: Any, *, loc: str = "lower left", fontsize: int = 7) -> None:
    """Attach a compact 5-lobe color legend to ``ax``."""
    from matplotlib.patches import Patch

    handles = [
        Patch(
            facecolor=DK_LOBE_COLORS[key],
            edgecolor="#334155",
            label=DK_LOBE_LABELS[key],
        )
        for key in (
            "frontal",
            "temporal",
            "parietal",
            "occipital",
            "cingulate_insula",
        )
    ]
    ax.legend(
        handles=handles,
        loc=loc,
        fontsize=fontsize,
        frameon=True,
        fancybox=False,
        edgecolor="#cbd5e1",
        title="Lobe",
        title_fontsize=fontsize,
    )


def draw_circular_edge_network(
    ax: Any,
    edges: Sequence[tuple[str, str, float]],
    *,
    nodes: Sequence[str] | None = None,
    top_k: int | None = None,
    node_size: int = 620,
    font_size: int = 7,
    show_legend: bool = False,
    title: str | None = None,
) -> nx.Graph:
    """Draw a circular NetworkX graph with DK lobe-colored nodes.

    ``edges`` is a sequence of ``(node_u, node_v, weight)`` using short labels
    (e.g. ``lh-cuneus``) or stems. When ``top_k`` is set, only the top-k edges
    are drawn and incident nodes are included automatically if ``nodes`` is None.
    """
    selected = select_top_edges(edges, top_k=top_k)
    G = nx.Graph()
    if nodes is not None:
        G.add_nodes_from(list(nodes))
    for u, v, w in selected:
        G.add_edge(u, v, weight=w)
        if nodes is None:
            G.add_node(u)
            G.add_node(v)

    pos = nx.circular_layout(G) if G.number_of_nodes() else {}
    node_list = list(G.nodes())
    colors = [dk_lobe_color_for_region(n) for n in node_list]
    if node_list:
        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=node_list,
            ax=ax,
            node_size=node_size,
            node_color=colors,
            edgecolors="#334155",
            linewidths=1.0,
        )
        labels = {n: n for n in node_list}
        nx.draw_networkx_labels(
            G,
            pos,
            labels=labels,
            ax=ax,
            font_size=font_size,
            font_color="#0f172a",
            font_family="sans-serif",
        )

    if G.number_of_edges():
        weights = [float(G[u][v]["weight"]) for u, v in G.edges()]
        w_max = max(weights) if max(weights) > 0 else 1.0
        widths = [1.0 + 4.0 * (w / w_max) for w in weights]
        nx.draw_networkx_edges(
            G,
            pos,
            ax=ax,
            width=widths,
            edge_color="#64748b",
            alpha=0.85,
        )
        for (u, v), w in zip(G.edges(), weights):
            x = 0.5 * (pos[u][0] + pos[v][0])
            y = 0.5 * (pos[u][1] + pos[v][1])
            ax.text(
                x,
                y,
                f"{w:.2f}",
                color="red",
                fontsize=font_size,
                ha="center",
                va="center",
                fontweight="bold",
                zorder=5,
            )

    if show_legend:
        add_lobe_legend(ax)
    if title:
        ax.set_title(title, fontsize=10)
    ax.set_axis_off()
    ax.set_aspect("equal")
    return G


def draw_anatomical_edge_network(
    ax: Any,
    edges: Sequence[tuple[str, str, float]],
    *,
    nodes: Sequence[str] | None = None,
    top_k: int = 25,
    atlas_alpha: float = 0.82,
    edge_alpha: float = 0.70,
    node_size: float = 180.0,
    font_size: int = 8,
    show_legend: bool = False,
    title: str | None = None,
) -> nx.Graph:
    """Glass-brain axial overlay: lobe-colored bubbles + top-k edges.

    Atlas background uses alpha ≥ 0.65. Red numeric weight is annotated only on
    the strongest inter-lobe edge (fallback: strongest edge overall).
    """
    selected = select_top_edges(edges, top_k=min(int(top_k), 25))
    G = nx.Graph()
    if nodes is not None:
        G.add_nodes_from(list(nodes))
    for u, v, w in selected:
        G.add_edge(u, v, weight=w)
        if nodes is None:
            G.add_node(u)
            G.add_node(v)

    node_list = list(G.nodes()) if G.number_of_nodes() else list(nodes or [])
    # Axial (x, y) positions in MNI mm.
    pos: dict[str, np.ndarray] = {}
    for n in node_list:
        xyz = LANDMARK_MNI_XYZ.get(n)
        if xyz is None:
            # Fallback: parse stem and try hemi-agnostic lookup.
            continue
        pos[n] = np.asarray([xyz[0], xyz[1]], dtype=np.float64)

    if not pos:
        ax.text(0.5, 0.5, "No landmark coordinates", ha="center", va="center")
        ax.set_axis_off()
        return G

    try:
        _mni_axial_background(ax, alpha=max(float(atlas_alpha), 0.65))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Anatomical atlas background failed (%s); plotting nodes only", exc)

    # Edges first (under nodes).
    if G.number_of_edges():
        weights = [float(G[u][v]["weight"]) for u, v in G.edges()]
        w_max = max(weights) if max(weights) > 0 else 1.0
        for (u, v), w in zip(list(G.edges()), weights):
            if u not in pos or v not in pos:
                continue
            lw = 1.0 + 4.0 * (w / w_max)
            ax.plot(
                [pos[u][0], pos[v][0]],
                [pos[u][1], pos[v][1]],
                color="#64748b",
                linewidth=lw,
                alpha=max(float(edge_alpha), 0.65),
                zorder=2,
                solid_capstyle="round",
            )

    # Nodes + short labels (SFG abbreviated + offset so medial labels stay readable).
    xs = [pos[n][0] for n in node_list if n in pos]
    ys = [pos[n][1] for n in node_list if n in pos]
    colors = [dk_lobe_color_for_region(n) for n in node_list if n in pos]
    if xs:
        ax.scatter(
            xs,
            ys,
            s=node_size,
            c=colors,
            edgecolors="#334155",
            linewidths=1.0,
            zorder=4,
        )
        for n in node_list:
            if n not in pos:
                continue
            tx, ty, label, ha = _node_label_xy(n, pos[n])
            ax.text(
                tx,
                ty,
                label,
                fontsize=font_size + (1 if "SFG" in label else 0),
                ha=ha,
                va="center",
                color="#0f172a",
                zorder=5,
                fontweight="bold" if "SFG" in label else "normal",
                bbox={
                    "boxstyle": "round,pad=0.15",
                    "facecolor": "white",
                    "edgecolor": "#94a3b8",
                    "linewidth": 0.4,
                    "alpha": 0.95,
                },
            )

    # Single red weight label on strongest inter-lobe edge.
    pick = strongest_interlobe_edge(selected)
    if pick is not None:
        u, v, w = pick
        if u in pos and v in pos:
            mx = 0.5 * (pos[u][0] + pos[v][0])
            my = 0.5 * (pos[u][1] + pos[v][1])
            ax.text(
                mx,
                my,
                f"{w:.2f}",
                color="red",
                fontsize=font_size + 1,
                ha="center",
                va="center",
                fontweight="bold",
                zorder=6,
                bbox={
                    "boxstyle": "round,pad=0.15",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.75,
                },
            )

    if show_legend:
        add_lobe_legend(ax)
    if title:
        ax.set_title(title, fontsize=10)
    ax.set_axis_off()
    ax.set_aspect("equal")
    return G


def landmark_edges_from_df(
    df: pd.DataFrame,
    *,
    weight_col: str,
    landmark_stems: Sequence[str] = DEFAULT_LANDMARK_STEMS,
) -> tuple[list[str], list[tuple[str, str, float]]]:
    """Extract landmark-restricted ``(short_u, short_v, weight)`` edges from a table."""
    landmarks = match_landmark_nodes(landmark_stems)
    short_by_full = {full: short for _, full, short in landmarks}
    allowed = set(short_by_full)
    nodes = [short for _, _, short in landmarks]
    edges: list[tuple[str, str, float]] = []
    for _, row in df.iterrows():
        nu, nv = str(row["node_u"]), str(row["node_v"])
        if nu not in allowed or nv not in allowed:
            continue
        w = float(row[weight_col])
        if not np.isfinite(w):
            continue
        edges.append((short_by_full[nu], short_by_full[nv], w))
    return nodes, edges


def aggregate_edge_scores_across_groups(
    df: pd.DataFrame,
    *,
    weight_col: str,
    group_col: str = "age_group",
) -> pd.DataFrame:
    """Mean ``weight_col`` per edge across groups (e.g. age bins)."""
    if df.empty:
        return df.copy()
    cols = ["node_u", "node_v", "edge_id", weight_col]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for aggregation: {missing}")
    grouped = (
        df.groupby(["edge_id", "node_u", "node_v"], as_index=False)[weight_col]
        .mean()
    )
    return grouped


def plot_edge_heritability_network(
    df: pd.DataFrame,
    out_path: Path,
    *,
    landmark_stems: Sequence[str] = DEFAULT_LANDMARK_STEMS,
    collapse_hemispheres: bool = False,
    dpi: int = 140,
) -> None:
    """Side-by-side circular NetworkX graphs of landmark edge h² by age group.

    Default keeps left/right hemispheres as distinct nodes (8–10 node layout).
    With ``collapse_hemispheres=True``, averages same-hemisphere homologues into
    a 5-node stem graph.
    """
    landmarks = match_landmark_nodes(landmark_stems)
    if not landmarks and not collapse_hemispheres:
        logger.warning("No landmark nodes matched; skipping network plot")
        return

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8), dpi=dpi, facecolor="white")
    for i, (ax, age_group) in enumerate(zip(axes, AGE_GROUP_LABELS)):
        ax.set_facecolor("white")
        df_age = df[df["age_group"] == age_group]
        if collapse_hemispheres:
            nodes = [s.strip().lower() for s in landmark_stems if s.strip()]
            edges = _collapse_landmark_edges(df_age, landmark_stems)
            draw_circular_edge_network(
                ax,
                edges,
                nodes=nodes,
                show_legend=(i == 0),
                title=age_group,
            )
        else:
            nodes, edges = landmark_edges_from_df(
                df_age, weight_col="h2_edge", landmark_stems=landmark_stems
            )
            draw_anatomical_edge_network(
                ax,
                edges,
                nodes=nodes,
                top_k=25,
                show_legend=(i == 0),
                title=age_group,
                font_size=7,
                node_size=160.0,
            )

    fig.suptitle(
        "Landmark edge heritability (mean h²)"
        + (
            " — hemispheres collapsed"
            if collapse_hemispheres
            else " — glass-brain axial, L/R distinct"
        ),
        fontsize=12,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s", out_path)


def plot_top_k_edge_network(
    df: pd.DataFrame,
    out_path: Path,
    *,
    weight_col: str = "h2_edge",
    top_k: int = 20,
    title: str | None = None,
    landmark_stems: Sequence[str] = DEFAULT_LANDMARK_STEMS,
    dpi: int = 140,
) -> None:
    """Single-panel circular network of the top-``k`` landmark edges by weight."""
    nodes, edges = landmark_edges_from_df(
        df, weight_col=weight_col, landmark_stems=landmark_stems
    )
    fig, ax = plt.subplots(figsize=(6.5, 6.0), dpi=dpi)
    draw_circular_edge_network(
        ax,
        edges,
        nodes=nodes,
        top_k=top_k,
        show_legend=True,
        title=title or f"Top {top_k} edges ({weight_col})",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s", out_path)


def plot_mz_vs_dz_edge_networks(
    df: pd.DataFrame,
    out_path: Path,
    *,
    top_k: int = 25,
    landmark_stems: Sequence[str] = DEFAULT_LANDMARK_STEMS,
    dpi: int = 300,
) -> None:
    """Side-by-side top-k MZ vs DZ landmark edge networks (mean cosine sim)."""
    if df.empty:
        logger.warning("Empty edge table; skipping MZ vs DZ plot")
        return

    # Aggregate across age bins when present.
    if "age_group" in df.columns and df["age_group"].nunique() > 1:
        mz_df = aggregate_edge_scores_across_groups(df, weight_col="r_mz")
        dz_df = aggregate_edge_scores_across_groups(df, weight_col="r_dz")
        # Merge back node columns from mz_df; attach r_dz
        merged = mz_df.merge(
            dz_df[["edge_id", "r_dz"]],
            on="edge_id",
            how="outer",
        )
    else:
        merged = df.copy()

    nodes_mz, edges_mz = landmark_edges_from_df(
        merged, weight_col="r_mz", landmark_stems=landmark_stems
    )
    nodes_dz, edges_dz = landmark_edges_from_df(
        merged, weight_col="r_dz", landmark_stems=landmark_stems
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8), dpi=dpi, facecolor="white")
    for ax in axes:
        ax.set_facecolor("white")
    draw_anatomical_edge_network(
        axes[0],
        edges_mz,
        nodes=nodes_mz,
        top_k=top_k,
        show_legend=True,
        title=f"A  Top {min(top_k, 25)} MZ edges ($r_{{MZ}}$)",
    )
    draw_anatomical_edge_network(
        axes[1],
        edges_dz,
        nodes=nodes_dz,
        top_k=top_k,
        show_legend=False,
        title=f"B  Top {min(top_k, 25)} DZ edges ($r_{{DZ}}$)",
    )
    fig.suptitle(
        "Landmark edge similarity: MZ vs DZ (Run 38, mean cosine)",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s", out_path)


def reshape_structural_nodes(
    h_nodes: torch.Tensor,
    batch: torch.Tensor,
    *,
    n_struct: int = N_STRUCT,
) -> torch.Tensor:
    """Reshape flat encoder node features → ``[B, n_struct, D]`` (structural only)."""
    if batch is None:
        if h_nodes.size(0) < n_struct:
            raise ValueError(
                f"Expected ≥{n_struct} nodes, got {h_nodes.size(0)}"
            )
        return h_nodes[:n_struct].unsqueeze(0)

    b_idx = batch.detach().cpu()
    n_graphs = int(b_idx.max().item()) + 1
    chunks: list[torch.Tensor] = []
    for g in range(n_graphs):
        xi = h_nodes[b_idx == g]
        if xi.size(0) < n_struct:
            raise ValueError(
                f"Graph {g}: expected ≥{n_struct} nodes (structural+comorb), "
                f"got {xi.size(0)}"
            )
        chunks.append(xi[:n_struct])
    return torch.stack(chunks, dim=0)


@torch.no_grad()
def encode_structural_node_features(
    model: SiameseBrainNet,
    data,
    device: torch.device,
    *,
    covariates: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return structural node latents ``[B, 68, D]`` via ``return_node_features``."""
    data = data.to(device)
    (
        x,
        edge_index,
        edge_weight,
        batch,
        image_volumes,
        dk_label,
        data_cov,
        edge_type,
        node_kind,
        num_structural,
    ) = SiameseBrainNet._extract(data)
    cov = covariates if covariates is not None else data_cov
    if cov is not None:
        cov = cov.to(device)

    from src.preprocessing.desikan_atlas import DK_LABEL_IDS

    out = model.encoder(
        x,
        edge_index,
        edge_weight,
        batch,
        return_node_features=True,
        image_volumes=image_volumes,
        dk_label_volume=dk_label,
        dk_label_ids=list(DK_LABEL_IDS),
        covariates=cov,
        edge_type=edge_type,
        node_kind=node_kind,
        num_structural=num_structural,
    )
    if not isinstance(out, tuple) or len(out) < 2:
        raise RuntimeError("encoder did not return node features")
    _z_graph, h_nodes = out[0], out[1]
    if batch is None:
        batch = torch.zeros(h_nodes.size(0), dtype=torch.long, device=h_nodes.device)
    n_struct = int(num_structural) if num_structural is not None else N_STRUCT
    if n_struct != N_STRUCT:
        logger.warning(
            "num_structural=%d (expected %d); slicing first %d nodes",
            n_struct,
            N_STRUCT,
            N_STRUCT,
        )
        n_struct = N_STRUCT
    return reshape_structural_nodes(h_nodes, batch, n_struct=n_struct)


def pair_edge_similarities(
    h_a: torch.Tensor,
    h_b: torch.Tensor,
    *,
    edge_repr: str = "concat",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Cosine similarity of edge vectors for each twin pair and upper-tri edge.

    Parameters
    ----------
    h_a, h_b
        ``[B, 68, D]`` node latents.
    edge_repr
        ``concat`` (default) or ``hadamard``. Node vectors are L2-normalized
        before forming the edge representation.

    Returns
    -------
    sims
        ``[B, E]`` with ``E = 68·67/2``, column order matching
        ``torch.triu_indices(68, 68, offset=1)``.
    """
    if h_a.ndim != 3 or h_b.ndim != 3:
        raise ValueError(f"Expected [B,68,D], got {tuple(h_a.shape)} / {tuple(h_b.shape)}")
    if h_a.shape != h_b.shape:
        raise ValueError(f"Twin shapes differ: {tuple(h_a.shape)} vs {tuple(h_b.shape)}")
    n = h_a.size(1)
    if n != N_STRUCT:
        raise ValueError(f"Expected {N_STRUCT} nodes, got {n}")

    ha = F.normalize(h_a, dim=-1, eps=eps)
    hb = F.normalize(h_b, dim=-1, eps=eps)
    iu, iv = torch.triu_indices(n, n, offset=1, device=ha.device)

    if edge_repr == "concat":
        e_a = torch.cat([ha[:, iu], ha[:, iv]], dim=-1)
        e_b = torch.cat([hb[:, iu], hb[:, iv]], dim=-1)
    elif edge_repr == "hadamard":
        e_a = ha[:, iu] * ha[:, iv]
        e_b = hb[:, iu] * hb[:, iv]
    else:
        raise ValueError(f"Unknown edge_repr={edge_repr!r}")

    e_a = F.normalize(e_a, dim=-1, eps=eps)
    e_b = F.normalize(e_b, dim=-1, eps=eps)
    return (e_a * e_b).sum(dim=-1)


def upper_tri_edge_table(
    region_names: Sequence[str] = DK_REGION_NAMES,
) -> pd.DataFrame:
    """Metadata for each upper-triangular DK edge (index = column in sims)."""
    iu, iv = np.triu_indices(len(region_names), k=1)
    rows = []
    for e, (u, v) in enumerate(zip(iu.tolist(), iv.tolist())):
        nu, nv = region_names[u], region_names[v]
        rows.append(
            {
                "edge_col": e,
                "node_u_idx": u,
                "node_v_idx": v,
                "node_u": nu,
                "node_v": nv,
                "edge_id": edge_id_for(nu, nv),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Heritability computation
# ---------------------------------------------------------------------------


def compute_edge_heritability_for_fold(
    sims: np.ndarray,
    zygosities: Sequence[str],
    ages: Sequence[float | None],
    edge_meta: pd.DataFrame,
    *,
    fold: int,
    min_pairs: int = 5,
    age_groups: Sequence[str] | None = None,
    stratum_label: str | None = None,
) -> pd.DataFrame:
    """Per-fold ``r_mz``, ``r_dz``, ``h2_edge`` for every age_group × edge.

    When ``stratum_label`` is set, all pairs are placed in a single group with
    that label (no Twin-A age binning). Rows with insufficient MZ/DZ pairs
    receive NaN ``h2_edge`` (and a warning is logged once per group).
    """
    sims = np.asarray(sims, dtype=np.float64)
    if sims.ndim != 2:
        raise ValueError(f"sims must be [N_pairs, E], got {sims.shape}")
    n_pairs, n_edges = sims.shape
    if len(zygosities) != n_pairs or len(ages) != n_pairs:
        raise ValueError("zygosities/ages length must match number of pairs")
    if len(edge_meta) != n_edges:
        raise ValueError("edge_meta rows must match sims columns")

    zyg = np.asarray(list(zygosities), dtype=object)
    if stratum_label is not None:
        group_labels = list(age_groups) if age_groups is not None else [stratum_label]
        pair_groups = [stratum_label] * n_pairs
    else:
        group_labels = list(age_groups) if age_groups is not None else list(AGE_GROUP_LABELS)
        pair_groups = [age_group_for(a) for a in ages]

    rows: list[dict[str, Any]] = []
    warned_bins: set[str] = set()

    for age_group in group_labels:
        age_mask = np.array([lab == age_group for lab in pair_groups], dtype=bool)
        mz_mask = age_mask & (zyg == "MZ")
        dz_mask = age_mask & (zyg == "DZ")
        n_mz = int(mz_mask.sum())
        n_dz = int(dz_mask.sum())
        enough = n_mz >= min_pairs and n_dz >= min_pairs
        if not enough and age_group not in warned_bins:
            logger.warning(
                "Fold %d age_group=%s: insufficient pairs "
                "(MZ=%d, DZ=%d; min_pairs=%d) — h2_edge set to NaN",
                fold,
                age_group,
                n_mz,
                n_dz,
                min_pairs,
            )
            warned_bins.add(age_group)

        if enough:
            r_mz = sims[mz_mask].mean(axis=0)
            r_dz = sims[dz_mask].mean(axis=0)
            h2 = np.maximum(0.0, 2.0 * (r_mz - r_dz))
        else:
            r_mz = np.full(n_edges, np.nan, dtype=np.float64)
            r_dz = np.full(n_edges, np.nan, dtype=np.float64)
            h2 = np.full(n_edges, np.nan, dtype=np.float64)

        for e in range(n_edges):
            meta = edge_meta.iloc[e]
            rows.append(
                {
                    "fold": fold,
                    "age_group": age_group,
                    "node_u": meta["node_u"],
                    "node_v": meta["node_v"],
                    "edge_id": meta["edge_id"],
                    "r_mz": float(r_mz[e]),
                    "r_dz": float(r_dz[e]),
                    "h2_edge": float(h2[e]),
                    "n_mz": n_mz,
                    "n_dz": n_dz,
                }
            )
    return pd.DataFrame(rows)


def aggregate_edge_heritability_across_folds(per_fold_df: pd.DataFrame) -> pd.DataFrame:
    """5-fold mean ± std of ``h2_edge`` (and mean ``r_mz`` / ``r_dz``)."""
    if per_fold_df.empty:
        return pd.DataFrame(
            columns=[
                "age_group",
                "node_u",
                "node_v",
                "edge_id",
                "r_mz",
                "r_dz",
                "h2_edge",
                "h2_edge_std",
                "n_folds",
                "n_mz",
                "n_dz",
            ]
        )

    keys = ["age_group", "node_u", "node_v", "edge_id"]
    records: list[dict[str, Any]] = []
    for key_vals, grp in per_fold_df.groupby(keys, sort=False):
        if not isinstance(key_vals, tuple):
            key_vals = (key_vals,)
        h2_vals = grp["h2_edge"].to_numpy(dtype=np.float64)
        finite = np.isfinite(h2_vals)
        n_folds = int(finite.sum())
        if n_folds == 0:
            h2_mean = float("nan")
            h2_std = float("nan")
        elif n_folds == 1:
            h2_mean = float(h2_vals[finite][0])
            h2_std = float("nan")
        else:
            h2_mean = float(np.mean(h2_vals[finite]))
            h2_std = float(np.std(h2_vals[finite], ddof=1))

        r_mz_vals = grp["r_mz"].to_numpy(dtype=np.float64)
        r_dz_vals = grp["r_dz"].to_numpy(dtype=np.float64)
        r_mz_f = r_mz_vals[np.isfinite(r_mz_vals)]
        r_dz_f = r_dz_vals[np.isfinite(r_dz_vals)]

        records.append(
            {
                "age_group": key_vals[0],
                "node_u": key_vals[1],
                "node_v": key_vals[2],
                "edge_id": key_vals[3],
                "r_mz": float(np.mean(r_mz_f)) if r_mz_f.size else float("nan"),
                "r_dz": float(np.mean(r_dz_f)) if r_dz_f.size else float("nan"),
                "h2_edge": h2_mean,
                "h2_edge_std": h2_std,
                "n_folds": n_folds,
                "n_mz": int(grp["n_mz"].sum()),
                "n_dz": int(grp["n_dz"].sum()),
            }
        )
    return pd.DataFrame.from_records(records)


def compute_edge_heritability(
    per_fold_frames: Sequence[pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Concatenate per-fold frames and aggregate to mean±std.

    Returns ``(aggregated_df, per_fold_df)``.
    """
    if not per_fold_frames:
        empty_agg = aggregate_edge_heritability_across_folds(pd.DataFrame())
        return empty_agg, pd.DataFrame()
    per_fold_df = pd.concat(list(per_fold_frames), ignore_index=True)
    return aggregate_edge_heritability_across_folds(per_fold_df), per_fold_df


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def _collapse_landmark_edges(
    df_age: pd.DataFrame,
    stems: Sequence[str],
) -> list[tuple[str, str, float]]:
    """Average same-hemisphere homologous landmark edges into stem–stem weights.

    For stems ``s`` and ``t``, averages finite ``h2`` over
    ``(lh-s–lh-t)`` and ``(rh-s–rh-t)`` only (no cross-hemisphere mixing).
    """
    stem_list = [s.strip().lower() for s in stems if s.strip()]
    # Map short edge endpoints → stem
    weights: dict[tuple[str, str], list[float]] = {}
    for _, row in df_age.iterrows():
        pu = region_stem_and_hemi(str(row["node_u"]))
        pv = region_stem_and_hemi(str(row["node_v"]))
        if pu is None or pv is None:
            continue
        hemi_u, stem_u = pu
        hemi_v, stem_v = pv
        if hemi_u != hemi_v:
            continue  # same-hemisphere homologues only
        if stem_u not in stem_list or stem_v not in stem_list:
            continue
        if stem_u == stem_v:
            continue
        a, b = sorted((stem_u, stem_v))
        h2 = float(row["h2_edge"])
        if not np.isfinite(h2):
            continue
        weights.setdefault((a, b), []).append(h2)

    edges: list[tuple[str, str, float]] = []
    for (a, b), vals in weights.items():
        if vals:
            edges.append((a, b, float(np.mean(vals))))
    return edges


def plot_edge_heatmap(
    df: pd.DataFrame,
    out_path: Path,
    *,
    top_k: int = 25,
    dpi: int = 140,
) -> None:
    """Heatmap of the top-``k`` edges by variance of mean h² across age groups."""
    if df.empty:
        logger.warning("Empty edge heritability table; skipping heatmap")
        return

    pivot = df.pivot_table(
        index="edge_id",
        columns="age_group",
        values="h2_edge",
        aggfunc="first",
    )
    # Stable column order
    cols = [c for c in AGE_GROUP_LABELS if c in pivot.columns]
    pivot = pivot.reindex(columns=cols)

    finite_counts = pivot.notna().sum(axis=1)
    eligible = pivot.loc[finite_counts >= 2]
    if eligible.empty:
        logger.warning(
            "No edges with finite h² in ≥2 age bins; skipping heatmap"
        )
        fig, ax = plt.subplots(figsize=(8, 3), dpi=dpi)
        ax.text(0.5, 0.5, "No evolving edges to display", ha="center", va="center")
        ax.set_axis_off()
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return

    variances = eligible.var(axis=1, skipna=True)
    top_ids = variances.sort_values(ascending=False).head(top_k).index
    mat = eligible.loc[top_ids]

    fig_h = max(4.0, 0.28 * len(mat) + 1.5)
    fig, ax = plt.subplots(figsize=(8.5, fig_h), dpi=dpi)
    sns.heatmap(
        mat,
        ax=ax,
        cmap="YlOrRd",
        vmin=0.0,
        vmax=max(1.0, float(np.nanmax(mat.to_numpy())) if np.isfinite(mat.to_numpy()).any() else 1.0),
        linewidths=0.3,
        linecolor="white",
        cbar_kws={"label": "mean h²_edge"},
    )
    ax.set_title(f"Top {len(mat)} evolving edges (variance of h² across age)")
    ax.set_xlabel("Age group")
    ax.set_ylabel("Edge")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s", out_path)


# ---------------------------------------------------------------------------
# Fold inference loop
# ---------------------------------------------------------------------------


@torch.no_grad()
def collect_fold_edge_sims(
    model: SiameseBrainNet,
    val_loader: DataLoader,
    device: torch.device,
    pairs_df: pd.DataFrame,
    val_idx: np.ndarray,
    ages_by_subject: dict[str, float],
    *,
    edge_repr: str,
    max_val_batches: Optional[int] = None,
) -> tuple[np.ndarray, list[str], list[float | None]]:
    """Encode val fold; return ``(sims [N,E], zygosities, twin_a_ages)``.

    ``max_val_batches`` truncates the loader for smoke tests (does not require
    consuming the full ``val_idx`` list).
    """
    model.eval()
    sim_chunks: list[torch.Tensor] = []
    zygosities: list[str] = []
    ages: list[float | None] = []
    cursor = 0
    val_idx_list = [int(i) for i in val_idx.tolist()]
    n_batches = len(val_loader)
    logger.info(
        "Encoding %d val pairs (%d batches)%s",
        len(val_idx_list) if max_val_batches is None else min(
            len(val_idx_list), max_val_batches * max(1, getattr(val_loader, "batch_size", 1) or 1)
        ),
        n_batches if max_val_batches is None else min(n_batches, max_val_batches),
        f" [smoke max_val_batches={max_val_batches}]" if max_val_batches else "",
    )

    for batch_i, batch in enumerate(val_loader):
        if max_val_batches is not None and batch_i >= max_val_batches:
            break
        batch = batch.to(device)
        bsz = int(batch.label.size(0))
        idx_slice = val_idx_list[cursor : cursor + bsz]
        if len(idx_slice) != bsz:
            raise RuntimeError(
                f"val_idx cursor mismatch: need {bsz}, got {len(idx_slice)} "
                f"(shuffle must be False)"
            )
        cursor += bsz

        h_a = encode_structural_node_features(
            model,
            batch.data_a,
            device,
            covariates=getattr(batch, "covariates_a", None),
        )
        h_b = encode_structural_node_features(
            model,
            batch.data_b,
            device,
            covariates=getattr(batch, "covariates_b", None),
        )
        sims = pair_edge_similarities(h_a, h_b, edge_repr=edge_repr)
        sim_chunks.append(sims.detach().cpu())
        zygosities.extend(list(batch.zygosities))

        for row_i in idx_slice:
            sid = str(pairs_df.iloc[row_i]["subject_a"])
            ages.append(ages_by_subject.get(sid))

        if batch_i == 0 or (batch_i + 1) % 5 == 0:
            logger.info("  encoded batch %d/%d (%d pairs)", batch_i + 1, n_batches, cursor)

    if max_val_batches is None and cursor != len(val_idx_list):
        raise RuntimeError(
            f"Did not consume all val indices ({cursor} / {len(val_idx_list)})"
        )
    if not sim_chunks:
        return np.zeros((0, 0), dtype=np.float64), [], []
    return torch.cat(sim_chunks, dim=0).numpy(), zygosities, ages


def run_analysis(
    *,
    train_cfg: TrainConfig,
    checkpoint_dir: Path,
    out_dir: Path,
    checkpoint_kind: str,
    edge_repr: str,
    min_pairs: int,
    landmark_stems: Sequence[str],
    collapse_hemispheres: bool,
    top_k_edges: int,
    folds: Optional[Sequence[int]],
    device_str: str,
    dpi: int,
    max_val_batches: Optional[int] = None,
    pairs_csv: Optional[Path] = None,
    no_age_bin: bool = False,
    stratum_label: Optional[str] = None,
    top_k_network: int = 20,
) -> int:
    set_seed(train_cfg.seed)
    device = get_device(device_str)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_root = Path(train_cfg.data_root)
    enable_xa = bool(getattr(train_cfg, "enable_cross_attention", False))
    struct_root = getattr(train_cfg, "structural_data_root", None) or data_root
    tract_root = getattr(train_cfg, "tract_data_root", None)
    if enable_xa and tract_root is None:
        logger.error("enable_cross_attention=True but tract_data_root is missing")
        return 1

    registry_path = train_cfg.registry_path
    if registry_path is None:
        logger.error("registry_path required for age stratification")
        return 1

    effective_pairs_csv = pairs_csv if pairs_csv is not None else train_cfg.pairs_csv
    if no_age_bin and not stratum_label:
        stratum_label = Path(str(effective_pairs_csv)).stem
    # Lazy load (preload=False): analysis only iterates OOF val folds and full
    # RAM preload of ~1.4k pairs routinely OOMs on shared login nodes.
    ds = TwinBrainDataset(
        data_root,
        pairs_csv=effective_pairs_csv,
        include_zygosities=set(train_cfg.include_zygosities),
        preload=False,
        registry_path=registry_path
        if (train_cfg.use_covariate_conditioning or train_cfg.resolved_comorb_mode() != "off")
        else registry_path,
        clinical_codebook_path=train_cfg.clinical_codebook_path,
        covariate_fields=train_cfg.covariate_fields
        if train_cfg.use_covariate_conditioning
        else None,
        use_comorbidity_nodes=train_cfg.resolved_comorb_mode() == "graph_integrated",
        comorb_mode=train_cfg.resolved_comorb_mode(),  # type: ignore[arg-type]
        enable_cross_attention=enable_xa,
        structural_data_root=struct_root if enable_xa else None,
        tract_data_root=tract_root if enable_xa else None,
    )
    collate_fn = (
        make_twin_collate_fn(
            enable_cross_attention=True,
            structural_subjects_dir=ds.structural_subjects_dir,
            tract_subjects_dir=ds.tract_subjects_dir,
        )
        if enable_xa
        else twin_collate
    )
    pairs_df = pd.DataFrame(ds.pairs)
    subject_ids = sorted(
        set(pairs_df["subject_a"].astype(str)) | set(pairs_df["subject_b"].astype(str))
    )
    ages_by_subject = load_subject_ages(registry_path, subject_ids=subject_ids)
    logger.info(
        "Loaded ages for %d / %d subjects from %s",
        len(ages_by_subject),
        len(subject_ids),
        registry_path,
    )

    splits = list(
        family_stratified_kfold(
            pairs_df,
            n_splits=train_cfg.n_splits,
            shuffle=True,
            seed=train_cfg.seed,
        )
    )
    if not splits:
        logger.error("No CV splits produced")
        return 1

    fold_indices = list(folds) if folds is not None else list(range(len(splits)))
    edge_meta = upper_tri_edge_table()
    per_fold_frames: list[pd.DataFrame] = []

    for fold in fold_indices:
        if fold < 0 or fold >= len(splits):
            logger.error("Fold %d out of range (n_splits=%d)", fold, len(splits))
            return 1
        ckpt = resolve_fold_checkpoint(checkpoint_dir, fold, checkpoint_kind)
        if not ckpt.is_file():
            logger.warning("Skipping fold %d — missing checkpoint %s", fold, ckpt)
            continue

        train_idx, val_idx = splits[fold]
        cache_dirty = False
        if train_cfg.use_covariate_conditioning:
            ds.covariate_normalizer = _fit_fold_covariate_normalizer(
                train_cfg, pairs_df, train_idx.tolist()
            )
            cache_dirty = True
        if train_cfg.resolved_comorb_mode() != "off":
            ds.comorbidity_normalizer = _fit_fold_comorbidity_normalizer(
                train_cfg, pairs_df, train_idx.tolist()
            )
            cache_dirty = True
        if cache_dirty:
            ds._cache.clear()

        logger.info(
            "Fold %d: loading %s (kind=%s)", fold, ckpt.name, checkpoint_kind
        )
        model = build_siamese_model(train_cfg.to_siamese()).to(device)
        if enable_xa:
            attach_cross_attention_modules(model, device)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        logger.info("Fold %d: checkpoint loaded; building val loader (%d pairs)", fold, len(val_idx))

        val_loader = DataLoader(
            Subset(ds, val_idx.tolist()),
            batch_size=train_cfg.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            drop_last=False,
        )
        sims, zygosities, ages = collect_fold_edge_sims(
            model,
            val_loader,
            device,
            pairs_df,
            np.asarray(val_idx),
            ages_by_subject,
            edge_repr=edge_repr,
            max_val_batches=max_val_batches,
        )
        if sims.size == 0:
            logger.warning("Fold %d produced no pairs; skipping", fold)
            continue

        fold_df = compute_edge_heritability_for_fold(
            sims,
            zygosities,
            ages,
            edge_meta,
            fold=fold,
            min_pairs=min_pairs,
            stratum_label=stratum_label if no_age_bin else None,
        )
        per_fold_frames.append(fold_df)
        logger.info(
            "Fold %d: %d val pairs, %d edge×age rows",
            fold,
            sims.shape[0],
            len(fold_df),
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    agg_df, per_fold_df = compute_edge_heritability(per_fold_frames)
    if agg_df.empty:
        logger.error("No folds produced edge heritability estimates")
        return 1

    csv_path = out_dir / "edge_heritability.csv"
    per_fold_path = out_dir / "edge_heritability_per_fold.csv"
    agg_df.to_csv(csv_path, index=False)
    per_fold_df.to_csv(per_fold_path, index=False)
    logger.info("Wrote %s (%d rows)", csv_path, len(agg_df))
    logger.info("Wrote %s (%d rows)", per_fold_path, len(per_fold_df))

    if no_age_bin:
        plot_top_k_edge_network(
            agg_df,
            out_dir / "edge_heritability_top20_network.png",
            weight_col="h2_edge",
            top_k=top_k_network,
            title=f"Top {top_k_network} heritable edges — {stratum_label}",
            landmark_stems=landmark_stems,
            dpi=dpi,
        )
        # Also save under the generic network name for batch consumers.
        plot_top_k_edge_network(
            agg_df,
            out_dir / "edge_heritability_network.png",
            weight_col="h2_edge",
            top_k=top_k_network,
            title=f"Top {top_k_network} heritable edges — {stratum_label}",
            landmark_stems=landmark_stems,
            dpi=dpi,
        )
    else:
        plot_edge_heritability_network(
            agg_df,
            out_dir / "edge_heritability_network.png",
            landmark_stems=landmark_stems,
            collapse_hemispheres=collapse_hemispheres,
            dpi=dpi,
        )
        plot_edge_heatmap(
            agg_df,
            out_dir / "edge_heritability_top_evolving.png",
            top_k=top_k_edges,
            dpi=dpi,
        )

    # Compact summary JSON for quick inspection
    finite = agg_df["h2_edge"].to_numpy(dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    summary = {
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_kind": checkpoint_kind,
        "edge_repr": edge_repr,
        "min_pairs": min_pairs,
        "pairs_csv": str(effective_pairs_csv),
        "no_age_bin": bool(no_age_bin),
        "stratum_label": stratum_label,
        "n_folds": int(per_fold_df["fold"].nunique()) if not per_fold_df.empty else 0,
        "n_edges": int(agg_df["edge_id"].nunique()),
        "h2_edge_mean_over_all": float(np.mean(finite)) if finite.size else None,
        "h2_edge_median_over_all": float(np.median(finite)) if finite.size else None,
        "artifacts": {
            "edge_heritability_csv": str(csv_path),
            "edge_heritability_per_fold_csv": str(per_fold_path),
            "network_png": str(out_dir / "edge_heritability_network.png"),
            "heatmap_png": str(out_dir / "edge_heritability_top_evolving.png"),
            "top_k_network_png": str(out_dir / "edge_heritability_top20_network.png"),
        },
    }
    (out_dir / "edge_analysis_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Done. Mean edge h² (all finite cells)=%s", summary["h2_edge_mean_over_all"])
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_folds(raw: Optional[str]) -> Optional[list[int]]:
    if raw is None or str(raw).strip() == "":
        return None
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    return [int(p) for p in parts]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "run38.yaml",
        help="YAML pointer config (train_config / checkpoint_dir / checkpoint_kind).",
    )
    p.add_argument(
        "--checkpoint_dir",
        "--checkpoint-dir",
        dest="checkpoint_dir",
        type=Path,
        default=None,
        help="Directory with fold_*_best_*.pt (overrides YAML).",
    )
    p.add_argument(
        "--out_dir",
        "--out-dir",
        dest="out_dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "edge_analysis",
        help="Output directory for CSV + figures.",
    )
    p.add_argument(
        "--checkpoint-kind",
        default=None,
        choices=["embedding", "classification", "pareto", "heritability"],
        help="Which specialized checkpoint to load (default: from YAML or embedding).",
    )
    p.add_argument(
        "--edge-repr",
        default="concat",
        choices=["concat", "hadamard"],
        help="Edge vector definition after per-node L2 normalization.",
    )
    p.add_argument(
        "--min-pairs",
        type=int,
        default=5,
        help="Minimum MZ and DZ pairs per age bin per fold for a finite h².",
    )
    p.add_argument(
        "--landmark-regions",
        type=str,
        default=",".join(DEFAULT_LANDMARK_STEMS),
        help="Comma-separated DK stems for the landmark network plot.",
    )
    p.add_argument(
        "--collapse-hemispheres",
        action="store_true",
        help=(
            "Average same-hemisphere homologous landmark edges into a 5-node "
            "stem graph (default: keep L/R distinct)."
        ),
    )
    p.add_argument(
        "--top-k-edges",
        type=int,
        default=25,
        help="Number of top variance edges in the heatmap.",
    )
    p.add_argument(
        "--folds",
        type=str,
        default=None,
        help="Comma-separated fold indices (default: all).",
    )
    p.add_argument("--seed", type=int, default=None, help="Override TrainConfig.seed.")
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "mps", "cuda", "cpu"],
    )
    p.add_argument("--dpi", type=int, default=140)
    p.add_argument(
        "--max-val-batches",
        type=int,
        default=None,
        help="Smoke/debug: encode only the first N validation batches per fold.",
    )
    p.add_argument(
        "--pairs-csv",
        type=Path,
        default=None,
        help="Override TrainConfig pairs CSV (absolute path or relative to repo).",
    )
    p.add_argument(
        "--no-age-bin",
        action="store_true",
        help="Treat all pairs as one group (stratum_label) instead of Twin-A age bins.",
    )
    p.add_argument(
        "--stratum-label",
        type=str,
        default=None,
        help="Group label used with --no-age-bin (default: pairs CSV stem).",
    )
    p.add_argument(
        "--top-k-network",
        type=int,
        default=20,
        help="Top-k edges for the single-panel stratum network plot (--no-age-bin).",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config_path = _resolve_repo_path(args.config)
    if not config_path.is_file():
        logger.error("Missing config: %s", config_path)
        return 1
    ycfg = load_yaml_config(config_path)

    train_config_path = _resolve_repo_path(
        ycfg.get("train_config", "runs/38_emb_auc_push/config.json")
    )
    if not train_config_path.is_file():
        logger.error("Missing train_config JSON: %s", train_config_path)
        return 1
    train_cfg = load_train_config(train_config_path)
    if args.seed is not None:
        train_cfg.seed = int(args.seed)

    ckpt_raw = args.checkpoint_dir or ycfg.get("checkpoint_dir")
    if ckpt_raw is None:
        logger.error("checkpoint_dir not set in CLI or YAML")
        return 1
    checkpoint_dir = _resolve_repo_path(ckpt_raw)
    if not checkpoint_dir.is_dir():
        logger.error("checkpoint_dir is not a directory: %s", checkpoint_dir)
        return 1

    checkpoint_kind = (
        args.checkpoint_kind
        or ycfg.get("checkpoint_kind")
        or "embedding"
    )
    out_dir = _resolve_repo_path(args.out_dir)
    landmark_stems = [
        s.strip() for s in str(args.landmark_regions).split(",") if s.strip()
    ]
    folds = _parse_folds(args.folds)
    pairs_csv = (
        _resolve_repo_path(args.pairs_csv) if args.pairs_csv is not None else None
    )

    return run_analysis(
        train_cfg=train_cfg,
        checkpoint_dir=checkpoint_dir,
        out_dir=out_dir,
        checkpoint_kind=str(checkpoint_kind),
        edge_repr=args.edge_repr,
        min_pairs=int(args.min_pairs),
        landmark_stems=landmark_stems,
        collapse_hemispheres=bool(args.collapse_hemispheres),
        top_k_edges=int(args.top_k_edges),
        folds=folds,
        device_str=args.device,
        dpi=int(args.dpi),
        max_val_batches=args.max_val_batches,
        pairs_csv=pairs_csv,
        no_age_bin=bool(args.no_age_bin),
        stratum_label=args.stratum_label,
        top_k_network=int(args.top_k_network),
    )


if __name__ == "__main__":
    raise SystemExit(main())
