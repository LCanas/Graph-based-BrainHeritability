#!/usr/bin/env python
"""2×2 fsaverage surface + orthogonal volume views of the heritability atlas.

The heritability NIfTI is painted in native ``aparc+aseg`` space. For surface
projection we resample to MNI152 (nearest) then sample onto fsaverage pial
meshes via ``nilearn.surface.vol_to_surf``.

Usage
-----
    env_gnn/bin/python scripts/plot_heritability_surface.py \\
        --stat-map results/maps/heritability_atlas_3d.nii.gz \\
        --output-dir results/maps
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--stat-map",
        type=Path,
        default=REPO_ROOT / "results/maps/heritability_atlas_3d.nii.gz",
        help="Heritability scalar volume (DK-painted)",
    )
    p.add_argument(
        "--summary-json",
        type=Path,
        default=REPO_ROOT / "results/maps/heritability_regions_summary.json",
        help="Optional JSON for title metadata",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results/maps",
        help="Directory for PNG outputs",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=0.35,
        help="Surface display threshold for heritability H (hide weak genetic signal)",
    )
    p.add_argument(
        "--env-threshold",
        type=float,
        default=0.70,
        help=(
            "Surface display threshold for E = 1 − H. "
            "Must be high so only least-heritable parcels light up "
            "(low thresholds make E look like the same cortical footprint as H)."
        ),
    )
    p.add_argument("--cmap", type=str, default="inferno", help="Colormap for heritability (H)")
    p.add_argument(
        "--env-cmap",
        type=str,
        default="cividis",
        help="Colormap for environmental index E = 1 − H (distinct from H)",
    )
    p.add_argument(
        "--skip-environmental",
        action="store_true",
        help="Do not write environmental (least-heritable) 2×2 / NIfTI",
    )
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--mni-resolution", type=int, default=2, choices=[1, 2])
    p.add_argument(
        "--mz-stat-map",
        type=Path,
        default=None,
        help="MZ-only heritability volume (enables dual-panel MZ vs DZ figure)",
    )
    p.add_argument(
        "--dz-stat-map",
        type=Path,
        default=None,
        help="DZ-only heritability volume (enables dual-panel MZ vs DZ figure)",
    )
    p.add_argument(
        "--skip-pooled",
        action="store_true",
        help="Skip pooled (all-zygosity) surface/ortho/env plots; only MZ–DZ dual panel",
    )
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def _load_title(summary_json: Optional[Path], h_threshold: float) -> str:
    base = f"Most-heritable peaks  H  (display H ≥ {h_threshold:g})"
    if summary_json is None or not summary_json.is_file():
        return base
    raw = json.loads(summary_json.read_text())
    n_obs = raw.get("n_observations", "?")
    n_folds = raw.get("n_folds", "?")
    return f"{base}  ·  n={n_obs}, {n_folds}-fold held-out CV"


def _load_environmental_title(summary_json: Optional[Path], env_threshold: float) -> str:
    base = f"Least-heritable peaks  E = 1 − H  (display E ≥ {env_threshold:g})"
    if summary_json is None or not summary_json.is_file():
        return base
    raw = json.loads(summary_json.read_text())
    n_obs = raw.get("n_observations", "?")
    n_folds = raw.get("n_folds", "?")
    return f"{base}  ·  n={n_obs}, {n_folds}-fold held-out CV"


def write_environmental_atlas_nifti(
    summary_json: Path,
    heritability_nifti: Path,
    output_path: Path,
) -> Path:
    """Paint E = 1 − H onto the same DK template geometry as the H atlas."""
    raw = json.loads(summary_json.read_text())
    if "H_vector" in raw:
        H = np.asarray(raw["H_vector"], dtype=np.float64)
    else:
        regions = sorted(raw.get("regions", []), key=lambda r: int(r.get("index", 0)))
        H = np.asarray([float(r["H"]) for r in regions], dtype=np.float64)
    if H.size != 68:
        raise ValueError(f"Expected 68-region H vector, got {H.size}")
    E = np.clip(1.0 - H, 0.0, 1.0)

    # Reuse affine/header from the H volume; paint via label template path in summary.
    template = raw.get("template_atlas")
    if template is None or not Path(template).is_file():
        # Fallback: invert non-zero voxels of the existing H NIfTI (same geometry).
        img = nib.load(str(heritability_nifti))
        data = np.asarray(img.get_fdata(), dtype=np.float32)
        mask = data > 0
        env = np.zeros_like(data, dtype=np.float32)
        env[mask] = np.clip(1.0 - data[mask], 0.0, 1.0)
        out = nib.Nifti1Image(env, img.affine, img.header)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(out, str(output_path))
        return output_path.resolve()

    from src.utils.visualization import paint_dk_regions_to_volume

    return paint_dk_regions_to_volume(
        E.astype(np.float32),
        Path(template),
        output_path,
        fill_background=0.0,
    ).resolve()


def _short_region_name(name: str) -> str:
    for prefix in ("ctx-lh-", "ctx-rh-"):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def plot_top15_barchart(
    summary_json: Path,
    output_path: Path,
    *,
    top_k: int = 15,
    dpi: int = 200,
    title: str,
) -> Path:
    raw = json.loads(summary_json.read_text())
    regions = raw.get("regions", [])
    if not regions:
        raise ValueError(f"No regions in {summary_json}")

    ranked = sorted(regions, key=lambda r: float(r.get("H", 0.0)), reverse=True)[:top_k]
    names = [_short_region_name(str(r["name"])) for r in ranked]
    values = [float(r["H"]) for r in ranked]

    fig, ax = plt.subplots(figsize=(10, 6), dpi=dpi)
    y_pos = np.arange(len(names))
    ax.barh(y_pos, values, color="steelblue")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Heritability index H")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path.resolve()


def plot_bottom15_barchart(
    summary_json: Path,
    output_path: Path,
    *,
    bottom_k: int = 15,
    dpi: int = 200,
    title: str,
) -> Path:
    """Lowest-H regions (environmental / least heritable)."""
    raw = json.loads(summary_json.read_text())
    regions = raw.get("regions", [])
    if not regions:
        raise ValueError(f"No regions in {summary_json}")

    ranked = sorted(regions, key=lambda r: float(r.get("H", 0.0)))[:bottom_k]
    names = [_short_region_name(str(r["name"])) for r in ranked]
    values = [float(r["H"]) for r in ranked]

    fig, ax = plt.subplots(figsize=(10, 6), dpi=dpi)
    y_pos = np.arange(len(names))
    ax.barh(y_pos, values, color="#C44E52")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Heritability index H")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path.resolve()


def _vol_to_fsaverage_textures(
    stat_map_path: Path,
    *,
    mni_resolution: int,
    mesh: str = "fsaverage6",
) -> tuple[np.ndarray, np.ndarray, Any]:
    """Resample volume → MNI → fsaverage pial textures (left, right) + mesh bundle.

    Defaults to ``fsaverage6`` (sharper than fsaverage5; much lighter than full
    fsaverage) so surface panels stay crisp at publication DPI on login nodes.
    """
    from nilearn import datasets, image, surface

    img = nib.load(str(stat_map_path))
    mni = datasets.load_mni152_template(resolution=mni_resolution)
    resampled = image.resample_to_img(img, mni, interpolation="nearest")
    fs = datasets.fetch_surf_fsaverage(mesh=mesh)
    tex_l = surface.vol_to_surf(
        resampled,
        fs.pial_left,
        radius=2.0,
        interpolation="nearest_most_frequent",
    )
    tex_r = surface.vol_to_surf(
        resampled,
        fs.pial_right,
        radius=2.0,
        interpolation="nearest_most_frequent",
    )
    return tex_l, tex_r, fs


def _tighten_surf_ax(ax) -> None:
    """Pull the camera in so the cortex fills more of each panel."""
    try:
        ax.dist = 5.4
    except Exception:  # noqa: BLE001
        pass
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:  # noqa: BLE001
        pass
    ax.set_axis_off()


def _render_surf_panel_rgb(
    mesh,
    tex,
    *,
    hemi: str,
    view: str,
    cmap: str,
    threshold: float,
    vmax: float,
    bg,
    dpi: int,
) -> np.ndarray:
    """Render one hemisphere view and return a tightly cropped RGB array."""
    from nilearn import plotting

    # Larger canvas + 2× supersample so the composite stays sharp after crop/resize.
    render_dpi = max(int(dpi), 300) * 2
    fig = plt.figure(figsize=(5.6, 4.8), dpi=render_dpi, facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    plotting.plot_surf_stat_map(
        mesh,
        stat_map=tex,
        hemi=hemi,
        view=view,
        cmap=cmap,
        threshold=threshold,
        vmax=vmax,
        bg_map=bg,
        axes=ax,
        colorbar=False,
        title=None,
    )
    _tighten_surf_ax(ax)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    plt.close(fig)
    # Trim near-white margins so the cortex fills the panel.
    gray = rgb.mean(axis=2)
    mask = gray < 242
    if mask.any():
        rows = np.where(mask.any(axis=1))[0]
        cols = np.where(mask.any(axis=0))[0]
        pad = 8
        r0 = max(int(rows[0]) - pad, 0)
        r1 = min(int(rows[-1]) + pad + 1, rgb.shape[0])
        c0 = max(int(cols[0]) - pad, 0)
        c1 = min(int(cols[-1]) + pad + 1, rgb.shape[1])
        rgb = rgb[r0:r1, c0:c1]
    return rgb


def _add_large_surf_colorbar(
    fig,
    *,
    cmap: str,
    vmin: float,
    vmax: float,
    label: str = "H",
) -> None:
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    cax = fig.add_axes([0.90, 0.10, 0.042, 0.76])
    sm = ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(label, fontsize=13)
    cb.ax.tick_params(labelsize=11)


def plot_surface_2x2(
    stat_map_path: Path,
    output_path: Path,
    *,
    threshold: float,
    cmap: str,
    dpi: int,
    mni_resolution: int,
    title: str,
    vmax: Optional[float] = None,
) -> Path:
    from nilearn import plotting

    tex_l, tex_r, fs = _vol_to_fsaverage_textures(
        stat_map_path, mni_resolution=mni_resolution
    )
    above = np.concatenate([tex_l[tex_l >= threshold], tex_r[tex_r >= threshold]])
    data_vmax = float(np.max(above)) if above.size else float(max(np.max(tex_l), np.max(tex_r)))
    use_vmax = float(vmax) if vmax is not None else data_vmax
    logger.info(
        "Surface samples: lh nonzero=%d max=%.3f | rh nonzero=%d max=%.3f | "
        "display threshold=%.3f vmax=%.3f above=%d",
        int(np.count_nonzero(tex_l)),
        float(np.max(tex_l)),
        int(np.count_nonzero(tex_r)),
        float(np.max(tex_r)),
        threshold,
        use_vmax,
        int(above.size),
    )

    from mpl_toolkits.axes_grid1 import ImageGrid

    fig = plt.figure(figsize=(10.2, 8.4), dpi=dpi)
    grid = ImageGrid(
        fig,
        111,
        nrows_ncols=(2, 2),
        axes_pad=(0.12, 0.28),
        cbar_mode="single",
        cbar_location="right",
        cbar_size="6%",
        cbar_pad=0.12,
    )
    panels = (
        ("left", "lateral", fs.infl_left, fs.sulc_left, tex_l),
        ("right", "lateral", fs.infl_right, fs.sulc_right, tex_r),
        ("left", "medial", fs.infl_left, fs.sulc_left, tex_l),
        ("right", "medial", fs.infl_right, fs.sulc_right, tex_r),
    )
    for ax, (hemi, view, mesh, bg, tex) in zip(grid, panels):
        rgb = _render_surf_panel_rgb(
            mesh,
            tex,
            hemi=hemi,
            view=view,
            cmap=cmap,
            threshold=threshold,
            vmax=use_vmax,
            bg=bg,
            dpi=dpi,
        )
        ax.imshow(rgb, interpolation="bilinear")
        ax.set_axis_off()
        ax.set_title(f"{hemi.upper()} {view}", fontsize=11, pad=4)

    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    sm = ScalarMappable(norm=Normalize(vmin=threshold, vmax=use_vmax), cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=grid.cbar_axes[0])
    cb.set_label("Regional heritability index H (unitless; display H ≥ 0.15)", fontsize=13)
    cb.ax.tick_params(labelsize=11)
    fig.suptitle(title, fontsize=13, y=0.98)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_dpi = max(int(dpi), 300)
    fig.savefig(output_path, dpi=out_dpi, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(output_path.with_suffix(".pdf"), dpi=out_dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return output_path.resolve()


def plot_mz_vs_dz_dual_panel(
    mz_stat_map: Path,
    dz_stat_map: Path,
    output_path: Path,
    *,
    threshold: float,
    cmap: str,
    dpi: int,
    mni_resolution: int,
    mz_title: str = "Mean MZ saliency",
    dz_title: str = "Mean DZ saliency",
    vmax: Optional[float] = None,
    colorbar_label: str = "Regional saliency (unitless; display ≥ threshold)",
) -> Path:
    """Stacked 2×2 surface blocks (MZ then DZ) matching the pooled H atlas layout."""
    tex_mz_l, tex_mz_r, fs = _vol_to_fsaverage_textures(
        mz_stat_map, mni_resolution=mni_resolution
    )
    tex_dz_l, tex_dz_r, _ = _vol_to_fsaverage_textures(
        dz_stat_map, mni_resolution=mni_resolution
    )
    stacked = np.concatenate(
        [
            tex_mz_l[tex_mz_l >= threshold],
            tex_mz_r[tex_mz_r >= threshold],
            tex_dz_l[tex_dz_l >= threshold],
            tex_dz_r[tex_dz_r >= threshold],
        ]
    )
    if stacked.size:
        data_vmax = float(np.max(stacked))
    else:
        data_vmax = float(
            max(
                np.max(tex_mz_l),
                np.max(tex_mz_r),
                np.max(tex_dz_l),
                np.max(tex_dz_r),
            )
        )
    use_vmax = float(vmax) if vmax is not None else data_vmax

    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    panel_views = (
        ("left", "lateral"),
        ("right", "lateral"),
        ("left", "medial"),
        ("right", "medial"),
    )
    blocks = (
        (mz_title, tex_mz_l, tex_mz_r),
        (dz_title, tex_dz_l, tex_dz_r),
    )

    fig = plt.figure(figsize=(10.2, 16.8), dpi=max(int(dpi), 300))
    outer = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.0, 0.055],
        height_ratios=[1.0, 1.0],
        wspace=0.06,
        hspace=0.14,
    )
    cbar_ax = fig.add_subplot(outer[:, 1])

    for row_idx, (block_title, tex_l, tex_r) in enumerate(blocks):
        inner = outer[row_idx, 0].subgridspec(2, 2, wspace=0.04, hspace=0.06)
        textures = {"left": tex_l, "right": tex_r}
        meshes = {"left": fs.infl_left, "right": fs.infl_right}
        bgs = {"left": fs.sulc_left, "right": fs.sulc_right}
        for col_idx, (hemi, view) in enumerate(panel_views):
            ax = fig.add_subplot(inner[col_idx // 2, col_idx % 2])
            rgb = _render_surf_panel_rgb(
                meshes[hemi],
                textures[hemi],
                hemi=hemi,
                view=view,
                cmap=cmap,
                threshold=threshold,
                vmax=use_vmax,
                bg=bgs[hemi],
                dpi=dpi,
            )
            ax.imshow(rgb, interpolation="bilinear")
            ax.set_axis_off()
            prefix = f"{block_title}\n" if col_idx == 0 else ""
            ax.set_title(f"{prefix}{hemi.upper()} {view}", fontsize=10, pad=3)
        # row titles handled on first column panel

    sm = ScalarMappable(norm=Normalize(vmin=threshold, vmax=use_vmax), cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cbar_ax)
    cb.set_label(
        colorbar_label.replace("threshold", f"{threshold:g}"),
        fontsize=12,
    )
    cb.ax.tick_params(labelsize=10)
    fig.suptitle(
        "Dual-panel attribution saliency  ·  MZ vs DZ (Champion Siamese GNN)",
        fontsize=13,
        y=0.995,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_dpi = max(int(dpi), 300)
    fig.savefig(output_path, dpi=out_dpi, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(output_path.with_suffix(".pdf"), dpi=out_dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    logger.info("Wrote dual-panel MZ vs DZ surface: %s", output_path)
    return output_path.resolve()


def plot_volume_ortho(
    stat_map_path: Path,
    output_path: Path,
    *,
    threshold: float,
    cmap: str,
    dpi: int,
    title: str,
    vmax: Optional[float] = None,
) -> Path:
    from nilearn import plotting

    img = nib.load(str(stat_map_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = dict(
        display_mode="ortho",
        cut_coords=None,
        cmap=cmap,
        threshold=threshold,
        colorbar=True,
        title=title,
    )
    if vmax is not None:
        kwargs["vmax"] = vmax
    display = plotting.plot_stat_map(img, **kwargs)
    display.savefig(str(output_path), dpi=dpi)
    display.close()
    return output_path.resolve()


def _n_obs_from_summary(path: Optional[Path]) -> str:
    if path is None or not path.is_file():
        return "?"
    try:
        return str(json.loads(path.read_text()).get("n_observations", "?"))
    except (OSError, json.JSONDecodeError, TypeError):
        return "?"


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    output_dir = args.output_dir.expanduser().resolve()
    summary = args.summary_json.expanduser().resolve() if args.summary_json else None

    mz_map = args.mz_stat_map.expanduser().resolve() if args.mz_stat_map else None
    dz_map = args.dz_stat_map.expanduser().resolve() if args.dz_stat_map else None
    # Auto-detect sibling MZ/DZ volumes next to the pooled atlas when present.
    if mz_map is None or dz_map is None:
        pooled_parent = args.stat_map.expanduser().resolve().parent
        cand_mz = pooled_parent / "heritability_atlas_3d_mz.nii.gz"
        cand_dz = pooled_parent / "heritability_atlas_3d_dz.nii.gz"
        if mz_map is None and cand_mz.is_file():
            mz_map = cand_mz
        if dz_map is None and cand_dz.is_file():
            dz_map = cand_dz

    if mz_map is not None and dz_map is not None:
        if not mz_map.is_file() or not dz_map.is_file():
            logger.error("MZ/DZ maps missing: mz=%s dz=%s", mz_map, dz_map)
            return 1
        mz_sum = mz_map.parent / "heritability_regions_summary_mz.json"
        dz_sum = dz_map.parent / "heritability_regions_summary_dz.json"
        dual_out = plot_mz_vs_dz_dual_panel(
            mz_map,
            dz_map,
            output_dir / "heritability_surface_mz_vs_dz.png",
            threshold=args.threshold,
            cmap=args.cmap,
            dpi=args.dpi,
            mni_resolution=args.mni_resolution,
            mz_title=f"Mean MZ saliency  (n={_n_obs_from_summary(mz_sum)})",
            dz_title=f"Mean DZ saliency  (n={_n_obs_from_summary(dz_sum)})",
            vmax=None,
            colorbar_label="Regional saliency (unitless; display ≥ threshold)",
        )
        logger.info("Wrote %s", dual_out)
    elif args.skip_pooled:
        logger.error(
            "--skip-pooled requires MZ and DZ atlases "
            "(pass --mz-stat-map / --dz-stat-map or place "
            "heritability_atlas_3d_{mz,dz}.nii.gz beside --stat-map)"
        )
        return 1

    if args.skip_pooled:
        return 0

    stat_map = args.stat_map.expanduser().resolve()
    if not stat_map.is_file():
        logger.error("Stat map not found: %s", stat_map)
        return 1

    title = _load_title(summary, args.threshold)
    # Symmetric peak display: high H vs high E (= low H), not the full cortex.
    logger.info(
        "Display thresholds: H ≥ %.3f (genetic peaks) | E ≥ %.3f (least-heritable peaks)",
        args.threshold,
        args.env_threshold,
    )

    surf_out = plot_surface_2x2(
        stat_map,
        output_dir / "heritability_surface_2x2.png",
        threshold=args.threshold,
        cmap=args.cmap,
        dpi=args.dpi,
        mni_resolution=args.mni_resolution,
        title=title,
        vmax=1.0,
    )
    logger.info("Wrote %s", surf_out)

    ortho_out = plot_volume_ortho(
        stat_map,
        output_dir / "heritability_volume_ortho.png",
        threshold=args.threshold,
        cmap=args.cmap,
        dpi=args.dpi,
        title=title,
        vmax=1.0,
    )
    logger.info("Wrote %s", ortho_out)

    if summary is not None and summary.is_file() and not args.skip_environmental:
        env_nii = output_dir / "environmental_atlas_3d.nii.gz"
        env_path = write_environmental_atlas_nifti(summary, stat_map, env_nii)
        logger.info("Wrote %s", env_path)
        env_title = _load_environmental_title(summary, args.env_threshold)
        env_surf = plot_surface_2x2(
            env_path,
            output_dir / "environmental_surface_2x2.png",
            threshold=args.env_threshold,
            cmap=args.env_cmap,
            dpi=args.dpi,
            mni_resolution=args.mni_resolution,
            title=env_title,
            vmax=1.0,
        )
        logger.info("Wrote %s", env_surf)
        env_ortho = plot_volume_ortho(
            env_path,
            output_dir / "environmental_volume_ortho.png",
            threshold=args.env_threshold,
            cmap=args.env_cmap,
            dpi=args.dpi,
            title=env_title,
            vmax=1.0,
        )
        logger.info("Wrote %s", env_ortho)

    if summary is not None and summary.is_file():
        bar_out = plot_top15_barchart(
            summary,
            output_dir / "heritability_top15_barchart.png",
            dpi=args.dpi,
            title=f"Top {15} regions by H (most heritable / genetic)",
        )
        logger.info("Wrote %s", bar_out)
        bottom_out = plot_bottom15_barchart(
            summary,
            output_dir / "heritability_bottom15_barchart.png",
            dpi=args.dpi,
            title=f"Bottom {15} regions by H (least heritable / environmental)",
        )
        logger.info("Wrote %s", bottom_out)
    else:
        logger.warning("Skipping H bar charts — summary JSON not found: %s", summary)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
