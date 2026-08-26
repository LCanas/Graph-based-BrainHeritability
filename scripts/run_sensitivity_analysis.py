#!/usr/bin/env python
"""Demographic sensitivity analysis: stratify pairs, run champion pipeline, aggregate metrics.

Usage
-----
    python scripts/run_sensitivity_analysis.py --dry-run
    python scripts/run_sensitivity_analysis.py --device cuda
    python scripts/run_sensitivity_analysis.py --strata age_80_above --skip-atlas
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis.sensitivity_strata import (  # noqa: E402
    ALL_STRATA,
    StratumSlice,
    adaptive_n_splits,
    build_demographics_lookup,
    build_master_summary,
    extract_stratum_metrics,
    format_results_markdown,
    slice_pairs_by_strata,
    write_stratum_csvs,
)

logger = logging.getLogger(__name__)

DEFAULT_COHORT = REPO_ROOT / "data/structural/twinsuk_cohort_ct_sa"
DEFAULT_PAIRS = DEFAULT_COHORT / "pairs_valid.csv"
DEFAULT_REGISTRY = REPO_ROOT / "data/twinsuk_registry.csv"
DEFAULT_CODEBOOK = REPO_ROOT / "data/clinical_data_20260513.json"
DEFAULT_SENSITIVITY_DIR = REPO_ROOT / "data/sensitivity"
DEFAULT_TWINSUK = Path("/scratch/users/k22030155/TwinsUK_T1")
SCRATCH_REPO = Path("/scratch/users/k22030155/NeuroSpectral-GNN")
SCRATCH_PYTHON = SCRATCH_REPO / "env_gnn/bin/python"
LOG_DIR = REPO_ROOT / "logs/slurm"
_BASE_CONFIG: dict[str, Any] = {
    "model_variant": "graph_only_concat",
    "in_channels": 2,
    "modality_parts": 2,
    "modality_names": ["CT", "SA"],
    "pooling": "topk",
    "topk_ratio": 0.5,
    "num_communities": 4,
    "covariate_conditioning": True,
    "conditioning_mode": "concat",
    "covariate_fields": ["Age", "Sex", "Education"],
    "gcn_channel_dims": [64, 32, 16],
    "num_layers": 3,
    "max_epochs": 50,
    "batch_size": 8,
    "n_splits": 5,
}

ARM4_CONFIG: dict[str, Any] = {
    **_BASE_CONFIG,
    "arm": 4,
    "label": "learned_edge_weighting",
    "covariate_conditioning": False,
    "use_triplet_loss": True,
    "age_matched_triplets": False,
    "learnable_edges": True,
}

ARM5_CONFIG: dict[str, Any] = {
    **_BASE_CONFIG,
    "arm": 5,
    "label": "covariate_conditioning_only",
    "use_triplet_loss": False,
    "age_matched_triplets": False,
    "learnable_edges": False,
}

ARM6_CONFIG: dict[str, Any] = {
    **_BASE_CONFIG,
    "arm": 6,
    "label": "full_demographic_stack",
    "use_triplet_loss": True,
    "age_matched_triplets": True,
    "age_tolerance_years": 2.0,
    "learnable_edges": True,
}

# Back-compat alias for tests and callers expecting CHAMPION_CONFIG (Arm 5).
CHAMPION_CONFIG = ARM5_CONFIG


def _config_for_arm(arm: int) -> dict[str, Any]:
    configs = {4: ARM4_CONFIG, 5: ARM5_CONFIG, 6: ARM6_CONFIG}
    if arm not in configs:
        raise ValueError(f"Unsupported --arm {arm}; choose 4, 5, or 6")
    return configs[arm].copy()


def _run_prefix(arm: int) -> str:
    if arm == 4:
        return "sensitivity_arm4"
    if arm == 6:
        return "sensitivity_arm6"
    return "sensitivity"


def _default_population_run_dir(arm: int) -> Path:
    if arm == 4:
        return REPO_ROOT / "runs/twinsuk_ragconv_learned_connectivity"
    if arm == 6:
        return REPO_ROOT / "runs/twinsuk_ragconv_demographic_metric"
    raise ValueError(f"No default population run dir for arm {arm}")


def _default_master_json(arm: int, *, eval_only: bool = False) -> Path:
    if eval_only:
        if arm == 4:
            return REPO_ROOT / "results/sensitivity_eval_only_arm4_master.json"
        if arm == 6:
            return REPO_ROOT / "results/sensitivity_eval_only_arm6_master.json"
    if arm == 4:
        return REPO_ROOT / "results/sensitivity_analysis_arm4_master.json"
    if arm == 6:
        return REPO_ROOT / "results/sensitivity_analysis_arm6_master.json"
    return REPO_ROOT / "results/sensitivity_analysis_master.json"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--pairs-csv", type=Path, default=DEFAULT_PAIRS)
    p.add_argument("--data-root", type=Path, default=DEFAULT_COHORT)
    p.add_argument("--registry-path", type=Path, default=DEFAULT_REGISTRY)
    p.add_argument("--clinical-codebook", type=Path, default=DEFAULT_CODEBOOK)
    p.add_argument("--sensitivity-dir", type=Path, default=DEFAULT_SENSITIVITY_DIR)
    p.add_argument("--twinsuk-root", type=Path, default=DEFAULT_TWINSUK)
    p.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs")
    p.add_argument("--maps-dir", type=Path, default=REPO_ROOT / "results/maps")
    p.add_argument(
        "--arm",
        type=int,
        default=5,
        choices=[4, 5, 6],
        help="Arm 4=learned edges, Arm 5=covariates only, Arm 6=full stack",
    )
    p.add_argument("--master-json", type=Path, default=None)
    p.add_argument("--min-pairs", type=int, default=10)
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument(
        "--strata",
        nargs="+",
        default=None,
        choices=list(ALL_STRATA),
        help="Subset of strata to run (default: all)",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training; evaluate population checkpoints on stratified pairs.",
    )
    p.add_argument(
        "--population-run-dir",
        type=Path,
        default=None,
        help="Population checkpoint dir for --eval-only (default: arm-specific run).",
    )
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--skip-atlas", action="store_true")
    p.add_argument("--continue-on-error", action="store_true")
    p.add_argument("--device", default="cuda", choices=["auto", "cuda", "cpu", "mps"])
    p.add_argument(
        "--python",
        type=Path,
        default=None,
        help="Python interpreter for subprocesses (default: $PYTHON, scratch env_gnn, or sys.executable)",
    )
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def _resolve_python(python: Path | None) -> str:
    """Pick venv entrypoint; never resolve() symlinks (that drops site-packages)."""
    candidates: list[Path] = []
    if python is not None:
        candidates.append(python)
    env_python = os.environ.get("PYTHON")
    if env_python:
        candidates.append(Path(env_python))
    candidates.extend([SCRATCH_PYTHON, REPO_ROOT / "env_gnn/bin/python", Path(sys.executable)])
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    for venv_root in (SCRATCH_REPO, REPO_ROOT):
        pyvenv = venv_root / "env_gnn/pyvenv.cfg"
        if pyvenv.is_file():
            env["VIRTUAL_ENV"] = str(venv_root / "env_gnn")
            break
    return env


def _log_header(log_path: Path, title: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"\n=== {title} === {datetime.now(timezone.utc).isoformat()}\n")


def _run_subprocess(
    cmd: list[str],
    log_path: Path,
    *,
    cwd: Path,
) -> None:
    _log_header(log_path, "COMMAND")
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(" ".join(cmd) + "\n")
    with log_path.open("a", encoding="utf-8") as fh:
        subprocess.run(
            cmd,
            cwd=str(cwd),
            stdout=fh,
            stderr=subprocess.STDOUT,
            check=True,
            env=_subprocess_env(),
        )


def _train_cmd(
    python: str,
    *,
    data_root: Path,
    pairs_csv: Path,
    run_dir: Path,
    registry_path: Path,
    codebook_path: Path,
    n_splits: int,
    device: str,
    champion_config: dict[str, Any],
) -> list[str]:
    cmd = [
        python,
        str(REPO_ROOT / "training_routine/train.py"),
        "--data-root",
        str(data_root),
        "--pairs-csv",
        str(pairs_csv.resolve()),
        "--output-dir",
        str(run_dir),
        "--in-channels",
        "2",
        "--modality-parts",
        "2",
        "--modality-names",
        "CT",
        "SA",
        "--model-variant",
        champion_config["model_variant"],
        "--pooling",
        champion_config["pooling"],
        "--topk-ratio",
        str(champion_config["topk_ratio"]),
        "--num-communities",
        str(champion_config["num_communities"]),
        "--gcn-channel-dims",
        *[str(d) for d in champion_config["gcn_channel_dims"]],
        "--num-layers",
        str(champion_config["num_layers"]),
        "--max-epochs",
        str(champion_config["max_epochs"]),
        "--batch-size",
        str(champion_config["batch_size"]),
        "--n-splits",
        str(n_splits),
        "--device",
        device,
        "--include-zygosities",
        "MZ",
        "DZ",
    ]
    if champion_config.get("covariate_conditioning"):
        cmd.extend(
            [
                "--covariate-conditioning",
                "--registry-path",
                str(registry_path),
                "--clinical-codebook",
                str(codebook_path),
                "--covariate-fields",
                *champion_config["covariate_fields"],
                "--conditioning-mode",
                champion_config["conditioning_mode"],
            ]
        )
    if champion_config.get("use_triplet_loss"):
        cmd.append("--use-triplet-loss")
    if champion_config.get("age_matched_triplets"):
        cmd.append("--age-matched-triplets")
    if champion_config.get("learnable_edges"):
        cmd.append("--learnable-edges")
    return cmd


def _eval_cmd(
    python: str,
    *,
    run_dir: Path,
    pairs_csv: Path,
    data_root: Path,
    output_dir: Path,
    device: str,
) -> list[str]:
    return [
        python,
        str(REPO_ROOT / "scripts/evaluate_run.py"),
        "--run-dir",
        str(run_dir),
        "--pairs-csv",
        str(pairs_csv.resolve()),
        "--data-root",
        str(data_root),
        "--output-dir",
        str(output_dir),
        "--device",
        device,
    ]


def _atlas_cmd(
    python: str,
    *,
    run_dir: Path,
    data_root: Path,
    pairs_csv: Path,
    map_dir: Path,
    twinsuk_root: Path,
    device: str,
) -> list[str]:
    return [
        python,
        str(REPO_ROOT / "scripts/generate_heritability_atlas.py"),
        "--checkpoints-dir",
        str(run_dir),
        "--data-root",
        str(data_root),
        "--pairs-csv",
        str(pairs_csv.resolve()),
        "--output-dir",
        str(map_dir),
        "--twinsuk-root",
        str(twinsuk_root),
        "--ig-steps",
        "64",
        "--no-preload",
        "--device",
        device,
    ]


def _paths_for_stratum(
    name: str,
    pairs_csv: Path,
    runs_dir: Path,
    maps_dir: Path,
    *,
    run_prefix: str,
    eval_only: bool = False,
    population_run_dir: Path | None = None,
) -> dict[str, Path]:
    if eval_only:
        arm_tag = run_prefix.replace("sensitivity_", "")
        slug = f"{arm_tag}_{name}"
        eval_parent = runs_dir / "sensitivity_eval_only" / slug
        map_parent = maps_dir / "sensitivity_eval_only" / slug
        checkpoint_dir = population_run_dir or runs_dir
        return {
            "pairs_csv": pairs_csv,
            "run_dir": checkpoint_dir,
            "eval_dir": eval_parent / "eval",
            "eval_json": eval_parent / "eval" / "metrics_summary.json",
            "atlas_json": map_parent / "heritability_regions_summary.json",
            "log": LOG_DIR / f"eval_only_{slug}.log",
            "map_dir": map_parent,
        }

    slug = f"{run_prefix}_{name}"
    run_dir = runs_dir / slug
    return {
        "pairs_csv": pairs_csv,
        "run_dir": run_dir,
        "eval_dir": run_dir / "eval",
        "eval_json": run_dir / "eval" / "metrics_summary.json",
        "atlas_json": maps_dir / slug / "heritability_regions_summary.json",
        "log": LOG_DIR / f"{slug}.log",
        "map_dir": maps_dir / slug,
    }


def _execute_stratum(
    slc: StratumSlice,
    pairs_csv: Path,
    args: argparse.Namespace,
    python: str,
    *,
    champion_config: dict[str, Any],
    run_prefix: str,
    eval_only: bool = False,
    population_run_dir: Path | None = None,
) -> dict[str, Any]:
    paths = _paths_for_stratum(
        slc.name,
        pairs_csv,
        args.runs_dir,
        args.maps_dir,
        run_prefix=run_prefix,
        eval_only=eval_only,
        population_run_dir=population_run_dir,
    )
    n_splits = adaptive_n_splits(slc.n_pairs, args.n_splits)
    result: dict[str, Any] = {
        "n_pairs": slc.n_pairs,
        "status": slc.status,
        "skipped_reason": slc.skipped_reason,
        "n_splits": n_splits,
        "paths": {k: str(v) for k, v in paths.items() if k != "log"},
        "metrics": {},
        "top_regions": [],
        "error": None,
    }

    if slc.status == "skipped":
        return result

    log_path = paths["log"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        log_path.unlink()

    try:
        skip_train = args.skip_train or eval_only
        if not skip_train:
            _log_header(log_path, "TRAIN")
            _run_subprocess(
                _train_cmd(
                    python,
                    data_root=args.data_root,
                    pairs_csv=pairs_csv,
                    run_dir=paths["run_dir"],
                    registry_path=args.registry_path,
                    codebook_path=args.clinical_codebook,
                    n_splits=n_splits,
                    device=args.device,
                    champion_config=champion_config,
                ),
                log_path,
                cwd=REPO_ROOT,
            )

        if not args.skip_eval:
            paths["eval_dir"].mkdir(parents=True, exist_ok=True)
            _log_header(log_path, "EVAL")
            _run_subprocess(
                _eval_cmd(
                    python,
                    run_dir=paths["run_dir"],
                    pairs_csv=pairs_csv,
                    data_root=args.data_root,
                    output_dir=paths["eval_dir"],
                    device=args.device,
                ),
                log_path,
                cwd=REPO_ROOT,
            )

        if not args.skip_atlas:
            paths["map_dir"].mkdir(parents=True, exist_ok=True)
            _log_header(log_path, "ATLAS")
            _run_subprocess(
                _atlas_cmd(
                    python,
                    run_dir=paths["run_dir"],
                    data_root=args.data_root,
                    pairs_csv=pairs_csv,
                    map_dir=paths["map_dir"],
                    twinsuk_root=args.twinsuk_root,
                    device=args.device,
                ),
                log_path,
                cwd=REPO_ROOT,
            )

        extracted = extract_stratum_metrics(
            paths["eval_json"] if paths["eval_json"].is_file() else None,
            paths["atlas_json"] if paths["atlas_json"].is_file() else None,
        )
        result["metrics"] = extracted["metrics"]
        result["top_regions"] = extracted["top_regions"]
        result["status"] = "completed"
    except subprocess.CalledProcessError as exc:
        result["status"] = "failed"
        result["error"] = f"subprocess exit code {exc.returncode}"
        logger.error("Stratum %s failed: %s", slc.name, result["error"])
        if not args.continue_on_error:
            raise
    except Exception as exc:  # noqa: BLE001
        result["status"] = "failed"
        result["error"] = str(exc)
        logger.exception("Stratum %s failed", slc.name)
        if not args.continue_on_error:
            raise

    return result


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    pairs_path = args.pairs_csv.expanduser().resolve()
    if not pairs_path.is_file():
        logger.error("Pairs CSV not found: %s", pairs_path)
        return 1

    pairs_df = pd.read_csv(pairs_path)
    lookup = build_demographics_lookup(
        pairs_df,
        args.registry_path,
        args.clinical_codebook,
    )
    slices = slice_pairs_by_strata(
        pairs_df,
        lookup,
        min_pairs=args.min_pairs,
        strata=args.strata,
    )
    csv_paths = write_stratum_csvs(slices, args.sensitivity_dir)

    champion_config = _config_for_arm(args.arm)
    run_prefix = _run_prefix(args.arm)
    eval_only = bool(args.eval_only)
    if eval_only:
        if args.arm not in (4, 6):
            logger.error("--eval-only supports arms 4 and 6 only")
            return 1
        args.skip_train = True
        population_run_dir = (
            args.population_run_dir.expanduser().resolve()
            if args.population_run_dir is not None
            else _default_population_run_dir(args.arm)
        )
        if not population_run_dir.is_dir():
            logger.error("Population run dir not found: %s", population_run_dir)
            return 1
        args.runs_dir = REPO_ROOT / "runs"
        args.maps_dir = REPO_ROOT / "results/maps"
    else:
        population_run_dir = None

    if args.master_json is None:
        args.master_json = _default_master_json(args.arm, eval_only=eval_only)

    if args.dry_run:
        logger.info(
            "Dry run — arm=%d (%s), run_prefix=%s, eval_only=%s, strata=%d",
            args.arm,
            champion_config["label"],
            run_prefix,
            eval_only,
            len(slices),
        )
        logger.info("Dry run — stratum counts:")
        for name, slc in slices.items():
            logger.info("  %s: n=%d status=%s", name, slc.n_pairs, slc.status)
        return 0

    python = _resolve_python(args.python)
    logger.info("Arm %d (%s); subprocess interpreter: %s", args.arm, champion_config["label"], python)
    stratum_results: dict[str, dict[str, Any]] = {}

    for name, slc in slices.items():
        pairs_csv = csv_paths.get(name)
        if pairs_csv is None:
            stratum_results[name] = {
                "n_pairs": slc.n_pairs,
                "status": slc.status,
                "skipped_reason": slc.skipped_reason,
                "metrics": {},
                "top_regions": [],
            }
            continue
        logger.info("Running pipeline for stratum: %s", name)
        stratum_results[name] = _execute_stratum(
            slc,
            pairs_csv,
            args,
            python,
            champion_config=champion_config,
            run_prefix=run_prefix,
            eval_only=eval_only,
            population_run_dir=population_run_dir,
        )

    master = build_master_summary(stratum_results, champion_config=champion_config)
    args.master_json.parent.mkdir(parents=True, exist_ok=True)
    args.master_json.write_text(json.dumps(master, indent=2), encoding="utf-8")
    logger.info("Wrote master summary: %s", args.master_json)

    print(format_results_markdown(master))
    failed = [n for n, r in stratum_results.items() if r.get("status") == "failed"]
    return 1 if failed and not args.continue_on_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
