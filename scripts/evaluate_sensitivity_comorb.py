#!/usr/bin/env python
"""Eval-only demographic / environmental sensitivity for multitask GNN runs.

Loads converged checkpoints from a population run directory (no training).

Slice modes
-----------
* ``absolute`` (default): Twin-A demographic strata (age / education / BMI /
  activity) — the original Fig 4.4 path.
* ``discordance``: pair-level |Δ| bins for education, BMI, and IPAQ activity
  (Low / Mid / High), evaluating zygAUC and Falconer h² under environmental
  discordance.

For each stratum, runs ``evaluate_run.py`` (and optionally
``generate_heritability_atlas.py``), then writes a master JSON payload.

Usage
-----
    # Absolute Twin-A strata (legacy)
    python scripts/evaluate_sensitivity_comorb.py --device cuda --continue-on-error

    # Pairwise environmental discordance (Run 38)
    python scripts/evaluate_sensitivity_comorb.py \\
      --slice-mode discordance \\
      --population-run-dir runs/38_emb_auc_push \\
      --checkpoint-kind classification \\
      --device cuda --continue-on-error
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
    COMORB_SENSITIVITY_STRATA,
    DISCORDANCE_STRATA,
    MIN_FOLD_PAIRS_DEFAULT,
    MIN_PAIRS_DISCORDANCE_DEFAULT,
    StratumSlice,
    adaptive_n_splits,
    build_demographics_lookup,
    build_master_summary,
    extract_stratum_metrics,
    format_discordance_markdown,
    format_results_markdown,
    slice_pairs_by_discordance,
    slice_pairs_by_strata,
    write_stratum_csvs,
)

logger = logging.getLogger(__name__)

DEFAULT_COHORT = REPO_ROOT / "data/structural/twinsuk_cohort_ct_sa"
DEFAULT_PAIRS = DEFAULT_COHORT / "pairs_valid.csv"
DEFAULT_REGISTRY = REPO_ROOT / "data/twinsuk_registry.csv"
DEFAULT_CODEBOOK = REPO_ROOT / "data/clinical_data_20260513.json"
DEFAULT_SENSITIVITY_DIR = REPO_ROOT / "data/sensitivity"
DEFAULT_DISCORDANCE_DIR = REPO_ROOT / "data/sensitivity/discordance"
DEFAULT_TWINSUK = Path("/scratch/users/k22030155/TwinsUK_T1")
DEFAULT_POPULATION = REPO_ROOT / "runs/twinsuk_comorb_graph_integrated_multitask"
DEFAULT_MASTER = REPO_ROOT / "results/sensitivity_eval_only_comorb_multitask_master.json"
DEFAULT_DISCORDANCE_MASTER = (
    REPO_ROOT / "results/sensitivity_eval_only_run38_emb_auc_push_discordance_master.json"
)
SCRATCH_REPO = Path("/scratch/users/k22030155/NeuroSpectral-GNN")
SCRATCH_PYTHON = SCRATCH_REPO / "env_gnn/bin/python"
LOG_DIR = REPO_ROOT / "logs/slurm"


def require_json_footprint(path: Path | str, *, stratum: str) -> Path:
    """Raise if a child subprocess did not materialize its expected JSON."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            f"Subprocess failed to generate output footprint for stratum {stratum}: {p}"
        )
    return p


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--pairs-csv", type=Path, default=DEFAULT_PAIRS)
    p.add_argument("--data-root", type=Path, default=DEFAULT_COHORT)
    p.add_argument("--registry-path", type=Path, default=DEFAULT_REGISTRY)
    p.add_argument("--clinical-codebook", type=Path, default=DEFAULT_CODEBOOK)
    p.add_argument("--sensitivity-dir", type=Path, default=None)
    p.add_argument("--twinsuk-root", type=Path, default=DEFAULT_TWINSUK)
    p.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs")
    p.add_argument("--maps-dir", type=Path, default=REPO_ROOT / "results/maps")
    p.add_argument(
        "--population-run-dir",
        type=Path,
        default=DEFAULT_POPULATION,
        help="Champion multitask checkpoint folder (fold_XX/best.pt).",
    )
    p.add_argument("--master-json", type=Path, default=None)
    p.add_argument(
        "--output-prefix",
        type=str,
        default=None,
        help="Prefix for per-stratum eval/map directories.",
    )
    p.add_argument(
        "--slice-mode",
        choices=["absolute", "discordance"],
        default="absolute",
        help=(
            "absolute: Twin-A demographic strata (default). "
            "discordance: pairwise |Δ| bins for activity/BMI/education."
        ),
    )
    p.add_argument(
        "--checkpoint-kind",
        default="best",
        choices=["best", "pareto", "classification", "heritability"],
        help=(
            "Checkpoint used by evaluate_run.py. Use 'classification' for "
            "zygosity-prioritized Run 30/38 AUC reporting."
        ),
    )
    p.add_argument("--min-pairs", type=int, default=None)
    p.add_argument(
        "--min-fold-pairs",
        type=int,
        default=MIN_FOLD_PAIRS_DEFAULT,
        help="Skip folds with fewer than this many val pairs when aggregating "
        "discordance metrics (ignored for absolute mode).",
    )
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument(
        "--strata",
        nargs="+",
        default=None,
        help="Subset of strata for the active slice-mode (default: all).",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--skip-atlas", action="store_true", default=None)
    p.add_argument("--continue-on-error", action="store_true")
    p.add_argument("--device", default="cuda", choices=["auto", "cuda", "cpu", "mps"])
    p.add_argument(
        "--python",
        type=Path,
        default=None,
        help="Python interpreter for subprocesses.",
    )
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = p.parse_args()

    # Mode-specific defaults (preserve absolute-mode backward compatibility).
    if args.slice_mode == "discordance":
        if args.sensitivity_dir is None:
            args.sensitivity_dir = DEFAULT_DISCORDANCE_DIR
        if args.master_json is None:
            args.master_json = DEFAULT_DISCORDANCE_MASTER
        if args.output_prefix is None:
            args.output_prefix = "run38_disc"
        if args.min_pairs is None:
            args.min_pairs = MIN_PAIRS_DISCORDANCE_DEFAULT
        if args.skip_atlas is None:
            args.skip_atlas = True
    else:
        if args.sensitivity_dir is None:
            args.sensitivity_dir = DEFAULT_SENSITIVITY_DIR
        if args.master_json is None:
            args.master_json = DEFAULT_MASTER
        if args.output_prefix is None:
            args.output_prefix = "comorb"
        if args.min_pairs is None:
            args.min_pairs = 10
        if args.skip_atlas is None:
            args.skip_atlas = False

    return args


def _resolve_python(python: Path | None) -> str:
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
    expected_json: Path,
    stratum: str,
) -> None:
    """Block until the child exits, then verify its JSON footprint on disk."""
    _log_header(log_path, "COMMAND")
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(" ".join(cmd) + "\n")
    with log_path.open("a", encoding="utf-8") as fh:
        process = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=fh,
            stderr=subprocess.STDOUT,
            env=_subprocess_env(),
        )
        # Force parent process to wait and explicitly verify child JSON files exist.
        returncode = process.wait()
    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, cmd)
    require_json_footprint(expected_json, stratum=stratum)


def _eval_cmd(
    python: str,
    *,
    run_dir: Path,
    pairs_csv: Path,
    data_root: Path,
    output_dir: Path,
    device: str,
    checkpoint_kind: str = "best",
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
        "--checkpoint-kind",
        checkpoint_kind,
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
    population_run_dir: Path,
    output_prefix: str = "comorb",
) -> dict[str, Path]:
    slug = f"{output_prefix}_{name}"
    eval_parent = runs_dir / "sensitivity_eval_only" / slug
    map_parent = maps_dir / "sensitivity_eval_only" / slug
    return {
        "pairs_csv": pairs_csv,
        "run_dir": population_run_dir,
        "eval_dir": eval_parent / "eval",
        "eval_json": eval_parent / "eval" / "metrics_summary.json",
        "map_dir": map_parent,
        "atlas_json": map_parent / "heritability_regions_summary.json",
        "log": LOG_DIR / f"eval_only_{slug}.log",
    }


def _load_champion_config(population_run_dir: Path) -> dict[str, Any]:
    cfg_path = population_run_dir / "config.json"
    if not cfg_path.is_file():
        return {
            "label": "comorb_graph_integrated_multitask",
            "population_run_dir": str(population_run_dir),
            "eval_only": True,
        }
    raw = json.loads(cfg_path.read_text())
    return {
        "label": Path(population_run_dir).name,
        "eval_only": True,
        "population_run_dir": str(population_run_dir),
        "comorb_mode": raw.get("comorb_mode"),
        "use_multitask_heads": raw.get("use_multitask_heads"),
        "use_comorbidity_nodes": raw.get("use_comorbidity_nodes"),
        "comorbidity_dim": raw.get("comorbidity_dim"),
        "weight_zygosity": raw.get("weight_zygosity"),
        "weight_kinship": raw.get("weight_kinship"),
        "weight_graph_reg": raw.get("weight_graph_reg"),
        "enable_cross_attention": raw.get("enable_cross_attention"),
        "gcn_channel_dims": raw.get("gcn_channel_dims"),
        "pooling": raw.get("pooling"),
        "n_splits": raw.get("n_splits"),
        "seed": raw.get("seed"),
    }


def _execute_stratum(
    slc: StratumSlice,
    pairs_csv: Path,
    args: argparse.Namespace,
    python: str,
    *,
    population_run_dir: Path,
) -> dict[str, Any]:
    paths = _paths_for_stratum(
        slc.name,
        pairs_csv,
        args.runs_dir,
        args.maps_dir,
        population_run_dir=population_run_dir,
        output_prefix=args.output_prefix,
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
        logger.info("Skipping stratum %s (%s)", slc.name, slc.skipped_reason)
        return result

    log_path = paths["log"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        log_path.unlink()

    logger.info(
        "Starting stratum %s (n_pairs=%d, n_splits=%d)",
        slc.name,
        slc.n_pairs,
        n_splits,
    )

    try:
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
                    checkpoint_kind=args.checkpoint_kind,
                ),
                log_path,
                cwd=REPO_ROOT,
                expected_json=paths["eval_json"],
                stratum=slc.name,
            )
            logger.info("Eval footprint OK for %s: %s", slc.name, paths["eval_json"])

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
                expected_json=paths["atlas_json"],
                stratum=slc.name,
            )
            logger.info("Atlas footprint OK for %s: %s", slc.name, paths["atlas_json"])

        eval_json = (
            require_json_footprint(paths["eval_json"], stratum=slc.name)
            if not args.skip_eval
            else None
        )
        atlas_json = (
            require_json_footprint(paths["atlas_json"], stratum=slc.name)
            if not args.skip_atlas
            else None
        )
        extracted = extract_stratum_metrics(
            eval_json,
            atlas_json,
            min_fold_pairs=(
                args.min_fold_pairs if args.slice_mode == "discordance" else None
            ),
        )
        result["metrics"] = extracted["metrics"]
        result["top_regions"] = extracted["top_regions"]
        if "fold_filter" in extracted:
            result["fold_filter"] = extracted["fold_filter"]
            if extracted["fold_filter"].get("insufficient_folds"):
                result["status"] = "skipped"
                result["skipped_reason"] = (
                    f"fewer than 2 folds with n_val_pairs>="
                    f"{args.min_fold_pairs}"
                )
                return result
        result["status"] = "completed"
        logger.info(
            "Completed stratum %s | h2=%.3f zyg_auc=%.3f kin_auc=%.3f top=%s",
            slc.name,
            float(result["metrics"].get("h2", float("nan"))),
            float(result["metrics"].get("zygosity_auc", float("nan"))),
            float(result["metrics"].get("kinship_auc", float("nan"))),
            [r.get("short_name") for r in result["top_regions"]],
        )
    except subprocess.CalledProcessError as exc:
        result["status"] = "failed"
        result["error"] = f"subprocess exit code {exc.returncode}"
        logger.error("Stratum %s failed: %s", slc.name, result["error"])
        if not args.continue_on_error:
            raise
    except FileNotFoundError as exc:
        result["status"] = "failed"
        result["error"] = str(exc)
        logger.error("Stratum %s footprint missing: %s", slc.name, exc)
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

    if (
        not args.output_prefix
        or args.output_prefix in {".", ".."}
        or "/" in args.output_prefix
        or "\\" in args.output_prefix
    ):
        logger.error(
            "--output-prefix must be a non-empty directory-name prefix without path separators"
        )
        return 2

    population_run_dir = args.population_run_dir.resolve()
    if not (population_run_dir / "config.json").is_file():
        logger.error("Population run dir missing config.json: %s", population_run_dir)
        return 1
    for fold in range(5):
        best = population_run_dir / f"fold_{fold:02d}" / "best.pt"
        clf = population_run_dir / f"fold_{fold:02d}_best_classification.pt"
        if args.checkpoint_kind == "classification":
            if not clf.is_file() and not best.is_file():
                logger.error("Missing classification/best checkpoint for fold %d", fold)
                return 1
        elif not best.is_file():
            logger.error("Missing checkpoint: %s", best)
            return 1

    pairs_path = args.pairs_csv
    if not pairs_path.is_file() and pairs_path.name == "pairs_valid.csv":
        alt = args.data_root / "pairs.csv"
        if alt.is_file():
            pairs_path = alt
    if not pairs_path.is_file():
        logger.error("Pairs CSV not found: %s", pairs_path)
        return 1

    champion_config = _load_champion_config(population_run_dir)
    champion_config["output_prefix"] = args.output_prefix
    champion_config["checkpoint_kind"] = args.checkpoint_kind
    champion_config["slice_mode"] = args.slice_mode

    if args.slice_mode == "discordance":
        allowed = list(DISCORDANCE_STRATA)
        default_strata = list(DISCORDANCE_STRATA)
    else:
        allowed = list(COMORB_SENSITIVITY_STRATA)
        default_strata = list(COMORB_SENSITIVITY_STRATA)

    if args.strata is not None:
        unknown = sorted(set(args.strata) - set(allowed))
        if unknown:
            logger.error(
                "Unknown strata for slice-mode=%s: %s (allowed: %s)",
                args.slice_mode,
                unknown,
                allowed,
            )
            return 2
        requested = list(args.strata)
    else:
        requested = default_strata

    python = _resolve_python(args.python)

    logger.info(
        "Sensitivity eval-only | slice_mode=%s",
        args.slice_mode,
    )
    logger.info("Population checkpoints: %s", population_run_dir)
    logger.info("Checkpoint kind: %s", args.checkpoint_kind)
    logger.info("Output prefix: %s", args.output_prefix)
    logger.info("Strata (%d): %s", len(requested), ", ".join(requested))
    logger.info("Subprocess interpreter: %s", python)

    pairs_df = pd.read_csv(pairs_path)
    lookup = build_demographics_lookup(
        pairs_df,
        args.registry_path,
        args.clinical_codebook,
    )
    if args.slice_mode == "discordance":
        slices = slice_pairs_by_discordance(
            pairs_df,
            lookup,
            min_pairs=args.min_pairs,
            strata=requested,
        )
    else:
        slices = slice_pairs_by_strata(
            pairs_df,
            lookup,
            min_pairs=args.min_pairs,
            strata=requested,
        )
    args.sensitivity_dir.mkdir(parents=True, exist_ok=True)
    csv_paths = write_stratum_csvs(
        {name: slices[name] for name in requested if name in slices},
        args.sensitivity_dir,
    )

    if args.dry_run:
        for name in requested:
            slc = slices[name]
            logger.info(
                "[dry-run] %s n_pairs=%d status=%s",
                name,
                slc.n_pairs,
                slc.status,
            )
        return 0

    stratum_results: dict[str, dict[str, Any]] = {}
    for name in requested:
        slc = slices[name]
        pairs_csv = csv_paths.get(name, args.sensitivity_dir / f"{name}.csv")
        stratum_results[name] = _execute_stratum(
            slc,
            pairs_csv,
            args,
            python,
            population_run_dir=population_run_dir,
        )

    master = build_master_summary(stratum_results, champion_config=champion_config)
    args.master_json.parent.mkdir(parents=True, exist_ok=True)
    args.master_json.write_text(json.dumps(master, indent=2))
    logger.info("Wrote master JSON: %s", args.master_json)
    if args.slice_mode == "discordance":
        print(format_discordance_markdown(master))
    else:
        print(format_results_markdown(master))
    n_ok = sum(1 for r in stratum_results.values() if r.get("status") == "completed")
    n_skip = sum(1 for r in stratum_results.values() if r.get("status") == "skipped")
    n_fail = sum(1 for r in stratum_results.values() if r.get("status") == "failed")
    logger.info("Done: completed=%d skipped=%d failed=%d", n_ok, n_skip, n_fail)
    return 1 if n_fail and not args.continue_on_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
