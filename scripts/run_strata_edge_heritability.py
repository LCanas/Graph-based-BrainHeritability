#!/usr/bin/env python
"""Batch edge-heritability analysis over absolute + discordance strata.

Runs ``analysis/analyze_edge_heritability.py`` once per stratum pairs CSV with
``--no-age-bin``, writing under ``outputs/edge_analysis/strata/<name>/``.

Usage
-----
    python scripts/run_strata_edge_heritability.py --dry-run
    python scripts/run_strata_edge_heritability.py \\
        --config configs/run38.yaml --checkpoint-kind embedding --device cuda
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

logger = logging.getLogger(__name__)

ABSOLUTE_STRATA: tuple[str, ...] = (
    "bmi_healthy",
    "bmi_overweight",
    "bmi_obese_class_1_2",
    "activity_low",
    "activity_moderate",
    "activity_high",
    "edu_low",
    "edu_mid",
    "edu_high",
)

DISCORDANCE_STRATA: tuple[str, ...] = (
    "activity_disc_low",
    "activity_disc_mid",
    "activity_disc_high",
    "bmi_disc_low",
    "bmi_disc_mid",
    "bmi_disc_high",
    "edu_disc_low",
    "edu_disc_mid",
    "edu_disc_high",
)

ALL_STRATA: tuple[str, ...] = ABSOLUTE_STRATA + DISCORDANCE_STRATA


def stratum_pairs_csv(name: str, *, sensitivity_dir: Path, discordance_dir: Path) -> Path:
    if name in DISCORDANCE_STRATA:
        return discordance_dir / f"{name}.csv"
    return sensitivity_dir / f"{name}.csv"


def list_stratum_jobs(
    *,
    sensitivity_dir: Path,
    discordance_dir: Path,
    out_root: Path,
    strata: Sequence[str] | None = None,
) -> list[dict[str, Path | str]]:
    requested = list(strata) if strata is not None else list(ALL_STRATA)
    jobs: list[dict[str, Path | str]] = []
    for name in requested:
        pairs = stratum_pairs_csv(
            name, sensitivity_dir=sensitivity_dir, discordance_dir=discordance_dir
        )
        jobs.append(
            {
                "name": name,
                "pairs_csv": pairs,
                "out_dir": out_root / name,
            }
        )
    return jobs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "run38.yaml",
    )
    p.add_argument(
        "--checkpoint-kind",
        default="embedding",
        choices=["embedding", "classification", "pareto", "heritability"],
    )
    p.add_argument(
        "--sensitivity-dir",
        type=Path,
        default=REPO_ROOT / "data" / "sensitivity",
    )
    p.add_argument(
        "--discordance-dir",
        type=Path,
        default=REPO_ROOT / "data" / "sensitivity" / "discordance",
    )
    p.add_argument(
        "--out-root",
        type=Path,
        default=REPO_ROOT / "outputs" / "edge_analysis" / "strata",
    )
    p.add_argument(
        "--strata",
        nargs="+",
        default=None,
        help="Subset of stratum names (default: all 18).",
    )
    p.add_argument("--device", default="cuda", choices=["auto", "cuda", "cpu", "mps"])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--continue-on-error", action="store_true")
    p.add_argument("--python", type=Path, default=None)
    p.add_argument("--dpi", type=int, default=140)
    p.add_argument("--min-pairs", type=int, default=5)
    p.add_argument("--top-k-network", type=int, default=20)
    p.add_argument("--max-val-batches", type=int, default=None)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    python = str(args.python) if args.python else sys.executable
    analysis_script = REPO_ROOT / "analysis" / "analyze_edge_heritability.py"
    jobs = list_stratum_jobs(
        sensitivity_dir=args.sensitivity_dir,
        discordance_dir=args.discordance_dir,
        out_root=args.out_root,
        strata=args.strata,
    )

    logger.info("Planning %d stratum edge-heritability jobs", len(jobs))
    for job in jobs:
        exists = Path(job["pairs_csv"]).is_file()
        logger.info(
            "  %s → pairs=%s exists=%s out=%s",
            job["name"],
            job["pairs_csv"],
            exists,
            job["out_dir"],
        )

    if args.dry_run:
        return 0

    n_ok = 0
    n_fail = 0
    n_skip = 0
    for job in jobs:
        name = str(job["name"])
        pairs_csv = Path(job["pairs_csv"])
        out_dir = Path(job["out_dir"])
        if not pairs_csv.is_file():
            logger.warning("Skipping %s — missing pairs CSV %s", name, pairs_csv)
            n_skip += 1
            continue
        cmd = [
            python,
            str(analysis_script),
            "--config",
            str(args.config),
            "--checkpoint-kind",
            args.checkpoint_kind,
            "--pairs-csv",
            str(pairs_csv.resolve()),
            "--no-age-bin",
            "--stratum-label",
            name,
            "--out-dir",
            str(out_dir),
            "--device",
            args.device,
            "--dpi",
            str(args.dpi),
            "--min-pairs",
            str(args.min_pairs),
            "--top-k-network",
            str(args.top_k_network),
        ]
        if args.max_val_batches is not None:
            cmd.extend(["--max-val-batches", str(args.max_val_batches)])
        logger.info("Running stratum %s", name)
        try:
            subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
            n_ok += 1
        except subprocess.CalledProcessError as exc:
            n_fail += 1
            logger.error("Stratum %s failed with exit %s", name, exc.returncode)
            if not args.continue_on_error:
                return exc.returncode or 1

    logger.info("Done: ok=%d skip=%d fail=%d", n_ok, n_skip, n_fail)
    return 1 if n_fail and not args.continue_on_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
