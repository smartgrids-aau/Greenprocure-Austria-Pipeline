"""Entry point: discover the municipality configs in dataset-pipeline/ and run the pipeline.

    python run.py                              # from GreenProcureAnalyzer/
    python -m GreenProcureAnalyzer.run         # from the repository root

Options: --output-language EN|DE, --min-year, --max-year, --period M|Q|Y,
--dataset-dir, --output-dir, --sample N (dev subsample).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Runnable as a script or as a module.
if __package__ in (None, ""):
    HERE = Path(__file__).resolve().parent
    sys.path.insert(0, str(HERE.parent))
    from GreenProcureAnalyzer.config import CONFIG
    from GreenProcureAnalyzer.dataset_config import load_run_configs
    from GreenProcureAnalyzer import tblanalyzer
else:
    from .config import CONFIG
    from .dataset_config import load_run_configs
    from . import tblanalyzer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GreenProcureAnalyzer ABC/XYZ pipeline")
    p.add_argument("--output-language", choices=["DE", "EN"], default=None)
    p.add_argument("--enable-co2", action="store_true")
    p.add_argument("--min-year", type=int, default=None)
    p.add_argument("--max-year", type=int, default=None)
    p.add_argument("--period", choices=["M", "Q", "Y"], default=None)
    p.add_argument("--dataset-dir", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--sample", type=int, default=None,
                   help="Dev quick-turnaround: classify only the top-N unique "
                        "item texts by spend per municipality; the rest are "
                        "marked UNCLASSIFIED. Omit for a full run.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = CONFIG
    if args.output_language: cfg.output_language = args.output_language
    if args.enable_co2:     cfg.enable_co2 = True
    if args.min_year is not None: cfg.min_year = args.min_year
    if args.max_year is not None: cfg.max_year = args.max_year
    if args.period:         cfg.xyz_period = args.period
    if args.dataset_dir:    cfg.dataset_dir = args.dataset_dir
    if args.output_dir:     cfg.output_dir = args.output_dir
    if args.sample is not None: cfg.sample_size = args.sample

    dataset_dir = cfg.resolve(cfg.dataset_dir)
    output_root = cfg.resolve(cfg.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    if not dataset_dir.exists():
        print(f"[run] dataset directory not found: {dataset_dir}", file=sys.stderr)
        return 1

    print(f"[run] dataset_dir = {dataset_dir}")
    print(f"[run] output_dir  = {output_root}")
    print(f"[run] min_year    = {cfg.min_year}")
    print(f"[run] max_year    = {cfg.max_year}")
    print(f"[run] language    = {cfg.output_language}")
    print(f"[run] enable_co2  = {cfg.enable_co2}")
    if cfg.sample_size:
        print(f"[run] sample_size = {cfg.sample_size} (DEV subsample — top-N terms by spend)")

    run_configs = load_run_configs(cfg)
    if not run_configs:
        print(f"[run] no dataset JSON configs in {dataset_dir}", file=sys.stderr)
        return 1

    tblanalyzer.analyze(run_configs, cfg)
    print("\n[run] done.")
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
