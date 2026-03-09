"""
run_all.py

One-command pipeline runner for this project.

Usage:
  python code/run_all.py
  python code/run_all.py --full-preprocess
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]
CODE = ROOT / "code"


def run_step(script_name: str) -> None:
    script_path = CODE / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Missing script: {script_path}")

    print(f"\n=== Running: {script_name} ===")
    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(ROOT),
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Step failed ({script_name}) with exit code {result.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full ABIDE pipeline end-to-end.")
    parser.add_argument(
        "--full-preprocess",
        action="store_true",
        help="Use preprocess_fast.py instead of preprocess_fast_sampled.py.",
    )
    args = parser.parse_args()

    steps = [
        "phenotype_cleanup.py",
        "sample_subjects.py",
        "make_bids.py",
        "make_func_json.py",
        "preprocess_fast.py" if args.full_preprocess else "preprocess_fast_sampled.py",
        "motion_qc.py",
        "extract_connectivity.py",
        "inspect_exclusions.py",
        "filter_features_meta.py",
        "run_harmonize_on_kept.py",
        "run_loso_ml.py",
    ]

    print(f"Project root: {ROOT}")
    print(f"Python executable: {sys.executable}")
    print("Pipeline mode:", "full preprocess" if args.full_preprocess else "sampled preprocess")

    for step in steps:
        run_step(step)

    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
