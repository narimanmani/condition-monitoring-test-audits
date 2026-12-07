from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from _common import ROOT


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one ablation configuration of the TRACE-SELECT CI experiment.")
    parser.add_argument("--ablation-target", choices=["cdm", "rpe", "ras"], required=True)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--budget-runtime-ms", type=int, default=180000)
    parser.add_argument("--budget-energy-wh", type=float, default=120.0)
    parser.add_argument("--budget-cost-usd", type=float, default=8.0)
    parser.add_argument("--model-version", default="local-generator-v1")
    parser.add_argument("--index-version", default="local-index-v1")
    parser.add_argument("--corpus-path", type=Path, default=ROOT / "data" / "docs")
    parser.add_argument("--test-catalog", type=Path, default=ROOT / "testsuite" / "test_catalog.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--state-dir", type=Path, default=ROOT / "state")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--backend", choices=["simple", "haystack"], default="simple")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--evaluate-oracle", type=parse_bool, default=True)
    parser.add_argument("--ground-truth", type=Path, default=ROOT / "testsuite" / "oracle_ground_truth.json")
    args = parser.parse_args()

    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_ci_cycle.py"),
        "--mode", "ablation",
        "--ablation-target", args.ablation_target,
        "--cycles", str(args.cycles),
        "--budget-runtime-ms", str(args.budget_runtime_ms),
        "--budget-energy-wh", str(args.budget_energy_wh),
        "--budget-cost-usd", str(args.budget_cost_usd),
        "--model-version", args.model_version,
        "--index-version", args.index_version,
        "--corpus-path", str(args.corpus_path),
        "--test-catalog", str(args.test_catalog),
        "--output-dir", str(args.output_dir),
        "--state-dir", str(args.state_dir),
        "--seed", str(args.seed),
        "--backend", args.backend,
        "--evaluate-oracle", str(args.evaluate_oracle).lower(),
        "--ground-truth", str(args.ground_truth),
    ]
    if args.run_id:
        cmd.extend(["--run-id", args.run_id])
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()


