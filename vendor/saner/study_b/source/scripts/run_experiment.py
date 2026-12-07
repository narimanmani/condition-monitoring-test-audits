from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

from _common import ROOT
from app.utils import ensure_dir, save_json, utc_timestamp

CONFIGURATIONS = [
    ("baseline", "none"),
    ("trace_select", "none"),
    ("ablation", "cdm"),
    ("ablation", "rpe"),
    ("ablation", "ras"),
]


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full repeated CI-cycle comparison across baseline, TRACE-SELECT, and ablations.")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--budget-runtime-ms", type=int, default=180000)
    parser.add_argument("--budget-energy-wh", type=float, default=120.0)
    parser.add_argument("--budget-cost-usd", type=float, default=8.0)
    parser.add_argument("--model-version", default="local-generator-v1")
    parser.add_argument("--baseline-model-version", default="baseline-generator-v1")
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

    experiment_id = args.run_id or f"experiment_{utc_timestamp()}"
    manifest: List[Dict[str, str]] = []
    for mode, ablation_target in CONFIGURATIONS:
        local_run_id = f"{experiment_id}_{mode if ablation_target == 'none' else f'ablation_{ablation_target}'}"
        model_version = args.baseline_model_version if mode == "baseline" else args.model_version
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "run_ci_cycle.py"),
            "--mode", mode,
            "--ablation-target", ablation_target,
            "--cycles", str(args.cycles),
            "--budget-runtime-ms", str(args.budget_runtime_ms),
            "--budget-energy-wh", str(args.budget_energy_wh),
            "--budget-cost-usd", str(args.budget_cost_usd),
            "--model-version", model_version,
            "--index-version", args.index_version,
            "--corpus-path", str(args.corpus_path),
            "--test-catalog", str(args.test_catalog),
            "--output-dir", str(args.output_dir),
            "--state-dir", str(args.state_dir),
            "--seed", str(args.seed),
            "--backend", args.backend,
            "--run-id", local_run_id,
        ]
        cmd.extend(["--evaluate-oracle", str(args.evaluate_oracle).lower(), "--ground-truth", str(args.ground_truth)])
        subprocess.run(cmd, check=True)

        run_dir = args.output_dir / local_run_id
        coverage_analysis_path = run_dir / "coverage_analysis.json"
        coverage_cmd = [
            sys.executable,
            str(ROOT / "scripts" / "analyze_coverage.py"),
            "--coverage-file", str(args.state_dir / local_run_id / "pbg.json"),
            "--test-catalog", str(args.test_catalog),
            "--output", str(coverage_analysis_path),
            "--run-dir", str(run_dir),
            "--budget-output", str(args.output_dir / "coverage_vs_budget.json"),
            "--plot-dir", str(args.output_dir / "plots"),
        ]
        subprocess.run(coverage_cmd, check=True)
        manifest.append(
            {
                "mode": mode,
                "ablation_target": ablation_target,
                "run_id": local_run_id,
                "coverage_analysis": str(coverage_analysis_path),
                "oracle_ground_truth_metrics": str(run_dir / "oracle_ground_truth_metrics.json"),
            }
        )

    bundle_dir = ensure_dir(args.output_dir / experiment_id)
    budget_curve_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "analyze_coverage.py"),
        "--test-catalog", str(args.test_catalog),
        "--output", str(bundle_dir / "coverage_analysis_bundle.json"),
        "--budget-output", str(args.output_dir / "coverage_vs_budget.json"),
        "--plot-dir", str(args.output_dir / "plots"),
    ]
    for item in manifest:
        budget_curve_cmd.extend(["--run-dir", str(args.output_dir / item["run_id"])])
    subprocess.run(budget_curve_cmd, check=True)

    save_json(bundle_dir / "experiment_manifest.json", {"experiment_id": experiment_id, "runs": manifest})
    print(f"Completed experiment bundle: {bundle_dir}")


if __name__ == "__main__":
    main()


