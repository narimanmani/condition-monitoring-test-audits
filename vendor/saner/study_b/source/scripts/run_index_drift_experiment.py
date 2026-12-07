from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from _common import ROOT
from trace_select.cycle_schedule import parse_schedule_arg

DEFAULT_CORPUS_SCHEDULE = "data/corpus_v1,data/corpus_v2,data/corpus_v3"
DEFAULT_INDEX_SCHEDULE = "index_v1,index_v2,index_v3"


def fit_schedule_to_cycles(raw_schedule: str, cycles: int) -> str:
    values = parse_schedule_arg(raw_schedule)
    if not values:
        return ""
    if len(values) >= cycles:
        return ",".join(values[:cycles])
    padded_values = [*values, *([values[-1]] * (cycles - len(values)))]
    return ",".join(padded_values)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the paper-oriented 3-cycle index-evolution experiment.")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--drift-scenario", choices=["index_evolution"], default="index_evolution")
    parser.add_argument("--corpus-schedule", default=DEFAULT_CORPUS_SCHEDULE)
    parser.add_argument("--index-schedule", default=DEFAULT_INDEX_SCHEDULE)
    parser.add_argument("--corpus-path", type=Path, default=ROOT / "data" / "corpus_v1")
    parser.add_argument("--index-version", default="index_v1")
    parser.add_argument("--budget-runtime-ms", type=int, default=180000)
    parser.add_argument("--budget-energy-wh", type=float, default=120.0)
    parser.add_argument("--budget-cost-usd", type=float, default=8.0)
    parser.add_argument("--model-version", default="local-generator-v1")
    parser.add_argument("--test-catalog", type=Path, default=ROOT / "testsuite" / "test_catalog.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--state-dir", type=Path, default=ROOT / "state")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--backend", choices=["simple", "haystack"], default="simple")
    parser.add_argument("--run-id", default="index_evolution_run")
    args = parser.parse_args()

    fitted_corpus_schedule = fit_schedule_to_cycles(args.corpus_schedule, args.cycles)
    fitted_index_schedule = fit_schedule_to_cycles(args.index_schedule, args.cycles)

    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_trace_select.py"),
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
        "--run-id", args.run_id,
        "--drift-scenario", args.drift_scenario,
        "--corpus-schedule", fitted_corpus_schedule,
        "--index-schedule", fitted_index_schedule,
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()


