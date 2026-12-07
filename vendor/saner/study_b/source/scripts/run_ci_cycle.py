from __future__ import annotations

import argparse
from pathlib import Path

from _common import ROOT
from app.utils import utc_timestamp
from trace_select.ci_workflow import CycleWorkflowConfig, WorkflowValidationError, run_cycles
from trace_select.cycle_schedule import parse_schedule_arg


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one or more reproducible CI cycles for baseline, full TRACE-SELECT, or an ablation.")
    parser.add_argument("--mode", choices=["baseline", "trace_select", "ablation"], required=True)
    parser.add_argument("--ablation-target", choices=["none", "cdm", "rpe", "ras"], default="none")
    parser.add_argument("--cycles", type=int, required=True)
    parser.add_argument("--budget-runtime-ms", type=int, required=True)
    parser.add_argument("--budget-energy-wh", type=float, required=True)
    parser.add_argument("--budget-cost-usd", type=float, required=True)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--index-version", required=True)
    parser.add_argument("--corpus-path", type=Path, required=True)
    parser.add_argument("--test-catalog", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--backend", choices=["simple", "haystack"], default="simple")
    parser.add_argument("--state-dir", type=Path, default=ROOT / "state")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--top-k-docs", type=int, default=3)
    parser.add_argument("--drift-scenario", choices=["default", "index_evolution"], default="default")
    parser.add_argument("--corpus-schedule", default="")
    parser.add_argument("--index-schedule", default="")
    parser.add_argument("--evaluate-oracle", type=parse_bool, default=True)
    parser.add_argument("--ground-truth", type=Path, default=ROOT / "testsuite" / "oracle_ground_truth.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_id = args.run_id or f"{args.mode}_{args.ablation_target}_{utc_timestamp()}"
    config = CycleWorkflowConfig(
        mode=args.mode,
        ablation_target=args.ablation_target,
        backend=args.backend,
        corpus_path=args.corpus_path,
        test_catalog=args.test_catalog,
        output_dir=args.output_dir,
        state_dir=args.state_dir,
        run_id=run_id,
        cycles=args.cycles,
        budget_runtime_ms=args.budget_runtime_ms,
        budget_energy_wh=args.budget_energy_wh,
        budget_cost_usd=args.budget_cost_usd,
        model_version=args.model_version,
        index_version=args.index_version,
        seed=args.seed,
        top_k_docs=args.top_k_docs,
        drift_scenario=args.drift_scenario,
        corpus_schedule=parse_schedule_arg(args.corpus_schedule),
        index_schedule=parse_schedule_arg(args.index_schedule),
        evaluate_oracle=args.evaluate_oracle,
        ground_truth_path=args.ground_truth,
    )
    try:
        summary = run_cycles(config)
    except WorkflowValidationError as exc:
        raise SystemExit(f"Input validation failed: {exc}") from exc

    print(f"Completed {summary['configuration']} run: {args.output_dir / run_id}")


if __name__ == "__main__":
    main()


