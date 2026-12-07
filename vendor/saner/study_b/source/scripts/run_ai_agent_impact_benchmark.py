from __future__ import annotations

import argparse
from pathlib import Path

from _common import ROOT
from app.config import TraceSelectConfig
from trace_select.cycle_schedule import parse_schedule_arg
from trace_select.ai_agent_impact_benchmark import BenchmarkCycleSelection, GroundTruthConfig, AIAgentImpactBenchmark, load_tests


def _fit_schedule(values: list[str], cycles: int) -> list[str]:
    if not values:
        return []
    if len(values) >= cycles:
        return values[:cycles]
    return [*values, *([values[-1]] * (cycles - len(values)))]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the AI-Agent multi-agent impact benchmark.")
    parser.add_argument("--backend", choices=["simple", "haystack"], default="simple")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--corpus-schedule", default="data/corpus_v1,data/corpus_v2,data/corpus_v3")
    parser.add_argument("--index-schedule", default="index_v1,index_v2,index_v3")
    parser.add_argument("--test-catalog", type=Path, default=ROOT / "testsuite" / "test_catalog.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--run-id", default="ai_agent_impact_case_study")
    parser.add_argument("--model-version", default="local-generator-v1")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--budget-k", type=int, default=22)
    parser.add_argument("--budget-fraction", type=float, default=0.18)
    parser.add_argument("--min-budget-k", type=int, default=10)
    parser.add_argument("--min-selected-recall-target", type=float, default=0.20)
    parser.add_argument("--min-candidate-reduction-target", type=float, default=0.30)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--semantic-change-threshold", type=float, default=0.75)
    parser.add_argument("--retrieval-overlap-threshold", type=float, default=0.55)
    parser.add_argument("--confidence-delta-threshold", type=float, default=0.18)
    parser.add_argument("--pass-rate-delta-threshold", type=float, default=0.34)
    args = parser.parse_args()

    corpus_schedule = _fit_schedule(parse_schedule_arg(args.corpus_schedule), args.cycles)
    index_schedule = _fit_schedule(parse_schedule_arg(args.index_schedule), args.cycles)
    selections = [
        BenchmarkCycleSelection(
            cycle_index=index + 1,
            corpus_path=(ROOT / corpus_value).resolve() if not Path(corpus_value).is_absolute() else Path(corpus_value),
            index_version=index_schedule[index],
        )
        for index, corpus_value in enumerate(corpus_schedule[: args.cycles])
    ]
    tests = load_tests(args.test_catalog)
    benchmark = AIAgentImpactBenchmark(
        config=TraceSelectConfig(seed=args.seed, oracle_samples_k=1),
        ground_truth_config=GroundTruthConfig(
            replicates=args.replicates,
            semantic_change_threshold=args.semantic_change_threshold,
            retrieval_overlap_threshold=args.retrieval_overlap_threshold,
            confidence_delta_threshold=args.confidence_delta_threshold,
            pass_rate_delta_threshold=args.pass_rate_delta_threshold,
        ),
        backend=args.backend,
        model_version=args.model_version,
        seed=args.seed,
        budget_k=args.budget_k,
        budget_fraction=args.budget_fraction,
        min_budget_k=args.min_budget_k,
        min_selected_recall_target=args.min_selected_recall_target,
        min_candidate_reduction_target=args.min_candidate_reduction_target,
    )
    summary = benchmark.run(
        run_id=args.run_id,
        tests=tests,
        cycle_selections=selections,
        output_dir=args.output_dir,
    )
    print(f"[OK] AI-Agent benchmark written to {args.output_dir / args.run_id}")
    for row in summary.aggregate_metrics:
        print(row)


if __name__ == "__main__":
    main()


