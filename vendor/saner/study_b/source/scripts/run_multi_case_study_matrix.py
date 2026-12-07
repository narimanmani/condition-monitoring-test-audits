from __future__ import annotations

import argparse
from pathlib import Path

from _common import ROOT
from app.config import TraceSelectConfig
from app.utils import ensure_dir, save_json
from trace_select.ai_agent_impact_benchmark import AIAgentImpactBenchmark, GroundTruthConfig
from trace_select.case_studies import (
    CASE_STUDIES,
    available_case_studies,
    method_rows_for_case_study,
    per_service_result_rows,
    research_question_rows,
    sample_tests,
    save_case_study_tables,
    study_matrix_rows,
    write_generated_case_study_catalogs,
)


def _parse_case_studies(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ICSE-style multi-domain TRACE-SELECT case-study matrix.")
    parser.add_argument("--case-studies", default="nutrosal_rag,microservice_app,cicd_pipeline")
    parser.add_argument("--backend", choices=["simple", "haystack"], default="simple")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--replicates", type=int, default=2)
    parser.add_argument("--budget-k", type=int, default=22)
    parser.add_argument("--budget-fraction", type=float, default=0.18)
    parser.add_argument("--min-budget-k", type=int, default=10)
    parser.add_argument("--max-tests-per-domain", type=int, default=120)
    parser.add_argument("--run-id", default="multi_case_study_matrix")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--model-version", default="local-generator-v1")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--semantic-change-threshold", type=float, default=0.75)
    parser.add_argument("--retrieval-overlap-threshold", type=float, default=0.55)
    parser.add_argument("--confidence-delta-threshold", type=float, default=0.18)
    parser.add_argument("--pass-rate-delta-threshold", type=float, default=0.34)
    args = parser.parse_args()

    requested_ids = _parse_case_studies(args.case_studies)
    unknown = sorted(set(requested_ids) - set(CASE_STUDIES))
    if unknown:
        raise SystemExit(f"Unknown case studies: {', '.join(unknown)}")

    generated_needed = [
        case_study_id
        for case_study_id in requested_ids
        if case_study_id in {"microservice_app", "cicd_pipeline"} and not CASE_STUDIES[case_study_id].catalog_path.exists()
    ]
    if generated_needed:
        write_generated_case_study_catalogs()

    matrix_root = ensure_dir(args.output_dir / args.run_id)
    selected_case_studies = [available_case_studies()[case_study_id] for case_study_id in requested_ids]
    aggregate_by_case: dict[str, list[dict[str, object]]] = {}
    all_method_rows: list[dict[str, object]] = []
    all_ablation_rows: list[dict[str, object]] = []
    all_per_service_rows: list[dict[str, object]] = []
    run_manifest: dict[str, object] = {
        "run_id": args.run_id,
        "case_studies": [],
        "settings": {
            "cycles": args.cycles,
            "replicates": args.replicates,
            "budget_k": args.budget_k,
            "budget_fraction": args.budget_fraction,
            "max_tests_per_domain": args.max_tests_per_domain,
            "backend": args.backend,
            "model_version": args.model_version,
            "seed": args.seed,
        },
    }

    for offset, case_study in enumerate(selected_case_studies):
        tests = sample_tests(
            case_study.load_tests(),
            max_tests=args.max_tests_per_domain,
            seed=args.seed + offset,
        )
        benchmark = AIAgentImpactBenchmark(
            config=TraceSelectConfig(seed=args.seed + offset, oracle_samples_k=1),
            ground_truth_config=GroundTruthConfig(
                replicates=args.replicates,
                semantic_change_threshold=args.semantic_change_threshold,
                retrieval_overlap_threshold=args.retrieval_overlap_threshold,
                confidence_delta_threshold=args.confidence_delta_threshold,
                pass_rate_delta_threshold=args.pass_rate_delta_threshold,
            ),
            backend=args.backend,
            model_version=args.model_version,
            seed=args.seed + offset,
            budget_k=args.budget_k,
            budget_fraction=args.budget_fraction,
            min_budget_k=args.min_budget_k,
            case_study_id=case_study.case_study_id,
            system_label=case_study.system_label,
        )
        summary = benchmark.run(
            run_id=case_study.case_study_id,
            tests=tests,
            cycle_selections=case_study.selections(args.cycles),
            output_dir=matrix_root,
        )
        aggregate_by_case[case_study.case_study_id] = summary.aggregate_metrics
        all_method_rows.extend(method_rows_for_case_study(case_study=case_study, aggregate_metrics=summary.aggregate_metrics))
        for row in summary.ablation_metrics:
            enriched = dict(row)
            enriched["system"] = case_study.system_label
            enriched["domain"] = case_study.domain_label
            all_ablation_rows.append(enriched)
        all_per_service_rows.extend(
            per_service_result_rows(
                case_study=case_study,
                result_root=matrix_root / case_study.case_study_id,
            )
        )
        run_manifest["case_studies"].append(
            {
                "case_study_id": case_study.case_study_id,
                "system_label": case_study.system_label,
                "domain_label": case_study.domain_label,
                "catalog_path": str(case_study.catalog_path),
                "test_count": len(tests),
                "result_dir": str(matrix_root / case_study.case_study_id),
            }
        )
        print(f"[OK] {case_study.system_label}: {matrix_root / case_study.case_study_id}")

    matrix_rows = study_matrix_rows(selected_case_studies, aggregate_by_case)
    rq_rows = research_question_rows(all_method_rows, all_ablation_rows)
    save_case_study_tables(
        matrix_root,
        method_rows=all_method_rows,
        matrix_rows=matrix_rows,
        rq_rows=rq_rows,
        ablation_rows=all_ablation_rows,
        per_service_rows=all_per_service_rows,
    )
    save_json(matrix_root / "multi_case_study_summary.json", run_manifest)
    print(f"[OK] Multi-case-study tables written to {matrix_root}")


if __name__ == "__main__":
    main()


