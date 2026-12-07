from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from app.config import TraceSelectConfig
from app.pipeline_wrapper import PipelineWrapper
from app.utils import append_csv, ensure_dir, load_json, save_csv, save_json, sha256_file
from trace_select.cdm.drift_monitor import DriftMonitor
from trace_select.cdm.fingerprint import Fingerprinter
from trace_select.cycle_schedule import resolve_cycle_selection
from trace_select.experiment import build_run_manifest
from trace_select.metrics import summarize_execution
from trace_select.models import Budget, DependencyFingerprint
from trace_select.orchestrator import TraceSelectOrchestrator
from trace_select.scl.pbg import PromptBehaviorGraph
from trace_select.oracle_evaluation import evaluate
from trace_select.oracle_ground_truth import ensure_ground_truth
from trace_select.shared_artifacts import SharedArtifactRepository


@dataclass(frozen=True)
class CycleWorkflowConfig:
    mode: str
    ablation_target: str
    backend: str
    corpus_path: Path
    test_catalog: Path
    output_dir: Path
    state_dir: Path
    run_id: str
    cycles: int
    budget_runtime_ms: int
    budget_energy_wh: float
    budget_cost_usd: float
    model_version: str
    index_version: str
    seed: int
    top_k_docs: int = 3
    drift_scenario: str = "default"
    corpus_schedule: List[str] = field(default_factory=list)
    index_schedule: List[str] = field(default_factory=list)
    evaluate_oracle: bool = True
    ground_truth_path: Path = Path("testsuite/oracle_ground_truth.json")

    @property
    def configuration_flags(self) -> Dict[str, bool]:
        return {
            "disable_cdm": self.mode == "baseline" or self.ablation_target == "cdm",
            "disable_rpe": self.mode == "baseline" or self.ablation_target == "rpe",
            "disable_ras": self.mode == "baseline" or self.ablation_target == "ras",
        }

    @property
    def configuration_slug(self) -> str:
        if self.mode == "baseline":
            return "baseline"
        if self.mode == "trace_select":
            return "full_trace_select"
        if self.mode == "ablation":
            return f"ablation_no_{self.ablation_target}"
        return self.mode


class WorkflowValidationError(ValueError):
    """Raised when CLI inputs do not satisfy the workflow contract."""


_ALLOWED_DRIFT_SCENARIOS = {"default", "index_evolution"}


def validate_workflow_config(config: CycleWorkflowConfig) -> None:
    if config.mode not in {"baseline", "trace_select", "ablation"}:
        raise WorkflowValidationError("--mode must be one of: baseline, trace_select, ablation")
    if config.ablation_target not in {"none", "cdm", "rpe", "ras"}:
        raise WorkflowValidationError("--ablation-target must be one of: none, cdm, rpe, ras")
    if config.mode == "ablation" and config.ablation_target == "none":
        raise WorkflowValidationError("--ablation-target cannot be 'none' when --mode=ablation")
    if config.mode != "ablation" and config.ablation_target != "none":
        raise WorkflowValidationError("--ablation-target must be 'none' unless --mode=ablation")
    if config.cycles < 1:
        raise WorkflowValidationError("--cycles must be at least 1")
    if config.budget_runtime_ms <= 0:
        raise WorkflowValidationError("--budget-runtime-ms must be positive")
    if config.budget_energy_wh <= 0:
        raise WorkflowValidationError("--budget-energy-wh must be positive")
    if config.budget_cost_usd <= 0:
        raise WorkflowValidationError("--budget-cost-usd must be positive")
    if not config.corpus_path.exists() or not config.corpus_path.is_dir():
        raise WorkflowValidationError(f"--corpus-path must point to an existing directory: {config.corpus_path}")
    if not any(config.corpus_path.glob("*.txt")) and not any(config.corpus_path.glob("*.md")) and not (config.corpus_path / "corpus_overlay.json").exists():
        raise WorkflowValidationError(f"--corpus-path does not contain any .txt/.md files or a corpus_overlay.json manifest: {config.corpus_path}")
    if not config.test_catalog.exists() or not config.test_catalog.is_file():
        raise WorkflowValidationError(f"--test-catalog must point to an existing file: {config.test_catalog}")
    if not config.model_version.strip():
        raise WorkflowValidationError("--model-version must be a non-empty string")
    if not config.index_version.strip():
        raise WorkflowValidationError("--index-version must be a non-empty string")
    if config.backend not in {"simple", "haystack"}:
        raise WorkflowValidationError("--backend must be 'simple' or 'haystack'")
    if config.drift_scenario not in _ALLOWED_DRIFT_SCENARIOS:
        raise WorkflowValidationError(f"--drift-scenario must be one of: {', '.join(sorted(_ALLOWED_DRIFT_SCENARIOS))}")
    try:
        for cycle_index in range(1, config.cycles + 1):
            selection = resolve_cycle_selection(
                cycle_index=cycle_index,
                cycles=config.cycles,
                default_corpus_path=config.corpus_path,
                default_index_version=config.index_version,
                corpus_schedule=config.corpus_schedule,
                index_schedule=config.index_schedule,
            )
            if not selection.corpus_path.exists() or not selection.corpus_path.is_dir():
                raise WorkflowValidationError(f"scheduled corpus path does not exist for cycle {cycle_index}: {selection.corpus_path}")
            if not any(selection.corpus_path.glob("*.txt")) and not any(selection.corpus_path.glob("*.md")) and not (selection.corpus_path / "corpus_overlay.json").exists():
                raise WorkflowValidationError(f"scheduled corpus path is empty for cycle {cycle_index}: {selection.corpus_path}")
    except ValueError as exc:
        raise WorkflowValidationError(str(exc)) from exc
    ensure_dir(config.output_dir)
    ensure_dir(config.state_dir)


def load_test_cases(catalog_path: Path) -> List[Any]:
    payload = load_json(catalog_path, default=[])
    from trace_select.models import TestCase

    return [TestCase(**item) for item in payload]


def _fingerprint_objects(payload: Dict[str, Any]) -> Dict[str, DependencyFingerprint]:
    return {name: DependencyFingerprint(**value) for name, value in payload.items()}


def _cycle_selection(config: CycleWorkflowConfig, cycle_index: int):
    return resolve_cycle_selection(
        cycle_index=cycle_index,
        cycles=config.cycles,
        default_corpus_path=config.corpus_path,
        default_index_version=config.index_version,
        corpus_schedule=config.corpus_schedule,
        index_schedule=config.index_schedule,
    )


def run_one_cycle(
    config: CycleWorkflowConfig,
    cycle_index: int,
    repository: SharedArtifactRepository,
    pbg_path: Path,
    state_root: Path,
) -> Dict[str, Any]:
    tests = load_test_cases(config.test_catalog)
    trace_select_config = TraceSelectConfig(seed=config.seed, top_k_docs=config.top_k_docs)
    pbg = PromptBehaviorGraph.from_dict(load_json(pbg_path, default=None))
    selection = _cycle_selection(config, cycle_index)

    wrapper = PipelineWrapper(
        docs_dir=selection.corpus_path,
        index_path=state_root / f"{config.configuration_slug}_{selection.index_version}.pkl",
        backend=config.backend,
        model_version=config.model_version,
        config=trace_select_config,
    )
    wrapper.build_index()
    runtime_index_version = wrapper.index_version

    fingerprinter = Fingerprinter(selection.corpus_path)
    current_fingerprints = fingerprinter.build_all(
        model_version=config.model_version,
        index_version=selection.index_version or runtime_index_version,
        backend=config.backend,
        retriever_config={
            "backend": config.backend,
            "top_k_docs": config.top_k_docs,
            "drift_scenario": config.drift_scenario,
            "cycle_index": cycle_index,
        },
    )
    previous_fingerprints = _fingerprint_objects(repository.fingerprints) if repository.fingerprints else {}
    monitor = DriftMonitor(trace_select_config)
    all_drift_events = monitor.compare_all(previous=previous_fingerprints, current=current_fingerprints) if previous_fingerprints else []
    scoped_drift_events = monitor.scope_to_behavior_modes(all_drift_events, pbg) if all_drift_events else []
    detected_drift_events = [event for event in scoped_drift_events if event.drift_score >= trace_select_config.drift_tau_delta]

    orchestrator = TraceSelectOrchestrator(pipeline=wrapper, config=trace_select_config, pbg=pbg)
    orchestrator.scl.register_expected_tests(tests)
    flags = config.configuration_flags
    candidate_tests = orchestrator.select_tests_after_drift(
        all_tests=tests,
        drift_events=detected_drift_events,
        disable_cdm=flags["disable_cdm"],
    )
    if not candidate_tests and (flags["disable_cdm"] or not detected_drift_events):
        candidate_tests = list(tests)

    usage_map = repository.usage_percentile_map or {
        test.test_id: (idx + 1) / max(len(tests), 1) for idx, test in enumerate(tests)
    }
    budget = Budget(
        max_runtime_ms=float(config.budget_runtime_ms),
        max_energy_wh=float(config.budget_energy_wh),
        max_cost_usd=float(config.budget_cost_usd),
    )
    prioritized, execution_plan, drift_exposure_map, coverage_signal_map = orchestrator.prioritize_and_schedule(
        candidate_tests=candidate_tests,
        budget=budget,
        failure_history=repository.failure_history,
        usage_percentile_map=usage_map,
        drift_events=detected_drift_events,
        behavior_history=repository.behavior_history,
        disable_rpe=flags["disable_rpe"],
        disable_ras=flags["disable_ras"],
    )

    results, verdicts, baseline_passes, behavior_nodes, telemetry = orchestrator.execute_plan(
        execution_plan=execution_plan,
        all_tests=tests,
        seed=config.seed + cycle_index * 1000,
    )
    coverage = orchestrator.scl.snapshot()
    impacted_dependency_map = orchestrator.impact_mapper.impacted_dependencies_for_tests(tests, detected_drift_events)
    previous_coverage = repository.coverage_history[-1] if repository.coverage_history else {"cv": 0.0, "ce": 0.0, "crisk": 0.0}
    previous_ranking = repository.latest_ranking()
    ranking_now = [item.test_case.test_id for item in prioritized[:20]]

    summary = summarize_execution(
        tests=tests,
        results=results,
        verdicts=verdicts,
        baseline_passes=baseline_passes,
        coverage=coverage,
    )
    summary.update(
        {
            "mode": config.mode,
            "ablation_target": config.ablation_target,
            "configuration": config.configuration_slug,
            "backend": config.backend,
            "model_version": config.model_version,
            "index_version": selection.index_version,
            "selected_index_version": selection.index_version,
            "selected_corpus": str(selection.corpus_path),
            "candidate_tests": len(candidate_tests),
            "impacted_tests": len(candidate_tests),
            "scheduled_tests": len(execution_plan.scheduled_tests),
            "monitored_dependencies_count": len(current_fingerprints),
            "detected_drift_event_count": len(detected_drift_events),
            "per_dependency_drift_scores": {event.dependency_name: event.drift_score for event in all_drift_events},
            "revalidation_fraction": len(candidate_tests) / max(len(tests), 1),
            "disable_cdm": flags["disable_cdm"],
            "disable_rpe": flags["disable_rpe"],
            "disable_ras": flags["disable_ras"],
            "budget_used": {
                "runtime_ms": execution_plan.total_runtime_ms,
                "energy_wh": execution_plan.total_energy_wh,
                "cost_usd": execution_plan.total_cost_usd,
            },
            "budget_available": budget.to_dict(),
            "coverage_delta_cv": coverage.cv - float(previous_coverage.get("cv", 0.0)),
            "coverage_delta_ce": coverage.ce - float(previous_coverage.get("ce", 0.0)),
            "coverage_delta_crisk": coverage.crisk - float(previous_coverage.get("crisk", 0.0)),
            "ranking_stability": _jaccard(previous_ranking[:20], ranking_now),
            "cycle_index": cycle_index,
            "run_id": config.run_id,
            "drift_scenario": config.drift_scenario,
            "total_tests": len(tests),
            "cv": coverage.cv,
            "ce": coverage.ce,
            "crisk": coverage.crisk,
            "runtime_ms": execution_plan.total_runtime_ms,
            "energy_wh": execution_plan.total_energy_wh,
            "cost_usd": execution_plan.total_cost_usd,
        }
    )

    orchestrator.persist_cycle_artifacts(
        repository=repository,
        tests=tests,
        pbg_path_payload=orchestrator.scl.pbg.to_dict(),
        prioritized=prioritized,
        verdicts=verdicts,
        telemetry=telemetry,
    )
    for test_id, verdict in verdicts.items():
        repository.add_failure_observation(test_id=test_id, failed=not verdict.passed)
        dependencies = impacted_dependency_map.get(test_id, [])
        if dependencies:
            repository.add_drift_association(test_id, dependencies)
        repository.record_behavior_outcome(behavior_nodes[test_id], passed=verdict.passed, drift_dependencies=dependencies)
    repository.set_usage_percentiles(usage_map)
    repository.set_fingerprints(current_fingerprints)
    repository.add_coverage_snapshot(coverage)
    repository.add_cycle_summary(summary)
    repository.add_ranking_snapshot(f"{config.run_id}:cycle_{cycle_index:02d}", [item.test_case.test_id for item in prioritized])
    repository.save()
    save_json(pbg_path, orchestrator.scl.pbg.to_dict())

    cycle_dir = ensure_dir(config.output_dir / config.run_id / f"cycle_{cycle_index:02d}")
    manifest = build_run_manifest(
        root=Path(__file__).resolve().parents[1],
        run_label=config.mode,
        run_id=config.run_id,
        configuration=config.configuration_slug,
        configuration_flags=flags,
        backend=config.backend,
        model_version=config.model_version,
        docs_version=str(selection.corpus_path),
        index_version=selection.index_version or runtime_index_version,
        test_catalog_hash=sha256_file(config.test_catalog),
        seed=config.seed,
        experiment_mode="drift_eval" if config.cycles > 1 else "static_snapshot_eval",
        snapshot_manifest={
            "corpus_path": str(selection.corpus_path),
            "test_catalog": str(config.test_catalog),
            "index_version": selection.index_version,
            "drift_scenario": config.drift_scenario,
        },
    )
    oracle_metrics = {
        "pass_rate": summary["pass_rate"],
        "baseline_agreement": summary["baseline_agreement"],
        "critical_failures": summary["critical_failures"],
        "failures_found": summary["failures_found"],
    }
    drift_statistics = {
        "events_detected": len(detected_drift_events),
        "all_events": [event.to_dict() for event in all_drift_events],
        "detected_events": [event.to_dict() for event in detected_drift_events],
        "revalidation_fraction": summary["revalidation_fraction"],
    }
    prioritization_metrics = {
        "candidate_tests": len(candidate_tests),
        "scheduled_tests": len(execution_plan.scheduled_tests),
        "ranking_stability": summary["ranking_stability"],
        "top_ranked": [item.to_dict() for item in prioritized[:20]],
    }
    resource_metrics = {
        "budget_available": budget.to_dict(),
        "budget_used": summary["budget_used"],
        "skipped_candidates": execution_plan.skipped_candidates,
        "scheduler_metadata": execution_plan.metadata,
    }
    fingerprint_payload = {name: value.to_dict() for name, value in current_fingerprints.items()}

    save_json(cycle_dir / "manifest.json", manifest)
    save_json(cycle_dir / "summary.json", summary)
    save_json(cycle_dir / "oracle_metrics.json", oracle_metrics)
    save_json(cycle_dir / "coverage_metrics.json", coverage.to_dict())
    save_json(cycle_dir / "drift_statistics.json", drift_statistics)
    save_json(cycle_dir / "prioritization_metrics.json", prioritization_metrics)
    save_json(cycle_dir / "resource_metrics.json", resource_metrics)
    save_json(cycle_dir / "fingerprints.json", fingerprint_payload)
    ground_truth_metrics: Dict[str, Any] | None = None
    evaluation_results = results
    evaluation_verdicts = verdicts
    evaluation_scope = "scheduled_tests"
    if config.evaluate_oracle:
        ensure_ground_truth(config.test_catalog, config.ground_truth_path)
        evaluation_results, evaluation_verdicts = orchestrator.evaluate_test_suite(
            test_cases=tests,
            selected_mode="cpu",
            samples_k=1,
            seed=config.seed + cycle_index * 10_000,
        )
        evaluation_scope = "all_tests"
    save_json(cycle_dir / "scheduled_verdicts.json", {key: value.to_dict() for key, value in verdicts.items()})
    save_json(cycle_dir / "scheduled_results.json", {key: value.to_dict() for key, value in results.items()})
    verdicts_path = cycle_dir / "verdicts.json"
    save_json(verdicts_path, {key: value.to_dict() for key, value in evaluation_verdicts.items()})
    save_json(cycle_dir / "results.json", {key: value.to_dict() for key, value in evaluation_results.items()})

    if config.evaluate_oracle:
        ground_truth_metrics = evaluate(
            test_results_path=verdicts_path,
            ground_truth_path=config.ground_truth_path,
            include_unmatched=True,
        )
        ground_truth_metrics["evaluation_scope"] = evaluation_scope
        ground_truth_metrics["available_verdict_count"] = len(evaluation_verdicts)
        save_json(cycle_dir / "oracle_ground_truth_metrics.json", ground_truth_metrics)
    save_json(cycle_dir / "scheduled_tests.json", [item.to_dict() for item in execution_plan.scheduled_tests])
    save_json(cycle_dir / "prioritized_tests.json", [item.to_dict() for item in prioritized])
    save_json(cycle_dir / "impact_details.json", orchestrator.impact_mapper.explain_impacts(tests, detected_drift_events))
    save_json(cycle_dir / "state_snapshot.json", repository.payload)
    append_csv(
        cycle_dir / "executions.csv",
        {
            "tests_executed": summary["tests_executed"],
            "pass_rate": summary["pass_rate"],
            "runtime_ms": summary["runtime_ms"],
            "energy_wh": summary["energy_wh"],
            "cost_usd": summary["cost_usd"],
            "cycle_index": cycle_index,
        },
    )
    return {
        "cycle_index": cycle_index,
        "cycle_dir": str(cycle_dir),
        "summary": summary,
        "oracle_metrics": oracle_metrics,
        "oracle_ground_truth_metrics": ground_truth_metrics,
        "coverage_metrics": coverage.to_dict(),
        "drift_statistics": drift_statistics,
        "prioritization_metrics": prioritization_metrics,
        "resource_metrics": resource_metrics,
    }


def run_cycles(config: CycleWorkflowConfig) -> Dict[str, Any]:
    validate_workflow_config(config)
    run_root = ensure_dir(config.output_dir / config.run_id)
    state_root = ensure_dir(config.state_dir / config.run_id)
    repository = SharedArtifactRepository(state_root / "artifacts.json")
    pbg_path = state_root / "pbg.json"

    cycle_summaries: List[Dict[str, Any]] = []
    for cycle_index in range(1, config.cycles + 1):
        cycle_summaries.append(run_one_cycle(config, cycle_index, repository, pbg_path, state_root))

    aggregate_rows = [
        {
            "cycle_number": item["summary"]["cycle_index"],
            "selected_corpus": item["summary"]["selected_corpus"],
            "selected_index_version": item["summary"]["selected_index_version"],
            "detected_drift_event_count": item["summary"]["detected_drift_event_count"],
            "per_dependency_drift_scores": item["summary"]["per_dependency_drift_scores"],
            "total_tests": item["summary"]["total_tests"],
            "impacted_tests": item["summary"]["impacted_tests"],
            "revalidation_fraction": item["summary"]["revalidation_fraction"],
            "scheduled_tests": item["summary"]["scheduled_tests"],
            "failures_found": item["summary"]["failures_found"],
            "CV": item["summary"]["cv"],
            "CE": item["summary"]["ce"],
            "Crisk": item["summary"]["crisk"],
            "runtime_ms": item["summary"]["runtime_ms"],
            "energy_wh": item["summary"]["energy_wh"],
            "cost_usd": item["summary"]["cost_usd"],
        }
        for item in cycle_summaries
    ]
    success_checks = {
        "detected_drift_gt_zero_cycles_2_plus": all(
            row["detected_drift_event_count"] > 0 for row in aggregate_rows[1:]
        ) if len(aggregate_rows) >= 2 else False,
        "impacted_tests_lt_total_tests_cycles_2_plus": all(
            row["impacted_tests"] < row["total_tests"] for row in aggregate_rows[1:]
        ) if len(aggregate_rows) >= 2 else False,
        "revalidation_fraction_lt_one_cycles_2_plus": all(
            row["revalidation_fraction"] < 1.0 for row in aggregate_rows[1:]
        ) if len(aggregate_rows) >= 2 else False,
    }

    experiment_summary = {
        "run_id": config.run_id,
        "mode": config.mode,
        "ablation_target": config.ablation_target,
        "configuration": config.configuration_slug,
        "cycles": config.cycles,
        "backend": config.backend,
        "model_version": config.model_version,
        "index_version": config.index_version,
        "corpus_path": str(config.corpus_path),
        "test_catalog": str(config.test_catalog),
        "drift_scenario": config.drift_scenario,
        "corpus_schedule": list(config.corpus_schedule),
        "index_schedule": list(config.index_schedule),
        "cycle_dirs": [item["cycle_dir"] for item in cycle_summaries],
        "cycle_summaries": [item["summary"] for item in cycle_summaries],
        "oracle_ground_truth_metrics_by_cycle": [item["oracle_ground_truth_metrics"] for item in cycle_summaries if item["oracle_ground_truth_metrics"] is not None],
        "paper_cycle_summary": aggregate_rows,
        "success_criteria": success_checks,
    }
    save_json(run_root / "run_summary.json", experiment_summary)
    save_json(
        run_root / "run_config.json",
        {
            "mode": config.mode,
            "ablation_target": config.ablation_target,
            "backend": config.backend,
            "cycles": config.cycles,
            "budget_runtime_ms": config.budget_runtime_ms,
            "budget_energy_wh": config.budget_energy_wh,
            "budget_cost_usd": config.budget_cost_usd,
            "model_version": config.model_version,
            "index_version": config.index_version,
            "corpus_path": str(config.corpus_path),
            "test_catalog": str(config.test_catalog),
            "seed": config.seed,
            "drift_scenario": config.drift_scenario,
            "corpus_schedule": list(config.corpus_schedule),
            "index_schedule": list(config.index_schedule),
        },
    )
    save_json(run_root / "paper_cycle_summary.json", aggregate_rows)
    if config.evaluate_oracle and cycle_summaries:
        latest_ground_truth_metrics = cycle_summaries[-1]["oracle_ground_truth_metrics"]
        if latest_ground_truth_metrics is not None:
            save_json(run_root / "oracle_ground_truth_metrics.json", latest_ground_truth_metrics)
    save_json(
        run_root / "paper_aggregate_summary.json",
        {
            "run_id": config.run_id,
            "drift_scenario": config.drift_scenario,
            "success_criteria": success_checks,
            "cycles": aggregate_rows,
        },
    )
    summary_lines = [
        "Index drift experiment summary",
        f"Success criteria: {success_checks}",
        "",
    ]
    summary_lines.extend(
        (
            "Cycle "
            f"{row['cycle_number']}: corpus={row['selected_corpus']}, "
            f"index={row['selected_index_version']}, "
            f"drift={row['detected_drift_event_count']}, "
            f"impacted={row['impacted_tests']}/{row['total_tests']}, "
            f"revalidation_fraction={row['revalidation_fraction']:.3f}"
        )
        for row in aggregate_rows
    )
    (run_root / "paper_aggregate_summary.txt").write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )
    save_csv(
        run_root / "paper_cycle_summary.csv",
        [
            {**row, "per_dependency_drift_scores": str(row["per_dependency_drift_scores"])}
            for row in aggregate_rows
        ],
    )
    return experiment_summary


def _jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(len(sa | sb), 1)


