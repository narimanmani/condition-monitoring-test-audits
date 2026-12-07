from __future__ import annotations

from typing import Dict, List, Tuple

from app.config import TraceSelectConfig
from app.pipeline_wrapper import PipelineWrapper
from trace_select.cdm.impact_mapper import ImpactMapper
from trace_select.col.oracle import CognitiveOracleLayer
from trace_select.models import (
    Budget,
    CoverageMetrics,
    DriftEvent,
    ExecutionCandidate,
    ExecutionPlan,
    OracleVerdict,
    PipelineResult,
    ScheduledTest,
    TelemetryRecord,
    TestCase,
)
from trace_select.ras.scheduler import ResourceAwareScheduler
from trace_select.rpe.prioritizer import RiskDrivenPrioritizationEngine
from trace_select.scl.coverage import SemanticCoverageLayer
from trace_select.scl.pbg import PromptBehaviorGraph
from trace_select.shared_artifacts import SharedArtifactRepository
from app.utils import utc_timestamp


class TraceSelectOrchestrator:
    """Coordinates all five TRACE-SELECT layers for a CI cycle."""

    def __init__(
        self,
        pipeline: PipelineWrapper,
        config: TraceSelectConfig,
        pbg: PromptBehaviorGraph | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.config = config
        self.col = CognitiveOracleLayer(config)
        self.scl = SemanticCoverageLayer(config, pbg or PromptBehaviorGraph())
        self.impact_mapper = ImpactMapper(config, scl=self.scl)
        self.rpe = RiskDrivenPrioritizationEngine(config)
        self.ras = ResourceAwareScheduler()

    def activation_rules_for_test(self, test_case: TestCase, budget: Budget) -> List[str]:
        rules: List[str] = []
        if test_case.metadata.get("nondeterministic", True) or "semantic" in test_case.oracle_type:
            rules.append("COL")
        if test_case.metadata.get("trace_embeddable", True):
            rules.append("SCL")
        if test_case.dependencies:
            rules.append("CDM")
        if test_case.risk >= 4:
            rules.append("RPE")
        if min(budget.max_runtime_ms, budget.max_energy_wh, budget.max_cost_usd) >= 0:
            rules.append("RAS")
        return rules

    def select_tests_after_drift(
        self,
        all_tests: List[TestCase],
        drift_events: List[DriftEvent],
        disable_cdm: bool = False,
    ) -> List[TestCase]:
        if disable_cdm or not drift_events:
            return all_tests
        return self.impact_mapper.select_revalidation_set(all_tests, drift_events)

    def prioritize_and_schedule(
        self,
        candidate_tests: List[TestCase],
        budget: Budget,
        failure_history: Dict[str, List[int]],
        usage_percentile_map: Dict[str, float],
        drift_events: List[DriftEvent],
        behavior_history: Dict[str, Dict[str, float]] | None = None,
        disable_rpe: bool = False,
        disable_ras: bool = False,
    ) -> Tuple[List[ExecutionCandidate], ExecutionPlan, Dict[str, float], Dict[str, float]]:
        drift_exposure_map = self.impact_mapper.drift_exposure_map(candidate_tests, drift_events)
        estimated_energy_map = {test.test_id: 3.0 for test in candidate_tests}
        estimated_runtime_map = {test.test_id: 1800.0 for test in candidate_tests}
        estimated_cost_map = {test.test_id: 0.12 for test in candidate_tests}
        coverage_signal_map = {
            test.test_id: self.scl.coverage_signal(test, behavior_history=behavior_history)
            for test in candidate_tests
        }
        adaptive_risk_map = {
            test.test_id: self.scl.adaptive_risk(test, behavior_history=behavior_history)
            for test in candidate_tests
        }
        behavior_mode_map = {
            test.test_id: ",".join(self.impact_mapper.impacted_behavior_modes(test, drift_events)) or test.intent
            for test in candidate_tests
        }

        if disable_rpe:
            prioritized = [
                ExecutionCandidate(
                    test_case=test,
                    behavior_node_id=behavior_mode_map.get(test.test_id, test.intent),
                    risk_features=self.rpe.feature_builder.build(
                        test_case=test,
                        failure_history=failure_history.get(test.test_id, []),
                        drift_exposure=drift_exposure_map.get(test.test_id, 0.0),
                        usage_percentile=usage_percentile_map.get(test.test_id, 0.5),
                        estimated_energy_wh=estimated_energy_map[test.test_id],
                        estimated_runtime_ms=estimated_runtime_map[test.test_id],
                        estimated_cost_usd=estimated_cost_map[test.test_id],
                        coverage_gap=coverage_signal_map.get(test.test_id, 0.0),
                        adaptive_risk=adaptive_risk_map.get(test.test_id, 0.0),
                    ),
                    priority_score=0.0,
                    predicted_failure_probability=0.0,
                    candidate_modes=["cached", "cpu", "full-fidelity"],
                    activation_reasons=["RPE disabled; preserving candidate order."],
                    feature_breakdown={
                        "drift_exposure": drift_exposure_map.get(test.test_id, 0.0),
                        "coverage_gap": coverage_signal_map.get(test.test_id, 0.0),
                    },
                )
                for test in candidate_tests
            ]
        else:
            prioritized = self.rpe.prioritize(
                test_cases=candidate_tests,
                failure_histories=failure_history,
                drift_exposure_map=drift_exposure_map,
                usage_percentile_map=usage_percentile_map,
                estimated_energy_map=estimated_energy_map,
                estimated_runtime_map=estimated_runtime_map,
                estimated_cost_map=estimated_cost_map,
                coverage_signal_map=coverage_signal_map,
                adaptive_risk_map=adaptive_risk_map,
                behavior_mode_map=behavior_mode_map,
            )

        if disable_ras:
            scheduled = [
                ScheduledTest(
                    test_case=item.test_case,
                    selected_mode="full-fidelity",
                    planned_runtime_ms=item.risk_features.estimated_runtime_ms,
                    planned_energy_wh=item.risk_features.estimated_energy_wh,
                    planned_cost_usd=item.risk_features.estimated_cost_usd,
                    priority_score=item.priority_score,
                    behavior_node_id=item.behavior_node_id,
                    selection_reason={
                        "mode": "full-fidelity",
                        "priority_score": item.priority_score,
                        "activation_reasons": item.activation_reasons,
                        "feature_breakdown": item.feature_breakdown,
                    },
                )
                for item in prioritized
            ]
            plan = ExecutionPlan(
                scheduled_tests=scheduled,
                budget=budget,
                total_runtime_ms=sum(item.planned_runtime_ms for item in scheduled),
                total_energy_wh=sum(item.planned_energy_wh for item in scheduled),
                total_cost_usd=sum(item.planned_cost_usd for item in scheduled),
                metadata={"scheduler": "disabled"},
            )
            return prioritized, plan, drift_exposure_map, coverage_signal_map

        plan = self.ras.schedule(prioritized, budget)
        return prioritized, plan, drift_exposure_map, coverage_signal_map

    def execute_plan(
        self,
        execution_plan: ExecutionPlan,
        all_tests: List[TestCase],
        seed: int = 7,
    ) -> Tuple[Dict[str, PipelineResult], Dict[str, OracleVerdict], Dict[str, bool], Dict[str, str], List[TelemetryRecord]]:
        test_lookup = {test.test_id: test for test in all_tests}
        results: Dict[str, PipelineResult] = {}
        verdicts: Dict[str, OracleVerdict] = {}
        baseline_passes: Dict[str, bool] = {}
        behavior_nodes: Dict[str, str] = {}
        telemetry: List[TelemetryRecord] = []

        for order, scheduled in enumerate(execution_plan.scheduled_tests, start=1):
            test_case = test_lookup[scheduled.test_case.test_id]
            primary_result, verdict = self._evaluate_single_test(
                test_case=test_case,
                selected_mode=scheduled.selected_mode,
                selection_reason=scheduled.selection_reason,
                order=order,
                seed=seed,
            )
            results[test_case.test_id] = primary_result
            verdicts[test_case.test_id] = verdict
            baseline_passes[test_case.test_id] = self.col.baseline_verdict(test_case=test_case, result=primary_result)
            behavior_nodes[test_case.test_id] = self.scl.update(test_case=test_case, result=primary_result)
            telemetry.append(
                TelemetryRecord(
                    test_id=test_case.test_id,
                    mode=scheduled.selected_mode,
                    runtime_ms=primary_result.latency_ms,
                    energy_wh=primary_result.energy_wh,
                    cost_usd=primary_result.cost_usd,
                    timestamp=utc_timestamp(),
                    metadata={"behavior_node_id": behavior_nodes[test_case.test_id]},
                )
            )

        return results, verdicts, baseline_passes, behavior_nodes, telemetry

    def evaluate_test_suite(
        self,
        test_cases: List[TestCase],
        selected_mode: str = "cpu",
        samples_k: int = 1,
        seed: int = 7,
    ) -> Tuple[Dict[str, PipelineResult], Dict[str, OracleVerdict]]:
        results: Dict[str, PipelineResult] = {}
        verdicts: Dict[str, OracleVerdict] = {}
        selection_reason = {
            "mode": selected_mode,
            "evaluation_scope": "full_test_suite",
            "activation_reasons": ["Exhaustive oracle-validation sweep across all matched tests."],
        }
        for order, test_case in enumerate(test_cases, start=1):
            primary_result, verdict = self._evaluate_single_test(
                test_case=test_case,
                selected_mode=selected_mode,
                selection_reason=selection_reason,
                order=order,
                seed=seed,
                samples_k=samples_k,
            )
            results[test_case.test_id] = primary_result
            verdicts[test_case.test_id] = verdict
        return results, verdicts

    def _evaluate_single_test(
        self,
        test_case: TestCase,
        selected_mode: str,
        selection_reason: Dict[str, object],
        order: int,
        seed: int,
        samples_k: int | None = None,
    ) -> Tuple[PipelineResult, OracleVerdict]:
        pipeline_mode = {"cached": "cached", "cpu": "light", "gpu": "full", "full-fidelity": "full"}.get(selected_mode, "full")
        effective_samples_k = samples_k if samples_k is not None else (1 if selected_mode == "cached" else self.config.oracle_samples_k)
        sampled = self.pipeline.sample_outputs(
            test_case=test_case,
            k=effective_samples_k,
            mode=pipeline_mode,
            seed=seed + order * 17,
        )
        transformed_results = None
        transformed_query = test_case.metadata.get("transformed_query")
        if transformed_query:
            transformed_case = TestCase(
                test_id=f"{test_case.test_id}_mr",
                query=transformed_query,
                intent=test_case.intent,
                risk=test_case.risk,
                dependencies=test_case.dependencies,
                oracle_type=test_case.oracle_type,
                expected_properties=test_case.expected_properties,
                metadata=test_case.metadata,
                intent_details=test_case.intent_details,
            )
            transformed_results = self.pipeline.sample_outputs(
                test_case=transformed_case,
                k=effective_samples_k,
                mode=pipeline_mode,
                seed=seed + order * 31,
            )

        verdict = self.col.evaluate(test_case=test_case, sampled_results=sampled, transformed_results=transformed_results)
        primary_result = sampled[0]
        primary_result.extra["execution_order"] = order
        primary_result.extra["selected_mode"] = selected_mode
        primary_result.extra["selection_reason"] = selection_reason
        return primary_result, verdict

    def build_reports(
        self,
        prioritized: List[ExecutionCandidate],
        execution_plan: ExecutionPlan,
        coverage: CoverageMetrics,
        drift_events: List[DriftEvent],
    ) -> Dict[str, object]:
        return {
            "coverage_report": coverage.to_dict(),
            "drift_report": [event.to_dict() for event in drift_events],
            "prioritized_plan": [candidate.to_dict() for candidate in prioritized],
            "execution_schedule": execution_plan.to_dict(),
        }

    def persist_cycle_artifacts(
        self,
        repository: SharedArtifactRepository,
        tests: List[TestCase],
        pbg_path_payload: Dict[str, object],
        prioritized: List[ExecutionCandidate],
        verdicts: Dict[str, OracleVerdict],
        telemetry: List[TelemetryRecord],
    ) -> None:
        repository.save_test_definitions(tests)
        repository.set_behavior_graph(pbg_path_payload)
        for telemetry_record in telemetry:
            repository.add_telemetry_record(telemetry_record)
        repository.set_risk_features(
            {
                candidate.test_case.test_id: candidate.risk_features.to_dict()
                for candidate in prioritized
            }
        )
        for test_id, verdict in verdicts.items():
            repository.add_verdict_log({"test_id": test_id, **verdict.to_dict()})


