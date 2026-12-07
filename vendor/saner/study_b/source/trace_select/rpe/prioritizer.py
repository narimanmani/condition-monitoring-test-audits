from __future__ import annotations

from typing import Dict, List, Protocol

from app.config import TraceSelectConfig
from trace_select.models import ExecutionCandidate, TestCase
from trace_select.rpe.bandit import SimpleBanditModel
from trace_select.rpe.features import FeatureBuilder


class PriorityPolicy(Protocol):
    def predict_failure_probability(self, features: Dict[str, float]) -> float: ...


class RiskDrivenPrioritizationEngine:
    """Adaptive but inspectable prioritization over behavior-centric test targets."""

    def __init__(self, config: TraceSelectConfig, policy: PriorityPolicy | None = None) -> None:
        self.config = config
        self.feature_builder = FeatureBuilder()
        self.policy = policy or SimpleBanditModel()

    def candidate_modes_for_test(self, test_case: TestCase, coverage_signal: float, drift_exposure: float) -> List[str]:
        modes = ["cached", "cpu"]
        if test_case.risk >= 4 or drift_exposure >= 0.5 or coverage_signal >= 0.4:
            modes.append("full-fidelity")
        if test_case.metadata.get("gpu_preferred") or test_case.intent == "multi_hop_reasoning":
            modes.append("gpu")
        return list(dict.fromkeys(modes))

    def prioritize(
        self,
        test_cases: List[TestCase],
        failure_histories: Dict[str, List[int]],
        drift_exposure_map: Dict[str, float],
        usage_percentile_map: Dict[str, float],
        estimated_energy_map: Dict[str, float],
        estimated_runtime_map: Dict[str, float],
        estimated_cost_map: Dict[str, float] | None = None,
        coverage_signal_map: Dict[str, float] | None = None,
        adaptive_risk_map: Dict[str, float] | None = None,
        behavior_mode_map: Dict[str, str] | None = None,
    ) -> List[ExecutionCandidate]:
        prioritized: List[ExecutionCandidate] = []
        coverage_signal_map = coverage_signal_map or {}
        adaptive_risk_map = adaptive_risk_map or {}
        estimated_cost_map = estimated_cost_map or {}
        behavior_mode_map = behavior_mode_map or {}

        for test_case in test_cases:
            test_id = test_case.test_id
            coverage_signal = coverage_signal_map.get(test_id, 0.0)
            adaptive_risk = adaptive_risk_map.get(test_id, 0.0)
            risk_features = self.feature_builder.build(
                test_case=test_case,
                failure_history=failure_histories.get(test_id, []),
                drift_exposure=drift_exposure_map.get(test_id, 0.0),
                usage_percentile=usage_percentile_map.get(test_id, 0.5),
                estimated_energy_wh=estimated_energy_map.get(test_id, 1.0),
                estimated_runtime_ms=estimated_runtime_map.get(test_id, 1000.0),
                estimated_cost_usd=estimated_cost_map.get(test_id, 0.1),
                coverage_gap=coverage_signal,
                adaptive_risk=adaptive_risk,
            )
            model_features = self.feature_builder.to_model_features(risk_features)
            predicted_failure_probability = self.policy.predict_failure_probability(model_features)
            severity = risk_features.severity + adaptive_risk
            cost_penalty = (
                self.config.prioritization_lambda_energy * risk_features.estimated_energy_wh
                + self.config.prioritization_lambda_time * (risk_features.estimated_runtime_ms / 1000.0)
                + 0.2 * risk_features.estimated_cost_usd
            )
            priority_score = (
                0.45 * severity * predicted_failure_probability
                + 0.20 * risk_features.drift_exposure
                + 0.15 * risk_features.usage_frequency
                + 0.15 * risk_features.coverage_gap
                + 0.05 * (1.0 / (1.0 + risk_features.time_since_last_failure))
                - cost_penalty
            )
            reasons = [
                f"severity={severity:.3f}",
                f"predicted_failure={predicted_failure_probability:.3f}",
                f"drift_exposure={risk_features.drift_exposure:.3f}",
                f"coverage_gap={risk_features.coverage_gap:.3f}",
            ]
            prioritized.append(
                ExecutionCandidate(
                    test_case=test_case,
                    behavior_node_id=behavior_mode_map.get(test_id, test_case.intent),
                    risk_features=risk_features,
                    priority_score=priority_score,
                    predicted_failure_probability=predicted_failure_probability,
                    candidate_modes=self.candidate_modes_for_test(test_case, coverage_signal, risk_features.drift_exposure),
                    activation_reasons=reasons,
                    feature_breakdown={**model_features, "final_priority_score": priority_score},
                )
            )

        prioritized.sort(key=lambda item: item.priority_score, reverse=True)
        return prioritized


