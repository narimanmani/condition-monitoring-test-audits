from __future__ import annotations

from typing import Dict, List

from trace_select.models import RiskFeatures, TestCase


class FeatureBuilder:
    """Builds compact, inspectable risk features for prioritization."""

    def build(
        self,
        test_case: TestCase,
        failure_history: List[int],
        drift_exposure: float,
        usage_percentile: float,
        estimated_energy_wh: float,
        estimated_runtime_ms: float,
        estimated_cost_usd: float,
        coverage_gap: float,
        adaptive_risk: float = 0.0,
    ) -> RiskFeatures:
        recent = failure_history[-10:]
        recent_failure_rate = sum(recent) / max(len(recent), 1)
        if 1 in recent:
            time_since_last_failure = float(recent[::-1].index(1))
        else:
            time_since_last_failure = float(len(recent) or 10)
        return RiskFeatures(
            recent_failure_rate=recent_failure_rate,
            time_since_last_failure=time_since_last_failure,
            severity=float(test_case.risk),
            usage_frequency=usage_percentile,
            drift_exposure=drift_exposure,
            estimated_runtime_ms=estimated_runtime_ms,
            estimated_energy_wh=estimated_energy_wh,
            estimated_cost_usd=estimated_cost_usd,
            coverage_gap=coverage_gap,
            historical_failures=sum(failure_history),
            adaptive_risk=adaptive_risk,
        )

    def to_model_features(self, features: RiskFeatures) -> Dict[str, float]:
        return {
            "risk": features.severity,
            "recent_failure_rate": features.recent_failure_rate,
            "time_since_last_fail": features.time_since_last_failure,
            "drift_exposure": features.drift_exposure,
            "usage_percentile": features.usage_frequency,
            "estimated_energy_wh": features.estimated_energy_wh,
            "estimated_runtime_ms": features.estimated_runtime_ms,
            "coverage_gap": features.coverage_gap,
            "estimated_cost_usd": features.estimated_cost_usd,
            "adaptive_risk": features.adaptive_risk,
        }


