from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from app.utils import load_json, save_json
from trace_select.models import CoverageMetrics, DependencyFingerprint, TelemetryRecord, TestCase


class SharedArtifactRepository:
    """Persistent artifact store shared across all TRACE-SELECT layers."""

    DEFAULT_PAYLOAD: Dict[str, Any] = {
        "test_definitions": {},
        "test_intents": {},
        "behavior_embeddings": {},
        "behavior_graph": {},
        "dependency_fingerprints": {},
        "verdict_logs": [],
        "risk_features": {},
        "telemetry": [],
        "historical_failure_data": {},
        "failure_history": {},
        "usage_percentile_map": {},
        "coverage_history": [],
        "cycle_history": [],
        "behavior_history": {},
        "drift_associations": {},
        "ranking_history": [],
    }

    def __init__(self, state_path: Path) -> None:
        self.state_path = state_path
        self.payload: Dict[str, Any] = load_json(state_path, default=dict(self.DEFAULT_PAYLOAD))
        for key, value in self.DEFAULT_PAYLOAD.items():
            self.payload.setdefault(key, value.copy() if isinstance(value, dict) else list(value) if isinstance(value, list) else value)

    @property
    def failure_history(self) -> Dict[str, List[int]]:
        return self.payload.setdefault("failure_history", {})

    @property
    def usage_percentile_map(self) -> Dict[str, float]:
        return self.payload.setdefault("usage_percentile_map", {})

    @property
    def fingerprints(self) -> Dict[str, Any]:
        return self.payload.setdefault("dependency_fingerprints", self.payload.setdefault("fingerprints", {}))

    @property
    def coverage_history(self) -> List[Dict[str, Any]]:
        return self.payload.setdefault("coverage_history", [])

    @property
    def cycle_history(self) -> List[Dict[str, Any]]:
        return self.payload.setdefault("cycle_history", [])

    @property
    def behavior_history(self) -> Dict[str, Dict[str, float]]:
        return self.payload.setdefault("behavior_history", {})

    @property
    def drift_associations(self) -> Dict[str, Dict[str, float]]:
        return self.payload.setdefault("drift_associations", {})

    @property
    def ranking_history(self) -> List[Dict[str, Any]]:
        return self.payload.setdefault("ranking_history", [])

    @property
    def verdict_logs(self) -> List[Dict[str, Any]]:
        return self.payload.setdefault("verdict_logs", [])

    @property
    def telemetry(self) -> List[Dict[str, Any]]:
        return self.payload.setdefault("telemetry", [])

    @property
    def risk_features(self) -> Dict[str, Any]:
        return self.payload.setdefault("risk_features", {})

    def save_test_definitions(self, tests: List[TestCase]) -> None:
        self.payload["test_definitions"] = {test.test_id: test.to_dict() for test in tests}
        intents = {}
        for test in tests:
            if test.intent_details is not None:
                intents[test.intent] = test.intent_details.to_dict()
        self.payload["test_intents"] = intents

    def set_behavior_graph(self, graph_payload: Dict[str, Any]) -> None:
        self.payload["behavior_graph"] = graph_payload

    def add_behavior_embedding(self, step_id: str, embedding: List[float], metadata: Dict[str, Any] | None = None) -> None:
        self.payload.setdefault("behavior_embeddings", {})[step_id] = {
            "embedding": embedding,
            "metadata": metadata or {},
        }

    def add_verdict_log(self, row: Dict[str, Any]) -> None:
        self.verdict_logs.append(row)

    def add_telemetry_record(self, telemetry: TelemetryRecord) -> None:
        self.telemetry.append(telemetry.to_dict())

    def add_failure_observation(self, test_id: str, failed: bool) -> None:
        self.failure_history.setdefault(test_id, []).append(1 if failed else 0)
        stats = self.payload.setdefault("historical_failure_data", {}).setdefault(test_id, {"failures": 0, "executions": 0})
        stats["executions"] += 1
        if failed:
            stats["failures"] += 1

    def record_behavior_outcome(self, node_id: str, passed: bool, drift_dependencies: List[str] | None = None) -> None:
        stats = self.behavior_history.setdefault(node_id, {"executions": 0.0, "failures": 0.0, "drift_hits": 0.0})
        stats["executions"] += 1.0
        if not passed:
            stats["failures"] += 1.0
        if drift_dependencies:
            stats["drift_hits"] += float(len(drift_dependencies))

    def add_drift_association(self, test_id: str, dependencies: List[str]) -> None:
        mapping = self.drift_associations.setdefault(test_id, {})
        for dependency in dependencies:
            mapping[dependency] = float(mapping.get(dependency, 0.0) + 1.0)

    def add_ranking_snapshot(self, run_id: str, ordered_test_ids: List[str]) -> None:
        self.ranking_history.append({"run_id": run_id, "ordered_test_ids": ordered_test_ids})

    def latest_ranking(self) -> List[str]:
        if not self.ranking_history:
            return []
        return list(self.ranking_history[-1].get("ordered_test_ids", []))

    def set_usage_percentiles(self, usage_map: Dict[str, float]) -> None:
        self.payload["usage_percentile_map"] = usage_map

    def set_risk_features(self, features: Dict[str, Any]) -> None:
        self.payload["risk_features"] = features

    def set_fingerprints(self, fingerprints: Dict[str, DependencyFingerprint | Dict[str, Any]]) -> None:
        self.payload["dependency_fingerprints"] = {
            name: value.to_dict() if hasattr(value, "to_dict") else value
            for name, value in fingerprints.items()
        }
        self.payload["fingerprints"] = self.payload["dependency_fingerprints"]

    def add_coverage_snapshot(self, snapshot: CoverageMetrics) -> None:
        self.coverage_history.append(snapshot.to_dict())

    def add_cycle_summary(self, summary: Dict[str, Any]) -> None:
        self.cycle_history.append(summary)

    def save(self) -> None:
        save_json(self.state_path, self.payload)


