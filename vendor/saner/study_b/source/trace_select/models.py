from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class SerializableDataclass:
    """Small helper for JSON-friendly dataclasses."""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TestIntent(SerializableDataclass):
    """Normalized intent metadata shared across layers."""

    name: str
    description: str = ""
    severity: int = 1
    usage_weight: float = 0.5
    oracle_type: str = "semantic"
    metamorphic_relations: List[str] = field(default_factory=list)
    dependency_names: List[str] = field(default_factory=list)
    nondeterministic: bool = True
    embeddable_trace: bool = True
    version_sensitive: bool = True
    budget_sensitive: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TestCase(SerializableDataclass):
    test_id: str
    query: str
    intent: str
    risk: int
    dependencies: List[str]
    oracle_type: str
    expected_properties: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)
    intent_details: Optional[TestIntent] = None


@dataclass
class Dependency(SerializableDataclass):
    name: str
    kind: str
    version_sensitive: bool = True
    canary_queries: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DependencyFingerprint(SerializableDataclass):
    dependency_name: str
    version_hash: str
    embedding_mean: List[float]
    embedding_cov_diag: List[float]
    ranking_distribution: List[float] = field(default_factory=list)
    canary_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def rank_histogram(self) -> List[float]:
        """Backward-compatible alias used by older code/tests."""
        return self.ranking_distribution


@dataclass
class DriftEvent(SerializableDataclass):
    dependency_name: str
    drift_score: float
    details: Dict[str, Any] = field(default_factory=dict)
    impacted_behavior_modes: List[str] = field(default_factory=list)


@dataclass
class RetrievedDoc(SerializableDataclass):
    doc_id: str
    title: str
    content: str
    score: float
    source: Optional[str] = None

    def short_content(self, limit: int = 180) -> str:
        text = self.content.replace("\n", " ").strip()
        return text[:limit] + ("..." if len(text) > limit else "")


@dataclass
class PipelineResult(SerializableDataclass):
    test_id: str
    query: str
    answer: str
    retrieved_docs: List[RetrievedDoc]
    traces: List[str]
    model_version: str
    index_version: str
    latency_ms: float
    energy_wh: float
    cost_usd: float
    mode: str
    backend: str
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BehaviorStep(SerializableDataclass):
    step_id: str
    stage: str
    content: str
    embedding: List[float]
    dependency_name: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BehaviorTrace(SerializableDataclass):
    trace_id: str
    test_id: str
    steps: List[BehaviorStep]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BehaviorNode(SerializableDataclass):
    node_id: str
    label: str
    severity: int
    centroid: Optional[List[float]] = None
    member_step_ids: List[str] = field(default_factory=list)
    exposures: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BehaviorEdge(SerializableDataclass):
    source_node_id: str
    target_node_id: str
    weight: float = 1.0
    severity: float = 1.0
    transition_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def edge_id(self) -> str:
        return f"{self.source_node_id}->{self.target_node_id}"


@dataclass
class CoverageMetrics(SerializableDataclass):
    node_coverage: float
    edge_coverage: float
    risk_weighted_coverage: float
    covered_nodes: List[str] = field(default_factory=list)
    covered_edges: List[str] = field(default_factory=list)
    uncovered_high_risk_nodes: List[str] = field(default_factory=list)
    uncovered_high_risk_edges: List[str] = field(default_factory=list)

    @property
    def cv(self) -> float:
        return self.node_coverage

    @property
    def ce(self) -> float:
        return self.edge_coverage

    @property
    def crisk(self) -> float:
        return self.risk_weighted_coverage


@dataclass
class OracleVerdict(SerializableDataclass):
    passed: bool
    confidence: float
    semantic_score: float
    evaluator_score: float
    composite_score: float
    metamorphic_passed: bool
    safety_passed: bool
    sample_count: int = 1
    reasons: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RiskFeatures(SerializableDataclass):
    recent_failure_rate: float
    time_since_last_failure: float
    severity: float
    usage_frequency: float
    drift_exposure: float
    estimated_runtime_ms: float
    estimated_energy_wh: float
    estimated_cost_usd: float
    coverage_gap: float
    historical_failures: int
    adaptive_risk: float = 0.0


@dataclass
class ExecutionCandidate(SerializableDataclass):
    test_case: TestCase
    behavior_node_id: str
    risk_features: RiskFeatures
    priority_score: float
    predicted_failure_probability: float
    candidate_modes: List[str]
    activation_reasons: List[str] = field(default_factory=list)
    feature_breakdown: Dict[str, float] = field(default_factory=dict)

    @property
    def predicted_failure_prob(self) -> float:
        return self.predicted_failure_probability

    @property
    def reasons(self) -> List[str]:
        return self.activation_reasons


@dataclass
class ScheduledTest(SerializableDataclass):
    test_case: TestCase
    selected_mode: str
    planned_runtime_ms: float
    planned_energy_wh: float
    planned_cost_usd: float
    selection_reason: Dict[str, Any] = field(default_factory=dict)
    priority_score: float = 0.0
    behavior_node_id: str = ""


@dataclass
class ExecutionPlan(SerializableDataclass):
    scheduled_tests: List[ScheduledTest]
    budget: "Budget"
    total_runtime_ms: float
    total_energy_wh: float
    total_cost_usd: float
    skipped_candidates: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Budget(SerializableDataclass):
    max_energy_wh: float
    max_runtime_ms: float
    max_cost_usd: float


@dataclass
class TelemetryRecord(SerializableDataclass):
    test_id: str
    mode: str
    runtime_ms: float
    energy_wh: float
    cost_usd: float
    timestamp: str
    metadata: Dict[str, Any] = field(default_factory=dict)


# Backward-compatible names used by scripts/tests.
PrioritizedTest = ExecutionCandidate
CoverageSnapshot = CoverageMetrics
DriftFingerprint = DependencyFingerprint


