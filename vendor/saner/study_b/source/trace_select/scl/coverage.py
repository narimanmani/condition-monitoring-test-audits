from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from app.config import TraceSelectConfig
from app.citations import extract_citations
from trace_select.models import BehaviorNode, BehaviorStep, BehaviorTrace, CoverageMetrics, PipelineResult, TestCase
from trace_select.scl.clustering import BehaviorClustering
from trace_select.scl.pbg import PromptBehaviorGraph


class SemanticCoverageLayer:
    """Tracks behavior-space coverage over a Prompt Behavior Graph."""

    STAGE_DEPENDENCY_MAP = {
        "retrieve": "retriever",
        "compose": "llm",
        "finalize": "llm",
        "cache": "cache",
    }

    def __init__(self, config: TraceSelectConfig, pbg: PromptBehaviorGraph) -> None:
        self.config = config
        self.pbg = pbg
        self.clusterer = BehaviorClustering(threshold=config.centroid_distance_threshold)

    def embed_text(self, text: str) -> List[float]:
        tokens = text.lower().split()
        unique = len(set(tokens))
        alpha = sum(ch.isalpha() for ch in text)
        digit = sum(ch.isdigit() for ch in text)
        return [
            len(tokens) / 32.0,
            unique / max(len(tokens), 1),
            alpha / max(len(text), 1),
            digit / max(len(text), 1),
        ]

    def embed_step(self, test_case: TestCase, result: PipelineResult, stage: str) -> List[float]:
        answer_len = len(result.answer.split()) / 80.0
        query_len = len(test_case.query.split()) / 20.0
        docs_count = len(result.retrieved_docs) / 5.0
        citation_flag = 1.0 if extract_citations(result.answer) else 0.0
        stage_flag = float(sum(ord(ch) for ch in stage) % 11) / 10.0
        intent_flag = float(sum(ord(ch) for ch in test_case.intent) % 17) / 16.0
        text_stats = self.embed_text(result.answer if stage != "retrieve" else test_case.query)
        return [query_len, answer_len, docs_count, citation_flag, stage_flag, intent_flag, test_case.risk / 5.0, *text_stats]

    def build_trace(self, test_case: TestCase, result: PipelineResult) -> BehaviorTrace:
        steps: List[BehaviorStep] = []
        for idx, stage in enumerate(result.traces or ["retrieve", "compose", "finalize"]):
            dependency_name = self.STAGE_DEPENDENCY_MAP.get(stage)
            content = result.answer if stage != "retrieve" else test_case.query
            steps.append(
                BehaviorStep(
                    step_id=f"{test_case.test_id}:{stage}:{idx}",
                    stage=stage,
                    content=content,
                    embedding=self.embed_step(test_case, result, stage),
                    dependency_name=dependency_name,
                    metadata={"test_id": test_case.test_id, "intent": test_case.intent},
                )
            )
        return BehaviorTrace(
            trace_id=f"trace:{test_case.test_id}:{result.mode}",
            test_id=test_case.test_id,
            steps=steps,
            metadata={"mode": result.mode, "backend": result.backend},
        )

    def _node_label_hint(self, test_case: TestCase, stage: str) -> str:
        return f"{test_case.intent}_{stage}".replace(" ", "_")

    def _upsert_behavior_node(self, test_case: TestCase, step: BehaviorStep) -> str:
        centroids = {
            node_id: node.centroid
            for node_id, node in self.pbg.nodes.items()
            if node.centroid is not None and node.label.startswith(test_case.intent)
        }
        node_id, centroid = self.clusterer.assign_node_id(
            vector=step.embedding,
            label_hint=self._node_label_hint(test_case, step.stage),
            existing_centroids=centroids,
        )
        node = self.pbg.nodes.get(node_id) or BehaviorNode(
            node_id=node_id,
            label=f"{test_case.intent}:{step.stage}",
            severity=test_case.risk,
            centroid=centroid,
            member_step_ids=[],
            exposures=sorted(set(test_case.dependencies + ([step.dependency_name] if step.dependency_name else []))),
            metadata={"intent": test_case.intent, "dependencies": list(test_case.dependencies)},
        )
        node.centroid = centroid
        node.severity = max(node.severity, test_case.risk)
        node.member_step_ids = sorted(set(node.member_step_ids + [step.step_id]))
        node.exposures = sorted(set(node.exposures + test_case.dependencies + ([step.dependency_name] if step.dependency_name else [])))
        self.pbg.add_node(node)
        self.pbg.mark_node_covered(node_id)
        return node_id

    def register_expected_tests(self, all_tests: Sequence[TestCase]) -> None:
        for test_case in all_tests:
            stages = test_case.metadata.get("expected_trace", ["retrieve", "compose", "finalize"])
            previous_node_id = None
            for stage in stages:
                label_hint = self._node_label_hint(test_case, stage)
                node_id = f"expected_{label_hint}"
                self.pbg.add_node(
                    BehaviorNode(
                        node_id=node_id,
                        label=f"{test_case.intent}:{stage}",
                        severity=test_case.risk,
                        centroid=None,
                        exposures=list(test_case.dependencies),
                        metadata={"expected": True, "dependencies": list(test_case.dependencies)},
                    )
                )
                if previous_node_id is not None:
                    self.pbg.add_edge(previous_node_id, node_id, severity=float(test_case.risk))
                previous_node_id = node_id

    def coverage_signal(self, test_case: TestCase, behavior_history: Dict[str, Dict[str, float]] | None = None) -> float:
        history = behavior_history or {}
        relevant_nodes = [
            node_id for node_id, node in self.pbg.nodes.items() if node.metadata.get("intent") == test_case.intent
        ]
        if not relevant_nodes:
            return 1.0
        covered = sum(1 for node_id in relevant_nodes if node_id in self.pbg.covered_nodes)
        executions = sum(float(history.get(node_id, {}).get("executions", 0.0)) for node_id in relevant_nodes)
        failures = sum(float(history.get(node_id, {}).get("failures", 0.0)) for node_id in relevant_nodes)
        coverage_gap = 1.0 - (covered / max(len(relevant_nodes), 1))
        novelty = 1.0 / (1.0 + executions)
        failure_pressure = failures / max(executions, 1.0)
        return min(1.0, 0.45 * coverage_gap + 0.35 * novelty + 0.20 * failure_pressure)

    def adaptive_risk(self, test_case: TestCase, behavior_history: Dict[str, Dict[str, float]] | None = None) -> float:
        history = behavior_history or {}
        relevant_nodes = [
            node_id for node_id, node in self.pbg.nodes.items() if node.metadata.get("intent") == test_case.intent
        ]
        executions = sum(float(history.get(node_id, {}).get("executions", 0.0)) for node_id in relevant_nodes)
        failures = sum(float(history.get(node_id, {}).get("failures", 0.0)) for node_id in relevant_nodes)
        drift_hits = sum(float(history.get(node_id, {}).get("drift_hits", 0.0)) for node_id in relevant_nodes)
        if executions <= 0.0:
            return 0.0
        return min(1.5, (failures / executions) + 0.1 * drift_hits)

    def update(self, test_case: TestCase, result: PipelineResult) -> str:
        trace = self.build_trace(test_case, result)
        previous_node_id = ""
        first_node_id = ""
        for step in trace.steps:
            current_node_id = self._upsert_behavior_node(test_case, step)
            if not first_node_id:
                first_node_id = current_node_id
            if previous_node_id:
                self.pbg.add_edge(previous_node_id, current_node_id, severity=float(test_case.risk))
                self.pbg.mark_edge_covered(previous_node_id, current_node_id)
            previous_node_id = current_node_id
        return first_node_id or f"expected_{self._node_label_hint(test_case, 'retrieve')}"

    def snapshot(self) -> CoverageMetrics:
        total_nodes = max(len(self.pbg.nodes), 1)
        total_edges = max(len(self.pbg.edges), 1)
        node_coverage = len(self.pbg.covered_nodes) / total_nodes
        edge_coverage = len(self.pbg.covered_edges) / total_edges
        covered_node_weight = sum(self.pbg.node_weights.get(node_id, 1.0) for node_id in self.pbg.covered_nodes)
        total_node_weight = max(sum(self.pbg.node_weights.values()), 1.0)
        covered_edge_weight = sum(
            self.pbg.edge_weights.get(f"{src}->{dst}", 1.0)
            for src, dst in self.pbg.covered_edges
        )
        total_edge_weight = max(sum(self.pbg.edge_weights.values()), 1.0)
        lam = self.config.pbg_edge_lambda
        risk_weighted_coverage = (covered_node_weight + lam * covered_edge_weight) / (total_node_weight + lam * total_edge_weight)
        return CoverageMetrics(
            node_coverage=node_coverage,
            edge_coverage=edge_coverage,
            risk_weighted_coverage=risk_weighted_coverage,
            covered_nodes=sorted(self.pbg.covered_nodes),
            covered_edges=sorted(f"{src}->{dst}" for src, dst in self.pbg.covered_edges),
            uncovered_high_risk_nodes=self.pbg.uncovered_high_risk_nodes(),
            uncovered_high_risk_edges=self.pbg.uncovered_high_risk_edges(),
        )


