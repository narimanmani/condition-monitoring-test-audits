from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Set

from app.config import TraceSelectConfig
from trace_select.models import DriftEvent, TestCase
from trace_select.scl.coverage import SemanticCoverageLayer


class ImpactMapper:
    """Maps dependency drift to exposed tests and behavior modes."""

    def __init__(self, config: TraceSelectConfig, scl: SemanticCoverageLayer | None = None) -> None:
        self.config = config
        self.scl = scl

    @staticmethod
    def _changed_documents(event: DriftEvent) -> Set[str]:
        return set(event.details.get("changed_document_ids", [])) | set(event.details.get("added_document_ids", [])) | set(event.details.get("removed_document_ids", []))

    def _index_document_relevance(self, test_case: TestCase, event: DriftEvent) -> float:
        changed_documents = self._changed_documents(event)
        if not changed_documents:
            return 1.0
        source_documents = set(test_case.metadata.get("source_documents", []))
        if source_documents & changed_documents:
            return 1.0
        dependency_mapping = test_case.metadata.get("dependency_mapping", {})
        mapped_index_docs = set(dependency_mapping.get("index_documents", [])) if isinstance(dependency_mapping, dict) else set()
        if mapped_index_docs & changed_documents:
            return 0.9
        document_titles = {str(item).lower() for item in test_case.metadata.get("document_titles", [])}
        if any(doc_id.lower().replace("_", " ") in document_titles for doc_id in changed_documents):
            return 0.8
        if test_case.intent == "ambiguous_query_handling":
            return 0.25
        return 0.05

    def exposure_for_test(self, test_case: TestCase, dependency_name: str, event: DriftEvent | None = None) -> float:
        if dependency_name not in set(test_case.dependencies):
            return 0.0
        intent = test_case.intent
        metadata = test_case.metadata
        source_documents = metadata.get("source_documents", [])
        transformed_query = metadata.get("transformed_query")
        stage_bonus = 0.0
        if dependency_name == "index":
            stage_bonus = 0.10 if source_documents else 0.0
            base = {
                "citation_required_response": 0.80,
                "multi_hop_reasoning": 0.75,
                "fact_based_qa": 0.60,
                "no_answer_fallback": 0.40,
                "ambiguous_query_handling": 0.30,
            }.get(intent, 0.40)
            event = event or DriftEvent(dependency_name="index", drift_score=1.0)
            doc_relevance = self._index_document_relevance(test_case, event)
            return min(1.0, (base + stage_bonus) * doc_relevance)
        if dependency_name == "llm":
            stage_bonus = 0.10 if transformed_query else 0.0
            base = {
                "citation_required_response": 0.85,
                "multi_hop_reasoning": 0.85,
                "ambiguous_query_handling": 0.75,
                "no_answer_fallback": 0.70,
                "fact_based_qa": 0.35,
            }.get(intent, 0.55)
            return min(1.0, base + stage_bonus)
        if dependency_name == "retriever":
            base = {
                "citation_required_response": 0.85,
                "multi_hop_reasoning": 0.80,
                "fact_based_qa": 0.75,
                "no_answer_fallback": 0.55,
                "ambiguous_query_handling": 0.35,
            }.get(intent, 0.45)
            if event is not None and self._changed_documents(event):
                return min(1.0, base * self._index_document_relevance(test_case, event))
            return base
        return 0.25

    def explain_impacts(self, test_cases: List[TestCase], drift_events: List[DriftEvent]) -> Dict[str, Dict[str, float]]:
        explanations: Dict[str, Dict[str, float]] = {}
        for test_case in test_cases:
            per_dependency: Dict[str, float] = {}
            for event in drift_events:
                exposure = self.exposure_for_test(test_case, event.dependency_name, event)
                per_dependency[event.dependency_name] = round(exposure * event.drift_score, 6)
            explanations[test_case.test_id] = per_dependency
        return explanations

    def select_revalidation_set(self, test_cases: List[TestCase], drift_events: List[DriftEvent]) -> List[TestCase]:
        selected: List[TestCase] = []
        for test_case in test_cases:
            if any(
                self.exposure_for_test(test_case, event.dependency_name, event) * event.drift_score >= self.config.drift_tau_exposure
                for event in drift_events
            ):
                selected.append(test_case)
        return selected

    def drift_exposure_map(self, test_cases: List[TestCase], drift_events: List[DriftEvent]) -> Dict[str, float]:
        exposures: Dict[str, float] = {}
        for test_case in test_cases:
            exposures[test_case.test_id] = max(
                [
                    self.exposure_for_test(test_case, event.dependency_name, event) * min(event.drift_score, 1.5)
                    for event in drift_events
                ]
                or [0.0]
            )
        return exposures

    def impacted_dependencies_for_tests(self, test_cases: List[TestCase], drift_events: List[DriftEvent]) -> Dict[str, List[str]]:
        output: Dict[str, List[str]] = defaultdict(list)
        for test_case in test_cases:
            for event in drift_events:
                impact = self.exposure_for_test(test_case, event.dependency_name, event) * event.drift_score
                if impact >= self.config.drift_tau_exposure:
                    output[test_case.test_id].append(event.dependency_name)
        return dict(output)

    def impacted_behavior_modes(self, test_case: TestCase, drift_events: List[DriftEvent]) -> List[str]:
        if self.scl is None:
            return []
        modes: List[str] = []
        for event in drift_events:
            if self.exposure_for_test(test_case, event.dependency_name, event) <= 0.0:
                continue
            modes.extend(
                node_id
                for node_id, node in self.scl.pbg.nodes.items()
                if node.metadata.get("intent") == test_case.intent and event.dependency_name in node.exposures
            )
        return sorted(set(modes))


