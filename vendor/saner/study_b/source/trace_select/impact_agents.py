from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

from app.config import TraceSelectConfig
from app.utils import cosine_like_overlap
from trace_select.cdm.impact_mapper import ImpactMapper
from trace_select.models import DriftEvent, TestCase


@dataclass
class AgentMessage:
    sender: str
    receiver: str
    message_type: str
    payload: Dict[str, Any]
    round_index: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sender": self.sender,
            "receiver": self.receiver,
            "message_type": self.message_type,
            "payload": self.payload,
            "round_index": self.round_index,
        }


@dataclass
class ImpactAgentContext:
    tests: Sequence[TestCase]
    drift_events: Sequence[DriftEvent]
    changed_document_ids: Set[str]
    previous_docs: Mapping[str, str]
    current_docs: Mapping[str, str]
    cycle_index: int
    budget_k: int | None = None


@dataclass
class AgentRuntimeArtifact:
    predictor_name: str
    cycle_index: int
    candidate_test_ids: List[str] = field(default_factory=list)
    ranked_test_ids: List[str] = field(default_factory=list)
    selected_test_ids_at_budget: List[str] = field(default_factory=list)
    selected_test_ids: List[str] = field(default_factory=list)
    per_test_scores: Dict[str, float] = field(default_factory=dict)
    component_scores: Dict[str, Dict[str, float]] = field(default_factory=dict)
    explanations: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    messages: List[AgentMessage] = field(default_factory=list)
    analysis: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "predictor_name": self.predictor_name,
            "cycle_index": self.cycle_index,
            "candidate_test_ids": list(self.candidate_test_ids),
            "ranked_test_ids": list(self.ranked_test_ids),
            "selected_test_ids_at_budget": list(self.selected_test_ids_at_budget),
            "selected_test_ids": list(self.selected_test_ids),
            "per_test_scores": {k: round(v, 6) for k, v in self.per_test_scores.items()},
            "component_scores": {
                key: {inner_key: round(inner_value, 6) for inner_key, inner_value in value.items()}
                for key, value in self.component_scores.items()
            },
            "explanations": self.explanations,
            "messages": [message.to_dict() for message in self.messages],
            "analysis": self.analysis,
        }


class FeatureProber:
    def __init__(self, config: TraceSelectConfig) -> None:
        self.config = config
        self.impact_mapper = ImpactMapper(config)

    @staticmethod
    def normalize_doc_id(doc_id: str) -> str:
        return doc_id.lower().replace("_", " ")

    def structural_scores(self, tests: Sequence[TestCase], drift_events: Sequence[DriftEvent]) -> Dict[str, float]:
        return self.impact_mapper.drift_exposure_map(list(tests), list(drift_events))

    def structural_explanation(self, test_case: TestCase, drift_events: Sequence[DriftEvent]) -> Dict[str, float]:
        return {
            event.dependency_name: round(self.impact_mapper.exposure_for_test(test_case, event.dependency_name, event) * event.drift_score, 6)
            for event in drift_events
        }

    def direct_document_score(self, test_case: TestCase, changed_document_ids: Set[str]) -> Tuple[float, Dict[str, Any]]:
        source_documents = set(test_case.metadata.get("source_documents", []))
        direct_hits = sorted(source_documents & changed_document_ids)
        dependency_mapping = test_case.metadata.get("dependency_mapping", {})
        mapped_docs = set(dependency_mapping.get("index_documents", [])) if isinstance(dependency_mapping, dict) else set()
        mapped_hits = sorted(mapped_docs & changed_document_ids)
        title_hits = sorted(
            doc_id
            for doc_id in changed_document_ids
            if self.normalize_doc_id(doc_id) in {str(value).lower() for value in test_case.metadata.get("document_titles", [])}
        )
        if direct_hits:
            return 1.0, {"match_type": "source_document", "matched_docs": direct_hits}
        if mapped_hits:
            return 0.9, {"match_type": "dependency_mapping", "matched_docs": mapped_hits}
        if title_hits:
            return 0.75, {"match_type": "title_overlap", "matched_docs": title_hits}
        return 0.0, {"match_type": "none", "matched_docs": []}

    def semantic_link_score(
        self,
        test_case: TestCase,
        changed_document_ids: Set[str],
        previous_docs: Mapping[str, str],
        current_docs: Mapping[str, str],
    ) -> Tuple[float, Dict[str, Any]]:
        query_text = " ".join(
            [
                test_case.query,
                str(test_case.metadata.get("topic", "")),
                " ".join(test_case.metadata.get("reference_keywords", [])[:12]),
                str(test_case.metadata.get("reference_answer", ""))[:240],
            ]
        )
        if not changed_document_ids:
            return 0.0, {"matched_doc_id": None, "similarity": 0.0}
        scored: List[Tuple[str, float]] = []
        for doc_id in changed_document_ids:
            doc_text = current_docs.get(doc_id) or previous_docs.get(doc_id) or ""
            bundle = f"{self.normalize_doc_id(doc_id)} {doc_text[:800]}"
            scored.append((doc_id, cosine_like_overlap(query_text, bundle)))
        matched_doc_id, similarity = max(scored, key=lambda item: item[1])
        return similarity, {"matched_doc_id": matched_doc_id, "similarity": round(similarity, 6)}

    def retrieval_sensitivity_score(
        self,
        test_case: TestCase,
        changed_document_ids: Set[str],
        previous_docs: Mapping[str, str],
        current_docs: Mapping[str, str],
    ) -> Tuple[float, Dict[str, Any]]:
        base = {
            "citation_required_response": 0.85,
            "multi_hop_reasoning": 0.80,
            "fact_based_qa": 0.60,
            "no_answer_fallback": 0.35,
            "ambiguous_query_handling": 0.30,
        }.get(test_case.intent, 0.45)
        title_alignment = 0.0
        aligned_docs: List[str] = []
        query = f"{test_case.query} {' '.join(test_case.metadata.get('reference_keywords', [])[:8])}"
        for doc_id in changed_document_ids:
            title = self.normalize_doc_id(doc_id)
            doc_text = current_docs.get(doc_id) or previous_docs.get(doc_id) or ""
            title_sim = cosine_like_overlap(query, title)
            text_sim = cosine_like_overlap(query, doc_text[:500])
            sim = max(title_sim, text_sim)
            if sim > title_alignment:
                title_alignment = sim
            if sim >= 0.15:
                aligned_docs.append(doc_id)
        boost = 0.25 if test_case.metadata.get("source_documents") else 0.0
        score = min(1.0, base * (0.65 + title_alignment) + boost)
        return score, {"aligned_docs": sorted(set(aligned_docs))[:5], "alignment": round(title_alignment, 6)}

    @staticmethod
    def risk_score(test_case: TestCase) -> Tuple[float, Dict[str, Any]]:
        risk = max(float(test_case.risk), 1.0) / 5.0
        oracle_factor = 0.15 if test_case.intent == "citation_required_response" else 0.0
        return min(1.0, risk + oracle_factor), {"risk": test_case.risk, "oracle_factor": oracle_factor}


class BaseImpactAgent:
    name = "base_agent"

    def score(self, context: ImpactAgentContext, feature_prober: FeatureProber) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]], List[AgentMessage]]:
        raise NotImplementedError


class DriftEvidenceAgent(BaseImpactAgent):
    name = "drift_evidence_agent"

    def score(self, context: ImpactAgentContext, feature_prober: FeatureProber) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]], List[AgentMessage]]:
        changed_docs = sorted(context.changed_document_ids)
        payload = {
            "changed_document_ids": changed_docs[:20],
            "changed_document_count": len(changed_docs),
            "drift_events": [
                {
                    "dependency_name": event.dependency_name,
                    "drift_score": round(event.drift_score, 6),
                    "changed_document_count": event.details.get("changed_document_count", 0),
                }
                for event in context.drift_events
            ],
        }
        message = AgentMessage(
            sender=self.name,
            receiver="*",
            message_type="drift_evidence",
            payload=payload,
            round_index=0,
        )
        return {}, {}, [message]


class StructuralImpactAgent(BaseImpactAgent):
    name = "structural_impact_agent"

    def score(self, context: ImpactAgentContext, feature_prober: FeatureProber) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]], List[AgentMessage]]:
        scores = feature_prober.structural_scores(context.tests, context.drift_events)
        explanations = {
            test.test_id: {
                "reason": "dependency_drift_exposure",
                "per_dependency": feature_prober.structural_explanation(test, context.drift_events),
            }
            for test in context.tests
        }
        top = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:10]
        return scores, explanations, [
            AgentMessage(
                sender=self.name,
                receiver="coordinator",
                message_type="component_scores",
                payload={"top_tests": [{"test_id": test_id, "score": round(score, 6)} for test_id, score in top]},
                round_index=1,
            )
        ]


class DirectDocumentAgent(BaseImpactAgent):
    name = "direct_document_agent"

    def score(self, context: ImpactAgentContext, feature_prober: FeatureProber) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]], List[AgentMessage]]:
        scores: Dict[str, float] = {}
        explanations: Dict[str, Dict[str, Any]] = {}
        for test in context.tests:
            score, explanation = feature_prober.direct_document_score(test, context.changed_document_ids)
            scores[test.test_id] = score
            explanations[test.test_id] = explanation
        top = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:10]
        return scores, explanations, [
            AgentMessage(
                sender=self.name,
                receiver="coordinator",
                message_type="component_scores",
                payload={"top_tests": [{"test_id": test_id, "score": round(score, 6)} for test_id, score in top]},
                round_index=1,
            )
        ]


class SemanticLinkAgent(BaseImpactAgent):
    name = "semantic_link_agent"

    def score(self, context: ImpactAgentContext, feature_prober: FeatureProber) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]], List[AgentMessage]]:
        scores: Dict[str, float] = {}
        explanations: Dict[str, Dict[str, Any]] = {}
        for test in context.tests:
            score, explanation = feature_prober.semantic_link_score(test, context.changed_document_ids, context.previous_docs, context.current_docs)
            scores[test.test_id] = score
            explanations[test.test_id] = explanation
        top = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:10]
        return scores, explanations, [
            AgentMessage(
                sender=self.name,
                receiver="coordinator",
                message_type="component_scores",
                payload={"top_tests": [{"test_id": test_id, "score": round(score, 6)} for test_id, score in top]},
                round_index=1,
            )
        ]


class RetrievalSensitivityAgent(BaseImpactAgent):
    name = "retrieval_sensitivity_agent"

    def score(self, context: ImpactAgentContext, feature_prober: FeatureProber) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]], List[AgentMessage]]:
        scores: Dict[str, float] = {}
        explanations: Dict[str, Dict[str, Any]] = {}
        for test in context.tests:
            score, explanation = feature_prober.retrieval_sensitivity_score(test, context.changed_document_ids, context.previous_docs, context.current_docs)
            scores[test.test_id] = score
            explanations[test.test_id] = explanation
        top = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:10]
        return scores, explanations, [
            AgentMessage(
                sender=self.name,
                receiver="coordinator",
                message_type="component_scores",
                payload={"top_tests": [{"test_id": test_id, "score": round(score, 6)} for test_id, score in top]},
                round_index=1,
            )
        ]


class RiskContextAgent(BaseImpactAgent):
    name = "risk_context_agent"

    def score(self, context: ImpactAgentContext, feature_prober: FeatureProber) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]], List[AgentMessage]]:
        scores: Dict[str, float] = {}
        explanations: Dict[str, Dict[str, Any]] = {}
        for test in context.tests:
            score, explanation = feature_prober.risk_score(test)
            scores[test.test_id] = score
            explanations[test.test_id] = explanation
        top = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:10]
        return scores, explanations, [
            AgentMessage(
                sender=self.name,
                receiver="coordinator",
                message_type="component_scores",
                payload={"top_tests": [{"test_id": test_id, "score": round(score, 6)} for test_id, score in top]},
                round_index=1,
            )
        ]


class CriticAgent(BaseImpactAgent):
    name = "critic_agent"

    def review(
        self,
        provisional_scores: Mapping[str, float],
        component_scores: Mapping[str, Mapping[str, float]],
        context: ImpactAgentContext,
    ) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]], List[AgentMessage]]:
        adjustments: Dict[str, float] = {}
        explanations: Dict[str, Dict[str, Any]] = {}
        for test in context.tests:
            test_id = test.test_id
            structural = component_scores.get("structural_impact_agent", {}).get(test_id, 0.0)
            direct_doc = component_scores.get("direct_document_agent", {}).get(test_id, 0.0)
            semantic = component_scores.get("semantic_link_agent", {}).get(test_id, 0.0)
            retrieval = component_scores.get("retrieval_sensitivity_agent", {}).get(test_id, 0.0)
            risk = component_scores.get("risk_context_agent", {}).get(test_id, 0.0)
            provisional = provisional_scores.get(test_id, 0.0)
            evidence_count = sum(1 for value in [structural, direct_doc, semantic, retrieval] if value >= 0.25)
            adjustment = 0.0
            reasons: List[str] = []
            if semantic >= 0.30 and retrieval >= 0.55 and structural < 0.20 and direct_doc < 0.20:
                adjustment += 0.10
                reasons.append("recover_semantic_retrieval_alignment")
            if direct_doc >= 0.90 and structural >= 0.40:
                adjustment += 0.06
                reasons.append("reinforce_direct_changed_document")
            if provisional >= 0.35 and evidence_count <= 1 and risk < 0.80:
                adjustment -= 0.03
                reasons.append("penalize_single_weak_signal")
            if provisional >= 0.40 and semantic < 0.10 and direct_doc < 0.10 and structural < 0.10:
                adjustment -= 0.05
                reasons.append("penalize_unexplained_selection")
            adjustments[test_id] = adjustment
            explanations[test_id] = {
                "provisional": round(provisional, 6),
                "adjustment": round(adjustment, 6),
                "reasons": reasons,
                "evidence_count": evidence_count,
            }
        challenged = sorted(
            [(test_id, score) for test_id, score in adjustments.items() if abs(score) > 0.0],
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:12]
        message = AgentMessage(
            sender=self.name,
            receiver="coordinator",
            message_type="critic_adjustments",
            payload={"challenged_tests": [{"test_id": test_id, "adjustment": round(score, 6)} for test_id, score in challenged]},
            round_index=2,
        )
        return adjustments, explanations, [message]


class MonolithicFusionPredictor:
    def __init__(self, name: str, config: TraceSelectConfig, weights: Mapping[str, float], threshold: float, budget_k: int = 22) -> None:
        self.name = name
        self.config = config
        self.weights = dict(weights)
        self.threshold = threshold
        self.budget_k = budget_k
        self.feature_prober = FeatureProber(config)

    @staticmethod
    def _top_component_ids(
        component_scores: Mapping[str, Mapping[str, float]],
        *,
        top_n_by_component: Mapping[str, int],
        enabled_components: Set[str],
    ) -> Set[str]:
        top_ids: Set[str] = set()
        for component_name, top_n in top_n_by_component.items():
            if component_name not in enabled_components or top_n <= 0:
                continue
            ranked = sorted(component_scores.get(component_name, {}).items(), key=lambda item: item[1], reverse=True)[:top_n]
            top_ids.update(test_id for test_id, _ in ranked)
        return top_ids

    def _candidate_policy(self, enabled_components: Set[str]) -> Dict[str, Any]:
        single_component_name = next(iter(enabled_components)) if len(enabled_components) == 1 else ""
        if single_component_name == "semantic_link_agent":
            return {
                "family": "semantic_only",
                "thresholds": {"semantic_link_agent": 0.42},
                "top_n": {"semantic_link_agent": 8},
                "min_signals": 1,
                "rescue_factor": 0.92,
            }
        if single_component_name == "retrieval_sensitivity_agent":
            return {
                "family": "retrieval_only",
                "thresholds": {"retrieval_sensitivity_agent": 0.66},
                "top_n": {"retrieval_sensitivity_agent": 8},
                "min_signals": 1,
                "rescue_factor": 0.92,
            }
        if single_component_name == "direct_document_agent":
            return {
                "family": "direct_document_only",
                "thresholds": {"direct_document_agent": 0.82},
                "top_n": {"direct_document_agent": 6},
                "min_signals": 1,
                "rescue_factor": 0.90,
            }
        if single_component_name == "structural_impact_agent":
            return {
                "family": "structural_only",
                "thresholds": {"structural_impact_agent": 0.24},
                "top_n": {"structural_impact_agent": 8},
                "min_signals": 1,
                "rescue_factor": 0.92,
            }
        if single_component_name == "risk_context_agent":
            return {
                "family": "risk_only",
                "thresholds": {"risk_context_agent": 0.90},
                "top_n": {"risk_context_agent": 5},
                "min_signals": 1,
                "rescue_factor": 0.90,
            }
        return {
            "family": "fusion",
            "thresholds": {
                "structural_impact_agent": 0.26,
                "direct_document_agent": 0.84,
                "semantic_link_agent": 0.40,
                "retrieval_sensitivity_agent": 0.64,
                "risk_context_agent": 0.90,
            },
            "top_n": {
                "structural_impact_agent": 5,
                "direct_document_agent": 4,
                "semantic_link_agent": 6,
                "retrieval_sensitivity_agent": 6,
                "risk_context_agent": 3,
            },
            "min_signals": 2,
            "rescue_factor": 0.95,
        }

    def _candidate_ids(
        self,
        context: ImpactAgentContext,
        component_scores: Mapping[str, Mapping[str, float]],
        *,
        enabled_components: Set[str] | None = None,
    ) -> Set[str]:
        return set(self._candidate_decisions(context, component_scores, enabled_components=enabled_components).keys())

    def _candidate_decisions(
        self,
        context: ImpactAgentContext,
        component_scores: Mapping[str, Mapping[str, float]],
        *,
        enabled_components: Set[str] | None = None,
    ) -> Dict[str, str]:
        enabled = enabled_components or self._enabled_components()
        if not enabled:
            return {}
        policy = self._candidate_policy(enabled)
        threshold_by_component: Dict[str, float] = policy["thresholds"]
        top_n_by_component: Dict[str, int] = policy["top_n"]
        min_signals = int(policy["min_signals"])
        rescue_factor = float(policy["rescue_factor"])
        top_ids = MonolithicFusionPredictor._top_component_ids(
            component_scores,
            top_n_by_component=top_n_by_component,
            enabled_components=enabled,
        )
        decisions: Dict[str, str] = {}
        for test in context.tests:
            test_id = test.test_id
            enabled_scores = {
                name: component_scores.get(name, {}).get(test_id, 0.0)
                for name in enabled
            }
            strong_signal = any(
                score >= threshold_by_component.get(name, 1.0)
                for name, score in enabled_scores.items()
            )
            supporting_signal_count = sum(
                1
                for name, score in enabled_scores.items()
                if score >= (threshold_by_component.get(name, 1.0) * 0.78)
            )
            rescue_eligible = (
                test_id in top_ids
                and any(
                    enabled_scores.get(name, 0.0) >= (threshold_by_component.get(name, 1.0) * rescue_factor)
                    for name in enabled
                )
            )
            risk_fallback = (
                "risk_context_agent" in enabled_scores
                and enabled_scores.get("risk_context_agent", 0.0) >= 0.92
                and any(
                    enabled_scores.get(name, 0.0) >= 0.22
                    for name in {"semantic_link_agent", "retrieval_sensitivity_agent", "direct_document_agent", "structural_impact_agent"}
                    if name in enabled_scores
                )
            )
            if strong_signal and supporting_signal_count >= min_signals:
                decisions[test_id] = "threshold_admission"
            elif rescue_eligible:
                decisions[test_id] = "top_n_rescue"
            elif risk_fallback:
                decisions[test_id] = "risk_fallback"
        return decisions

    def _fused_score(
        self,
        test_id: str,
        component_scores: Mapping[str, Mapping[str, float]],
        *,
        enabled_components: Set[str],
    ) -> Dict[str, float]:
        structural = component_scores.get("structural_impact_agent", {}).get(test_id, 0.0)
        direct = component_scores.get("direct_document_agent", {}).get(test_id, 0.0)
        semantic = component_scores.get("semantic_link_agent", {}).get(test_id, 0.0)
        retrieval = component_scores.get("retrieval_sensitivity_agent", {}).get(test_id, 0.0)
        risk = component_scores.get("risk_context_agent", {}).get(test_id, 0.0)
        structural_weight = self.weights.get("structural", 0.0) * (0.75 if len(enabled_components) > 1 else 1.0)
        risk_weight = self.weights.get("risk", 0.0) * (0.70 if len(enabled_components) > 1 else 1.0)
        weighted_sum = (
            structural_weight * structural
            + self.weights.get("direct_document", 0.0) * direct
            + self.weights.get("semantic", 0.0) * semantic
            + self.weights.get("retrieval", 0.0) * retrieval
            + risk_weight * risk
        )
        dominance_base = max(
            semantic if "semantic_link_agent" in enabled_components else 0.0,
            retrieval if "retrieval_sensitivity_agent" in enabled_components else 0.0,
        )
        dominance_boost = 0.12 * dominance_base if len(enabled_components) > 1 else 0.0
        final = min(1.5, max(0.0, weighted_sum + dominance_boost))
        return {
            "final": final,
            "weighted_sum": weighted_sum,
            "dominance_boost": dominance_boost,
            "structural": structural,
            "direct_document": direct,
            "semantic": semantic,
            "retrieval": retrieval,
            "risk": risk,
        }

    def _enabled_components(self) -> Set[str]:
        enabled: Set[str] = set()
        if self.weights.get("structural", 0.0) > 0.0:
            enabled.add("structural_impact_agent")
        if self.weights.get("direct_document", 0.0) > 0.0:
            enabled.add("direct_document_agent")
        if self.weights.get("semantic", 0.0) > 0.0:
            enabled.add("semantic_link_agent")
        if self.weights.get("retrieval", 0.0) > 0.0:
            enabled.add("retrieval_sensitivity_agent")
        if self.weights.get("risk", 0.0) > 0.0:
            enabled.add("risk_context_agent")
        return enabled

    def _selection_limit(self, context: ImpactAgentContext, ranked_count: int) -> int:
        if ranked_count <= 0:
            return 0
        if context.budget_k is not None:
            return max(1, min(context.budget_k, ranked_count))
        return max(1, min(self.budget_k, ranked_count))

    def predict(self, context: ImpactAgentContext) -> AgentRuntimeArtifact:
        enabled_components = self._enabled_components()
        component_agents = [
            agent
            for agent in [
                StructuralImpactAgent(),
                DirectDocumentAgent(),
                SemanticLinkAgent(),
                RetrievalSensitivityAgent(),
                RiskContextAgent(),
            ]
            if agent.name in enabled_components
        ]
        component_scores: Dict[str, Dict[str, float]] = {}
        explanations: Dict[str, Dict[str, Any]] = {test.test_id: {} for test in context.tests}
        messages: List[AgentMessage] = []
        for agent in component_agents:
            scores, component_explanations, agent_messages = agent.score(context, self.feature_prober)
            component_scores[agent.name] = scores
            messages.extend(agent_messages)
            for test_id, explanation in component_explanations.items():
                explanations[test_id][agent.name] = explanation
        final_scores: Dict[str, float] = {}
        score_breakdowns: Dict[str, Dict[str, float]] = {}
        for test in context.tests:
            test_id = test.test_id
            breakdown = self._fused_score(test_id, component_scores, enabled_components=enabled_components)
            final_scores[test_id] = breakdown["final"]
            score_breakdowns[test_id] = breakdown
        candidate_decisions = self._candidate_decisions(context, component_scores, enabled_components=enabled_components)
        candidates = set(candidate_decisions)
        ranked_candidates = [
            test_id
            for test_id, _ in sorted(
                [(test_id, score) for test_id, score in final_scores.items() if test_id in candidates],
                key=lambda item: (item[1], item[0]),
                reverse=True,
            )
        ]
        ranked_candidates = [test_id for test_id in ranked_candidates if final_scores[test_id] >= 0.15]
        threshold_filtered = [test_id for test_id in ranked_candidates if final_scores[test_id] >= self.threshold]
        selection_limit = self._selection_limit(context, len(threshold_filtered))
        selected = threshold_filtered[:selection_limit]
        for test_id, reason in candidate_decisions.items():
            explanations.setdefault(test_id, {})["candidate_admission"] = reason
        selected_sources = {test_id: candidate_decisions.get(test_id, "ranking_only") for test_id in selected}
        top_breakdown = [
            {
                "test_id": test_id,
                "final_score": round(final_scores[test_id], 6),
                "breakdown": {k: round(v, 6) for k, v in score_breakdowns[test_id].items()},
            }
            for test_id in ranked_candidates[:20]
        ]
        return AgentRuntimeArtifact(
            predictor_name=self.name,
            cycle_index=context.cycle_index,
            candidate_test_ids=sorted(candidates),
            ranked_test_ids=ranked_candidates,
            selected_test_ids_at_budget=list(selected),
            selected_test_ids=list(selected),
            per_test_scores=final_scores,
            component_scores=component_scores,
            explanations=explanations,
            messages=messages,
            analysis={
                "predictor_family": self.name,
                "candidate_admission_reasons": candidate_decisions,
                "selected_sources": selected_sources,
                "ranking_positions": {test_id: index + 1 for index, test_id in enumerate(ranked_candidates)},
                "top_20_score_breakdown": top_breakdown,
                "enabled_components": sorted(enabled_components),
            },
        )


class AgentConsensusPredictor:
    def __init__(
        self,
        name: str,
        config: TraceSelectConfig,
        weights: Mapping[str, float],
        threshold: float,
        budget_k: int = 22,
        critic_enabled: bool = True,
        disabled_components: Iterable[str] | None = None,
    ) -> None:
        self.name = name
        self.config = config
        self.weights = dict(weights)
        self.threshold = threshold
        self.budget_k = budget_k
        self.critic_enabled = critic_enabled
        self.disabled_components = set(disabled_components or [])
        self.feature_prober = FeatureProber(config)
        self.scoring_agents: List[BaseImpactAgent] = [
            StructuralImpactAgent(),
            DirectDocumentAgent(),
            SemanticLinkAgent(),
            RetrievalSensitivityAgent(),
            RiskContextAgent(),
        ]
        self.critic = CriticAgent()
        self.evidence_agent = DriftEvidenceAgent()

    def _enabled_components(self) -> Set[str]:
        enabled: Set[str] = set()
        if self.weights.get("structural", 0.0) > 0.0:
            enabled.add("structural_impact_agent")
        if self.weights.get("direct_document", 0.0) > 0.0:
            enabled.add("direct_document_agent")
        if self.weights.get("semantic", 0.0) > 0.0:
            enabled.add("semantic_link_agent")
        if self.weights.get("retrieval", 0.0) > 0.0:
            enabled.add("retrieval_sensitivity_agent")
        if self.weights.get("risk", 0.0) > 0.0:
            enabled.add("risk_context_agent")
        enabled.difference_update(self.disabled_components)
        return enabled

    def _candidate_policy(self, enabled_components: Set[str]) -> Dict[str, Any]:
        if len(enabled_components) == 1:
            return MonolithicFusionPredictor._candidate_policy(self, enabled_components)  # type: ignore[arg-type]
        return {
            "family": "agent_consensus",
            "thresholds": {
                "structural_impact_agent": 0.24,
                "direct_document_agent": 0.82,
                "semantic_link_agent": 0.39,
                "retrieval_sensitivity_agent": 0.62,
                "risk_context_agent": 0.88,
            },
            "top_n": {
                "structural_impact_agent": 6,
                "direct_document_agent": 5,
                "semantic_link_agent": 7,
                "retrieval_sensitivity_agent": 7,
                "risk_context_agent": 4,
            },
            "min_signals": 2,
            "rescue_factor": 0.94,
        }

    def _candidate_ids(self, context: ImpactAgentContext, component_scores: Mapping[str, Mapping[str, float]]) -> Set[str]:
        return MonolithicFusionPredictor._candidate_ids(  # type: ignore[arg-type]
            self,
            context,
            component_scores,
            enabled_components=self._enabled_components(),
        )

    def _candidate_decisions(self, context: ImpactAgentContext, component_scores: Mapping[str, Mapping[str, float]], *, enabled_components: Set[str] | None = None) -> Dict[str, str]:
        return MonolithicFusionPredictor._candidate_decisions(  # type: ignore[arg-type]
            self,
            context,
            component_scores,
            enabled_components=enabled_components or self._enabled_components(),
        )

    def _selection_limit(self, context: ImpactAgentContext, ranked_count: int) -> int:
        return MonolithicFusionPredictor._selection_limit(self, context, ranked_count)  # type: ignore[arg-type]

    def _enabled_score(self, component_name: str, test_id: str, component_scores: Mapping[str, Mapping[str, float]]) -> float:
        if component_name in self.disabled_components:
            return 0.0
        return component_scores.get(component_name, {}).get(test_id, 0.0)

    def _consensus_score(
        self,
        test_id: str,
        component_scores: Mapping[str, Mapping[str, float]],
        *,
        enabled_components: Set[str],
    ) -> Dict[str, float]:
        structural = self._enabled_score("structural_impact_agent", test_id, component_scores)
        direct = self._enabled_score("direct_document_agent", test_id, component_scores)
        semantic = self._enabled_score("semantic_link_agent", test_id, component_scores)
        retrieval = self._enabled_score("retrieval_sensitivity_agent", test_id, component_scores)
        risk = self._enabled_score("risk_context_agent", test_id, component_scores)
        structural_weight = min(self.weights.get("structural", 0.0), 0.05)
        risk_weight = min(self.weights.get("risk", 0.0), 0.05)
        weighted_sum = (
            structural_weight * structural
            + self.weights.get("direct_document", 0.0) * direct
            + self.weights.get("semantic", 0.0) * semantic
            + self.weights.get("retrieval", 0.0) * retrieval
            + risk_weight * risk
        )
        provisional = min(1.5, max(0.0, weighted_sum))
        return {
            "provisional": provisional,
            "weighted_sum": weighted_sum,
            "dominance_boost": 0.0,
            "structural": structural,
            "direct_document": direct,
            "semantic": semantic,
            "retrieval": retrieval,
            "risk": risk,
        }

    def predict(self, context: ImpactAgentContext) -> AgentRuntimeArtifact:
        messages: List[AgentMessage] = []
        component_scores: Dict[str, Dict[str, float]] = {}
        explanations: Dict[str, Dict[str, Any]] = {test.test_id: {} for test in context.tests}
        enabled_components = self._enabled_components()
        _, _, evidence_messages = self.evidence_agent.score(context, self.feature_prober)
        messages.extend(evidence_messages)
        for agent in self.scoring_agents:
            if agent.name in self.disabled_components:
                continue
            scores, component_explanations, agent_messages = agent.score(context, self.feature_prober)
            component_scores[agent.name] = scores
            messages.extend(agent_messages)
            for test_id, explanation in component_explanations.items():
                explanations[test_id][agent.name] = explanation

        provisional_scores: Dict[str, float] = {}
        score_breakdowns: Dict[str, Dict[str, float]] = {}
        semantic_disabled = "semantic_link_agent" in self.disabled_components or self.weights.get("semantic", 0.0) <= 0.0
        retrieval_disabled = "retrieval_sensitivity_agent" in self.disabled_components or self.weights.get("retrieval", 0.0) <= 0.0
        for test in context.tests:
            test_id = test.test_id
            breakdown = self._consensus_score(test_id, component_scores, enabled_components=enabled_components)
            semantic_score = component_scores.get("semantic_link_agent", {}).get(test_id, 0.0)
            retrieval_score = component_scores.get("retrieval_sensitivity_agent", {}).get(test_id, 0.0)
            if not semantic_disabled and not retrieval_disabled:
                dominance_signal = max(semantic_score, retrieval_score)
            elif not semantic_disabled:
                dominance_signal = semantic_score
            elif not retrieval_disabled:
                dominance_signal = retrieval_score
            else:
                dominance_signal = 0.0
            fused_score = 0.6 * breakdown["weighted_sum"] + 0.4 * dominance_signal
            sharpened_score = fused_score ** 1.3
            breakdown["dominance_boost"] = dominance_signal
            breakdown["provisional"] = min(1.5, max(0.0, sharpened_score))
            breakdown["fused_score"] = fused_score
            breakdown["sharpened_score"] = sharpened_score
            provisional_scores[test_id] = breakdown["provisional"]
            score_breakdowns[test_id] = breakdown
        messages.append(
            AgentMessage(
                sender="coordinator",
                receiver="critic_agent" if self.critic_enabled else "*",
                message_type="provisional_consensus",
                payload={
                    "threshold": self.threshold,
                    "top_tests": [
                        {"test_id": test_id, "score": round(score, 6)}
                        for test_id, score in sorted(provisional_scores.items(), key=lambda item: item[1], reverse=True)[:12]
                    ],
                },
                round_index=1,
            )
        )

        final_scores = dict(provisional_scores)
        if self.critic_enabled and "critic_agent" not in self.disabled_components:
            adjustments, critic_explanations, critic_messages = self.critic.review(provisional_scores, component_scores, context)
            messages.extend(critic_messages)
            for test_id, explanation in critic_explanations.items():
                explanations[test_id][self.critic.name] = explanation
                final_scores[test_id] = min(1.5, max(0.0, final_scores[test_id] + adjustments[test_id]))
        candidate_decisions = self._candidate_decisions(context, component_scores, enabled_components=enabled_components)
        candidates = set(candidate_decisions)
        ranked_candidates = [
            test_id
            for test_id, _ in sorted(
                [(test_id, score) for test_id, score in final_scores.items() if test_id in candidates],
                key=lambda item: (
                    item[1],
                    max(
                        (
                            component_scores.get(component_name, {}).get(item[0], 0.0)
                            for component_name in enabled_components
                        ),
                        default=0.0,
                    ),
                    item[0],
                ),
                reverse=True,
            )
        ]
        ranked_candidates = [test_id for test_id in ranked_candidates if final_scores[test_id] >= 0.15]
        threshold_filtered = [test_id for test_id in ranked_candidates if final_scores[test_id] >= self.threshold]
        if len(threshold_filtered) <= 0:
            selection_limit = 0
        else:
            candidate_pool_budget = int(0.4 * len(candidates))
            selection_limit = max(1, min(candidate_pool_budget, len(threshold_filtered)))
        selected = threshold_filtered[:selection_limit]
        selected_set = set(selected)
        for test_id, reason in candidate_decisions.items():
            explanations.setdefault(test_id, {})["candidate_admission"] = reason
        messages.append(
            AgentMessage(
                sender="coordinator",
                receiver="*",
                message_type="final_selection",
                payload={
                    "candidate_count": len(candidates),
                    "selection_limit": selection_limit,
                    "selected_count": len(selected),
                    "selected_examples": [
                        {"test_id": test_id, "score": round(final_scores[test_id], 6)}
                        for test_id in [candidate for candidate in ranked_candidates if candidate in selected_set][:12]
                    ],
                },
                round_index=3,
            )
        )
        top_breakdown = [
            {
                "test_id": test_id,
                "final_score": round(final_scores[test_id], 6),
                "breakdown": {k: round(v, 6) for k, v in score_breakdowns.get(test_id, {}).items()},
            }
            for test_id in ranked_candidates[:20]
        ]
        return AgentRuntimeArtifact(
            predictor_name=self.name,
            cycle_index=context.cycle_index,
            candidate_test_ids=sorted(candidates),
            ranked_test_ids=ranked_candidates,
            selected_test_ids_at_budget=list(selected),
            selected_test_ids=list(selected),
            per_test_scores=final_scores,
            component_scores=component_scores,
            explanations=explanations,
            messages=messages,
            analysis={
                "predictor_family": self.name,
                "disabled_components": sorted(self.disabled_components),
                "candidate_admission_reasons": candidate_decisions,
                "selected_sources": {test_id: candidate_decisions.get(test_id, "ranking_only") for test_id in selected},
                "ranking_positions": {test_id: index + 1 for index, test_id in enumerate(ranked_candidates)},
                "top_20_score_breakdown": top_breakdown,
                "enabled_components": sorted(enabled_components),
            },
        )


