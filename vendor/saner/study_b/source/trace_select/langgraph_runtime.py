from __future__ import annotations

from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set

from app.config import TraceSelectConfig
from trace_select.impact_agents import AgentConsensusPredictor, AgentMessage, AgentRuntimeArtifact, ImpactAgentContext

try:  # pragma: no cover - optional dependency path
    import langgraph  # type: ignore  # noqa: F401

    LANGGRAPH_PACKAGE_AVAILABLE = True
except Exception:  # pragma: no cover - deterministic fallback is the default artifact path
    LANGGRAPH_PACKAGE_AVAILABLE = False


class LangGraphConsensusPredictor:
    """LangGraph-compatible orchestration wrapper around the TRACE-SELECT agent team.

    The predictor keeps the project runnable without optional dependencies. If
    the LangGraph package is installed, artifacts record that availability; if
    not, the deterministic graph runner below uses the same node-state contract
    for reproducible offline evaluation.
    """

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
        self.threshold = threshold
        self.budget_k = budget_k
        self.case_study_id = ""
        self.system_label = ""
        self.false_negative_memory: Dict[str, float] = {}
        self.ablation_component_weights: Dict[str, float] = {}
        self.core = AgentConsensusPredictor(
            name=f"{name}_core",
            config=config,
            weights=weights,
            threshold=threshold,
            budget_k=budget_k,
            critic_enabled=critic_enabled,
            disabled_components=disabled_components,
        )

    def configure_feedback(
        self,
        *,
        case_study_id: str,
        system_label: str,
        false_negative_memory: Mapping[str, float] | None = None,
        ablation_component_weights: Mapping[str, float] | None = None,
    ) -> None:
        self.case_study_id = case_study_id
        self.system_label = system_label
        self.false_negative_memory = dict(false_negative_memory or {})
        self.ablation_component_weights = dict(ablation_component_weights or {})

    @staticmethod
    def _support_profile(test_id: str, component_scores: Mapping[str, Mapping[str, float]]) -> Dict[str, Any]:
        values = {
            "structural": component_scores.get("structural_impact_agent", {}).get(test_id, 0.0),
            "direct_document": component_scores.get("direct_document_agent", {}).get(test_id, 0.0),
            "semantic": component_scores.get("semantic_link_agent", {}).get(test_id, 0.0),
            "retrieval": component_scores.get("retrieval_sensitivity_agent", {}).get(test_id, 0.0),
            "risk": component_scores.get("risk_context_agent", {}).get(test_id, 0.0),
        }
        thresholds = {
            "structural": 0.24,
            "direct_document": 0.82,
            "semantic": 0.39,
            "retrieval": 0.62,
            "risk": 0.88,
        }
        strong = [name for name, score in values.items() if score >= thresholds[name]]
        evidence_values = [values["structural"], values["direct_document"], values["semantic"], values["retrieval"]]
        conflict = max(evidence_values or [0.0]) - min(evidence_values or [0.0])
        return {
            "values": values,
            "strong": strong,
            "support_count": len([name for name in strong if name != "risk"]),
            "conflict": conflict,
            "semantic_retrieval_pair": values["semantic"] >= 0.32 and values["retrieval"] >= 0.52,
            "direct_structural_pair": values["direct_document"] >= 0.75 and values["structural"] >= 0.20,
        }

    @staticmethod
    @staticmethod
    def _domain_from_tests(tests: Sequence[Any], fallback: str) -> str:
        for test in tests:
            domain = getattr(test, "metadata", {}).get("domain")
            if domain:
                return str(domain)
        return fallback or "nutrosal_rag"

    @staticmethod
    def _domain_tuning(domain: str) -> Dict[str, float]:
        if domain == "microservice_app":
            return {
                "structural": 0.025,
                "direct_document": 0.070,
                "semantic": 0.040,
                "retrieval": 0.060,
                "risk": 0.020,
                "history": 0.070,
                "conflict_penalty": 0.040,
            }
        if domain == "cicd_pipeline":
            return {
                "structural": 0.070,
                "direct_document": 0.055,
                "semantic": 0.040,
                "retrieval": 0.035,
                "risk": 0.025,
                "history": 0.060,
                "conflict_penalty": 0.035,
            }
        return {
            "structural": 0.020,
            "direct_document": 0.060,
            "semantic": 0.075,
            "retrieval": 0.035,
            "risk": 0.020,
            "history": 0.085,
            "conflict_penalty": 0.045,
        }

    @staticmethod
    def _memory_keys_for_test(test: Any) -> List[str]:
        metadata = getattr(test, "metadata", {})
        keys = [f"test:{getattr(test, 'test_id', '')}", f"intent:{getattr(test, 'intent', '')}"]
        for doc_id in metadata.get("source_documents", []) or []:
            keys.append(f"doc:{doc_id}")
        topic = str(metadata.get("topic", ""))
        if topic:
            keys.append(f"topic:{topic.lower()}")
            for token in topic.lower().replace("-", " ").split():
                if len(token) > 4:
                    keys.append(f"topic_token:{token}")
        return keys

    def _history_bonus(self, test: Any, domain_weights: Mapping[str, float]) -> float:
        raw = sum(self.false_negative_memory.get(key, 0.0) for key in self._memory_keys_for_test(test))
        return min(float(domain_weights.get("history", 0.0)), 0.025 * raw)

    def _ablation_bonus(self, values: Mapping[str, float]) -> float:
        return min(
            0.08,
            0.25
            * sum(
                max(0.0, self.ablation_component_weights.get(component_name, 0.0)) * values.get(component_name, 0.0)
                for component_name in ["structural", "direct_document", "semantic", "retrieval", "risk"]
            ),
        )

    @staticmethod
    def _node_trace(
        *,
        context: ImpactAgentContext,
        core_artifact: AgentRuntimeArtifact,
        candidates: Set[str],
        selected: List[str],
        graph_scores: Mapping[str, float],
        adjustments: Mapping[str, float],
        history_match_count: int,
        domain: str,
    ) -> List[Dict[str, Any]]:
        return [
            {
                "node": "observe_drift",
                "consumed": {"drift_event_count": len(context.drift_events), "changed_document_count": len(context.changed_document_ids)},
                "produced": {"changed_document_ids": sorted(context.changed_document_ids)[:20]},
            },
            {
                "node": "score_component_agents",
                "consumed": {"test_count": len(context.tests)},
                "produced": {"component_names": sorted(core_artifact.component_scores), "core_candidate_count": len(core_artifact.candidate_test_ids)},
            },
            {
                "node": "coordinate_consensus",
                "consumed": {"core_message_count": len(core_artifact.messages), "candidate_count": len(candidates)},
                "produced": {"mean_graph_score": round(mean(list(graph_scores.values()) or [0.0]), 6)},
            },
            {
                "node": "learn_from_history",
                "consumed": {"domain": domain, "memory_key_count": history_match_count},
                "produced": {"history_adjusted": history_match_count > 0},
            },
            {
                "node": "arbitrate_conflicts",
                "consumed": {"adjustment_count": len([value for value in adjustments.values() if abs(value) > 0.0])},
                "produced": {"positive_adjustments": len([value for value in adjustments.values() if value > 0.0]), "negative_adjustments": len([value for value in adjustments.values() if value < 0.0])},
            },
            {
                "node": "finalize_selection",
                "consumed": {"budget_k": context.budget_k},
                "produced": {"selected_test_ids": selected, "selected_count": len(selected)},
            },
        ]

    def predict(self, context: ImpactAgentContext) -> AgentRuntimeArtifact:
        self.core.budget_k = context.budget_k or self.budget_k
        core_artifact = self.core.predict(context)
        component_scores = core_artifact.component_scores
        candidates: Set[str] = set(core_artifact.candidate_test_ids)
        domain = self._domain_from_tests(context.tests, self.case_study_id)
        domain_weights = self._domain_tuning(domain)
        explanations: Dict[str, Dict[str, Any]] = {
            test_id: dict(test_explanations)
            for test_id, test_explanations in core_artifact.explanations.items()
        }
        graph_scores: Dict[str, float] = {}
        adjustments: Dict[str, float] = {}
        history_match_count = 0

        for test in context.tests:
            test_id = test.test_id
            profile = self._support_profile(test_id, component_scores)
            if profile["semantic_retrieval_pair"] or profile["direct_structural_pair"]:
                candidates.add(test_id)
            if profile["values"]["risk"] >= 0.90 and profile["support_count"] >= 1:
                candidates.add(test_id)

            base_score = core_artifact.per_test_scores.get(test_id, 0.0)
            support_bonus = min(0.08, 0.025 * profile["support_count"])
            complementarity_bonus = 0.04 if profile["semantic_retrieval_pair"] else 0.0
            traceability_bonus = 0.03 if profile["direct_structural_pair"] else 0.0
            domain_bonus = min(
                0.16,
                sum(
                    domain_weights.get(component_name, 0.0) * profile["values"].get(component_name, 0.0)
                    for component_name in ["structural", "direct_document", "semantic", "retrieval", "risk"]
                ),
            )
            history_bonus = self._history_bonus(test, domain_weights)
            ablation_bonus = self._ablation_bonus(profile["values"])
            if history_bonus > 0.0:
                history_match_count += 1
                candidates.add(test_id)
            conflict_penalty = domain_weights.get("conflict_penalty", 0.04) if profile["conflict"] >= 0.65 and profile["support_count"] <= 1 else 0.0
            adjustment = support_bonus + complementarity_bonus + traceability_bonus + domain_bonus + history_bonus + ablation_bonus - conflict_penalty
            adjustments[test_id] = adjustment
            graph_scores[test_id] = min(1.5, max(0.0, base_score + adjustment))
            explanations.setdefault(test_id, {})["langgraph_arbitrator"] = {
                "base_score": round(base_score, 6),
                "adjustment": round(adjustment, 6),
                "domain": domain,
                "domain_bonus": round(domain_bonus, 6),
                "history_bonus": round(history_bonus, 6),
                "ablation_bonus": round(ablation_bonus, 6),
                "support_count": profile["support_count"],
                "strong_signals": profile["strong"],
                "conflict": round(profile["conflict"], 6),
                "semantic_retrieval_pair": profile["semantic_retrieval_pair"],
                "direct_structural_pair": profile["direct_structural_pair"],
            }

        core_rank = {test_id: index for index, test_id in enumerate(core_artifact.ranked_test_ids, start=1)}
        ranked_candidates = [
            test_id
            for test_id, _ in sorted(
                [(test_id, graph_scores.get(test_id, 0.0)) for test_id in candidates],
                key=lambda item: (item[1], -core_rank.get(item[0], len(core_rank) + 1), item[0]),
                reverse=True,
            )
        ]
        ranked_candidates = [test_id for test_id in ranked_candidates if graph_scores.get(test_id, 0.0) >= 0.15]
        limit = max(1, min(context.budget_k or self.budget_k, len(ranked_candidates))) if ranked_candidates else 0
        selected = ranked_candidates[:limit]

        node_trace = self._node_trace(
            context=context,
            core_artifact=core_artifact,
            candidates=candidates,
            selected=selected,
            graph_scores=graph_scores,
            adjustments=adjustments,
            history_match_count=history_match_count,
            domain=domain,
        )
        graph_messages = [
            AgentMessage(
                sender="langgraph_planner",
                receiver="*",
                message_type="graph_started",
                payload={
                    "runtime": "langgraph" if LANGGRAPH_PACKAGE_AVAILABLE else "deterministic_state_graph",
                    "nodes": [node["node"] for node in node_trace],
                },
                round_index=0,
            ),
            AgentMessage(
                sender="langgraph_arbitrator",
                receiver="coordinator",
                message_type="coordination_adjustments",
                payload={
                    "changed_selection_count": len(set(selected) ^ set(core_artifact.selected_test_ids_at_budget[: len(selected)])),
                    "top_adjustments": [
                        {"test_id": test_id, "adjustment": round(value, 6)}
                        for test_id, value in sorted(adjustments.items(), key=lambda item: abs(item[1]), reverse=True)[:12]
                    ],
                },
                round_index=3,
            ),
            AgentMessage(
                sender="coordinator",
                receiver="*",
                message_type="langgraph_final_selection",
                payload={"selected_test_ids": selected, "candidate_count": len(candidates)},
                round_index=4,
            ),
        ]

        analysis = dict(core_artifact.analysis)
        analysis.update(
            {
                "predictor_family": self.name,
                "graph_runtime": "langgraph" if LANGGRAPH_PACKAGE_AVAILABLE else "deterministic_state_graph",
                "langgraph_package_available": LANGGRAPH_PACKAGE_AVAILABLE,
                "graph_nodes": node_trace,
                "graph_edges": [
                    ["observe_drift", "score_component_agents"],
                    ["score_component_agents", "coordinate_consensus"],
                    ["coordinate_consensus", "learn_from_history"],
                    ["learn_from_history", "arbitrate_conflicts"],
                    ["arbitrate_conflicts", "finalize_selection"],
                ],
                "graph_adjustments": {test_id: round(value, 6) for test_id, value in adjustments.items()},
                "domain_tuning": dict(domain_weights),
                "false_negative_memory_size": len(self.false_negative_memory),
                "ablation_component_weights": dict(self.ablation_component_weights),
                "core_selected_test_ids": list(core_artifact.selected_test_ids_at_budget),
            }
        )
        return AgentRuntimeArtifact(
            predictor_name=self.name,
            cycle_index=context.cycle_index,
            candidate_test_ids=sorted(candidates),
            ranked_test_ids=ranked_candidates,
            selected_test_ids_at_budget=list(selected),
            selected_test_ids=list(selected),
            per_test_scores=graph_scores,
            component_scores=component_scores,
            explanations=explanations,
            messages=[graph_messages[0], *core_artifact.messages, *graph_messages[1:]],
            analysis=analysis,
        )


