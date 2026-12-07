from __future__ import annotations

import random
from dataclasses import dataclass, field
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence, Set, Tuple

from app.config import TraceSelectConfig
from app.pipeline_wrapper import PipelineWrapper
from app.utils import ensure_dir, load_json, read_text_files, save_csv, save_json, cosine_like_overlap, utc_timestamp
from app.types import DependencyFingerprint, DriftEvent, OracleVerdict, PipelineResult, TestCase
from trace_select.cdm.drift_monitor import DriftMonitor
from trace_select.cdm.fingerprint import Fingerprinter
from trace_select.evaluation_metrics import mean_reciprocal_rank, ndcg_at_k, precision_at_k, recall_at_k
from trace_select.impact_agents import AgentConsensusPredictor, AgentRuntimeArtifact, ImpactAgentContext, MonolithicFusionPredictor
from trace_select.langgraph_runtime import LangGraphConsensusPredictor
from trace_select.orchestrator import TraceSelectOrchestrator


@dataclass(frozen=True)
class BenchmarkCycleSelection:
    cycle_index: int
    corpus_path: Path
    index_version: str


@dataclass(frozen=True)
class GroundTruthConfig:
    replicates: int = 3
    semantic_change_threshold: float = 0.75
    retrieval_overlap_threshold: float = 0.55
    confidence_delta_threshold: float = 0.18
    pass_rate_delta_threshold: float = 0.34


@dataclass
class StableTestObservation:
    test_id: str
    answers: List[str]
    answer_signature: str
    union_doc_ids: List[str]
    majority_passed: bool
    pass_rate: float
    mean_confidence: float
    risk: int
    intent: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "test_id": self.test_id,
            "answers": self.answers,
            "answer_signature": self.answer_signature,
            "union_doc_ids": self.union_doc_ids,
            "majority_passed": self.majority_passed,
            "pass_rate": round(self.pass_rate, 6),
            "mean_confidence": round(self.mean_confidence, 6),
            "risk": self.risk,
            "intent": self.intent,
            "metadata": self.metadata,
        }


@dataclass
class StableSuiteSnapshot:
    cycle_index: int
    corpus_path: str
    index_version: str
    replicate_seeds: List[int]
    tests: Dict[str, StableTestObservation]
    replicate_summaries: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cycle_index": self.cycle_index,
            "corpus_path": self.corpus_path,
            "index_version": self.index_version,
            "replicate_seeds": self.replicate_seeds,
            "tests": {test_id: observation.to_dict() for test_id, observation in self.tests.items()},
            "replicate_summaries": self.replicate_summaries,
        }


@dataclass
class GroundTruthRecord:
    test_id: str
    impacted: bool
    reasons: List[str]
    answer_similarity: float
    retrieval_overlap: float
    pass_rate_delta: float
    confidence_delta: float
    previous_majority: bool
    current_majority: bool
    hard_signal_count: int
    soft_signal_count: int
    impact_strength: float
    dominant_reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "test_id": self.test_id,
            "impacted": self.impacted,
            "reasons": self.reasons,
            "answer_similarity": round(self.answer_similarity, 6),
            "retrieval_overlap": round(self.retrieval_overlap, 6),
            "pass_rate_delta": round(self.pass_rate_delta, 6),
            "confidence_delta": round(self.confidence_delta, 6),
            "previous_majority": self.previous_majority,
            "current_majority": self.current_majority,
            "hard_signal_count": self.hard_signal_count,
            "soft_signal_count": self.soft_signal_count,
            "impact_strength": round(self.impact_strength, 6),
            "dominant_reason": self.dominant_reason,
        }


@dataclass
class PredictorMetrics:
    predictor: str
    cycle_index: int
    predicted_count: int
    true_count: int
    true_positive_count: int
    false_positive_count: int
    false_negative_count: int
    precision: float
    recall: float
    f1: float
    candidate_precision: float
    candidate_recall: float
    candidate_f1: float
    missed_impact_rate: float
    over_selection_ratio: float
    candidate_reduction: float
    candidate_count_before_budget: int
    selected_count_at_budget: int
    precision_at_budget: float
    recall_at_budget: float
    mrr_at_budget: float
    risk_weighted_recall_at_budget: float
    ndcg_at_budget: float
    f1_at_budget: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "predictor": self.predictor,
            "cycle_index": self.cycle_index,
            "predicted_count": self.predicted_count,
            "true_count": self.true_count,
            "true_positive_count": self.true_positive_count,
            "false_positive_count": self.false_positive_count,
            "false_negative_count": self.false_negative_count,
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "f1": round(self.f1, 6),
            "selected_precision": round(self.precision, 6),
            "selected_recall": round(self.recall, 6),
            "selected_f1": round(self.f1, 6),
            "candidate_precision": round(self.candidate_precision, 6),
            "candidate_recall": round(self.candidate_recall, 6),
            "candidate_f1": round(self.candidate_f1, 6),
            "missed_impact_rate": round(self.missed_impact_rate, 6),
            "over_selection_ratio": round(self.over_selection_ratio, 6),
            "candidate_reduction": round(self.candidate_reduction, 6),
            "candidate_count_before_budget": self.candidate_count_before_budget,
            "selected_count_at_budget": self.selected_count_at_budget,
            "precision_at_budget": round(self.precision_at_budget, 6),
            "recall_at_budget": round(self.recall_at_budget, 6),
            "f1_at_budget": round(self.f1_at_budget, 6),
            "mrr_at_budget": round(self.mrr_at_budget, 6),
            "risk_weighted_recall_at_budget": round(self.risk_weighted_recall_at_budget, 6),
            "ndcg_at_budget": round(self.ndcg_at_budget, 6),
        }


@dataclass
class CycleBenchmarkResult:
    cycle_index: int
    corpus_path: str
    index_version: str
    changed_document_ids: List[str]
    ground_truth_impacted_ids: List[str]
    predictor_metrics: List[PredictorMetrics]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cycle_index": self.cycle_index,
            "corpus_path": self.corpus_path,
            "index_version": self.index_version,
            "changed_document_ids": self.changed_document_ids,
            "ground_truth_impacted_ids": self.ground_truth_impacted_ids,
            "predictor_metrics": [item.to_dict() for item in self.predictor_metrics],
        }


@dataclass
class BenchmarkSummary:
    run_id: str
    cycles: List[CycleBenchmarkResult]
    aggregate_metrics: List[Dict[str, Any]]
    ablation_metrics: List[Dict[str, Any]]
    case_study_markdown: str
    case_study_id: str = "nutrosal_rag"
    system_label: str = "NutroSal RAG"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "cycles": [cycle.to_dict() for cycle in self.cycles],
            "aggregate_metrics": self.aggregate_metrics,
            "ablation_metrics": self.ablation_metrics,
            "case_study_markdown": self.case_study_markdown,
            "case_study_id": self.case_study_id,
            "system_label": self.system_label,
        }


def load_tests(path: Path) -> List[TestCase]:
    payload = load_json(path, default=[])
    return [TestCase(**item) for item in payload]


def _jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa = set(a)
    sb = set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(len(sa | sb), 1)


class StructuralBaselinePredictor:
    name = "structural_cdm"

    def __init__(self, config: TraceSelectConfig) -> None:
        from trace_select.cdm.impact_mapper import ImpactMapper

        self.mapper = ImpactMapper(config)

    def predict(self, context: ImpactAgentContext) -> AgentRuntimeArtifact:
        component_scores = {"structural": self.mapper.drift_exposure_map(list(context.tests), list(context.drift_events))}
        explanations = {
            test.test_id: {
                "structural": {
                    event.dependency_name: round(self.mapper.exposure_for_test(test, event.dependency_name, event) * event.drift_score, 6)
                    for event in context.drift_events
                }
            }
            for test in context.tests
        }
        selected = self.mapper.select_revalidation_set(list(context.tests), list(context.drift_events))
        ranked_ids = sorted(component_scores["structural"], key=component_scores["structural"].get, reverse=True)
        budgeted_ids = ranked_ids[: context.budget_k] if context.budget_k is not None else [test.test_id for test in selected]
        return AgentRuntimeArtifact(
            predictor_name=self.name,
            cycle_index=context.cycle_index,
            candidate_test_ids=sorted(test.test_id for test in selected),
            ranked_test_ids=ranked_ids,
            selected_test_ids_at_budget=list(budgeted_ids),
            selected_test_ids=list(budgeted_ids),
            per_test_scores=component_scores["structural"],
            component_scores=component_scores,
            explanations=explanations,
            messages=[],
        )


class SingleComponentPredictor:
    def __init__(self, name: str, component: str, config: TraceSelectConfig, threshold: float) -> None:
        self.name = name
        self.component = component
        self.predictor = MonolithicFusionPredictor(
            name=name,
            config=config,
            weights={
                "structural": 1.0 if component == "structural" else 0.0,
                "direct_document": 1.0 if component == "direct_document" else 0.0,
                "semantic": 1.0 if component == "semantic" else 0.0,
                "retrieval": 1.0 if component == "retrieval" else 0.0,
                "risk": 1.0 if component == "risk" else 0.0,
            },
            threshold=threshold,
            budget_k=22,
        )

    def predict(self, context: ImpactAgentContext) -> AgentRuntimeArtifact:
        self.predictor.budget_k = context.budget_k or self.predictor.budget_k
        return self.predictor.predict(context)


class FullRerunPredictor:
    name = "full_rerun_upper_bound"

    def predict(self, context: ImpactAgentContext) -> AgentRuntimeArtifact:
        scores = {test.test_id: 1.0 for test in context.tests}
        ranked_ids = sorted(test.test_id for test in context.tests)
        selected_ids = ranked_ids[: context.budget_k] if context.budget_k is not None else ranked_ids
        return AgentRuntimeArtifact(
            predictor_name=self.name,
            cycle_index=context.cycle_index,
            candidate_test_ids=sorted(test.test_id for test in context.tests),
            ranked_test_ids=ranked_ids,
            selected_test_ids_at_budget=list(selected_ids),
            selected_test_ids=list(selected_ids),
            per_test_scores=scores,
            component_scores={"all": scores},
            explanations={test.test_id: {"reason": "all_tests_selected"} for test in context.tests},
            messages=[],
        )


class RandomCardinalityPredictor:
    def __init__(self, target_fraction: float = 0.25, seed: int = 7) -> None:
        self.name = "random_cardinality"
        self.target_fraction = target_fraction
        self.seed = seed

    def predict(self, context: ImpactAgentContext) -> AgentRuntimeArtifact:
        rng = random.Random(self.seed + context.cycle_index)
        tests = list(context.tests)
        count = max(1, int(len(tests) * self.target_fraction))
        chosen = {test.test_id for test in rng.sample(tests, min(count, len(tests)))}
        scores = {test.test_id: (1.0 if test.test_id in chosen else 0.0) for test in tests}
        ranked_ids = sorted(scores, key=scores.get, reverse=True)
        selected_ids = ranked_ids[: context.budget_k] if context.budget_k is not None else sorted(chosen)
        return AgentRuntimeArtifact(
            predictor_name=self.name,
            cycle_index=context.cycle_index,
            candidate_test_ids=sorted(chosen),
            ranked_test_ids=ranked_ids,
            selected_test_ids_at_budget=list(selected_ids),
            selected_test_ids=list(selected_ids),
            per_test_scores=scores,
            component_scores={"random": scores},
            explanations={test.test_id: {"reason": "random_selection"} for test in tests},
            messages=[],
        )


class ChangedDocumentFirstPredictor:
    name = "changed_document_first"

    @staticmethod
    def _source_documents(test: TestCase) -> Set[str]:
        docs = set(str(doc_id) for doc_id in test.metadata.get("source_documents", []))
        dependency_mapping = test.metadata.get("dependency_mapping", {})
        if isinstance(dependency_mapping, dict):
            docs.update(str(doc_id) for doc_id in dependency_mapping.get("index_documents", []))
        return docs

    def predict(self, context: ImpactAgentContext) -> AgentRuntimeArtifact:
        changed_docs = set(context.changed_document_ids)
        scores: Dict[str, float] = {}
        explanations: Dict[str, Dict[str, Any]] = {}
        for test in context.tests:
            source_docs = self._source_documents(test)
            direct_hits = sorted(source_docs & changed_docs)
            score = 1.0 if direct_hits else 0.0
            scores[test.test_id] = score
            explanations[test.test_id] = {
                "reason": "changed_document_first",
                "source_documents": sorted(source_docs),
                "matched_documents": direct_hits,
            }
        candidates = {test_id for test_id, score in scores.items() if score > 0.0}
        if not candidates:
            candidates = {test.test_id for test in context.tests}
        risk_lookup = {test.test_id: test.risk for test in context.tests}
        ranked_ids = [
            test_id
            for test_id, _ in sorted(
                [(test_id, scores.get(test_id, 0.0)) for test_id in candidates],
                key=lambda item: (item[1], risk_lookup.get(item[0], 0), item[0]),
                reverse=True,
            )
        ]
        selected_ids = ranked_ids[: context.budget_k] if context.budget_k is not None else ranked_ids
        return AgentRuntimeArtifact(
            predictor_name=self.name,
            cycle_index=context.cycle_index,
            candidate_test_ids=sorted(candidates),
            ranked_test_ids=ranked_ids,
            selected_test_ids_at_budget=list(selected_ids),
            selected_test_ids=list(selected_ids),
            per_test_scores=scores,
            component_scores={"changed_document": scores},
            explanations=explanations,
            messages=[],
            analysis={"predictor_family": "simple_changed_artifact_heuristic"},
        )


class ChangedServiceFirstPredictor:
    name = "changed_service_first"

    @staticmethod
    def _service_from_doc(doc_id: str) -> str:
        value = doc_id.lower()
        return value[:-8] if value.endswith("_service") else value

    def predict(self, context: ImpactAgentContext) -> AgentRuntimeArtifact:
        changed_services = {self._service_from_doc(doc_id) for doc_id in context.changed_document_ids}
        doc_fallback = ChangedDocumentFirstPredictor()
        scores: Dict[str, float] = {}
        explanations: Dict[str, Dict[str, Any]] = {}
        for test in context.tests:
            service = str(test.metadata.get("service", "")).lower()
            source_docs = doc_fallback._source_documents(test)
            source_services = {self._service_from_doc(doc_id) for doc_id in source_docs}
            downstream = {str(item).lower() for item in test.metadata.get("downstream_services", [])}
            direct_service_hits = sorted((source_services | ({service} if service else set())) & changed_services)
            downstream_hits = sorted(downstream & changed_services)
            if direct_service_hits:
                score = 1.0
                reason = "changed_service_direct"
            elif downstream_hits:
                score = 0.7
                reason = "changed_service_downstream"
            elif source_docs & context.changed_document_ids:
                score = 0.6
                reason = "changed_document_fallback"
            else:
                score = 0.0
                reason = "no_changed_service_match"
            scores[test.test_id] = score
            explanations[test.test_id] = {
                "reason": reason,
                "service": service,
                "changed_services": sorted(changed_services),
                "matched_services": direct_service_hits,
                "downstream_hits": downstream_hits,
            }
        candidates = {test_id for test_id, score in scores.items() if score > 0.0}
        if not candidates:
            candidates = {test.test_id for test in context.tests}
        risk_lookup = {test.test_id: test.risk for test in context.tests}
        ranked_ids = [
            test_id
            for test_id, _ in sorted(
                [(test_id, scores.get(test_id, 0.0)) for test_id in candidates],
                key=lambda item: (item[1], risk_lookup.get(item[0], 0), item[0]),
                reverse=True,
            )
        ]
        selected_ids = ranked_ids[: context.budget_k] if context.budget_k is not None else ranked_ids
        return AgentRuntimeArtifact(
            predictor_name=self.name,
            cycle_index=context.cycle_index,
            candidate_test_ids=sorted(candidates),
            ranked_test_ids=ranked_ids,
            selected_test_ids_at_budget=list(selected_ids),
            selected_test_ids=list(selected_ids),
            per_test_scores=scores,
            component_scores={"changed_service": scores},
            explanations=explanations,
            messages=[],
            analysis={"predictor_family": "simple_changed_service_heuristic"},
        )


class DomainAdaptiveFusionPredictor:
    name = "domain_adaptive_fusion"

    def __init__(self, *, case_study_id: str, config: TraceSelectConfig, budget_k: int) -> None:
        weights_by_domain = {
            "nutrosal_rag": {"structural": 0.08, "direct_document": 0.14, "semantic": 0.38, "retrieval": 0.30, "risk": 0.10},
            "microservice_app": {"structural": 0.18, "direct_document": 0.32, "semantic": 0.16, "retrieval": 0.24, "risk": 0.10},
            "cicd_pipeline": {"structural": 0.12, "direct_document": 0.16, "semantic": 0.18, "retrieval": 0.26, "risk": 0.28},
        }
        self.case_study_id = case_study_id
        self.predictor = MonolithicFusionPredictor(
            name=self.name,
            config=config,
            weights=weights_by_domain.get(case_study_id, weights_by_domain["nutrosal_rag"]),
            threshold=0.36,
            budget_k=budget_k,
        )

    def predict(self, context: ImpactAgentContext) -> AgentRuntimeArtifact:
        self.predictor.budget_k = context.budget_k or self.predictor.budget_k
        artifact = self.predictor.predict(context)
        artifact.analysis["domain_adaptive_weights"] = dict(self.predictor.weights)
        artifact.analysis["case_study_id"] = self.case_study_id
        return artifact


class AIAgentImpactBenchmark:
    def __init__(
        self,
        *,
        config: TraceSelectConfig,
        ground_truth_config: GroundTruthConfig | None = None,
        backend: str = "simple",
        model_version: str = "local-generator-v1",
        seed: int = 7,
        budget_k: int = 22,
        budget_fraction: float = 0.18,
        min_budget_k: int = 10,
        min_selected_recall_target: float = 0.20,
        min_candidate_reduction_target: float = 0.30,
        case_study_id: str = "nutrosal_rag",
        system_label: str = "NutroSal RAG",
    ) -> None:
        self.config = config
        self.backend = backend
        self.model_version = model_version
        self.seed = seed
        self.budget_k = budget_k
        self.budget_fraction = budget_fraction
        self.min_budget_k = min_budget_k
        self.min_selected_recall_target = min_selected_recall_target
        self.min_candidate_reduction_target = min_candidate_reduction_target
        self.case_study_id = case_study_id
        self.system_label = system_label
        self.threshold_sweep_values = [0.34, 0.36, 0.38, 0.40]
        self.ground_truth_config = ground_truth_config or GroundTruthConfig()
        self.predictors = [
            StructuralBaselinePredictor(config),
            SingleComponentPredictor("direct_document_only", "direct_document", config, threshold=0.75),
            SingleComponentPredictor("semantic_only", "semantic", config, threshold=0.25),
            SingleComponentPredictor("retrieval_only", "retrieval", config, threshold=0.50),
            SingleComponentPredictor("risk_only", "risk", config, threshold=0.80),
            ChangedDocumentFirstPredictor(),
            ChangedServiceFirstPredictor(),
            MonolithicFusionPredictor(
                name="monolithic_fusion",
                config=config,
                weights={
                    "structural": 0.14,
                    "direct_document": 0.18,
                    "semantic": 0.28,
                    "retrieval": 0.28,
                    "risk": 0.12,
                },
                threshold=0.36,
                budget_k=budget_k,
            ),
            DomainAdaptiveFusionPredictor(case_study_id=case_study_id, config=config, budget_k=budget_k),
            AgentConsensusPredictor(
                name="agent_consensus_no_critic",
                config=config,
                weights={
                    "structural": 0.14,
                    "direct_document": 0.18,
                    "semantic": 0.28,
                    "retrieval": 0.28,
                    "risk": 0.12,
                },
                threshold=0.36,
                budget_k=budget_k,
                critic_enabled=False,
            ),
            AgentConsensusPredictor(
                name="agent_consensus",
                config=config,
                weights={
                    "structural": 0.14,
                    "direct_document": 0.18,
                    "semantic": 0.28,
                    "retrieval": 0.28,
                    "risk": 0.12,
                },
                threshold=0.36,
                budget_k=budget_k,
                critic_enabled=True,
            ),
            LangGraphConsensusPredictor(
                name="agent_graph",
                config=config,
                weights={
                    "structural": 0.14,
                    "direct_document": 0.18,
                    "semantic": 0.28,
                    "retrieval": 0.28,
                    "risk": 0.12,
                },
                threshold=0.36,
                budget_k=budget_k,
                critic_enabled=True,
            ),
            FullRerunPredictor(),
            RandomCardinalityPredictor(target_fraction=0.25, seed=seed),
        ]
        self.ablation_predictors = [
            AgentConsensusPredictor(
                name="ablation_no_structural",
                config=config,
                weights={
                    "structural": 0.0,
                    "direct_document": 0.30,
                    "semantic": 0.30,
                    "retrieval": 0.25,
                    "risk": 0.15,
                },
                threshold=0.36,
                budget_k=budget_k,
                critic_enabled=True,
                disabled_components={"structural_impact_agent"},
            ),
            AgentConsensusPredictor(
                name="ablation_no_direct_document",
                config=config,
                weights={
                    "structural": 0.36,
                    "direct_document": 0.0,
                    "semantic": 0.28,
                    "retrieval": 0.22,
                    "risk": 0.14,
                },
                threshold=0.36,
                budget_k=budget_k,
                critic_enabled=True,
                disabled_components={"direct_document_agent"},
            ),
            AgentConsensusPredictor(
                name="ablation_no_semantic",
                config=config,
                weights={
                    "structural": 0.34,
                    "direct_document": 0.26,
                    "semantic": 0.0,
                    "retrieval": 0.24,
                    "risk": 0.16,
                },
                threshold=0.36,
                budget_k=budget_k,
                critic_enabled=True,
                disabled_components={"semantic_link_agent"},
            ),
            AgentConsensusPredictor(
                name="ablation_no_retrieval",
                config=config,
                weights={
                    "structural": 0.34,
                    "direct_document": 0.28,
                    "semantic": 0.24,
                    "retrieval": 0.0,
                    "risk": 0.14,
                },
                threshold=0.36,
                budget_k=budget_k,
                critic_enabled=True,
                disabled_components={"retrieval_sensitivity_agent"},
            ),
            AgentConsensusPredictor(
                name="ablation_no_risk",
                config=config,
                weights={
                    "structural": 0.30,
                    "direct_document": 0.24,
                    "semantic": 0.24,
                    "retrieval": 0.22,
                    "risk": 0.0,
                },
                threshold=0.36,
                budget_k=budget_k,
                critic_enabled=True,
                disabled_components={"risk_context_agent"},
            ),
            AgentConsensusPredictor(
                name="ablation_no_critic",
                config=config,
                weights={
                    "structural": 0.14,
                    "direct_document": 0.18,
                    "semantic": 0.28,
                    "retrieval": 0.28,
                    "risk": 0.12,
                },
                threshold=0.36,
                budget_k=budget_k,
                critic_enabled=False,
                disabled_components={"critic_agent"},
            ),
        ]
        self.threshold_sweep_predictors = [
            MonolithicFusionPredictor(name=f"monolithic_fusion_t{int(t*100):02d}", config=config, weights={"structural": 0.14, "direct_document": 0.18, "semantic": 0.28, "retrieval": 0.28, "risk": 0.12}, threshold=t, budget_k=budget_k)
            for t in self.threshold_sweep_values
        ] + [
            AgentConsensusPredictor(name=f"agent_consensus_no_critic_t{int(t*100):02d}", config=config, weights={"structural": 0.14, "direct_document": 0.18, "semantic": 0.28, "retrieval": 0.28, "risk": 0.12}, threshold=t, budget_k=budget_k, critic_enabled=False)
            for t in self.threshold_sweep_values
        ] + [
            AgentConsensusPredictor(name=f"agent_consensus_t{int(t*100):02d}", config=config, weights={"structural": 0.14, "direct_document": 0.18, "semantic": 0.28, "retrieval": 0.28, "risk": 0.12}, threshold=t, budget_k=budget_k, critic_enabled=True)
            for t in self.threshold_sweep_values
        ] + [
            LangGraphConsensusPredictor(name=f"agent_graph_t{int(t*100):02d}", config=config, weights={"structural": 0.14, "direct_document": 0.18, "semantic": 0.28, "retrieval": 0.28, "risk": 0.12}, threshold=t, budget_k=budget_k, critic_enabled=True)
            for t in self.threshold_sweep_values
        ]

    @staticmethod
    def _append_activity(log: MutableMapping[str, Any], *, level: str, event_type: str, message: str, **details: Any) -> None:
        log.setdefault("events", []).append(
            {
                "timestamp_utc": utc_timestamp(),
                "event_index": len(log.get("events", [])) + 1,
                "level": level,
                "event_type": event_type,
                "message": message,
                "details": details,
            }
        )

    @staticmethod
    def _save_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
        ensure_dir(path.parent)
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")

    @staticmethod
    def _build_agent_activity_logs(artifact: AgentRuntimeArtifact, context: ImpactAgentContext) -> Dict[str, Dict[str, Any]]:
        agent_logs: Dict[str, Dict[str, Any]] = {}
        all_agent_names = set(artifact.component_scores.keys())
        for test_explanations in artifact.explanations.values():
            all_agent_names.update(test_explanations.keys())
        for message in artifact.messages:
            all_agent_names.add(message.sender)
            if message.receiver != "*":
                all_agent_names.add(message.receiver)
        for agent_name in sorted(name for name in all_agent_names if name):
            component_scores = artifact.component_scores.get(agent_name, {})
            top_tests = sorted(component_scores.items(), key=lambda item: item[1], reverse=True)[:15]
            explanation_count = sum(1 for explanation in artifact.explanations.values() if agent_name in explanation)
            outbound = [message.to_dict() for message in artifact.messages if message.sender == agent_name]
            inbound = [message.to_dict() for message in artifact.messages if message.receiver in {agent_name, "*"}]
            message_timeline: List[Dict[str, Any]] = []
            for timeline_index, message in enumerate(artifact.messages, start=1):
                if message.sender != agent_name and message.receiver not in {agent_name, "*"}:
                    continue
                direction = "sent" if message.sender == agent_name else "received"
                counterpart = message.receiver if direction == "sent" else message.sender
                message_timeline.append(
                    {
                        "timeline_index": timeline_index,
                        "when_round_index": message.round_index,
                        "when_stage": f"round_{message.round_index}",
                        "did": f"{direction}_{message.message_type}",
                        "counterparty": counterpart,
                        "consumed": {"message_payload_keys": sorted(message.payload.keys())},
                        "produced": {"message_type": message.message_type, "payload": message.payload},
                    }
                )
            consumed = {
                "test_count": len(context.tests),
                "changed_document_ids": sorted(context.changed_document_ids),
                "drift_event_count": len(context.drift_events),
                "received_message_count": len([item for item in inbound if item["sender"] != agent_name]),
                "received_message_types": sorted({item["message_type"] for item in inbound if item["sender"] != agent_name}),
            }
            produced = {
                "component_score_count": len(component_scores),
                "component_top_tests": [{"test_id": test_id, "score": round(score, 6)} for test_id, score in top_tests],
                "explanation_count": explanation_count,
                "outbound_message_count": len(outbound),
                "outbound_message_types": sorted({item["message_type"] for item in outbound}),
                "selected_test_count": len(artifact.selected_test_ids) if agent_name == "coordinator" else None,
            }
            agent_logs[agent_name] = {
                "predictor": artifact.predictor_name,
                "cycle_index": artifact.cycle_index,
                "agent_name": agent_name,
                "what_agent_did": {
                    "summary": f"{agent_name} participated in predictor {artifact.predictor_name}.",
                    "actions_recorded": len(message_timeline),
                    "timeline": message_timeline,
                },
                "what_agent_consumed": consumed,
                "what_agent_produced": produced,
                "outbound_messages": outbound,
                "inbound_messages": inbound,
            }
        return agent_logs

    def _replicate_seeds(self) -> List[int]:
        return [self.seed + 1000 * idx for idx in range(self.ground_truth_config.replicates)]

    def _run_cycle_snapshot(self, tests: Sequence[TestCase], selection: BenchmarkCycleSelection) -> StableSuiteSnapshot:
        wrapper = PipelineWrapper(
            docs_dir=selection.corpus_path,
            backend=self.backend,
            model_version=self.model_version,
            config=TraceSelectConfig(seed=self.seed, oracle_samples_k=1, top_k_docs=self.config.top_k_docs),
        )
        wrapper.build_index()
        orchestrator = TraceSelectOrchestrator(wrapper, TraceSelectConfig(seed=self.seed, oracle_samples_k=1, top_k_docs=self.config.top_k_docs))
        replicate_seeds = self._replicate_seeds()
        per_test_answers: Dict[str, List[str]] = {test.test_id: [] for test in tests}
        per_test_doc_ids: Dict[str, List[List[str]]] = {test.test_id: [] for test in tests}
        per_test_passes: Dict[str, List[bool]] = {test.test_id: [] for test in tests}
        per_test_confidences: Dict[str, List[float]] = {test.test_id: [] for test in tests}
        replicate_summaries: List[Dict[str, Any]] = []
        for replicate_index, seed in enumerate(replicate_seeds, start=1):
            results, verdicts = orchestrator.evaluate_test_suite(list(tests), selected_mode="cpu", samples_k=1, seed=seed)
            replicate_summaries.append(
                {
                    "replicate_index": replicate_index,
                    "seed": seed,
                    "pass_rate": round(mean([1.0 if verdict.passed else 0.0 for verdict in verdicts.values()]), 6),
                    "avg_confidence": round(mean([verdict.confidence for verdict in verdicts.values()]), 6),
                }
            )
            for test_id, result in results.items():
                verdict = verdicts[test_id]
                per_test_answers[test_id].append(result.answer)
                per_test_doc_ids[test_id].append([doc.doc_id for doc in result.retrieved_docs])
                per_test_passes[test_id].append(verdict.passed)
                per_test_confidences[test_id].append(verdict.confidence)
        stable_tests: Dict[str, StableTestObservation] = {}
        for test in tests:
            test_id = test.test_id
            answers = per_test_answers[test_id]
            unique_answers = list(dict.fromkeys(answers))
            union_docs = sorted({doc_id for doc_ids in per_test_doc_ids[test_id] for doc_id in doc_ids})
            pass_rate = mean([1.0 if value else 0.0 for value in per_test_passes[test_id]])
            majority_passed = pass_rate >= 0.5
            stable_tests[test_id] = StableTestObservation(
                test_id=test_id,
                answers=unique_answers[: min(3, len(unique_answers))],
                answer_signature=" || ".join(unique_answers[: min(3, len(unique_answers))]),
                union_doc_ids=union_docs,
                majority_passed=majority_passed,
                pass_rate=pass_rate,
                mean_confidence=mean(per_test_confidences[test_id]) if per_test_confidences[test_id] else 0.0,
                risk=test.risk,
                intent=test.intent,
                metadata={
                    "source_documents": test.metadata.get("source_documents", []),
                    "document_titles": test.metadata.get("document_titles", []),
                },
            )
        return StableSuiteSnapshot(
            cycle_index=selection.cycle_index,
            corpus_path=str(selection.corpus_path),
            index_version=selection.index_version,
            replicate_seeds=replicate_seeds,
            tests=stable_tests,
            replicate_summaries=replicate_summaries,
        )

    def _fingerprints(self, selection: BenchmarkCycleSelection) -> Dict[str, DependencyFingerprint]:
        fingerprinter = Fingerprinter(selection.corpus_path)
        return fingerprinter.build_all(
            model_version=self.model_version,
            index_version=selection.index_version,
            backend=self.backend,
            retriever_config={"benchmark": "ai_agent_impact", "cycle_index": selection.cycle_index},
        )

    def _ground_truth(self, previous: StableSuiteSnapshot, current: StableSuiteSnapshot) -> Tuple[Set[str], Dict[str, GroundTruthRecord]]:
        impacted: Set[str] = set()
        records: Dict[str, GroundTruthRecord] = {}
        cfg = self.ground_truth_config
        for test_id in sorted(set(previous.tests) | set(current.tests)):
            prev = previous.tests.get(test_id)
            curr = current.tests.get(test_id)
            if prev is None or curr is None:
                record = GroundTruthRecord(
                    test_id=test_id,
                    impacted=True,
                    reasons=["missing_in_one_cycle"],
                    answer_similarity=0.0,
                    retrieval_overlap=0.0,
                    pass_rate_delta=1.0,
                    confidence_delta=1.0,
                    previous_majority=False,
                    current_majority=False,
                    hard_signal_count=1,
                    soft_signal_count=0,
                    impact_strength=1.0,
                    dominant_reason="missing_in_one_cycle",
                )
                impacted.add(test_id)
                records[test_id] = record
                continue
            answer_similarity = cosine_like_overlap(prev.answer_signature, curr.answer_signature)
            retrieval_overlap = _jaccard(prev.union_doc_ids, curr.union_doc_ids)
            pass_rate_delta = abs(prev.pass_rate - curr.pass_rate)
            confidence_delta = abs(prev.mean_confidence - curr.mean_confidence)
            reasons: List[str] = []
            if prev.majority_passed != curr.majority_passed:
                reasons.append("majority_verdict_changed")
            if retrieval_overlap < cfg.retrieval_overlap_threshold:
                reasons.append("retrieval_changed")
            if answer_similarity < cfg.semantic_change_threshold:
                reasons.append("semantic_answer_changed")
            if pass_rate_delta >= cfg.pass_rate_delta_threshold:
                reasons.append("pass_rate_shift")
            if confidence_delta >= cfg.confidence_delta_threshold:
                reasons.append("confidence_shift")
            if reasons:
                impacted.add(test_id)
            hard_reasons = {"majority_verdict_changed", "pass_rate_shift"}
            soft_reasons = {"retrieval_changed", "semantic_answer_changed", "confidence_shift"}
            hard_signal_count = sum(1 for reason in reasons if reason in hard_reasons)
            soft_signal_count = sum(1 for reason in reasons if reason in soft_reasons)
            impact_strength = min(
                1.0,
                0.40 * hard_signal_count
                + 0.20 * soft_signal_count
                + max(0.0, cfg.semantic_change_threshold - answer_similarity)
                + max(0.0, cfg.retrieval_overlap_threshold - retrieval_overlap),
            )
            dominant_reason = reasons[0] if reasons else "none"
            records[test_id] = GroundTruthRecord(
                test_id=test_id,
                impacted=bool(reasons),
                reasons=reasons,
                answer_similarity=answer_similarity,
                retrieval_overlap=retrieval_overlap,
                pass_rate_delta=pass_rate_delta,
                confidence_delta=confidence_delta,
                previous_majority=prev.majority_passed,
                current_majority=curr.majority_passed,
                hard_signal_count=hard_signal_count,
                soft_signal_count=soft_signal_count,
                impact_strength=impact_strength,
                dominant_reason=dominant_reason,
            )
        return impacted, records

    @staticmethod
    def _changed_document_ids(events: Sequence[DriftEvent]) -> List[str]:
        changed: Set[str] = set()
        for event in events:
            details = event.details
            changed.update(details.get("changed_document_ids", []))
            changed.update(details.get("added_document_ids", []))
            changed.update(details.get("removed_document_ids", []))
        return sorted(changed)

    def _adaptive_budget_k(self, tests: Sequence[TestCase], changed_document_ids: Sequence[str]) -> int:
        suite_size = len(tests)
        if suite_size <= 0:
            return 0
        if self.budget_k > 0:
            return max(1, min(suite_size, max(self.min_budget_k, self.budget_k)))
        ceiling = max(1, int(0.70 * suite_size))
        fraction_target = max(1, int(round(suite_size * self.budget_fraction)))
        change_target = int(round(max(len(changed_document_ids), 1) * 4.0))
        baseline_target = max(self.min_budget_k, fraction_target, change_target)
        return max(1, min(ceiling, baseline_target))

    @staticmethod
    def _langgraph_memory_keys(test: TestCase) -> List[str]:
        metadata = test.metadata
        keys = [f"test:{test.test_id}", f"intent:{test.intent}"]
        for doc_id in metadata.get("source_documents", []) or []:
            keys.append(f"doc:{doc_id}")
        topic = str(metadata.get("topic", ""))
        if topic:
            keys.append(f"topic:{topic.lower()}")
            for token in topic.lower().replace("-", " ").split():
                if len(token) > 4:
                    keys.append(f"topic_token:{token}")
        return keys

    def _build_langgraph_feedback(
        self,
        *,
        tests: Sequence[TestCase],
        prior_memory: Mapping[str, float],
        primary_artifact: AgentRuntimeArtifact | None,
        truth_ids: Set[str],
        truth_records: Mapping[str, GroundTruthRecord],
        cycle_ablation_metrics: Sequence[PredictorMetrics],
        cycle_metrics: Sequence[PredictorMetrics],
    ) -> Dict[str, Dict[str, float]]:
        memory: Dict[str, float] = {
            key: round(value * 0.50, 6)
            for key, value in prior_memory.items()
            if value * 0.50 >= 0.10
        }
        if primary_artifact is not None:
            selected = set(primary_artifact.selected_test_ids_at_budget or primary_artifact.selected_test_ids)
            false_negative_ids = truth_ids - selected
            test_lookup = {test.test_id: test for test in tests}
            for test_id in false_negative_ids:
                test = test_lookup.get(test_id)
                if test is None:
                    continue
                record = truth_records.get(test_id)
                strength = 1.0 + (record.impact_strength if record else 0.0)
                for key in self._langgraph_memory_keys(test):
                    memory[key] = round(memory.get(key, 0.0) + strength, 6)
                if record is not None and record.dominant_reason:
                    key = f"reason:{record.dominant_reason}"
                    memory[key] = round(memory.get(key, 0.0) + 0.5 * strength, 6)

        base_metric = next((item for item in cycle_metrics if item.predictor == "agent_consensus"), None)
        component_name_by_ablation = {
            "ablation_no_structural": "structural",
            "ablation_no_direct_document": "direct_document",
            "ablation_no_semantic": "semantic",
            "ablation_no_retrieval": "retrieval",
            "ablation_no_risk": "risk",
        }
        component_weights: Dict[str, float] = {}
        if base_metric is not None:
            for item in cycle_ablation_metrics:
                component_name = component_name_by_ablation.get(item.predictor)
                if component_name is None:
                    continue
                component_weights[component_name] = round(max(0.0, base_metric.f1_at_budget - item.f1_at_budget), 6)
        return {
            "false_negative_memory": memory,
            "ablation_component_weights": component_weights,
        }

    def _configure_langgraph_predictor(self, predictor: Any, feedback: Mapping[str, Mapping[str, float]]) -> None:
        configure = getattr(predictor, "configure_feedback", None)
        if configure is None:
            return
        configure(
            case_study_id=self.case_study_id,
            system_label=self.system_label,
            false_negative_memory=feedback.get("false_negative_memory", {}),
            ablation_component_weights=feedback.get("ablation_component_weights", {}),
        )

    def _evaluate_prediction(
        self,
        predictor: str,
        cycle_index: int,
        tests: Sequence[TestCase],
        artifact: AgentRuntimeArtifact,
        truth: Set[str],
        *,
        budget_k: int | None = None,
    ) -> PredictorMetrics:
        candidate_ids = set(artifact.candidate_test_ids or artifact.selected_test_ids)
        risk_lookup = {test.test_id: test.risk for test in tests}
        ranked_ids = list(artifact.ranked_test_ids) if artifact.ranked_test_ids else [
            test_id for test_id, _ in sorted(artifact.per_test_scores.items(), key=lambda item: (item[1], risk_lookup.get(item[0], 0.0)), reverse=True)
        ]
        raw_selected_ids = list(artifact.selected_test_ids_at_budget or artifact.selected_test_ids)
        if not raw_selected_ids:
            raw_selected_ids = ranked_ids
        effective_budget_k = budget_k if budget_k is not None else self.budget_k
        effective_budget_k = max(0, min(int(effective_budget_k), len(tests)))
        selected_ids = raw_selected_ids[:effective_budget_k] if effective_budget_k else []
        selected_set = set(selected_ids)
        candidate_tp = candidate_ids & truth
        candidate_precision = len(candidate_tp) / len(candidate_ids) if candidate_ids else 0.0
        candidate_recall = len(candidate_tp) / len(truth) if truth else 0.0
        candidate_f1 = 0.0 if candidate_precision + candidate_recall == 0 else 2 * candidate_precision * candidate_recall / (candidate_precision + candidate_recall)
        tp = selected_set & truth
        fp = selected_set - truth
        fn = truth - selected_set
        precision = len(tp) / len(selected_set) if selected_set else 0.0
        recall = len(tp) / len(truth) if truth else 0.0
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        missed = len(fn) / len(truth) if truth else 0.0
        over = len(selected_set) / len(truth) if truth else 0.0
        reduction = 1.0 - (len(selected_set) / max(len(tests), 1))
        artifact.selected_test_ids_at_budget = list(selected_ids)
        artifact.analysis.setdefault("metric_normalization", {})
        artifact.analysis["metric_normalization"].update(
            {
                "budget_k": effective_budget_k,
                "raw_selected_count": len(raw_selected_ids),
                "normalized_selected_count": len(selected_ids),
                "metric_basis": "budget_normalized_selected_set",
            }
        )
        top_hits = [test_id for test_id in selected_ids if test_id in truth]
        eval_k = max(len(selected_ids), 1)
        precision_at_k_value = precision_at_k(selected_ids, truth, eval_k)
        recall_at_k_value = recall_at_k(selected_ids, truth, eval_k)
        f1_at_k_value = 0.0 if precision_at_k_value + recall_at_k_value == 0 else 2 * precision_at_k_value * recall_at_k_value / (precision_at_k_value + recall_at_k_value)
        mrr_at_k_value = mean_reciprocal_rank(selected_ids, truth, eval_k)
        weighted_hit = sum(risk_lookup.get(test_id, 1) for test_id in top_hits)
        weighted_total = sum(risk_lookup.get(test_id, 1) for test_id in truth) or 1
        risk_weighted_recall = weighted_hit / weighted_total
        ndcg = ndcg_at_k(
            selected_ids,
            truth,
            eval_k,
            relevance={test_id: float(risk_lookup.get(test_id, 1)) for test_id in truth},
        )
        return PredictorMetrics(
            predictor=predictor,
            cycle_index=cycle_index,
            predicted_count=len(candidate_ids),
            true_count=len(truth),
            true_positive_count=len(tp),
            false_positive_count=len(fp),
            false_negative_count=len(fn),
            precision=precision,
            recall=recall,
            f1=f1,
            candidate_precision=candidate_precision,
            candidate_recall=candidate_recall,
            candidate_f1=candidate_f1,
            missed_impact_rate=missed,
            over_selection_ratio=over,
            candidate_reduction=reduction,
            candidate_count_before_budget=len(candidate_ids),
            selected_count_at_budget=len(selected_ids),
            precision_at_budget=precision_at_k_value,
            recall_at_budget=recall_at_k_value,
            f1_at_budget=f1_at_k_value,
            mrr_at_budget=mrr_at_k_value,
            risk_weighted_recall_at_budget=risk_weighted_recall,
            ndcg_at_budget=ndcg,
        )

    @staticmethod
    def _aggregate(rows: Sequence[PredictorMetrics]) -> List[Dict[str, Any]]:
        groups: Dict[str, List[PredictorMetrics]] = {}
        for row in rows:
            groups.setdefault(row.predictor, []).append(row)
        aggregated: List[Dict[str, Any]] = []
        for predictor, items in sorted(groups.items()):
            aggregated.append(
                {
                    "predictor": predictor,
                    "cycles": len(items),
                    "macro_precision": round(mean(item.precision for item in items), 6),
                    "macro_recall": round(mean(item.recall for item in items), 6),
                    "macro_f1": round(mean(item.f1 for item in items), 6),
                    "macro_candidate_precision": round(mean(item.candidate_precision for item in items), 6),
                    "macro_candidate_recall": round(mean(item.candidate_recall for item in items), 6),
                    "macro_candidate_f1": round(mean(item.candidate_f1 for item in items), 6),
                    "macro_missed_impact_rate": round(mean(item.missed_impact_rate for item in items), 6),
                    "macro_over_selection_ratio": round(mean(item.over_selection_ratio for item in items), 6),
                    "macro_candidate_reduction": round(mean(item.candidate_reduction for item in items), 6),
                    "avg_candidate_count_before_budget": round(mean(item.candidate_count_before_budget for item in items), 3),
                    "avg_selected_count_at_budget": round(mean(item.selected_count_at_budget for item in items), 3),
                    "macro_precision_at_budget": round(mean(item.precision_at_budget for item in items), 6),
                    "macro_recall_at_budget": round(mean(item.recall_at_budget for item in items), 6),
                    "macro_f1_at_budget": round(mean(item.f1_at_budget for item in items), 6),
                    "macro_mrr_at_budget": round(mean(item.mrr_at_budget for item in items), 6),
                    "macro_risk_weighted_recall_at_budget": round(mean(item.risk_weighted_recall_at_budget for item in items), 6),
                    "macro_ndcg_at_budget": round(mean(item.ndcg_at_budget for item in items), 6),
                    "avg_predicted_count": round(mean(item.predicted_count for item in items), 3),
                    "avg_true_count": round(mean(item.true_count for item in items), 3),
                }
            )
        return aggregated

    def _choose_operating_point(
        self,
        rows: Sequence[PredictorMetrics],
        *,
        min_candidate_reduction: float | None = None,
        min_selected_recall: float | None = None,
    ) -> Dict[str, Any]:
        min_candidate_reduction_value = self.min_candidate_reduction_target if min_candidate_reduction is None else min_candidate_reduction
        min_selected_recall_value = self.min_selected_recall_target if min_selected_recall is None else min_selected_recall
        eligible = [
            row for row in rows
            if row.candidate_reduction >= min_candidate_reduction_value and row.recall_at_budget >= min_selected_recall_value
        ]
        target_rows = eligible if eligible else list(rows)
        if not target_rows:
            return {}
        best = max(
            target_rows,
            key=lambda row: (
                row.f1_at_budget,
                row.recall_at_budget,
                row.ndcg_at_budget,
                row.mrr_at_budget,
                row.candidate_reduction,
            ),
        )
        return {
            "predictor": best.predictor,
            "cycle_index": best.cycle_index,
            "selected_precision": round(best.precision, 6),
            "selected_recall": round(best.recall, 6),
            "selected_f1": round(best.f1, 6),
            "precision_at_budget": round(best.precision_at_budget, 6),
            "recall_at_budget": round(best.recall_at_budget, 6),
            "f1_at_budget": round(best.f1_at_budget, 6),
            "candidate_precision": round(best.candidate_precision, 6),
            "candidate_recall": round(best.candidate_recall, 6),
            "candidate_f1": round(best.candidate_f1, 6),
            "ndcg_at_budget": round(best.ndcg_at_budget, 6),
            "mrr_at_budget": round(best.mrr_at_budget, 6),
            "candidate_reduction": round(best.candidate_reduction, 6),
            "metric_basis": {
                "objective": "budget_normalized_f1",
                "constraints": ["selected_recall", "candidate_reduction"],
            },
            "constraints": {
                "min_candidate_reduction": min_candidate_reduction_value,
                "min_selected_recall": min_selected_recall_value,
                "constraints_satisfied": bool(eligible),
            },
        }

    def _apply_operating_point(self, operating_point: Mapping[str, Any]) -> None:
        predictor_name = str(operating_point.get("predictor", ""))
        if "_t" not in predictor_name:
            return
        threshold_suffix = predictor_name.split("_t")[-1]
        if not threshold_suffix.isdigit():
            return
        threshold = int(threshold_suffix) / 100.0
        family = predictor_name.rsplit("_t", 1)[0]
        for predictor in self.predictors:
            if getattr(predictor, "name", "") == family and hasattr(predictor, "threshold"):
                predictor.threshold = threshold

    def _case_study_markdown(
        self,
        cycles: Sequence[CycleBenchmarkResult],
        artifacts_by_cycle: Mapping[int, Mapping[str, AgentRuntimeArtifact]],
        ground_truth_by_cycle: Mapping[int, Mapping[str, GroundTruthRecord]],
    ) -> str:
        lines: List[str] = []
        lines.append(f"# AI-Agent Impact Case Study: {self.system_label}")
        lines.append("")
        lines.append(
            "This case study evaluates change-impact prediction using full-suite behavioral ground truth, "
            "single-signal baselines, monolithic reasoning, the TRACE-SELECT agent team, and a LangGraph-compatible coordination runtime."
        )
        lines.append("")
        for cycle in cycles:
            lines.append(f"## Cycle {cycle.cycle_index}")
            lines.append("")
            changed_docs = ", ".join(cycle.changed_document_ids) if cycle.changed_document_ids else "none"
            lines.append(f"- Changed documents: {changed_docs}")
            lines.append(f"- Ground-truth impacted tests: {len(cycle.ground_truth_impacted_ids)}")
            metric_map = {metric.predictor: metric for metric in cycle.predictor_metrics}
            for predictor in ["retrieval_only", "semantic_only", "monolithic_fusion", "agent_consensus", "agent_graph", "agent_consensus_no_critic"]:
                metric = metric_map.get(predictor)
                if metric is None:
                    continue
                lines.append(
                    f"- {predictor}: precision={metric.precision:.3f}, recall={metric.recall:.3f}, f1={metric.f1:.3f}, recall@{self.budget_k}={metric.recall_at_budget:.3f}, ndcg@{self.budget_k}={metric.ndcg_at_budget:.3f}"
                )
            lines.append("")
            artifacts = artifacts_by_cycle.get(cycle.cycle_index, {})
            structural = set(
                artifacts.get(
                    "structural_cdm",
                    AgentRuntimeArtifact("empty", cycle.cycle_index, [], [], [], [], {}, {}, {}),
                ).selected_test_ids
            )
            agent = set(
                artifacts.get(
                    "agent_consensus",
                    AgentRuntimeArtifact("empty", cycle.cycle_index, [], [], [], [], {}, {}, {}),
                ).selected_test_ids
            )
            truth = set(cycle.ground_truth_impacted_ids)
            recovered = sorted((agent - structural) & truth)[:5]
            overselected = sorted((agent - truth))[:5]
            if recovered:
                lines.append(f"- Agent-only recovered impacted tests: {', '.join(recovered)}")
            if overselected:
                lines.append(f"- Agent-only false positives: {', '.join(overselected)}")
            transcript = artifacts.get("agent_consensus")
            if transcript is not None:
                lines.append("")
                lines.append("TRACE-SELECT coordinator message trace:")
                for message in transcript.messages[:8]:
                    lines.append(
                        f"- r{message.round_index} {message.sender} -> {message.receiver}: {message.message_type}"
                    )
            graph_transcript = artifacts.get("agent_graph")
            if graph_transcript is not None:
                lines.append("")
                lines.append("LangGraph node trace:")
                for node in graph_transcript.analysis.get("graph_nodes", [])[:6]:
                    lines.append(f"- {node.get('node')}: produced={node.get('produced', {})}")
            records = ground_truth_by_cycle.get(cycle.cycle_index, {})
            illustrative_ids = [test_id for test_id, record in records.items() if record.impacted][:3]
            if illustrative_ids:
                lines.append("")
                lines.append("Illustrative ground-truth reasons:")
                for test_id in illustrative_ids:
                    record = records[test_id]
                    lines.append(
                        f"- {test_id}: reasons={', '.join(record.reasons)}; answer_similarity={record.answer_similarity:.3f}; retrieval_overlap={record.retrieval_overlap:.3f}"
                    )
            lines.append("")
        return "\n".join(lines).strip() + "\n"

    def run(
        self,
        *,
        run_id: str,
        tests: Sequence[TestCase],
        cycle_selections: Sequence[BenchmarkCycleSelection],
        output_dir: Path,
    ) -> BenchmarkSummary:
        run_root = ensure_dir(output_dir / run_id)
        run_activity_log: Dict[str, Any] = {
            "run_id": run_id,
            "case_study_id": self.case_study_id,
            "system_label": self.system_label,
            "backend": self.backend,
            "model_version": self.model_version,
            "budget_k": self.budget_k,
            "budget_fraction": self.budget_fraction,
            "min_budget_k": self.min_budget_k,
            "min_selected_recall_target": self.min_selected_recall_target,
            "min_candidate_reduction_target": self.min_candidate_reduction_target,
            "replicates": self.ground_truth_config.replicates,
            "events": [],
        }
        self._append_activity(
            run_activity_log,
            level="info",
            event_type="benchmark_started",
            message="AI-Agent impact benchmark run started.",
            cycle_count=len(cycle_selections),
            output_dir=str(run_root),
        )
        snapshots: Dict[int, StableSuiteSnapshot] = {}
        fingerprints: Dict[int, Dict[str, DependencyFingerprint]] = {}
        monitor = DriftMonitor(self.config)
        for selection in cycle_selections:
            self._append_activity(
                run_activity_log,
                level="info",
                event_type="cycle_snapshot_started",
                message=f"Building stable-suite snapshot for cycle {selection.cycle_index}.",
                cycle_index=selection.cycle_index,
                corpus_path=str(selection.corpus_path),
                index_version=selection.index_version,
            )
            snapshot = self._run_cycle_snapshot(tests, selection)
            snapshots[selection.cycle_index] = snapshot
            fingerprints[selection.cycle_index] = self._fingerprints(selection)
            cycle_root = ensure_dir(run_root / f"cycle_{selection.cycle_index:02d}")
            save_json(cycle_root / "stable_suite_snapshot.json", snapshot.to_dict())
            self._append_activity(
                run_activity_log,
                level="info",
                event_type="cycle_snapshot_completed",
                message=f"Stable-suite snapshot generated for cycle {selection.cycle_index}.",
                cycle_index=selection.cycle_index,
                test_count=len(snapshot.tests),
            )

        cycle_results: List[CycleBenchmarkResult] = []
        metric_rows: List[PredictorMetrics] = []
        ablation_rows: List[PredictorMetrics] = []
        threshold_sweep_rows: List[PredictorMetrics] = []
        candidate_pool_rows: List[Dict[str, Any]] = []
        artifacts_by_cycle: Dict[int, Dict[str, AgentRuntimeArtifact]] = {}
        ground_truth_by_cycle: Dict[int, Dict[str, GroundTruthRecord]] = {}
        langgraph_feedback: Dict[str, Dict[str, float]] = {
            "false_negative_memory": {},
            "ablation_component_weights": {},
        }

        for selection in cycle_selections[1:]:
            previous = snapshots[selection.cycle_index - 1]
            current = snapshots[selection.cycle_index]
            previous_fps = fingerprints[selection.cycle_index - 1]
            current_fps = fingerprints[selection.cycle_index]
            all_events = monitor.compare_all(previous_fps, current_fps)
            detected_events = [event for event in all_events if event.drift_score >= self.config.drift_tau_delta]
            changed_docs = self._changed_document_ids(detected_events)
            truth_ids, truth_records = self._ground_truth(previous, current)
            ground_truth_by_cycle[selection.cycle_index] = truth_records

            cycle_root = ensure_dir(run_root / f"cycle_{selection.cycle_index:02d}")
            cycle_activity_log: Dict[str, Any] = {
                "run_id": run_id,
                "cycle_index": selection.cycle_index,
                "corpus_path": str(selection.corpus_path),
                "index_version": selection.index_version,
                "events": [],
            }
            self._append_activity(
                cycle_activity_log,
                level="info",
                event_type="cycle_analysis_started",
                message=f"Evaluating cycle {selection.cycle_index} impact predictions.",
                previous_cycle_index=selection.cycle_index - 1,
            )
            save_json(cycle_root / "detected_drift_events.json", [event.to_dict() for event in detected_events])
            save_json(
                cycle_root / "ground_truth_impact.json",
                {
                    "cycle_index": selection.cycle_index,
                    "changed_document_ids": changed_docs,
                    "impacted_test_ids": sorted(truth_ids),
                    "records": {test_id: record.to_dict() for test_id, record in truth_records.items()},
                },
            )
            save_json(
                cycle_root / "ground_truth_impacted_tests.json",
                {
                    "cycle_index": selection.cycle_index,
                    "changed_document_ids": changed_docs,
                    "impacted_test_ids": sorted(truth_ids),
                    "records": {test_id: record.to_dict() for test_id, record in truth_records.items() if record.impacted},
                },
            )
            self._append_activity(
                cycle_activity_log,
                level="info",
                event_type="ground_truth_built",
                message="Ground-truth impacted set computed from stable-suite deltas.",
                changed_document_count=len(changed_docs),
                impacted_test_count=len(truth_ids),
            )
            self._append_activity(
                run_activity_log,
                level="info",
                event_type="cycle_ground_truth_built",
                message=f"Cycle {selection.cycle_index} ground truth generated.",
                cycle_index=selection.cycle_index,
                changed_document_count=len(changed_docs),
                impacted_test_count=len(truth_ids),
            )

            context = ImpactAgentContext(
                tests=tests,
                drift_events=detected_events,
                changed_document_ids=set(changed_docs),
                previous_docs=read_text_files(Path(previous.corpus_path)),
                current_docs=read_text_files(Path(current.corpus_path)),
                cycle_index=selection.cycle_index,
                budget_k=self._adaptive_budget_k(tests, changed_docs),
            )
            save_json(
                cycle_root / "budget_decision.json",
                {
                    "cycle_index": selection.cycle_index,
                    "chosen_budget_k": context.budget_k,
                    "suite_size": len(tests),
                    "budget_fraction": self.budget_fraction,
                    "min_budget_k": self.min_budget_k,
                    "changed_document_count": len(changed_docs),
                },
            )
            self._append_activity(
                cycle_activity_log,
                level="info",
                event_type="adaptive_budget_computed",
                message="Adaptive budget computed for cycle.",
                adaptive_budget_k=context.budget_k,
                changed_document_count=len(changed_docs),
            )
            cycle_metrics: List[PredictorMetrics] = []
            artifacts: Dict[str, AgentRuntimeArtifact] = {}
            predictions_root = ensure_dir(cycle_root / "predictions")
            cycle_activity_root = ensure_dir(cycle_root / "activity_logs")
            cycle_agent_root = ensure_dir(cycle_activity_root / "agents")
            cycle_messages: List[Dict[str, Any]] = []
            for predictor in self.predictors:
                if hasattr(predictor, "budget_k"):
                    predictor.budget_k = context.budget_k or self.budget_k
                if hasattr(predictor, "predictor") and hasattr(getattr(predictor, "predictor"), "budget_k"):
                    predictor.predictor.budget_k = context.budget_k or self.budget_k
                self._configure_langgraph_predictor(predictor, langgraph_feedback)
                self._append_activity(
                    cycle_activity_log,
                    level="info",
                    event_type="predictor_started",
                    message=f"Running predictor {getattr(predictor, 'name', predictor.__class__.__name__)}.",
                    predictor=getattr(predictor, "name", predictor.__class__.__name__),
                )
                artifact = predictor.predict(context)
                artifacts[artifact.predictor_name] = artifact
                predictor_agent_root = ensure_dir(cycle_agent_root / artifact.predictor_name)
                save_json(predictor_agent_root / "message_communication_activity_log.json", [message.to_dict() for message in artifact.messages])
                cycle_messages.extend(
                    [
                        {
                            "timestamp": utc_timestamp(),
                            "cycle": selection.cycle_index,
                            "round": message.round_index,
                            "agent": message.sender,
                            "action": message.message_type,
                            "consumed": {"receiver": message.receiver},
                            "produced": {"payload_keys": sorted(message.payload.keys())},
                            "message_payload_summary": {"predictor": artifact.predictor_name, "receiver": message.receiver},
                            "severity": "info",
                            "predictor": artifact.predictor_name,
                            "message_index_in_cycle": len(cycle_messages) + offset + 1,
                            **message.to_dict(),
                        }
                        for offset, message in enumerate(artifact.messages)
                    ]
                )
                for agent_name, agent_payload in self._build_agent_activity_logs(artifact, context).items():
                    save_json(predictor_agent_root / f"{agent_name}_activity_log.json", agent_payload)
                metrics = self._evaluate_prediction(artifact.predictor_name, selection.cycle_index, tests, artifact, truth_ids, budget_k=context.budget_k)
                save_json(predictions_root / f"{artifact.predictor_name}.json", artifact.to_dict())
                cycle_metrics.append(metrics)
                metric_rows.append(metrics)
                candidate_pool_rows.append(
                    {
                        "cycle_index": selection.cycle_index,
                        "predictor": artifact.predictor_name,
                        "chosen_budget_k": context.budget_k,
                        "candidate_count": len(artifact.candidate_test_ids),
                        "ranked_count": len(artifact.ranked_test_ids),
                        "selected_count_at_budget": len(artifact.selected_test_ids_at_budget),
                        "candidate_ratio_of_suite": round(len(artifact.candidate_test_ids) / max(len(tests), 1), 6),
                    }
                )
                self._append_activity(
                    cycle_activity_log,
                    level="info",
                    event_type="predictor_completed",
                    message=f"Predictor {artifact.predictor_name} completed.",
                    predictor=artifact.predictor_name,
                    selected_test_count=len(artifact.selected_test_ids),
                    message_count=len(artifact.messages),
                    precision=round(metrics.precision, 6),
                    recall=round(metrics.recall, 6),
                    f1=round(metrics.f1, 6),
                )
                self._append_activity(
                    run_activity_log,
                    level="info",
                    event_type="predictor_completed",
                    message=f"Cycle {selection.cycle_index}: predictor {artifact.predictor_name} completed.",
                    cycle_index=selection.cycle_index,
                    predictor=artifact.predictor_name,
                    selected_test_count=len(artifact.selected_test_ids),
                    message_count=len(artifact.messages),
                )
            ablations_root = ensure_dir(cycle_root / "ablations")
            for predictor in self.ablation_predictors:
                if hasattr(predictor, "budget_k"):
                    predictor.budget_k = context.budget_k or self.budget_k
                artifact = predictor.predict(context)
                metrics = self._evaluate_prediction(artifact.predictor_name, selection.cycle_index, tests, artifact, truth_ids, budget_k=context.budget_k)
                save_json(ablations_root / f"{artifact.predictor_name}.json", artifact.to_dict())
                ablation_rows.append(metrics)
                candidate_pool_rows.append(
                    {
                        "cycle_index": selection.cycle_index,
                        "predictor": artifact.predictor_name,
                        "chosen_budget_k": context.budget_k,
                        "candidate_count": len(artifact.candidate_test_ids),
                        "ranked_count": len(artifact.ranked_test_ids),
                        "selected_count_at_budget": len(artifact.selected_test_ids_at_budget),
                        "candidate_ratio_of_suite": round(len(artifact.candidate_test_ids) / max(len(tests), 1), 6),
                    }
                )
            threshold_sweep_root = ensure_dir(cycle_root / "threshold_sweep")
            for predictor in self.threshold_sweep_predictors:
                if hasattr(predictor, "budget_k"):
                    predictor.budget_k = context.budget_k or self.budget_k
                self._configure_langgraph_predictor(predictor, langgraph_feedback)
                artifact = predictor.predict(context)
                metrics = self._evaluate_prediction(artifact.predictor_name, selection.cycle_index, tests, artifact, truth_ids, budget_k=context.budget_k)
                threshold_sweep_rows.append(metrics)
                save_json(threshold_sweep_root / f"{artifact.predictor_name}.json", artifact.to_dict())
            cycle_sweep_rows = [row for row in threshold_sweep_rows if row.cycle_index == selection.cycle_index]
            save_csv(threshold_sweep_root / "metrics.csv", [row.to_dict() for row in cycle_sweep_rows])
            cycle_operating_point = self._choose_operating_point(cycle_sweep_rows)
            save_json(
                threshold_sweep_root / "selected_operating_point.json",
                cycle_operating_point,
            )
            self._apply_operating_point(cycle_operating_point)
            primary_artifact = artifacts.get("agent_consensus")
            cycle_ablation_rows = [metric for metric in ablation_rows if metric.cycle_index == selection.cycle_index]
            langgraph_feedback = self._build_langgraph_feedback(
                tests=tests,
                prior_memory=langgraph_feedback.get("false_negative_memory", {}),
                primary_artifact=primary_artifact,
                truth_ids=truth_ids,
                truth_records=truth_records,
                cycle_ablation_metrics=cycle_ablation_rows,
                cycle_metrics=cycle_metrics,
            )
            save_json(
                cycle_root / "langgraph_feedback.json",
                {
                    "cycle_index": selection.cycle_index,
                    "next_cycle_false_negative_memory": langgraph_feedback["false_negative_memory"],
                    "next_cycle_ablation_component_weights": langgraph_feedback["ablation_component_weights"],
                },
            )
            jsonl_events_by_agent: Dict[str, List[Dict[str, Any]]] = {
                "drift_evidence_agent": [],
                "structural_impact_agent": [],
                "direct_document_agent": [],
                "semantic_link_agent": [],
                "retrieval_sensitivity_agent": [],
                "risk_context_agent": [],
                "critic_agent": [],
                "coordinator": [],
            }
            if primary_artifact is not None:
                for message in primary_artifact.messages:
                    event = {
                        "timestamp": utc_timestamp(),
                        "cycle": selection.cycle_index,
                        "round": message.round_index,
                        "agent": message.sender,
                        "action": message.message_type,
                        "consumed": {"receiver": message.receiver},
                        "produced": {"payload_keys": sorted(message.payload.keys())},
                        "message_payload_summary": {"sender": message.sender, "receiver": message.receiver, "message_type": message.message_type},
                        "severity": "info",
                    }
                    if message.sender in jsonl_events_by_agent:
                        jsonl_events_by_agent[message.sender].append(event)
            for agent_name, rows in jsonl_events_by_agent.items():
                self._save_jsonl(cycle_activity_root / f"{agent_name}.jsonl", rows)
            self._save_jsonl(cycle_activity_root / "message_communication_activity_log.jsonl", cycle_messages)
            benchmark_rows = [
                {
                    "timestamp": event["timestamp_utc"],
                    "cycle": selection.cycle_index,
                    "round": event.get("event_index", 0),
                    "agent": "benchmark",
                    "action": event["event_type"],
                    "consumed": {},
                    "produced": event.get("details", {}),
                    "message_payload_summary": event["message"],
                    "severity": event["level"],
                }
                for event in cycle_activity_log.get("events", [])
            ]
            self._save_jsonl(cycle_activity_root / "benchmark_activity_log.jsonl", benchmark_rows)
            save_json(cycle_activity_root / "message_communication_activity_log.json", cycle_messages)
            if primary_artifact is not None:
                fn_ids = sorted(truth_ids - set(primary_artifact.selected_test_ids))
                fn_rows: List[Dict[str, Any]] = []
                for test_id in fn_ids:
                    fn_rows.append(
                        {
                            "test_id": test_id,
                            "structural_score": round(primary_artifact.component_scores.get("structural_impact_agent", {}).get(test_id, 0.0), 6),
                            "direct_document_score": round(primary_artifact.component_scores.get("direct_document_agent", {}).get(test_id, 0.0), 6),
                            "semantic_score": round(primary_artifact.component_scores.get("semantic_link_agent", {}).get(test_id, 0.0), 6),
                            "retrieval_score": round(primary_artifact.component_scores.get("retrieval_sensitivity_agent", {}).get(test_id, 0.0), 6),
                            "risk_score": round(primary_artifact.component_scores.get("risk_context_agent", {}).get(test_id, 0.0), 6),
                            "provisional_consensus": round(
                                primary_artifact.explanations.get(test_id, {}).get("critic_agent", {}).get("provisional", primary_artifact.per_test_scores.get(test_id, 0.0)),
                                6,
                            ),
                            "critic_adjustment": round(primary_artifact.explanations.get(test_id, {}).get("critic_agent", {}).get("adjustment", 0.0), 6),
                            "final_score": round(primary_artifact.per_test_scores.get(test_id, 0.0), 6),
                            "ground_truth_reasons": truth_records.get(test_id).reasons if truth_records.get(test_id) else [],
                        }
                    )
                save_json(cycle_root / "false_negative_analysis.json", {"cycle_index": selection.cycle_index, "false_negative_count": len(fn_rows), "items": fn_rows})
            artifacts_by_cycle[selection.cycle_index] = artifacts
            save_csv(cycle_root / "predictor_metrics.csv", [metric.to_dict() for metric in cycle_metrics])
            save_csv(cycle_root / "ablation_metrics.csv", [metric.to_dict() for metric in ablation_rows if metric.cycle_index == selection.cycle_index])
            save_csv(cycle_root / "candidate_pool_stats.csv", [row for row in candidate_pool_rows if row["cycle_index"] == selection.cycle_index])
            self._append_activity(
                cycle_activity_log,
                level="info",
                event_type="cycle_analysis_completed",
                message=f"Cycle {selection.cycle_index} completed.",
                predictor_count=len(cycle_metrics),
                ablation_count=len([metric for metric in ablation_rows if metric.cycle_index == selection.cycle_index]),
                communication_message_count=len(cycle_messages),
            )
            save_json(cycle_root / "activity_logs" / "main_activity_log.json", cycle_activity_log)
            cycle_results.append(
                CycleBenchmarkResult(
                    cycle_index=selection.cycle_index,
                    corpus_path=str(selection.corpus_path),
                    index_version=selection.index_version,
                    changed_document_ids=changed_docs,
                    ground_truth_impacted_ids=sorted(truth_ids),
                    predictor_metrics=cycle_metrics,
                )
            )

        aggregate = self._aggregate(metric_rows)
        ablation_aggregate = self._aggregate(ablation_rows)
        case_study = self._case_study_markdown(cycle_results, artifacts_by_cycle, ground_truth_by_cycle)
        summary = BenchmarkSummary(
            run_id=run_id,
            cycles=cycle_results,
            aggregate_metrics=aggregate,
            ablation_metrics=ablation_aggregate,
            case_study_markdown=case_study,
            case_study_id=self.case_study_id,
            system_label=self.system_label,
        )
        save_json(run_root / "benchmark_summary.json", summary.to_dict())
        save_csv(run_root / "aggregate_metrics.csv", aggregate)
        save_csv(run_root / "ablation_metrics.csv", ablation_aggregate)
        save_csv(run_root / "per_cycle_metrics.csv", [row.to_dict() for row in metric_rows])
        save_csv(run_root / "per_cycle_ablation_metrics.csv", [row.to_dict() for row in ablation_rows])
        save_csv(run_root / "threshold_sweep_metrics.csv", [row.to_dict() for row in threshold_sweep_rows])
        save_csv(run_root / "per_cycle_candidate_pool_stats.csv", candidate_pool_rows)
        save_json(run_root / "selected_operating_point.json", self._choose_operating_point(threshold_sweep_rows))
        (run_root / "case_study.md").write_text(case_study, encoding="utf-8")
        text_summary = [
            "AI-Agent impact benchmark summary",
            f"Run id: {run_id}",
            f"Budget projection top-k: {self.budget_k}",
            f"Replicates per cycle: {self.ground_truth_config.replicates}",
            "",
        ]
        for row in aggregate:
            text_summary.append(
                f"{row['predictor']}: macro_f1={row['macro_f1']:.3f}, macro_recall={row['macro_recall']:.3f}, macro_precision={row['macro_precision']:.3f}, macro_f1@{self.budget_k}={row['macro_f1_at_budget']:.3f}, macro_recall@{self.budget_k}={row['macro_recall_at_budget']:.3f}"
            )
        (run_root / "paper_summary.txt").write_text("\n".join(text_summary) + "\n", encoding="utf-8")
        self._append_activity(
            run_activity_log,
            level="info",
            event_type="benchmark_completed",
            message="AI-Agent impact benchmark run completed.",
            cycle_result_count=len(cycle_results),
            aggregate_predictor_count=len(aggregate),
            ablation_predictor_count=len(ablation_aggregate),
        )
        save_json(run_root / "main_activity_log.json", run_activity_log)
        return summary


