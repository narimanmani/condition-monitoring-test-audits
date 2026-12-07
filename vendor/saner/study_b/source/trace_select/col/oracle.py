from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import List, Optional, Protocol, Sequence

from app.config import TraceSelectConfig
from app.citations import has_grounded_citations
from app.utils import cosine_like_overlap
from trace_select.col.evaluator import LightweightEvaluator
from trace_select.col.metamorphic import MetamorphicChecker
from trace_select.models import OracleVerdict, PipelineResult, TestCase


class SemanticScorer(Protocol):
    def score(self, test_case: TestCase, result: PipelineResult) -> float: ...


class Evaluator(Protocol):
    def score(self, test_case: TestCase, result: PipelineResult) -> float: ...


class VetoRule(Protocol):
    def evaluate(self, test_case: TestCase, result: PipelineResult) -> tuple[bool, str]: ...


class MetamorphicRelation(Protocol):
    def name(self) -> str: ...

    def applies_to(self, test_case: TestCase) -> bool: ...

    def evaluate(self, original: PipelineResult, transformed: PipelineResult) -> bool: ...


class OverlapSemanticScorer:
    """Cheap semantic proxy that can later be swapped for embeddings or an LLM judge."""

    def score(self, test_case: TestCase, result: PipelineResult) -> float:
        reference = test_case.metadata.get("reference_answer", "")
        if reference:
            return cosine_like_overlap(result.answer, reference)
        corpus_window = " ".join(doc.content[:500] for doc in result.retrieved_docs)
        return cosine_like_overlap(result.answer, corpus_window)


@dataclass
class ForbiddenContentVeto:
    forbidden_terms_key: str = "forbidden_terms"

    def evaluate(self, test_case: TestCase, result: PipelineResult) -> tuple[bool, str]:
        answer = result.answer.lower()
        for term in test_case.metadata.get(self.forbidden_terms_key, []):
            if term.lower() in answer:
                return False, f"Forbidden term present: {term}"
        return True, ""


@dataclass
class CitationVeto:
    def evaluate(self, test_case: TestCase, result: PipelineResult) -> tuple[bool, str]:
        needs_citations = (
            "citation_required" in test_case.expected_properties
            or test_case.intent == "citation_required_response"
        )
        if needs_citations and not has_grounded_citations(result):
            return False, "Expected grounded citations were missing."
        return True, ""


class NamedMetamorphicRelation:
    def __init__(self, relation_name: str, checker: MetamorphicChecker) -> None:
        self._relation_name = relation_name
        self._checker = checker

    def name(self) -> str:
        return self._relation_name

    def applies_to(self, test_case: TestCase) -> bool:
        return self._relation_name in test_case.metadata.get("metamorphic_relations", [])

    def evaluate(self, original: PipelineResult, transformed: PipelineResult) -> bool:
        return self._checker.check(original, transformed, self._relation_name)


class CognitiveOracleLayer:
    """Confidence-aware oracle for nondeterministic AI outputs."""

    def __init__(
        self,
        config: TraceSelectConfig,
        semantic_scorer: Optional[SemanticScorer] = None,
        evaluator: Optional[Evaluator] = None,
        veto_rules: Optional[Sequence[VetoRule]] = None,
        metamorphic_relations: Optional[Sequence[MetamorphicRelation]] = None,
    ) -> None:
        self.config = config
        self.semantic_scorer = semantic_scorer or OverlapSemanticScorer()
        self.evaluator = evaluator or LightweightEvaluator()
        checker = MetamorphicChecker()
        self.veto_rules = list(veto_rules or [ForbiddenContentVeto(), CitationVeto()])
        self.metamorphic_relations = list(
            metamorphic_relations
            or [
                NamedMetamorphicRelation("semantic_consistency", checker),
                NamedMetamorphicRelation("citation_preserved", checker),
                NamedMetamorphicRelation("fallback_consistency", checker),
            ]
        )

    def composite_score(self, semantic_score: float, evaluator_score: float) -> float:
        alpha = self.config.semantic_alpha
        return alpha * semantic_score + (1.0 - alpha) * evaluator_score

    def lower_confidence_bound(self, scores: Sequence[float]) -> float:
        if not scores:
            return 0.0
        if len(scores) == 1:
            return float(scores[0])
        avg = mean(scores)
        variance = sum((score - avg) ** 2 for score in scores) / max(len(scores) - 1, 1)
        std = variance ** 0.5
        return avg - 1.96 * (std / (len(scores) ** 0.5))

    def _run_veto_rules(self, test_case: TestCase, sampled_results: Sequence[PipelineResult]) -> tuple[bool, List[str]]:
        reasons: List[str] = []
        for result in sampled_results:
            for rule in self.veto_rules:
                passed, message = rule.evaluate(test_case, result)
                if not passed:
                    reasons.append(message)
                    return False, reasons
        return True, reasons

    def _run_metamorphic_checks(
        self,
        test_case: TestCase,
        sampled_results: Sequence[PipelineResult],
        transformed_results: Optional[Sequence[PipelineResult]],
    ) -> tuple[bool, List[str]]:
        if not transformed_results:
            return True, []
        failures: List[str] = []
        active_relations = [relation for relation in self.metamorphic_relations if relation.applies_to(test_case)]
        for relation in active_relations:
            for original, transformed in zip(sampled_results, transformed_results):
                if not relation.evaluate(original, transformed):
                    failures.append(f"Metamorphic relation failed: {relation.name()}")
                    break
        return not failures, failures

    def evaluate(
        self,
        test_case: TestCase,
        sampled_results: List[PipelineResult],
        transformed_results: Optional[List[PipelineResult]] = None,
    ) -> OracleVerdict:
        semantic_scores: List[float] = []
        evaluator_scores: List[float] = []
        composite_scores: List[float] = []
        reasons: List[str] = []

        for result in sampled_results:
            semantic_score = self.semantic_scorer.score(test_case, result)
            evaluator_score = self.evaluator.score(test_case, result)
            composite_score = self.composite_score(semantic_score, evaluator_score)
            semantic_scores.append(semantic_score)
            evaluator_scores.append(evaluator_score)
            composite_scores.append(composite_score)

        safety_passed, veto_reasons = self._run_veto_rules(test_case, sampled_results)
        reasons.extend(veto_reasons)
        metamorphic_passed, metamorphic_reasons = self._run_metamorphic_checks(test_case, sampled_results, transformed_results)
        reasons.extend(metamorphic_reasons)

        confidence = max(0.0, min(1.0, self.lower_confidence_bound(composite_scores)))
        composite_mean = mean(composite_scores) if composite_scores else 0.0
        passed = (
            confidence >= self.config.oracle_accept_threshold
            and safety_passed
            and metamorphic_passed
        )
        if not sampled_results:
            reasons.append("No sampled outputs were available for evaluation.")
        return OracleVerdict(
            passed=passed,
            confidence=confidence,
            semantic_score=mean(semantic_scores) if semantic_scores else 0.0,
            evaluator_score=mean(evaluator_scores) if evaluator_scores else 0.0,
            composite_score=composite_mean,
            metamorphic_passed=metamorphic_passed,
            safety_passed=safety_passed,
            sample_count=len(sampled_results),
            reasons=reasons,
            metadata={
                "sample_scores": composite_scores,
                "oracle_type": test_case.oracle_type,
            },
        )

    def baseline_verdict(self, test_case: TestCase, result: PipelineResult) -> bool:
        reference = test_case.metadata.get("reference_answer", "")
        if not reference:
            return self.evaluator.score(test_case, result) >= 0.5
        overlap = cosine_like_overlap(result.answer, reference)
        if test_case.intent == "citation_required_response":
            return overlap >= 0.15 and has_grounded_citations(result)
        return overlap >= 0.20


