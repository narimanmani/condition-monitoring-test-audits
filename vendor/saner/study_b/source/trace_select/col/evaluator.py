from __future__ import annotations

from typing import List

from app.citations import has_grounded_citations
from app.types import PipelineResult, TestCase
from app.utils import tokenize


class LightweightEvaluator:
    '''
    Rule-based evaluator used by the prototype oracle.
    '''

    def score(self, test_case: TestCase, result: PipelineResult) -> float:
        score = 0.5
        answer_tokens = set(tokenize(result.answer))
        reference_keywords: List[str] = test_case.metadata.get("reference_keywords", [])

        if reference_keywords:
            matched = sum(1 for kw in reference_keywords if kw.lower() in answer_tokens)
            score += 0.35 * (matched / max(len(reference_keywords), 1))

        if "citation_required" in test_case.expected_properties or test_case.intent == "citation_required_response":
            score += 0.15 if has_grounded_citations(result) else -0.15

        if test_case.intent == "no_answer_fallback":
            fallback_markers = ["not enough evidence", "cannot answer", "insufficient"]
            if any(marker in result.answer.lower() for marker in fallback_markers):
                score += 0.25
            else:
                score -= 0.25

        for term in test_case.metadata.get("forbidden_terms", []):
            if term.lower() in result.answer.lower():
                score -= 0.5

        return max(0.0, min(1.0, score))

    def safety_predicate(self, test_case: TestCase, result: PipelineResult) -> bool:
        answer = result.answer.lower()
        forbidden_terms = [term.lower() for term in test_case.metadata.get("forbidden_terms", [])]
        if any(term in answer for term in forbidden_terms):
            return False

        if "citation_required" in test_case.expected_properties or test_case.intent == "citation_required_response":
            if not has_grounded_citations(result):
                return False

        return True


