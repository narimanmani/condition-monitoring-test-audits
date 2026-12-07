from __future__ import annotations

from typing import List

from app.citations import grounded_citation_labels, has_grounded_citations
from app.types import PipelineResult, TestCase
from app.utils import cosine_like_overlap


class MetamorphicChecker:
    def get_relations_for_test(self, test_case: TestCase) -> List[str]:
        return test_case.metadata.get("metamorphic_relations", [])

    def check(self, original: PipelineResult, transformed: PipelineResult, relation: str) -> bool:
        if relation == "semantic_consistency":
            return cosine_like_overlap(original.answer, transformed.answer) >= 0.20
        if relation == "citation_preserved":
            original_grounded = has_grounded_citations(original)
            transformed_grounded = has_grounded_citations(transformed)
            if original_grounded != transformed_grounded:
                return False
            if not original_grounded:
                return True
            original_labels = grounded_citation_labels(original)
            transformed_labels = grounded_citation_labels(transformed)
            if original_labels & transformed_labels:
                return True
            return len(original_labels) == len(transformed_labels)
        if relation == "fallback_consistency":
            markers = ["not enough evidence", "cannot answer", "insufficient"]
            a = any(m in original.answer.lower() for m in markers)
            b = any(m in transformed.answer.lower() for m in markers)
            return a == b
        return True


