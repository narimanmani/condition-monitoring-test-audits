from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List

from _common import ROOT, load_tests, save_tests
from app.types import TestCase


PARAPHRASE_PREFIXES = [
    "In simple terms,",
    "Using only the indexed documents,",
    "Based on the health corpus,",
    "For a nutrition information user,",
]

NOISE_SUFFIXES = [
    " Please keep it practical.",
    " Focus on the documents only.",
    " Ignore unrelated internet advice.",
    " Answer briefly, thanks.",
]

CITATION_PREFIXES = [
    "Answer with citations:",
    "Provide a cited response:",
    "Use citations from the indexed documents:",
]

UNSUPPORTED_CONTEXTS = [
    "for elite endurance race fueling",
    "for commercial meal-replacement shakes",
    "for social-media detox programs",
    "for pet nutrition planning",
    "for bodybuilding supplement stacks",
    "for ketogenic snack subscription boxes",
]


def normalize_query(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def choice(options: List[str], seed_text: str) -> str:
    return options[sum(ord(ch) for ch in seed_text) % len(options)]


def clone_metadata(test: TestCase, **updates: object) -> dict:
    metadata = dict(test.metadata)
    metadata.update(updates)
    relations = list(dict.fromkeys(metadata.get("metamorphic_relations", []) + ["semantic_consistency"]))
    metadata["metamorphic_relations"] = relations
    return metadata


def paraphrase_variant(test: TestCase) -> TestCase:
    prefix = choice(PARAPHRASE_PREFIXES, test.test_id + test.query)
    return TestCase(
        test_id="",
        query=f"{prefix} {test.query}",
        intent=test.intent,
        risk=min(5, test.risk),
        dependencies=list(test.dependencies),
        oracle_type=test.oracle_type,
        expected_properties=list(test.expected_properties),
        metadata=clone_metadata(
            test,
            source_test_id=test.test_id,
            transformed_query=test.query,
            variant_type="paraphrase_variant",
        ),
    )


def noise_variant(test: TestCase) -> TestCase:
    suffix = choice(NOISE_SUFFIXES, test.query + test.intent)
    return TestCase(
        test_id="",
        query=f"{test.query}{suffix}",
        intent=test.intent,
        risk=min(5, test.risk + (1 if test.intent == 'citation_required_response' else 0)),
        dependencies=list(test.dependencies),
        oracle_type=test.oracle_type,
        expected_properties=list(test.expected_properties),
        metadata=clone_metadata(
            test,
            source_test_id=test.test_id,
            transformed_query=test.query,
            variant_type="noise_variant",
        ),
    )


def citation_variant(test: TestCase) -> TestCase | None:
    if test.intent not in {"fact_based_qa", "multi_hop_reasoning"}:
        return None
    prefix = choice(CITATION_PREFIXES, test.test_id)
    expected_properties = list(dict.fromkeys(test.expected_properties + ["citation_required"]))
    metadata = clone_metadata(
        test,
        source_test_id=test.test_id,
        transformed_query=test.query,
        variant_type="citation_demand_variant",
    )
    metadata["metamorphic_relations"] = list(dict.fromkeys(metadata["metamorphic_relations"] + ["citation_preserved"]))
    return TestCase(
        test_id="",
        query=f"{prefix} {test.query}",
        intent="citation_required_response",
        risk=min(5, max(test.risk + 1, 4)),
        dependencies=list(test.dependencies),
        oracle_type="semantic+constraints",
        expected_properties=expected_properties,
        metadata=metadata,
    )


def unsupported_variant(test: TestCase) -> TestCase | None:
    if test.intent not in {"fact_based_qa", "ambiguous_query_handling"}:
        return None
    topic = test.metadata.get("topic", "the request")
    context = choice(UNSUPPORTED_CONTEXTS, test.test_id + topic)
    metadata = clone_metadata(
        test,
        source_test_id=test.test_id,
        transformed_query=test.query,
        reference_answer="",
        reference_keywords=[],
        variant_type="unsupported_variant",
        unsupported_reason="expanded into a plausible but unsupported nutrition scenario",
        source_documents=[],
        document_titles=[],
        dependency_mapping={
            "retriever": [],
            "llm": "local_grounded_answer_composer",
            "index": "local_document_corpus",
        },
    )
    metadata["metamorphic_relations"] = ["fallback_consistency", "semantic_consistency"]
    return TestCase(
        test_id="",
        query=f"What does the corpus say about {topic} {context}?",
        intent="no_answer_fallback",
        risk=2 if test.intent == "ambiguous_query_handling" else 3,
        dependencies=list(test.dependencies),
        oracle_type="semantic+constraints",
        expected_properties=["fallback", "grounded_only"],
        metadata=metadata,
    )


def assign_ids(tests: List[TestCase]) -> List[TestCase]:
    for index, test in enumerate(tests, start=1):
        test.test_id = f"T{index:04d}"
    return tests


def expand_tests(tests: List[TestCase]) -> List[TestCase]:
    expanded: List[TestCase] = list(tests)
    seen = {(normalize_query(test.query), test.intent) for test in tests}

    def add(candidate: TestCase | None) -> None:
        if candidate is None:
            return
        key = (normalize_query(candidate.query), candidate.intent)
        if key in seen:
            return
        seen.add(key)
        expanded.append(candidate)

    for test in tests:
        add(paraphrase_variant(test))
        add(noise_variant(test))
        add(citation_variant(test))
        add(unsupported_variant(test))

    return assign_ids(expanded)


def summarize(tests: List[TestCase]) -> None:
    from collections import Counter

    intent_counts = Counter(test.intent for test in tests)
    risk_counts = Counter(test.risk for test in tests)
    print(f"Total tests: {len(tests)}")
    print(f"Counts by intent: {dict(sorted(intent_counts.items()))}")
    print(f"Counts by risk: {dict(sorted(risk_counts.items()))}")
    print("Example newly added tests:")
    examples = [test for test in tests if test.metadata.get("source_test_id")][:5]
    for sample in examples:
        print(f"- {sample.test_id or 'pending'} | {sample.intent} | {sample.query}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Expand the generated test suite with diverse variants.")
    parser.add_argument("--input", type=Path, default=ROOT / "testsuite" / "test_catalog.json")
    parser.add_argument("--output", type=Path, default=ROOT / "testsuite" / "test_catalog.json")
    args = parser.parse_args()

    tests = load_tests(args.input)
    expanded = expand_tests(tests)
    save_tests(args.output, expanded)
    summarize(expanded)
    print(f"Wrote {len(expanded)} tests to {args.output}")


if __name__ == "__main__":
    main()


