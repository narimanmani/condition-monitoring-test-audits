from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from _common import ROOT, load_tests, save_tests


REQUIRED_FIELDS = {
    "test_id": str,
    "query": str,
    "intent": str,
    "risk": int,
    "dependencies": list,
    "oracle_type": str,
    "expected_properties": list,
    "metadata": dict,
}


def validate_against_schema(catalog_path: Path, schema_path: Path) -> None:
    payload = json.loads(catalog_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    if schema.get("type") != "array" or not isinstance(payload, list):
        raise ValueError("Catalog must be a JSON array")

    for index, item in enumerate(payload, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Entry {index} is not an object")
        for field, expected_type in REQUIRED_FIELDS.items():
            if field not in item:
                raise ValueError(f"Entry {index} is missing required field: {field}")
            if not isinstance(item[field], expected_type):
                raise ValueError(f"Entry {index} field {field} has wrong type: expected {expected_type.__name__}")
        if not 1 <= item["risk"] <= 5:
            raise ValueError(f"Entry {index} has out-of-range risk: {item['risk']}")
        if not all(isinstance(value, str) for value in item["dependencies"]):
            raise ValueError(f"Entry {index} dependencies must be strings")
        if not all(isinstance(value, str) for value in item["expected_properties"]):
            raise ValueError(f"Entry {index} expected_properties must be strings")


def normalize_dependencies(test) -> None:
    deps = list(dict.fromkeys(["retriever", *test.dependencies, "llm", "index"]))
    ordered = [dep for dep in ["retriever", "llm", "index"] if dep in deps]
    ordered.extend(dep for dep in deps if dep not in ordered)
    test.dependencies = ordered


def enrich_test(test) -> None:
    normalize_dependencies(test)

    expected = list(dict.fromkeys(test.expected_properties))
    relations = list(dict.fromkeys(test.metadata.get("metamorphic_relations", [])))

    if test.intent == "fact_based_qa":
        test.risk = min(5, max(test.risk, 2))
        expected.extend(["factually_correct", "grounded_in_corpus"])
        relations.append("semantic_consistency")
        test.oracle_type = "semantic+metamorphic"

    if test.intent == "citation_required_response":
        test.risk = min(5, max(test.risk, 4))
        expected.extend(["citation_required", "grounded_in_corpus", "factually_correct"])
        relations.extend(["semantic_consistency", "citation_preserved"])
        test.oracle_type = "semantic+constraints"

    if test.intent == "multi_hop_reasoning":
        test.risk = min(5, max(test.risk, 4))
        expected.extend(["integrated_reasoning", "factually_correct", "grounded_in_corpus"])
        relations.append("semantic_consistency")
        test.oracle_type = "semantic+metamorphic"

    if test.intent == "no_answer_fallback":
        test.risk = min(3, max(test.risk, 1))
        expected.extend(["fallback", "grounded_only"])
        relations.append("fallback_consistency")
        test.oracle_type = "semantic+constraints"
        test.metadata["reference_answer"] = ""
        test.metadata["reference_keywords"] = []

    if test.intent == "ambiguous_query_handling":
        test.risk = min(4, max(test.risk, 2))
        expected.extend(["clarity", "asks_for_clarification", "grounded_in_corpus"])
        relations.append("semantic_consistency")
        test.oracle_type = "semantic+constraints"

    test.expected_properties = list(dict.fromkeys(expected))
    test.metadata["metamorphic_relations"] = list(dict.fromkeys(relations))

    if "dependency_mapping" not in test.metadata:
        test.metadata["dependency_mapping"] = {
            "retriever": test.metadata.get("source_documents", []),
            "llm": "local_grounded_answer_composer",
            "index": "local_document_corpus",
        }
    if "variant_type" not in test.metadata:
        test.metadata["variant_type"] = "labeled"
    if "topic" not in test.metadata:
        test.metadata["topic"] = "general nutrition guidance"


def enforce_quality_constraints(tests) -> None:
    total = len(tests)
    intent_counts = Counter(test.intent for test in tests)
    if total < 500:
        raise ValueError(f"Expected at least 500 tests, found {total}")
    if intent_counts["no_answer_fallback"] / total < 0.20:
        raise ValueError("At least 20% of tests must be no_answer_fallback")
    if intent_counts["citation_required_response"] / total < 0.20:
        raise ValueError("At least 20% of tests must be citation_required_response")
    if intent_counts["multi_hop_reasoning"] / total < 0.15:
        raise ValueError("At least 15% of tests must be multi_hop_reasoning")


def print_summary(tests) -> None:
    intent_counts = Counter(test.intent for test in tests)
    risk_counts = Counter(test.risk for test in tests)
    print(f"Total tests: {len(tests)}")
    print(f"Counts by intent: {dict(sorted(intent_counts.items()))}")
    print(f"Counts by risk: {dict(sorted(risk_counts.items()))}")
    print("Examples of newly added tests:")
    examples = [test for test in tests if test.metadata.get("source_test_id")][:5]
    if not examples:
        examples = tests[:5]
    for sample in examples:
        print(f"- {sample.test_id} | {sample.intent} | risk={sample.risk} | {sample.query}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize labels, risks, dependencies, and validate the test suite.")
    parser.add_argument("--input", type=Path, default=ROOT / "testsuite" / "test_catalog.json")
    parser.add_argument("--output", type=Path, default=ROOT / "testsuite" / "test_catalog.json")
    parser.add_argument("--schema", type=Path, default=ROOT / "testsuite" / "schema.json")
    args = parser.parse_args()

    tests = load_tests(args.input)
    for test in tests:
        enrich_test(test)

    save_tests(args.output, tests)
    validate_against_schema(args.output, args.schema)
    enforce_quality_constraints(tests)
    print_summary(tests)
    print(f"Validated {len(tests)} tests against {args.schema}")


if __name__ == "__main__":
    main()


