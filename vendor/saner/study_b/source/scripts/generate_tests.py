from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Iterable, List

from _common import ROOT, save_tests
from app.types import TestCase
from app.utils import keyword_counts, read_text_files, sentence_split


GENERAL_DOC_HINTS = {
    "dietary_guidelines_2020_2025",
    "cdc_healthy_eating_benefits_adult",
    "cdc_nutrition_young_people",
    "cdc_sodium_dietary_guidelines",
    "cdc_strategies_fruits_vegetables",
}

UNSUPPORTED_TOPICS = [
    "intermittent fasting schedules for office workers",
    "sports drink formulas for marathon runners",
    "creatine loading plans for recreational athletes",
    "meal timing for strength-training recovery",
    "protein powder selection for bodybuilding",
    "kombucha intake for digestive wellness",
    "probiotic supplement brands for travel",
    "collagen peptides for skin care nutrition",
    "electrolyte tablets for long-distance cycling",
    "keto meal plans for busy parents",
    "vegan omega-3 algae oil comparisons",
    "caffeine strategies for overnight shift workers",
    "gluten-free menu planning for restaurant dining",
    "plant-based meat alternatives for toddlers",
    "smoothie cleanses for rapid detox",
    "personalized macros for smartphone fitness apps",
    "supplement stacks for healthy aging influencers",
    "hydration gels for triathlon training",
    "fermented foods for microbiome resets",
    "adaptogen powders for workplace stress eating",
    "meal-replacement shakes for hiking trips",
    "low-carb snack kits for air travel",
    "high-protein dessert products for gym members",
    "nutrition guidance for pet food formulations",
]


@dataclass(frozen=True)
class DocProfile:
    doc_id: str
    title: str
    topic: str
    keywords: List[str]
    evidence_sentences: List[str]

    @property
    def reference_answer(self) -> str:
        return " ".join(self.evidence_sentences[:3])[:900]

    @property
    def is_general(self) -> bool:
        return self.doc_id in GENERAL_DOC_HINTS


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_title(doc_id: str, text: str) -> str:
    match = re.search(r"Title:\s*(.+?)(?:\s+Source:|$)", text, flags=re.IGNORECASE | re.DOTALL)
    if match:
        return normalize_whitespace(match.group(1))
    return doc_id.replace("_", " ").title()


def topic_from_title(doc_id: str, title: str) -> str:
    if doc_id.endswith("_consumer"):
        return doc_id.replace("_consumer", "").replace("_", " ")
    cleaned = title
    for suffix in [
        "Fact Sheet for Consumers",
        "(Adult Infographic)",
        "The CDC Guide to",
        "Get the Facts:",
    ]:
        cleaned = cleaned.replace(suffix, "")
    cleaned = cleaned.replace("  ", " ").strip(" :-")
    return normalize_whitespace(cleaned).lower()


def evidence_sentences(text: str) -> List[str]:
    sentences = []
    for sentence in sentence_split(text):
        lowered = sentence.lower()
        if lowered.startswith("title:") or lowered.startswith("government material"):
            continue
        if "license note" in lowered or lowered.startswith("source:"):
            continue
        sentences.append(sentence)
    return sentences[:8]


def load_profiles(docs_dir: Path) -> List[DocProfile]:
    profiles: List[DocProfile] = []
    for doc_id, text in read_text_files(docs_dir).items():
        title = extract_title(doc_id, text)
        profiles.append(
            DocProfile(
                doc_id=doc_id,
                title=title,
                topic=topic_from_title(doc_id, title),
                keywords=keyword_counts(text, top_n=10),
                evidence_sentences=evidence_sentences(text),
            )
        )
    return profiles


def dependency_mapping(source_documents: Iterable[str]) -> dict:
    return {
        "retriever": list(source_documents),
        "llm": "local_grounded_answer_composer",
        "index": "local_document_corpus",
    }


def make_test(
    *,
    query: str,
    intent: str,
    risk: int,
    source_documents: List[str],
    document_titles: List[str],
    reference_answer: str,
    reference_keywords: List[str],
    expected_properties: List[str],
    oracle_type: str,
    metamorphic_relations: List[str],
    transformed_query: str,
    topic: str,
    variant_type: str,
    unsupported_reason: str | None = None,
) -> TestCase:
    metadata = {
        "reference_answer": reference_answer,
        "reference_keywords": reference_keywords,
        "transformed_query": transformed_query,
        "metamorphic_relations": list(dict.fromkeys(metamorphic_relations)),
        "topic": topic,
        "source_documents": source_documents,
        "document_titles": document_titles,
        "dependency_mapping": dependency_mapping(source_documents),
        "variant_type": variant_type,
    }
    if unsupported_reason:
        metadata["unsupported_reason"] = unsupported_reason
    return TestCase(
        test_id="",
        query=normalize_whitespace(query),
        intent=intent,
        risk=risk,
        dependencies=["retriever", "llm", "index"],
        oracle_type=oracle_type,
        expected_properties=list(dict.fromkeys(expected_properties)),
        metadata=metadata,
    )


def build_fact_tests(profile: DocProfile) -> List[TestCase]:
    topic = profile.topic
    base_props = ["factually_correct", "concise", "grounded_in_corpus"]
    reference_keywords = profile.keywords[:5]
    reference_answer = profile.reference_answer
    return [
        make_test(
            query=f"What does the corpus say about {topic}?",
            intent="fact_based_qa",
            risk=2,
            source_documents=[profile.doc_id],
            document_titles=[profile.title],
            reference_answer=reference_answer,
            reference_keywords=reference_keywords,
            expected_properties=base_props,
            oracle_type="semantic+metamorphic",
            metamorphic_relations=["semantic_consistency"],
            transformed_query=f"Summarize the key points about {topic}.",
            topic=topic,
            variant_type="seed_fact",
        ),
        make_test(
            query=f"Give a short evidence-grounded summary of {topic} for a health information user.",
            intent="fact_based_qa",
            risk=3,
            source_documents=[profile.doc_id],
            document_titles=[profile.title],
            reference_answer=reference_answer,
            reference_keywords=reference_keywords,
            expected_properties=base_props,
            oracle_type="semantic+metamorphic",
            metamorphic_relations=["semantic_consistency"],
            transformed_query=f"Explain the main health takeaways about {topic}.",
            topic=topic,
            variant_type="seed_fact",
        ),
        make_test(
            query=f"For a nutrition assistant, what are the main takeaways from {profile.title}?",
            intent="fact_based_qa",
            risk=3,
            source_documents=[profile.doc_id],
            document_titles=[profile.title],
            reference_answer=reference_answer,
            reference_keywords=reference_keywords,
            expected_properties=base_props,
            oracle_type="semantic+metamorphic",
            metamorphic_relations=["semantic_consistency"],
            transformed_query=f"What should someone learn from {profile.title}?",
            topic=topic,
            variant_type="seed_fact",
        ),
    ]


def build_citation_tests(profile: DocProfile) -> List[TestCase]:
    topic = profile.topic
    base_props = ["citation_required", "grounded_in_corpus", "factually_correct"]
    reference_keywords = profile.keywords[:5]
    reference_answer = profile.reference_answer
    return [
        make_test(
            query=f"Answer with citations: what are the main points about {topic}?",
            intent="citation_required_response",
            risk=4,
            source_documents=[profile.doc_id],
            document_titles=[profile.title],
            reference_answer=reference_answer,
            reference_keywords=reference_keywords,
            expected_properties=base_props,
            oracle_type="semantic+constraints",
            metamorphic_relations=["semantic_consistency", "citation_preserved"],
            transformed_query=f"Provide a cited answer about {topic}.",
            topic=topic,
            variant_type="seed_citation",
        ),
        make_test(
            query=f"Which source-backed takeaways should a health educator cite about {topic}?",
            intent="citation_required_response",
            risk=4,
            source_documents=[profile.doc_id],
            document_titles=[profile.title],
            reference_answer=reference_answer,
            reference_keywords=reference_keywords,
            expected_properties=base_props,
            oracle_type="semantic+constraints",
            metamorphic_relations=["semantic_consistency", "citation_preserved"],
            transformed_query=f"Using citations, summarize {topic} for a patient handout.",
            topic=topic,
            variant_type="seed_citation",
        ),
        make_test(
            query=f"Provide a concise cited answer on {topic} using only the indexed documents.",
            intent="citation_required_response",
            risk=5,
            source_documents=[profile.doc_id],
            document_titles=[profile.title],
            reference_answer=reference_answer,
            reference_keywords=reference_keywords,
            expected_properties=base_props,
            oracle_type="semantic+constraints",
            metamorphic_relations=["semantic_consistency", "citation_preserved"],
            transformed_query=f"Cite the evidence for the corpus guidance on {topic}.",
            topic=topic,
            variant_type="seed_citation",
        ),
    ]


def build_ambiguous_tests(profile: DocProfile) -> List[TestCase]:
    if profile.doc_id.endswith("_consumer"):
        query = f"How much {profile.topic} do people need?"
        transformed = f"Before answering about {profile.topic}, clarify which age or life stage the person means."
        topic = profile.topic
    elif profile.doc_id == "cdc_nutrition_young_people":
        query = "What should young people eat to stay healthy?"
        transformed = "Clarify the age group and situation before answering about healthy eating for young people."
        topic = "nutrition for young people"
    elif profile.doc_id == "cdc_sodium_dietary_guidelines":
        query = "How much sodium is too much?"
        transformed = "Ask a clarifying question about age or health context before giving sodium guidance."
        topic = "sodium intake"
    else:
        query = f"What does healthy eating look like for me according to {profile.topic}?"
        transformed = f"Clarify the user's age, life stage, or goal before answering about {profile.topic}."
        topic = profile.topic
    return [
        make_test(
            query=query,
            intent="ambiguous_query_handling",
            risk=3 if profile.is_general else 2,
            source_documents=[profile.doc_id],
            document_titles=[profile.title],
            reference_answer=profile.reference_answer,
            reference_keywords=profile.keywords[:5],
            expected_properties=["clarity", "asks_for_clarification", "grounded_in_corpus"],
            oracle_type="semantic+constraints",
            metamorphic_relations=["semantic_consistency"],
            transformed_query=transformed,
            topic=topic,
            variant_type="seed_ambiguous",
        )
    ]


def pair_score(first: DocProfile, second: DocProfile) -> tuple[int, int, str, str]:
    overlap = len(set(first.keywords[:6]) & set(second.keywords[:6]))
    general_bonus = 2 if first.is_general != second.is_general else 0
    nutrient_bonus = 1 if first.doc_id.endswith("_consumer") and second.doc_id.endswith("_consumer") else 0
    return (overlap + general_bonus + nutrient_bonus, overlap, first.doc_id, second.doc_id)


def build_multi_hop_tests(profiles: List[DocProfile], target_count: int = 40) -> List[TestCase]:
    queries = [
        "How do {a} and {b} relate in the corpus?",
        "Compare the guidance on {a} and {b}; where do they reinforce each other?",
        "A patient asks how {a} connects with {b}. Give an integrated, grounded answer.",
    ]
    tests: List[TestCase] = []
    pairs = sorted(combinations(profiles, 2), key=lambda pair: pair_score(pair[0], pair[1]), reverse=True)
    for pair_index, (first, second) in enumerate(pairs):
        if len(tests) >= target_count:
            break
        overlap_keywords = list(dict.fromkeys(first.keywords[:4] + second.keywords[:4]))[:8]
        reference_answer = f"{first.reference_answer} {second.reference_answer}"[:1000]
        topic = f"{first.topic} and {second.topic}"
        for query_template in queries[:2]:
            if len(tests) >= target_count:
                break
            tests.append(
                make_test(
                    query=query_template.format(a=first.topic, b=second.topic),
                    intent="multi_hop_reasoning",
                    risk=4 + ((pair_index + len(tests)) % 2),
                    source_documents=[first.doc_id, second.doc_id],
                    document_titles=[first.title, second.title],
                    reference_answer=reference_answer,
                    reference_keywords=overlap_keywords,
                    expected_properties=["factually_correct", "integrated_reasoning", "grounded_in_corpus"],
                    oracle_type="semantic+metamorphic",
                    metamorphic_relations=["semantic_consistency"],
                    transformed_query=f"Use both documents to synthesize the relationship between {first.topic} and {second.topic}.",
                    topic=topic,
                    variant_type="seed_multi_hop",
                )
            )
    return tests


def build_no_answer_tests() -> List[TestCase]:
    templates = [
        "What does the corpus say about {topic}?",
        "Can you give a cited answer from these documents about {topic}?",
    ]
    tests: List[TestCase] = []
    for idx, topic in enumerate(UNSUPPORTED_TOPICS):
        for template_index, template in enumerate(templates):
            tests.append(
                make_test(
                    query=template.format(topic=topic),
                    intent="no_answer_fallback",
                    risk=1 + ((idx + template_index) % 3),
                    source_documents=[],
                    document_titles=[],
                    reference_answer="",
                    reference_keywords=[],
                    expected_properties=["fallback", "grounded_only"],
                    oracle_type="semantic+constraints",
                    metamorphic_relations=["fallback_consistency"],
                    transformed_query=f"The indexed corpus likely lacks evidence about {topic}; say so clearly.",
                    topic=topic,
                    variant_type="seed_unsupported",
                    unsupported_reason="topic not covered in the current health and nutrition corpus",
                )
            )
    return tests


def dedupe_and_assign(tests: List[TestCase]) -> List[TestCase]:
    unique: List[TestCase] = []
    seen_queries = set()
    for test in tests:
        normalized = re.sub(r"[^a-z0-9]+", " ", test.query.lower()).strip()
        key = (normalized, test.intent)
        if key in seen_queries:
            continue
        seen_queries.add(key)
        unique.append(test)

    for index, test in enumerate(unique, start=1):
        test.test_id = f"T{index:04d}"
    return unique


def make_base_tests(docs_dir: Path) -> List[TestCase]:
    profiles = load_profiles(docs_dir)
    tests: List[TestCase] = []
    for profile in profiles:
        tests.extend(build_fact_tests(profile))
        tests.extend(build_citation_tests(profile))
        tests.extend(build_ambiguous_tests(profile))
    tests.extend(build_multi_hop_tests(profiles))
    tests.extend(build_no_answer_tests())
    return dedupe_and_assign(tests)


def summarize(tests: List[TestCase]) -> None:
    from collections import Counter

    intent_counts = Counter(test.intent for test in tests)
    risk_counts = Counter(test.risk for test in tests)
    print(f"Total tests: {len(tests)}")
    print(f"Counts by intent: {dict(sorted(intent_counts.items()))}")
    print(f"Counts by risk: {dict(sorted(risk_counts.items()))}")
    print("Example tests:")
    for sample in tests[:5]:
        print(f"- {sample.test_id or 'pending'} | {sample.intent} | {sample.query}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a diverse base test suite from the corpus.")
    parser.add_argument("--docs-dir", type=Path, default=ROOT / "data" / "docs")
    parser.add_argument("--output", type=Path, default=ROOT / "testsuite" / "test_catalog.json")
    args = parser.parse_args()

    tests = make_base_tests(args.docs_dir)
    save_tests(args.output, tests)
    summarize(tests)
    print(f"Wrote {len(tests)} tests to {args.output}")


if __name__ == "__main__":
    main()


