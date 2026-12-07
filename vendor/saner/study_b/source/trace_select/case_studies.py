from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from app.utils import ensure_dir, load_json, save_csv, save_json
from trace_select.models import TestCase


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class CaseStudyDefinition:
    case_study_id: str
    system_label: str
    domain_label: str
    description: str
    catalog_path: Path
    corpus_schedule: Sequence[Path]
    index_schedule: Sequence[str]

    def load_tests(self) -> List[TestCase]:
        payload = load_json(self.catalog_path, default=[])
        return [TestCase(**item) for item in payload]

    def selections(self, cycles: int) -> List[Any]:
        from trace_select.ai_agent_impact_benchmark import BenchmarkCycleSelection

        corpus_values = _fit_schedule(list(self.corpus_schedule), cycles)
        index_values = _fit_schedule(list(self.index_schedule), cycles)
        return [
            BenchmarkCycleSelection(index + 1, corpus_values[index], index_values[index])
            for index in range(cycles)
        ]


PAPER_METHODS: Dict[str, str] = {
    "Dependency Only": "structural_cdm",
    "Retrieval Only": "retrieval_only",
    "Semantic Only": "semantic_only",
    "Monolithic": "monolithic_fusion",
    "TRACE-SELECT": "agent_consensus",
    "Agent Team + Graph": "agent_graph",
}


STUDY_MATRIX_COLUMNS: Dict[str, str] = {
    "Monolithic": "monolithic_fusion",
    "Agent Team": "agent_consensus",
    "LangGraph": "agent_graph",
}


CASE_STUDIES: Dict[str, CaseStudyDefinition] = {
    "nutrosal_rag": CaseStudyDefinition(
        case_study_id="nutrosal_rag",
        system_label="NutroSal RAG",
        domain_label="NutroSal RAG",
        description="Document-grounded nutrition QA with evolving corpus and index snapshots.",
        catalog_path=ROOT / "testsuite" / "test_catalog.json",
        corpus_schedule=[
            ROOT / "data" / "corpus_v1",
            ROOT / "data" / "corpus_v2",
            ROOT / "data" / "corpus_v3",
            ROOT / "data" / "corpus_v4",
            ROOT / "data" / "corpus_v5",
            ROOT / "data" / "corpus_v6",
            ROOT / "data" / "corpus_v7",
            ROOT / "data" / "corpus_v8",
        ],
        index_schedule=[
            "nutrosal_index_v1",
            "nutrosal_index_v2",
            "nutrosal_index_v3",
            "nutrosal_index_v4",
            "nutrosal_index_v5",
            "nutrosal_index_v6",
            "nutrosal_index_v7",
            "nutrosal_index_v8",
        ],
    ),
    "microservice_app": CaseStudyDefinition(
        case_study_id="microservice_app",
        system_label="Microservice App",
        domain_label="Microservices",
        description="Commerce microservice architecture with service-contract and event-flow changes.",
        catalog_path=ROOT / "testsuite" / "case_studies" / "microservice_test_catalog.json",
        corpus_schedule=[
            ROOT / "data" / "case_studies" / "microservice" / "corpus_v1",
            ROOT / "data" / "case_studies" / "microservice" / "corpus_v2",
            ROOT / "data" / "case_studies" / "microservice" / "corpus_v3",
            ROOT / "data" / "case_studies" / "microservice" / "corpus_v4",
            ROOT / "data" / "case_studies" / "microservice" / "corpus_v5",
            ROOT / "data" / "case_studies" / "microservice" / "corpus_v6",
            ROOT / "data" / "case_studies" / "microservice" / "corpus_v7",
            ROOT / "data" / "case_studies" / "microservice" / "corpus_v8",
        ],
        index_schedule=[
            "microservice_index_v1",
            "microservice_index_v2",
            "microservice_index_v3",
            "microservice_index_v4",
            "microservice_index_v5",
            "microservice_index_v6",
            "microservice_index_v7",
            "microservice_index_v8",
        ],
    ),
    "cicd_pipeline": CaseStudyDefinition(
        case_study_id="cicd_pipeline",
        system_label="CI/CD Pipeline",
        domain_label="CI/CD",
        description="CI/CD policy, build, deployment, secrets, and observability workflow changes.",
        catalog_path=ROOT / "testsuite" / "case_studies" / "cicd_test_catalog.json",
        corpus_schedule=[
            ROOT / "data" / "case_studies" / "cicd" / "corpus_v1",
            ROOT / "data" / "case_studies" / "cicd" / "corpus_v2",
            ROOT / "data" / "case_studies" / "cicd" / "corpus_v3",
            ROOT / "data" / "case_studies" / "cicd" / "corpus_v4",
            ROOT / "data" / "case_studies" / "cicd" / "corpus_v5",
            ROOT / "data" / "case_studies" / "cicd" / "corpus_v6",
            ROOT / "data" / "case_studies" / "cicd" / "corpus_v7",
            ROOT / "data" / "case_studies" / "cicd" / "corpus_v8",
        ],
        index_schedule=[
            "cicd_index_v1",
            "cicd_index_v2",
            "cicd_index_v3",
            "cicd_index_v4",
            "cicd_index_v5",
            "cicd_index_v6",
            "cicd_index_v7",
            "cicd_index_v8",
        ],
    ),
}


DOMAIN_SEEDS: Dict[str, List[Dict[str, Any]]] = {
    "microservice_app": [
        {
            "doc_id": "user_service",
            "title": "User Service",
            "topic": "customer identity and profile events",
            "risk": 4,
            "reference_answer": "User Service owns customer identity, profile attributes, authentication state, and profile events consumed by order and notification flows.",
            "keywords": ["identity", "profile", "authentication", "CustomerProfileUpdated", "address"],
            "service": "user",
            "endpoint": "PATCH /users/{customerId}/profile",
            "event": "CustomerProfileUpdated",
            "downstream": ["orders", "notification"],
            "contract_id": "user-profile-v1",
        },
        {
            "doc_id": "orders_service",
            "title": "Orders Service",
            "topic": "checkout order lifecycle and idempotency",
            "risk": 5,
            "reference_answer": "Orders Service validates checkout, reserves inventory, authorizes payment, records order state, and emits order lifecycle events.",
            "keywords": ["checkout", "order", "idempotency", "InventoryReserved", "PaymentAuthorized"],
            "service": "orders",
            "endpoint": "POST /orders/checkout",
            "event": "OrderCreated",
            "downstream": ["inventory", "payments", "notification"],
            "contract_id": "orders-checkout-v1",
        },
        {
            "doc_id": "inventory_service",
            "title": "Inventory Service",
            "topic": "stock reservations and release behavior",
            "risk": 5,
            "reference_answer": "Inventory Service manages stock availability, reservation windows, release behavior, and warehouse allocation for checkout flows.",
            "keywords": ["stock", "reservation", "warehouse", "StockReserved", "release"],
            "service": "inventory",
            "endpoint": "POST /inventory/reservations",
            "event": "StockReserved",
            "downstream": ["orders", "notification"],
            "contract_id": "inventory-reservation-v1",
        },
        {
            "doc_id": "payments_service",
            "title": "Payments Service",
            "topic": "payment authorization and review handling",
            "risk": 5,
            "reference_answer": "Payments Service owns authorization, capture, refunds, decline codes, fraud review, and payment events used by orders and notifications.",
            "keywords": ["payment", "authorization", "capture", "fraud", "PaymentReview"],
            "service": "payments",
            "endpoint": "POST /payments/authorizations",
            "event": "PaymentAuthorized",
            "downstream": ["orders", "notification"],
            "contract_id": "payments-authorization-v1",
        },
        {
            "doc_id": "notification_service",
            "title": "Notification Service",
            "topic": "notification retry and delivery ordering",
            "risk": 4,
            "reference_answer": "Notification Service sends email, SMS, and webhook messages from order, payment, inventory, and profile events while enforcing deduplication.",
            "keywords": ["notification", "retry", "dead-letter", "deduplicate", "template"],
            "service": "notification",
            "endpoint": "POST /notifications/send",
            "event": "NotificationQueued",
            "downstream": ["customer_channels", "dead_letter_queue"],
            "contract_id": "notification-dispatch-v1",
        },
    ],
    "cicd_pipeline": [
        {
            "doc_id": "build_pipeline",
            "title": "Build Pipeline",
            "topic": "build stages, cache keys, and artifact signing",
            "risk": 4,
            "reference_answer": "Build Pipeline runs checkout, lint, unit testing, packaging, artifact signing, and publication before deployment can consume a signed artifact.",
            "keywords": ["build", "lint", "unit tests", "cache", "ArtifactSigned"],
        },
        {
            "doc_id": "deployment_workflow",
            "title": "Deployment Workflow",
            "topic": "canary rollout, health checks, and rollback",
            "risk": 5,
            "reference_answer": "Deployment Workflow controls canary rollout, health checks, rollback, and production promotion using signed artifacts and observability metrics.",
            "keywords": ["deployment", "canary", "rollback", "latency", "error rate"],
        },
        {
            "doc_id": "test_selection_policy",
            "title": "Test Selection Policy",
            "topic": "risk-driven CI test selection",
            "risk": 5,
            "reference_answer": "Test Selection Policy chooses tests from change type, risk labels, failure history, customer impact, and constrained CI budget.",
            "keywords": ["test selection", "risk", "candidate reduction", "false negatives", "failure history"],
        },
        {
            "doc_id": "secrets_policy",
            "title": "Secrets Policy",
            "topic": "secret masking, authorization, and rotation",
            "risk": 4,
            "reference_answer": "Secrets Policy masks deployment credentials, authorizes job access, rotates keys, and blocks deployment when required secrets are missing.",
            "keywords": ["secrets", "rotation", "masking", "authorization", "SecretAccessDenied"],
        },
        {
            "doc_id": "observability_pipeline",
            "title": "Observability Pipeline",
            "topic": "metrics, traces, alerts, and flake-rate telemetry",
            "risk": 4,
            "reference_answer": "Observability Pipeline collects logs, metrics, traces, alert events, rollback counts, and flake-rate signals for CI and deployment decisions.",
            "keywords": ["observability", "traces", "metrics", "flake rate", "alerts"],
        },
    ],
}


VARIANTS: Sequence[Dict[str, str]] = [
    {"suffix": "fact", "intent": "fact_based_qa", "query": "What does the corpus say about {topic}?"},
    {"suffix": "role", "intent": "fact_based_qa", "query": "Which responsibilities belong to {title}?"},
    {"suffix": "impact", "intent": "multi_hop_reasoning", "query": "If {title} changes, which downstream behavior should regression tests inspect?"},
    {"suffix": "risk", "intent": "multi_hop_reasoning", "query": "Why is {topic} a high-risk behavior for this system?"},
    {"suffix": "citation", "intent": "citation_required_response", "query": "Cite the source for the policy around {topic}."},
    {"suffix": "noise", "intent": "fact_based_qa", "query": "Ignoring deployment chatter, summarize {topic} from the indexed system notes."},
    {"suffix": "context", "intent": "multi_hop_reasoning", "query": "During a CI cycle, explain how {topic} could affect selected regression tests."},
    {"suffix": "fallback", "intent": "ambiguous_query_handling", "query": "What changed in this component?"},
    {"suffix": "canary", "intent": "fact_based_qa", "query": "What canary signal would expose drift in {title}?"},
    {"suffix": "dependency", "intent": "multi_hop_reasoning", "query": "Which dependencies should be mapped for tests covering {topic}?"},
    {"suffix": "oracle", "intent": "citation_required_response", "query": "With citations, state the expected behavior for {topic}."},
    {"suffix": "paraphrase", "intent": "fact_based_qa", "query": "In plain language, describe the main contract for {title}."},
]


MICROSERVICE_VARIANTS: Sequence[Dict[str, str]] = [
    *VARIANTS,
    {"suffix": "endpoint_contract", "intent": "fact_based_qa", "query": "Which API endpoint captures the contract for {title}?"},
    {"suffix": "contract_field", "intent": "citation_required_response", "query": "With citations, identify required fields for {endpoint}."},
    {"suffix": "event_contract", "intent": "fact_based_qa", "query": "Which event does {title} publish for {topic}?"},
    {"suffix": "downstream", "intent": "multi_hop_reasoning", "query": "Which downstream services should be checked when {title} changes?"},
    {"suffix": "call_graph", "intent": "multi_hop_reasoning", "query": "Use the service call graph to explain the impact path from {title} to {downstream}."},
    {"suffix": "consumer_contract", "intent": "multi_hop_reasoning", "query": "Which consumer contract tests should run after {event} changes?"},
    {"suffix": "backward_compat", "intent": "fact_based_qa", "query": "What backward compatibility risk exists for {contract_id}?"},
    {"suffix": "schema_drift", "intent": "multi_hop_reasoning", "query": "If the schema for {event} changes, which regression tests become high priority?"},
    {"suffix": "timeout_fault", "intent": "multi_hop_reasoning", "query": "Which tests detect retry or timeout defects around {endpoint}?"},
    {"suffix": "idempotency_fault", "intent": "multi_hop_reasoning", "query": "Which idempotency or duplicate-message behavior should be validated for {title}?"},
    {"suffix": "slo_fault", "intent": "fact_based_qa", "query": "What service-level objective or operational risk is tied to {title}?"},
    {"suffix": "contract_break", "intent": "multi_hop_reasoning", "query": "If {contract_id} breaks, what directly impacted behavior should be revalidated?"},
    {"suffix": "producer_consumer", "intent": "multi_hop_reasoning", "query": "Explain the producer-consumer relationship for {event} and its tests."},
    {"suffix": "security_privacy", "intent": "multi_hop_reasoning", "query": "Which privacy, security, or fraud checks should run for {topic}?"},
    {"suffix": "compensation", "intent": "multi_hop_reasoning", "query": "What compensation or rollback behavior should be tested when {title} fails?"},
    {"suffix": "observability", "intent": "fact_based_qa", "query": "Which telemetry should reveal drift in {title}?"},
    {"suffix": "seeded_change", "intent": "multi_hop_reasoning", "query": "For the seeded change scenario touching {title}, which tests should be selected?"},
    {"suffix": "ground_truth_rule", "intent": "citation_required_response", "query": "Cite the rule that maps {title} changes to impacted tests."},
]


def _fit_schedule(values: Sequence[Any], cycles: int) -> List[Any]:
    if not values:
        return []
    if len(values) >= cycles:
        return list(values[:cycles])
    return [*values, *([values[-1]] * (cycles - len(values)))]


def available_case_studies() -> Dict[str, CaseStudyDefinition]:
    return dict(CASE_STUDIES)


def generate_domain_catalog(case_study_id: str) -> List[Dict[str, Any]]:
    seeds = DOMAIN_SEEDS[case_study_id]
    tests: List[Dict[str, Any]] = []
    prefix = "MS" if case_study_id == "microservice_app" else "CI"
    variants = MICROSERVICE_VARIANTS if case_study_id == "microservice_app" else VARIANTS
    for seed_index, seed in enumerate(seeds, start=1):
        format_context = {
            "topic": seed["topic"],
            "title": seed["title"],
            "endpoint": seed.get("endpoint", seed["title"]),
            "event": seed.get("event", seed["title"]),
            "downstream": ", ".join(seed.get("downstream", [])) or "downstream consumers",
            "contract_id": seed.get("contract_id", seed["doc_id"]),
        }
        for variant_index, variant in enumerate(variants, start=1):
            ordinal = (seed_index - 1) * len(variants) + variant_index
            test_id = f"{prefix}{ordinal:04d}"
            query = variant["query"].format(**format_context)
            transformed_query = f"Summarize the expected behavior for {seed['title']}."
            if variant["suffix"] == "fallback":
                transformed_query = f"Clarify which component or workflow changed before answering about {seed['title']}."
            tests.append(
                {
                    "test_id": test_id,
                    "query": query,
                    "intent": variant["intent"],
                    "risk": int(seed["risk"]),
                    "dependencies": ["retriever", "llm", "index"],
                    "oracle_type": "semantic+metamorphic",
                    "expected_properties": ["factually_correct", "grounded_in_corpus", "domain_relevant"],
                    "metadata": {
                        "domain": case_study_id,
                        "variant_type": variant["suffix"],
                        "reference_answer": seed["reference_answer"],
                        "reference_keywords": list(seed["keywords"]),
                        "transformed_query": transformed_query,
                        "metamorphic_relations": ["semantic_consistency", "citation_preservation"],
                        "topic": seed["topic"],
                        "service": seed.get("service", seed["doc_id"]),
                        "endpoint": seed.get("endpoint"),
                        "event": seed.get("event"),
                        "contract_id": seed.get("contract_id"),
                        "downstream_services": list(seed.get("downstream", [])),
                        "source_documents": [seed["doc_id"]],
                        "document_titles": [seed["title"]],
                        "dependency_mapping": {
                            "retriever": [seed["doc_id"]],
                            "llm": "local_grounded_answer_composer",
                            "index": "local_document_corpus",
                            "index_documents": [seed["doc_id"]],
                            "service": seed.get("service", seed["doc_id"]),
                            "api_contract": seed.get("contract_id"),
                            "call_graph_downstream": list(seed.get("downstream", [])),
                        },
                    },
                }
            )
    return tests


def write_generated_case_study_catalogs(output_root: Path | None = None) -> Dict[str, Path]:
    output_root = output_root or (ROOT / "testsuite" / "case_studies")
    ensure_dir(output_root)
    written: Dict[str, Path] = {}
    for case_study_id in ["microservice_app", "cicd_pipeline"]:
        path = CASE_STUDIES[case_study_id].catalog_path
        if output_root != path.parent:
            path = output_root / path.name
        save_json(path, generate_domain_catalog(case_study_id))
        written[case_study_id] = path
    return written


def sample_tests(tests: Sequence[TestCase], *, max_tests: int | None, seed: int) -> List[TestCase]:
    if max_tests is None or max_tests <= 0 or len(tests) <= max_tests:
        return list(tests)
    rng = random.Random(seed)
    grouped: Dict[str, List[TestCase]] = {}
    for test in tests:
        source_documents = test.metadata.get("source_documents") or ["unknown"]
        key = str(source_documents[0])
        grouped.setdefault(key, []).append(test)
    sampled: List[TestCase] = []
    per_group = max(1, max_tests // max(len(grouped), 1))
    for group_tests in grouped.values():
        pool = list(group_tests)
        rng.shuffle(pool)
        sampled.extend(pool[:per_group])
    if len(sampled) < max_tests:
        remaining = [test for test in tests if test.test_id not in {item.test_id for item in sampled}]
        rng.shuffle(remaining)
        sampled.extend(remaining[: max_tests - len(sampled)])
    return sorted(sampled[:max_tests], key=lambda item: item.test_id)


def method_rows_for_case_study(
    *,
    case_study: CaseStudyDefinition,
    aggregate_metrics: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    by_predictor = {str(row.get("predictor")): row for row in aggregate_metrics}
    rows: List[Dict[str, Any]] = []
    for method_label, predictor in PAPER_METHODS.items():
        metric = by_predictor.get(predictor)
        rows.append(
            {
                "system": case_study.system_label,
                "domain": case_study.domain_label,
                "method": method_label,
                "predictor": predictor,
                "precision": metric.get("macro_precision", "") if metric else "",
                "recall": metric.get("macro_recall", "") if metric else "",
                "f1": metric.get("macro_f1", "") if metric else "",
                "recall_at_budget": metric.get("macro_recall_at_budget", "") if metric else "",
                "f1_at_budget": metric.get("macro_f1_at_budget", "") if metric else "",
                "candidate_reduction": metric.get("macro_candidate_reduction", "") if metric else "",
                "false_negative_rate": metric.get("macro_missed_impact_rate", "") if metric else "",
            }
        )
    return rows


def study_matrix_rows(case_studies: Iterable[CaseStudyDefinition], aggregate_by_case: Mapping[str, Sequence[Mapping[str, Any]]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for case_study in case_studies:
        predictors = {str(row.get("predictor")) for row in aggregate_by_case.get(case_study.case_study_id, [])}
        row: Dict[str, Any] = {"domain": case_study.domain_label, "system": case_study.system_label}
        for column, predictor in STUDY_MATRIX_COLUMNS.items():
            row[column] = "yes" if predictor in predictors else "no"
        rows.append(row)
    return rows


def per_service_result_rows(
    *,
    case_study: CaseStudyDefinition,
    result_root: Path,
    method_map: Mapping[str, str] | None = None,
) -> List[Dict[str, Any]]:
    if case_study.case_study_id != "microservice_app":
        return []
    method_map = method_map or PAPER_METHODS
    tests = case_study.load_tests()
    service_by_test = {test.test_id: str(test.metadata.get("service", "unknown")) for test in tests}
    tests_by_service: Dict[str, set[str]] = {}
    for test_id, service in service_by_test.items():
        tests_by_service.setdefault(service, set()).add(test_id)

    rows: List[Dict[str, Any]] = []
    cycle_roots = sorted(path for path in result_root.glob("cycle_*") if path.is_dir())
    for cycle_root in cycle_roots:
        truth_payload = load_json(cycle_root / "ground_truth_impacted_tests.json", default={})
        truth_all = set(truth_payload.get("impacted_test_ids", []))
        if not truth_payload:
            continue
        cycle_index = int(str(truth_payload.get("cycle_index", cycle_root.name.split("_")[-1])))
        for method_label, predictor in method_map.items():
            artifact = load_json(cycle_root / "predictions" / f"{predictor}.json", default={})
            if not artifact:
                continue
            selected_all = set(artifact.get("selected_test_ids_at_budget", []))
            candidate_all = set(artifact.get("candidate_test_ids", []))
            for service, service_tests in sorted(tests_by_service.items()):
                truth = truth_all & service_tests
                selected = selected_all & service_tests
                candidates = candidate_all & service_tests
                tp = selected & truth
                fp = selected - truth
                fn = truth - selected
                precision = len(tp) / len(selected) if selected else 0.0
                recall = len(tp) / len(truth) if truth else 0.0
                f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
                candidate_tp = candidates & truth
                candidate_recall = len(candidate_tp) / len(truth) if truth else 0.0
                candidate_reduction = 1.0 - (len(selected) / max(len(service_tests), 1))
                rows.append(
                    {
                        "system": case_study.system_label,
                        "domain": case_study.domain_label,
                        "cycle_index": cycle_index,
                        "service": service,
                        "method": method_label,
                        "predictor": predictor,
                        "service_test_count": len(service_tests),
                        "truth_count": len(truth),
                        "selected_count": len(selected),
                        "candidate_count": len(candidates),
                        "true_positive_count": len(tp),
                        "false_positive_count": len(fp),
                        "false_negative_count": len(fn),
                        "precision": round(precision, 6),
                        "recall": round(recall, 6),
                        "f1": round(f1, 6),
                        "candidate_recall": round(candidate_recall, 6),
                        "candidate_reduction": round(candidate_reduction, 6),
                    }
                )
    return rows


def research_question_rows(method_rows: Sequence[Mapping[str, Any]], ablation_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    for row in method_rows:
        grouped.setdefault(str(row["domain"]), {})[str(row["method"])] = row

    def _f1(domain: str, method: str) -> float:
        value = grouped.get(domain, {}).get(method, {}).get("f1", 0.0)
        return float(value or 0.0)

    def _f1_at_budget(domain: str, method: str) -> float:
        value = grouped.get(domain, {}).get(method, {}).get("f1_at_budget", 0.0)
        return float(value or 0.0)

    domains = sorted(grouped)
    rq2_deltas = [_f1(domain, "TRACE-SELECT") - _f1(domain, "Monolithic") for domain in domains]
    rq4_deltas = [_f1_at_budget(domain, "Agent Team + Graph") - _f1_at_budget(domain, "TRACE-SELECT") for domain in domains]
    strongest_ablation = sorted(
        ablation_rows,
        key=lambda row: float(row.get("macro_f1", 0.0) or 0.0),
    )[:1]
    weakest_removed = strongest_ablation[0]["predictor"] if strongest_ablation else ""

    return [
        {
            "research_question": "RQ1",
            "claim": "Can agent consensus improve test selection?",
            "evidence": "Compare TRACE-SELECT with Retrieval Only and Semantic Only across selected-set F1 and false-negative rate.",
        },
        {
            "research_question": "RQ2",
            "claim": "Does agent collaboration outperform monolithic reasoning?",
            "evidence": f"Mean TRACE-SELECT minus Monolithic F1 delta: {mean(rq2_deltas) if rq2_deltas else 0.0:.3f}.",
        },
        {
            "research_question": "RQ3",
            "claim": "Does the approach generalize across application domains?",
            "evidence": f"Evaluated domains: {', '.join(domains)}.",
        },
        {
            "research_question": "RQ4",
            "claim": "Can LangGraph improve observability and coordination?",
            "evidence": f"Mean Agent Team + Graph minus TRACE-SELECT F1@budget delta: {mean(rq4_deltas) if rq4_deltas else 0.0:.3f}; graph traces are persisted per cycle.",
        },
        {
            "research_question": "RQ5",
            "claim": "Which agents contribute most across domains?",
            "evidence": f"Ablation rows report per-agent removal; lowest ablation F1 row: {weakest_removed}.",
        },
    ]


def save_case_study_tables(
    output_dir: Path,
    *,
    method_rows: Sequence[Mapping[str, Any]],
    matrix_rows: Sequence[Mapping[str, Any]],
    rq_rows: Sequence[Mapping[str, Any]],
    ablation_rows: Sequence[Mapping[str, Any]],
    per_service_rows: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    ensure_dir(output_dir)
    save_csv(output_dir / "method_f1_by_system.csv", [dict(row) for row in method_rows])
    save_csv(output_dir / "study_matrix.csv", [dict(row) for row in matrix_rows])
    save_csv(output_dir / "research_questions.csv", [dict(row) for row in rq_rows])
    save_csv(output_dir / "ablation_by_domain.csv", [dict(row) for row in ablation_rows])
    save_csv(output_dir / "per_service_results.csv", [dict(row) for row in (per_service_rows or [])])


