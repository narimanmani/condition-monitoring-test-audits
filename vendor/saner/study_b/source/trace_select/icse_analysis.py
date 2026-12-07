from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping, Sequence

from app.utils import ensure_dir, load_json, save_csv, save_json


ROOT = Path(__file__).resolve().parents[1]

EXPECTED_GRAPH_NODES = [
    "observe_drift",
    "score_component_agents",
    "coordinate_consensus",
    "learn_from_history",
    "arbitrate_conflicts",
    "finalize_selection",
]

BASELINE_FAMILIES = [
    {"family": "Simple baselines", "method": "random_cardinality", "description": "Random cardinality-matched selector."},
    {"family": "Simple baselines", "method": "risk_only", "description": "Ranks by risk context only."},
    {"family": "Simple baselines", "method": "structural_cdm", "description": "Dependency/change-structure selector."},
    {"family": "Simple baselines", "method": "changed_document_first", "description": "Prioritizes tests mapped to changed documents."},
    {"family": "Simple baselines", "method": "changed_service_first", "description": "Prioritizes tests mapped to changed services and downstream services."},
    {"family": "Single-signal baselines", "method": "semantic_only", "description": "Semantic-link evidence only."},
    {"family": "Single-signal baselines", "method": "retrieval_only", "description": "Retrieval-sensitivity evidence only."},
    {"family": "Single-signal baselines", "method": "direct_document_only", "description": "Direct document/contract evidence only."},
    {"family": "Fusion baselines", "method": "monolithic_fusion", "description": "Single fused scorer with fixed weights."},
    {"family": "Fusion baselines", "method": "domain_adaptive_fusion", "description": "Domain-tuned weighted fusion without agent collaboration."},
    {"family": "Agent baselines", "method": "agent_consensus_no_critic", "description": "Agent team without critic recovery."},
    {"family": "Agent baselines", "method": "agent_consensus", "description": "Agent team with critic."},
    {"family": "Graph baselines", "method": "agent_graph", "description": "Agent team with graph-backed coordination trace."},
    {"family": "Upper bound", "method": "full_rerun_upper_bound", "description": "Full-suite ranking under the same selected-set budget."},
]

FAILURE_MODE_TAXONOMY = [
    {"code": "F1", "failure_mode": "dominant signal suppression", "description": "A strong single signal is diluted by consensus or arbitration."},
    {"code": "F2", "failure_mode": "candidate admission failure", "description": "The impacted test never enters the candidate pool."},
    {"code": "F3", "failure_mode": "budget ranking loss", "description": "The impacted test enters the pool but falls below the fixed budget."},
    {"code": "F4", "failure_mode": "retrieval mismatch", "description": "Retrieval evidence shift is not strong enough for the method."},
    {"code": "F5", "failure_mode": "semantic equivalence ambiguity", "description": "Semantic answer change is close to the impact threshold."},
    {"code": "F6", "failure_mode": "document mapping gap", "description": "Behavior changed but document/contract mapping is weak."},
    {"code": "F7", "failure_mode": "risk crowd-out", "description": "High-risk non-impacted tests displace impacted tests."},
    {"code": "F8", "failure_mode": "graph recovery missed", "description": "Graph trace did not recover a missed candidate."},
    {"code": "F9", "failure_mode": "ground-truth ambiguity", "description": "The benchmark-derived label is weak or threshold-sensitive."},
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(value: Any, default: float = 0.0) -> float:
    try:
        if value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value: Any, default: int = 0) -> int:
    try:
        if value == "":
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _relative_or_absolute(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else ROOT / path


def case_runs(matrix_root: Path) -> list[dict[str, Any]]:
    summary = load_json(matrix_root / "multi_case_study_summary.json", default={})
    rows: list[dict[str, Any]] = []
    for item in summary.get("case_studies", []):
        result_dir = _relative_or_absolute(item["result_dir"])
        rows.append(
            {
                "case_study_id": item["case_study_id"],
                "system": item["system_label"],
                "domain": item["domain_label"],
                "test_count": item.get("test_count", ""),
                "result_dir": result_dir,
            }
        )
    if rows:
        return rows
    if (matrix_root / "aggregate_metrics.csv").exists():
        return [{"case_study_id": matrix_root.name, "system": matrix_root.name, "domain": matrix_root.name, "test_count": "", "result_dir": matrix_root}]
    return []


def cycle_dirs(case_root: Path) -> list[Path]:
    return sorted(path for path in case_root.glob("cycle_*") if path.is_dir())


def bootstrap_ci(values: Sequence[float], *, confidence: float = 0.95, samples: int = 1000, seed: int = 7) -> tuple[float, float, float]:
    clean = [float(value) for value in values]
    if not clean:
        return 0.0, 0.0, 0.0
    if len(clean) == 1:
        return clean[0], clean[0], clean[0]
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        draw = [rng.choice(clean) for _ in clean]
        means.append(mean(draw))
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = max(0, min(len(means) - 1, int(alpha * len(means))))
    hi_idx = max(0, min(len(means) - 1, int((1.0 - alpha) * len(means)) - 1))
    return mean(clean), means[lo_idx], means[hi_idx]


def build_metric_confidence_intervals(matrix_root: Path, output_dir: Path) -> list[dict[str, Any]]:
    metrics = ["recall_at_budget", "missed_impact_rate", "f1_at_budget", "risk_weighted_recall_at_budget"]
    rows: list[dict[str, Any]] = []
    for case in case_runs(matrix_root):
        per_cycle = _read_csv(case["result_dir"] / "per_cycle_metrics.csv")
        grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
        for item in per_cycle:
            for metric in metrics:
                grouped[(item.get("predictor", ""), metric)].append(_float(item.get(metric)))
        for (predictor, metric), values in sorted(grouped.items()):
            avg, lo, hi = bootstrap_ci(values)
            rows.append(
                {
                    "system": case["system"],
                    "domain": case["domain"],
                    "predictor": predictor,
                    "metric": metric,
                    "mean": round(avg, 6),
                    "ci95_low": round(lo, 6),
                    "ci95_high": round(hi, 6),
                    "n_cycles": len(values),
                    "unit_of_analysis": "system_cycle_method_budget",
                }
            )
    save_csv(output_dir / "metric_confidence_intervals.csv", rows)
    return rows


def _artifact_scores(artifact: Mapping[str, Any], test_id: str) -> dict[str, float]:
    component_scores = artifact.get("component_scores", {})

    def from_keys(*keys: str) -> float:
        for key in keys:
            value = component_scores.get(key, {})
            if isinstance(value, Mapping) and test_id in value:
                return _float(value.get(test_id))
        return 0.0

    return {
        "structural_score": from_keys("structural_impact_agent", "structural", "changed_document", "changed_service"),
        "direct_document_score": from_keys("direct_document_agent", "direct_document"),
        "semantic_score": from_keys("semantic_link_agent", "semantic"),
        "retrieval_score": from_keys("retrieval_sensitivity_agent", "retrieval"),
        "risk_score": from_keys("risk_context_agent", "risk"),
        "final_score": _float(artifact.get("per_test_scores", {}).get(test_id)),
    }


def _dominant_signal(scores: Mapping[str, float]) -> tuple[str, float]:
    candidates = {
        "structural": scores.get("structural_score", 0.0),
        "direct_document": scores.get("direct_document_score", 0.0),
        "semantic": scores.get("semantic_score", 0.0),
        "retrieval": scores.get("retrieval_score", 0.0),
        "risk": scores.get("risk_score", 0.0),
    }
    name, value = max(candidates.items(), key=lambda item: item[1])
    return name, value


def _label_failure_mode(
    *,
    predictor: str,
    test_id: str,
    truth_record: Mapping[str, Any],
    artifact: Mapping[str, Any],
    selected_false_positive_risks: Sequence[float],
    budget_k: int,
) -> tuple[str, str]:
    candidate_ids = set(artifact.get("candidate_test_ids", []))
    ranked_ids = list(artifact.get("ranked_test_ids", []))
    reasons = set(truth_record.get("reasons", []))
    scores = _artifact_scores(artifact, test_id)
    dominant_name, dominant_value = _dominant_signal(scores)
    graph_adjustment = _float(artifact.get("analysis", {}).get("graph_adjustments", {}).get(test_id))
    rank_position = ranked_ids.index(test_id) + 1 if test_id in ranked_ids else 0
    impact_strength = _float(truth_record.get("impact_strength"))
    answer_similarity = _float(truth_record.get("answer_similarity"))

    if test_id not in candidate_ids:
        return "F2", "candidate admission failure"
    if impact_strength and impact_strength < 0.28:
        return "F9", "ground-truth ambiguity"
    if predictor == "agent_graph" and graph_adjustment <= 0.0:
        return "F8", "graph recovery missed"
    if dominant_value >= 0.75 and rank_position > budget_k:
        return "F1", "dominant signal suppression"
    if selected_false_positive_risks and scores.get("risk_score", 0.0) < max(selected_false_positive_risks) and rank_position > budget_k:
        return "F7", "risk crowd-out"
    if "retrieval_changed" in reasons and scores.get("retrieval_score", 0.0) < 0.55:
        return "F4", "retrieval mismatch"
    if "semantic_answer_changed" in reasons and 0.70 <= answer_similarity <= 0.80:
        return "F5", "semantic equivalence ambiguity"
    if reasons & {"majority_verdict_changed", "pass_rate_shift"} and scores.get("direct_document_score", 0.0) < 0.20 and scores.get("structural_score", 0.0) < 0.20:
        return "F6", "document mapping gap"
    return "F3", "budget ranking loss"


def build_failure_analysis(matrix_root: Path, output_dir: Path, *, include_ablations: bool = False) -> dict[str, list[dict[str, Any]]]:
    output_root = ensure_dir(output_dir / "failure_analysis")
    cases: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    ambiguous: list[dict[str, Any]] = []
    per_service: list[dict[str, Any]] = []

    for case in case_runs(matrix_root):
        for cycle_root in cycle_dirs(case["result_dir"]):
            truth = load_json(cycle_root / "ground_truth_impacted_tests.json", default={})
            stable = load_json(cycle_root / "stable_suite_snapshot.json", default={})
            budget = load_json(cycle_root / "budget_decision.json", default={})
            if not truth:
                continue
            truth_ids = set(truth.get("impacted_test_ids", []))
            truth_records = truth.get("records", {})
            stable_tests = stable.get("tests", {})
            budget_k = _int(budget.get("chosen_budget_k"), _int(budget.get("budget_k"), 0))
            artifact_roots = [cycle_root / "predictions"]
            if include_ablations:
                artifact_roots.append(cycle_root / "ablations")
            for artifact_root in artifact_roots:
                for artifact_path in sorted(artifact_root.glob("*.json")):
                    artifact = load_json(artifact_path, default={})
                    if not artifact:
                        continue
                    predictor = str(artifact.get("predictor_name", artifact_path.stem))
                    selected = set(artifact.get("selected_test_ids_at_budget", []))
                    candidate = set(artifact.get("candidate_test_ids", []))
                    ranked = list(artifact.get("ranked_test_ids", []))
                    false_positives = selected - truth_ids
                    selected_fp_risks = [_artifact_scores(artifact, fp).get("risk_score", 0.0) for fp in false_positives]
                    for test_id in sorted(truth_ids - selected):
                        record = truth_records.get(test_id, {})
                        scores = _artifact_scores(artifact, test_id)
                        dominant_name, dominant_value = _dominant_signal(scores)
                        rank_position = ranked.index(test_id) + 1 if test_id in ranked else ""
                        failure_code, failure_mode = _label_failure_mode(
                            predictor=predictor,
                            test_id=test_id,
                            truth_record=record,
                            artifact=artifact,
                            selected_false_positive_risks=selected_fp_risks,
                            budget_k=budget_k,
                        )
                        stable_record = stable_tests.get(test_id, {})
                        metadata = stable_record.get("metadata", {}) if isinstance(stable_record, Mapping) else {}
                        row = {
                            "system": case["system"],
                            "domain": case["domain"],
                            "cycle": truth.get("cycle_index", cycle_root.name),
                            "replicate": "stable_cycle",
                            "budget": budget_k,
                            "method": predictor,
                            "test_id": test_id,
                            "ground_truth_label": "impacted",
                            "selected_or_not": "false",
                            "candidate_included": str(test_id in candidate).lower(),
                            "selected_rank": "",
                            "rank_position": rank_position,
                            "changed_artifact": ";".join(truth.get("changed_document_ids", [])),
                            "retrieved_documents": ";".join(stable_record.get("union_doc_ids", [])) if isinstance(stable_record, Mapping) else "",
                            "semantic_signature_change": record.get("answer_similarity", ""),
                            "risk_label": stable_record.get("risk", "") if isinstance(stable_record, Mapping) else "",
                            "ground_truth_reason": ";".join(record.get("reasons", [])),
                            "dominant_signal": dominant_name,
                            "dominant_signal_score": round(dominant_value, 6),
                            "graph_adjusted": str(abs(_float(artifact.get("analysis", {}).get("graph_adjustments", {}).get(test_id))) > 0.0).lower(),
                            "failure_mode_code": failure_code,
                            "failure_mode": failure_mode,
                            "structural_score": round(scores["structural_score"], 6),
                            "direct_document_score": round(scores["direct_document_score"], 6),
                            "semantic_score": round(scores["semantic_score"], 6),
                            "retrieval_score": round(scores["retrieval_score"], 6),
                            "risk_score": round(scores["risk_score"], 6),
                            "final_score": round(scores["final_score"], 6),
                            "reviewer_1_label": "",
                            "reviewer_2_label": "",
                            "final_label": "benchmark_derived",
                            "notes": "automatic failure-mode label; manual audit pending",
                        }
                        cases.append(row)
                        labels.append({key: row[key] for key in ["system", "domain", "cycle", "budget", "method", "test_id", "failure_mode_code", "failure_mode", "final_label", "notes"]})
                        if failure_code == "F9" or _float(record.get("impact_strength")) < 0.30:
                            ambiguous.append(row)
                        service = metadata.get("service")
                        if service:
                            per_service.append(
                                {
                                    "system": case["system"],
                                    "cycle": row["cycle"],
                                    "service": service,
                                    "method": predictor,
                                    "failure_mode_code": failure_code,
                                    "failure_mode": failure_mode,
                                    "count": 1,
                                }
                            )

    summary_counter: Counter[tuple[str, str, str]] = Counter((row["failure_mode_code"], row["failure_mode"], row["system"]) for row in cases)
    systems = sorted({row["system"] for row in cases})
    summary_rows: list[dict[str, Any]] = []
    for taxonomy in FAILURE_MODE_TAXONOMY:
        row: dict[str, Any] = {
            "failure_mode_code": taxonomy["code"],
            "failure_mode": taxonomy["failure_mode"],
            "description": taxonomy["description"],
            "total": 0,
        }
        for system in systems:
            count = summary_counter.get((taxonomy["code"], taxonomy["failure_mode"], system), 0)
            row[system] = count
            row["total"] += count
        summary_rows.append(row)

    service_counter: Counter[tuple[str, str, str, str, str]] = Counter(
        (row["service"], row["method"], row["failure_mode_code"], row["failure_mode"], row["system"]) for row in per_service
    )
    service_rows = [
        {
            "system": system,
            "service": service,
            "method": method,
            "failure_mode_code": code,
            "failure_mode": mode,
            "false_negative_count": count,
        }
        for (service, method, code, mode, system), count in sorted(service_counter.items())
    ]

    save_csv(output_root / "false_negative_cases.csv", cases)
    save_csv(output_root / "false_negative_labels.csv", labels)
    save_csv(output_root / "failure_mode_summary.csv", summary_rows)
    save_csv(output_root / "ambiguous_cases.csv", ambiguous)
    save_csv(output_root / "per_service_false_negatives.csv", service_rows)
    return {
        "false_negative_cases": cases,
        "false_negative_labels": labels,
        "failure_mode_summary": summary_rows,
        "ambiguous_cases": ambiguous,
        "per_service_false_negatives": service_rows,
    }


def _node_payload(graph_nodes: Sequence[Mapping[str, Any]], node_name: str) -> Mapping[str, Any]:
    for node in graph_nodes:
        if node.get("node") == node_name:
            return node
    return {}


def build_graph_trace_analysis(matrix_root: Path, output_dir: Path) -> dict[str, list[dict[str, Any]]]:
    output_root = ensure_dir(output_dir / "graph_analysis")
    metric_rows: list[dict[str, Any]] = []
    adjustment_rows: list[dict[str, Any]] = []
    recovery_rows: list[dict[str, Any]] = []

    for case in case_runs(matrix_root):
        for cycle_root in cycle_dirs(case["result_dir"]):
            truth = load_json(cycle_root / "ground_truth_impacted_tests.json", default={})
            graph_artifact = load_json(cycle_root / "predictions" / "agent_graph.json", default={})
            agent_artifact = load_json(cycle_root / "predictions" / "agent_consensus.json", default={})
            if not graph_artifact:
                continue
            truth_ids = set(truth.get("impacted_test_ids", []))
            graph_selected = set(graph_artifact.get("selected_test_ids_at_budget", []))
            agent_selected = set(agent_artifact.get("selected_test_ids_at_budget", []))
            graph_nodes = graph_artifact.get("analysis", {}).get("graph_nodes", [])
            graph_edges = graph_artifact.get("analysis", {}).get("graph_edges", [])
            adjustments = graph_artifact.get("analysis", {}).get("graph_adjustments", {})
            node_names = {node.get("node") for node in graph_nodes}
            finalize_node = _node_payload(graph_nodes, "finalize_selection")
            replay_selected = set(finalize_node.get("produced", {}).get("selected_test_ids", [])) if finalize_node else set()
            recovered = sorted((graph_selected & truth_ids) - agent_selected)
            introduced_fp = sorted((graph_selected - truth_ids) - agent_selected)
            component_scores = graph_artifact.get("component_scores", {})
            disagreement_count = 0
            for test_id in graph_artifact.get("ranked_test_ids", []):
                values = [
                    _float(scores.get(test_id))
                    for scores in component_scores.values()
                    if isinstance(scores, Mapping) and test_id in scores
                ]
                if values and max(values) - min(values) >= 0.50:
                    disagreement_count += 1
            trace_completeness = len(node_names & set(EXPECTED_GRAPH_NODES)) / len(EXPECTED_GRAPH_NODES)
            positive_adjustments = sum(1 for value in adjustments.values() if _float(value) > 0.0)
            negative_adjustments = sum(1 for value in adjustments.values() if _float(value) < 0.0)
            metric_rows.append(
                {
                    "system": case["system"],
                    "domain": case["domain"],
                    "cycle": truth.get("cycle_index", cycle_root.name),
                    "replicate": "stable_cycle",
                    "budget": len(graph_selected),
                    "graph_nodes": len(graph_nodes),
                    "graph_edges": len(graph_edges),
                    "graph_adjustments": len(adjustments),
                    "positive_adjustments": positive_adjustments,
                    "negative_adjustments": negative_adjustments,
                    "selected_set_delta": len(graph_selected ^ agent_selected),
                    "recovered_false_negatives": len(recovered),
                    "introduced_false_positives": len(introduced_fp),
                    "trace_completeness": round(trace_completeness, 6),
                    "replay_success": str(bool(replay_selected) and replay_selected == graph_selected).lower(),
                    "disagreement_count": disagreement_count,
                    "false_negative_memory_size": graph_artifact.get("analysis", {}).get("false_negative_memory_size", 0),
                }
            )
            adjustment_rows.append(
                {
                    "system": case["system"],
                    "domain": case["domain"],
                    "cycle": truth.get("cycle_index", cycle_root.name),
                    "adjustment_count": len(adjustments),
                    "positive_adjustments": positive_adjustments,
                    "negative_adjustments": negative_adjustments,
                    "mean_adjustment": round(mean([_float(value) for value in adjustments.values()]) if adjustments else 0.0, 6),
                    "max_adjustment": round(max([_float(value) for value in adjustments.values()]) if adjustments else 0.0, 6),
                    "min_adjustment": round(min([_float(value) for value in adjustments.values()]) if adjustments else 0.0, 6),
                }
            )
            for test_id in recovered:
                recovery_rows.append(
                    {
                        "system": case["system"],
                        "domain": case["domain"],
                        "cycle": truth.get("cycle_index", cycle_root.name),
                        "test_id": test_id,
                        "recovery_type": "graph_selected_agent_missed",
                        "graph_adjustment": round(_float(adjustments.get(test_id)), 6),
                    }
                )

    save_csv(output_root / "graph_trace_metrics.csv", metric_rows)
    save_csv(output_root / "graph_adjustment_summary.csv", adjustment_rows)
    save_csv(output_root / "graph_recovery_cases.csv", recovery_rows)
    return {
        "graph_trace_metrics": metric_rows,
        "graph_adjustment_summary": adjustment_rows,
        "graph_recovery_cases": recovery_rows,
    }


def build_budget_sensitivity(run_roots: Sequence[Path], output_dir: Path) -> dict[str, list[dict[str, Any]]]:
    output_root = ensure_dir(output_dir / "budget_sensitivity")
    rows: list[dict[str, Any]] = []
    for matrix_root in run_roots:
        summary = load_json(matrix_root / "multi_case_study_summary.json", default={})
        budget_k = _int(summary.get("settings", {}).get("budget_k"), _int(str(matrix_root.name).split("b")[-1]))
        for case in case_runs(matrix_root):
            aggregate_rows = _read_csv(case["result_dir"] / "aggregate_metrics.csv")
            for item in aggregate_rows:
                rows.append(
                    {
                        "run_id": summary.get("run_id", matrix_root.name),
                        "budget_k": budget_k,
                        "system": case["system"],
                        "domain": case["domain"],
                        "predictor": item.get("predictor", ""),
                        "recall_at_budget": _float(item.get("macro_recall_at_budget")),
                        "f1_at_budget": _float(item.get("macro_f1_at_budget")),
                        "false_negative_rate": _float(item.get("macro_missed_impact_rate")),
                        "risk_weighted_recall_at_budget": _float(item.get("macro_risk_weighted_recall_at_budget")),
                        "ndcg_at_budget": _float(item.get("macro_ndcg_at_budget")),
                        "mrr_at_budget": _float(item.get("macro_mrr_at_budget")),
                        "candidate_reduction": _float(item.get("macro_candidate_reduction")),
                    }
                )

    marginal_rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["system"]), str(row["predictor"]))].append(row)
    for (system, predictor), items in grouped.items():
        ordered = sorted(items, key=lambda item: int(item["budget_k"]))
        for previous, current in zip(ordered, ordered[1:]):
            delta_budget = int(current["budget_k"]) - int(previous["budget_k"])
            delta_recall = _float(current["recall_at_budget"]) - _float(previous["recall_at_budget"])
            marginal_rows.append(
                {
                    "system": system,
                    "predictor": predictor,
                    "from_budget": previous["budget_k"],
                    "to_budget": current["budget_k"],
                    "delta_budget": delta_budget,
                    "delta_recall_at_budget": round(delta_recall, 6),
                    "marginal_recall_gain_per_test": round(delta_recall / delta_budget, 6) if delta_budget else 0.0,
                    "delta_f1_at_budget": round(_float(current["f1_at_budget"]) - _float(previous["f1_at_budget"]), 6),
                }
            )

    save_csv(output_root / "budget_sensitivity.csv", rows)
    save_csv(output_root / "marginal_gain.csv", marginal_rows)
    return {"budget_sensitivity": rows, "marginal_gain": marginal_rows}


def build_icse_tables(matrix_root: Path, output_dir: Path, *, budget_roots: Sequence[Path] = ()) -> dict[str, list[dict[str, Any]]]:
    output_root = ensure_dir(output_dir / "icse_tables")
    summary = load_json(matrix_root / "multi_case_study_summary.json", default={})
    settings = summary.get("settings", {})
    cases = case_runs(matrix_root)
    failure_outputs = build_failure_analysis(matrix_root, output_dir)
    graph_outputs = build_graph_trace_analysis(matrix_root, output_dir)
    ci_rows = build_metric_confidence_intervals(matrix_root, output_root)
    budget_outputs = build_budget_sensitivity(budget_roots or [matrix_root], output_dir)

    study_rows = [
        {
            "system": case["system"],
            "domain": case["domain"],
            "tests": case["test_count"],
            "snapshots": settings.get("cycles", ""),
            "replicates": settings.get("replicates", ""),
            "budget_k": settings.get("budget_k", ""),
            "monolithic": "yes",
            "agent_team": "yes",
            "langgraph": "yes",
        }
        for case in cases
    ]
    save_csv(output_root / "table1_study_matrix.csv", study_rows)

    ambiguous_by_system = Counter(row["system"] for row in failure_outputs["ambiguous_cases"])
    ground_truth_rows = [
        {
            "system": case["system"],
            "impact_rule_types_used": "verdict;retrieval;semantic;pass_rate;confidence" if case["case_study_id"] == "nutrosal_rag" else (
                "contracts;call_graph;seeded_rules;verdict;retrieval;semantic" if case["case_study_id"] == "microservice_app" else "workflow_policy;risk_dependency;verdict;retrieval;semantic"
            ),
            "manual_audit": "no",
            "ambiguous_cases": ambiguous_by_system.get(case["system"], 0),
            "notes": "benchmark-derived labels; human validation remains future work",
        }
        for case in cases
    ]
    save_csv(output_root / "table2_ground_truth_rules.csv", ground_truth_rows)
    save_csv(output_root / "table3_baseline_families.csv", BASELINE_FAMILIES)

    result_rows: list[dict[str, Any]] = []
    for case in cases:
        aggregate_rows = _read_csv(case["result_dir"] / "aggregate_metrics.csv")
        for row in aggregate_rows:
            result_rows.append(
                {
                    "system": case["system"],
                    "domain": case["domain"],
                    "predictor": row.get("predictor", ""),
                    "precision_at_budget": row.get("macro_precision_at_budget", ""),
                    "recall_at_budget": row.get("macro_recall_at_budget", ""),
                    "f1_at_budget": row.get("macro_f1_at_budget", ""),
                    "false_negative_rate": row.get("macro_missed_impact_rate", ""),
                    "risk_weighted_recall_at_budget": row.get("macro_risk_weighted_recall_at_budget", ""),
                    "ndcg_at_budget": row.get("macro_ndcg_at_budget", ""),
                    "candidate_reduction": row.get("macro_candidate_reduction", ""),
                }
            )
    save_csv(output_root / "table4_recall_f1_by_system.csv", result_rows)
    save_csv(output_root / "table5_budget_sensitivity.csv", budget_outputs["budget_sensitivity"])

    ablation_rows: list[dict[str, Any]] = []
    for case in cases:
        for row in _read_csv(case["result_dir"] / "ablation_metrics.csv"):
            enriched = {"system": case["system"], "domain": case["domain"], **row}
            ablation_rows.append(enriched)
    save_csv(output_root / "table6_ablation_by_domain.csv", ablation_rows)
    save_csv(output_root / "table7_failure_mode_taxonomy.csv", FAILURE_MODE_TAXONOMY)
    save_csv(output_root / "table8_graph_observability_metrics.csv", graph_outputs["graph_trace_metrics"])

    artifact_rows = [
        {"artifact": "results", "path": str(matrix_root), "description": "Extended matrix run outputs.", "exists": str(matrix_root.exists()).lower()},
        {"artifact": "tables", "path": str(output_root), "description": "ICSE publication tables.", "exists": str(output_root.exists()).lower()},
        {"artifact": "failure_analysis", "path": str(output_dir / "failure_analysis"), "description": "False-negative cases and failure-mode labels.", "exists": str((output_dir / "failure_analysis").exists()).lower()},
        {"artifact": "graph_analysis", "path": str(output_dir / "graph_analysis"), "description": "LangGraph trace and recovery metrics.", "exists": str((output_dir / "graph_analysis").exists()).lower()},
        {"artifact": "microservice_contracts", "path": str(ROOT / "data" / "case_studies" / "microservice" / "contracts"), "description": "OpenAPI-style microservice contracts.", "exists": str((ROOT / "data" / "case_studies" / "microservice" / "contracts").exists()).lower()},
        {"artifact": "service_call_graph", "path": str(ROOT / "data" / "case_studies" / "microservice" / "service_call_graph.json"), "description": "Microservice service call graph.", "exists": str((ROOT / "data" / "case_studies" / "microservice" / "service_call_graph.json").exists()).lower()},
    ]
    save_csv(output_root / "table9_artifact_contents.csv", artifact_rows)

    manifest = {
        "source_run": str(matrix_root),
        "settings": settings,
        "generated_tables": sorted(path.name for path in output_root.glob("*.csv")),
        "notes": "ICSE extension tables use benchmark-derived labels; manual audit columns are present but unfilled.",
    }
    save_json(output_root / "manifest.json", manifest)
    return {
        "study_matrix": study_rows,
        "ground_truth_rules": ground_truth_rows,
        "baseline_families": BASELINE_FAMILIES,
        "recall_f1_by_system": result_rows,
        "budget_sensitivity": budget_outputs["budget_sensitivity"],
        "ablation_by_domain": ablation_rows,
        "failure_taxonomy": FAILURE_MODE_TAXONOMY,
        "graph_metrics": graph_outputs["graph_trace_metrics"],
        "artifact_contents": artifact_rows,
        "metric_confidence_intervals": ci_rows,
    }


def write_run_manifest(matrix_root: Path, *, run_id: str, budgets: Sequence[int], threshold_profile: str = "default") -> Path:
    ensure_dir(matrix_root)
    commit_hash = ""
    try:
        import subprocess

        commit_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        commit_hash = "unavailable"
    summary = load_json(matrix_root / "multi_case_study_summary.json", default={})
    settings = summary.get("settings", {})
    lines = [
        f"# ICSE Extended Matrix Manifest: {run_id}",
        "",
        f"- Commit hash: `{commit_hash}`",
        f"- Backend: `{settings.get('backend', 'simple')}`",
        f"- Cycles: `{settings.get('cycles', '')}`",
        f"- Replicates: `{settings.get('replicates', '')}`",
        f"- Primary budget: `{settings.get('budget_k', '')}`",
        f"- Budget sweep: `{', '.join(str(item) for item in budgets)}`",
        f"- Threshold profile: `{threshold_profile}`",
        f"- Systems: `{', '.join(item.get('system_label', item.get('case_study_id', '')) for item in summary.get('case_studies', []))}`",
        "- Anonymization policy: synthetic or public-source-derived case-study artifacts only; no private user data.",
        "",
        "## Script Versions",
        "",
        "- `scripts/run_multi_case_study_matrix.py`",
        "- `scripts/make_icse_tables.py`",
        "- `scripts/make_icse_figures.py`",
        "- `scripts/make_failure_analysis.py`",
        "- `scripts/make_graph_trace_analysis.py`",
        "- `scripts/make_budget_sensitivity.py`",
    ]
    path = matrix_root / "manifest.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


