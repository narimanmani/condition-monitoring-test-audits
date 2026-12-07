from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from app.utils import load_json


def _normalize_ground_truth(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        return payload["samples"]
    raise ValueError("Ground truth must be a list or an object with a 'samples' list.")


def _normalize_verdicts(payload: Any) -> Dict[str, Dict[str, Any]]:
    if isinstance(payload, dict):
        if all(isinstance(value, dict) for value in payload.values()):
            return {str(test_id): value for test_id, value in payload.items()}
        if isinstance(payload.get("verdicts"), dict):
            return {str(test_id): value for test_id, value in payload["verdicts"].items()}
    if isinstance(payload, list):
        verdicts: Dict[str, Dict[str, Any]] = {}
        for row in payload:
            if isinstance(row, dict) and "test_id" in row:
                verdicts[str(row["test_id"])] = row
        if verdicts:
            return verdicts
    raise ValueError("Test results must be a verdict mapping, a payload with 'verdicts', or a list containing test_id rows.")


def _predicted_label(verdict_row: Dict[str, Any]) -> str:
    if "predicted_label" in verdict_row:
        label = str(verdict_row["predicted_label"]).strip().lower()
        if label in {"pass", "fail"}:
            return label
    if "passed" in verdict_row:
        return "pass" if bool(verdict_row["passed"]) else "fail"
    if "verdict" in verdict_row:
        label = str(verdict_row["verdict"]).strip().lower()
        if label in {"pass", "fail"}:
            return label
    raise ValueError("Verdict row does not include a recognizable pass/fail label.")


def _safe_rate(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def evaluate(test_results_path: Path, ground_truth_path: Path, include_unmatched: bool = False) -> Dict[str, Any]:
    verdicts = _normalize_verdicts(load_json(test_results_path, default={}))
    ground_truth_rows = _normalize_ground_truth(load_json(ground_truth_path, default=[]))

    comparisons: List[Dict[str, str]] = []
    unmatched_ground_truth_ids: List[str] = []
    for row in ground_truth_rows:
        test_id = str(row["test_id"])
        human_label = str(row["human_label"]).strip().lower()
        if human_label not in {"pass", "fail"}:
            raise ValueError(f"Ground-truth label for {test_id} must be pass or fail, got: {row['human_label']}")
        verdict = verdicts.get(test_id)
        if verdict is None:
            unmatched_ground_truth_ids.append(test_id)
            continue
        comparisons.append(
            {
                "test_id": test_id,
                "predicted_label": _predicted_label(verdict),
                "human_label": human_label,
            }
        )

    total_samples = len(comparisons)
    agreement_count = sum(1 for row in comparisons if row["predicted_label"] == row["human_label"])
    false_accept_count = sum(
        1 for row in comparisons if row["predicted_label"] == "pass" and row["human_label"] == "fail"
    )
    false_reject_count = sum(
        1 for row in comparisons if row["predicted_label"] == "fail" and row["human_label"] == "pass"
    )

    metrics: Dict[str, Any] = {
        "total_samples": total_samples,
        "agreement_rate": _safe_rate(agreement_count, total_samples),
        "false_accept_rate": _safe_rate(false_accept_count, total_samples),
        "false_reject_rate": _safe_rate(false_reject_count, total_samples),
    }
    if include_unmatched:
        metrics["unmatched_ground_truth_count"] = len(unmatched_ground_truth_ids)
        metrics["unmatched_ground_truth_ids"] = unmatched_ground_truth_ids
    return metrics


