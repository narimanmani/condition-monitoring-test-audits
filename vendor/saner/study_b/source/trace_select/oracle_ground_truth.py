from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from app.utils import load_json, save_json


def derive_human_label(test_row: Dict[str, Any]) -> str:
    metadata = test_row.get("metadata") or {}
    expected_properties = {str(value).strip().lower() for value in test_row.get("expected_properties", [])}
    reference_answer = str(metadata.get("reference_answer", "")).strip()

    requires_abstention = bool({"fallback", "asks_for_clarification"} & expected_properties)
    has_reference_answer = bool(reference_answer)
    return "fail" if requires_abstention or not has_reference_answer else "pass"


def build_ground_truth_rows(catalog_path: Path) -> List[Dict[str, str]]:
    payload = load_json(catalog_path, default=[])
    if not isinstance(payload, list):
        raise ValueError("Test catalog must be a JSON array.")

    rows: List[Dict[str, str]] = []
    for item in payload:
        if not isinstance(item, dict) or "test_id" not in item:
            raise ValueError("Every catalog row must be an object containing test_id.")
        rows.append(
            {
                "test_id": str(item["test_id"]),
                "human_label": derive_human_label(item),
            }
        )
    return rows


def ensure_ground_truth(catalog_path: Path, ground_truth_path: Path) -> List[Dict[str, str]]:
    rows = build_ground_truth_rows(catalog_path)
    save_json(ground_truth_path, rows)
    return rows


