from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.utils import save_json
from trace_select.oracle_evaluation import evaluate
from trace_select.oracle_ground_truth import ensure_ground_truth


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate COL verdicts against oracle ground truth labels.")
    parser.add_argument("--test-results", type=Path, required=True, help="Path to COL verdicts/results JSON.")
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=ROOT / "testsuite" / "oracle_ground_truth.json",
        help="Path to oracle ground truth JSON.",
    )
    parser.add_argument(
        "--test-catalog",
        type=Path,
        default=ROOT / "testsuite" / "test_catalog.json",
        help="Catalog used to generate deterministic oracle labels when the ground-truth file is missing or stale.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output path for aggregate oracle metrics JSON.")
    parser.add_argument(
        "--include-unmatched",
        type=parse_bool,
        default=False,
        help="Whether to include unmatched ground-truth test identifiers in the output payload.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_ground_truth(catalog_path=args.test_catalog, ground_truth_path=args.ground_truth)
    metrics = evaluate(
        test_results_path=args.test_results,
        ground_truth_path=args.ground_truth,
        include_unmatched=args.include_unmatched,
    )
    save_json(args.output, metrics)
    print(f"Saved oracle evaluation metrics to {args.output}")


if __name__ == "__main__":
    main()


