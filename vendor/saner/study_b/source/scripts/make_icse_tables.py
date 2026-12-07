from __future__ import annotations

import argparse
from pathlib import Path

from _common import ROOT
from trace_select.icse_analysis import build_icse_tables, write_run_manifest


def _parse_run_ids(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ICSE publication tables from an extended matrix run.")
    parser.add_argument("--run-id", default="icse_extended_matrix_b30")
    parser.add_argument("--matrix-root", type=Path)
    parser.add_argument("--budget-run-ids", default="")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--threshold-profile", default="default")
    args = parser.parse_args()

    matrix_root = args.matrix_root or (args.results_dir / args.run_id)
    output_dir = args.output_dir or matrix_root
    budget_roots = [args.results_dir / run_id for run_id in _parse_run_ids(args.budget_run_ids)]
    outputs = build_icse_tables(matrix_root, output_dir, budget_roots=budget_roots)
    budgets = sorted({int(row["budget_k"]) for row in outputs["budget_sensitivity"]}) if outputs["budget_sensitivity"] else []
    manifest_path = write_run_manifest(matrix_root, run_id=args.run_id, budgets=budgets, threshold_profile=args.threshold_profile)
    print(f"[OK] ICSE tables -> {output_dir / 'icse_tables'}")
    print(f"[OK] Manifest -> {manifest_path}")


if __name__ == "__main__":
    main()


