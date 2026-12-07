from __future__ import annotations

import argparse
from pathlib import Path

from _common import ROOT
from trace_select.icse_analysis import build_budget_sensitivity


def _parse_run_ids(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect budget-sweep outputs into ICSE budget-sensitivity tables.")
    parser.add_argument("--run-ids", default="")
    parser.add_argument("--run-glob", default="icse_extended_matrix_b*")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if args.run_ids:
        run_roots = [args.results_dir / run_id for run_id in _parse_run_ids(args.run_ids)]
    else:
        run_roots = sorted(path for path in args.results_dir.glob(args.run_glob) if (path / "multi_case_study_summary.json").exists())
    if not run_roots:
        raise SystemExit("No budget-sweep run roots found.")
    output_dir = args.output_dir or (args.results_dir / "icse_budget_sensitivity")
    outputs = build_budget_sensitivity(run_roots, output_dir)
    print(f"[OK] budget_rows={len(outputs['budget_sensitivity'])} -> {output_dir / 'budget_sensitivity'}")


if __name__ == "__main__":
    main()


