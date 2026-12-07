from __future__ import annotations

import argparse
from pathlib import Path

from _common import ROOT
from trace_select.icse_analysis import build_failure_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ICSE false-negative and failure-mode analysis tables.")
    parser.add_argument("--run-id", default="icse_extended_matrix_b30")
    parser.add_argument("--matrix-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--include-ablations", action="store_true")
    args = parser.parse_args()

    matrix_root = args.matrix_root or (ROOT / "results" / args.run_id)
    output_dir = args.output_dir or matrix_root
    outputs = build_failure_analysis(matrix_root, output_dir, include_ablations=args.include_ablations)
    print(f"[OK] false_negative_cases={len(outputs['false_negative_cases'])} -> {output_dir / 'failure_analysis'}")


if __name__ == "__main__":
    main()


