from __future__ import annotations

import argparse
from pathlib import Path

from _common import ROOT
from trace_select.icse_analysis import build_graph_trace_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ICSE LangGraph observability and recovery tables.")
    parser.add_argument("--run-id", default="icse_extended_matrix_b30")
    parser.add_argument("--matrix-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    matrix_root = args.matrix_root or (ROOT / "results" / args.run_id)
    output_dir = args.output_dir or matrix_root
    outputs = build_graph_trace_analysis(matrix_root, output_dir)
    print(f"[OK] graph_trace_metrics={len(outputs['graph_trace_metrics'])} -> {output_dir / 'graph_analysis'}")


if __name__ == "__main__":
    main()


