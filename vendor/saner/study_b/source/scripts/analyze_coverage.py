from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Sequence

from _common import ROOT, ensure_dir, load_json, load_tests, save_json
from trace_select.scl.pbg import PromptBehaviorGraph


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze SCL coverage with risk-aware breakdowns, coverage efficiency, "
            "and optional cross-run coverage-vs-budget outputs."
        )
    )
    parser.add_argument("--coverage-file", type=Path, default=None, help="Path to an SCL coverage artifact such as pbg.json.")
    parser.add_argument("--test-catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Path for the single-run coverage analysis JSON.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        action="append",
        default=[],
        help="Result directory for a run. May be supplied multiple times for cross-run analysis.",
    )
    parser.add_argument(
        "--budget-output",
        type=Path,
        default=ROOT / "results" / "coverage_vs_budget.json",
        help="Where to save the coverage-vs-budget dataset when run directories are provided.",
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=ROOT / "results" / "plots",
        help="Directory for optional matplotlib plots.",
    )
    return parser.parse_args()


def _load_pbg(path: Path) -> PromptBehaviorGraph:
    payload = load_json(path, default={})
    if not isinstance(payload, dict) or "nodes" not in payload or "covered_nodes" not in payload:
        raise ValueError(f"Unsupported coverage artifact for PBG analysis: {path}")
    return PromptBehaviorGraph.from_dict(payload)


def _load_summary_from_run_dir(run_dir: Path) -> Dict[str, Any]:
    if run_dir.is_file():
        payload = load_json(run_dir, default={})
        if isinstance(payload, dict) and "cycle_summaries" in payload:
            cycle_summaries = payload.get("cycle_summaries", [])
            return dict(cycle_summaries[-1]) if cycle_summaries else {}
        return payload if isinstance(payload, dict) else {}

    run_summary_path = run_dir / "run_summary.json"
    if run_summary_path.exists():
        payload = load_json(run_summary_path, default={})
        if isinstance(payload, dict):
            cycle_summaries = payload.get("cycle_summaries", [])
            if cycle_summaries:
                return dict(cycle_summaries[-1])
            return payload

    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        payload = load_json(summary_path, default={})
        return payload if isinstance(payload, dict) else {}

    raise FileNotFoundError(f"Could not find run summary under {run_dir}")


def _load_run_config(run_dir: Path) -> Dict[str, Any]:
    if run_dir.is_file():
        return {}
    run_config_path = run_dir / "run_config.json"
    payload = load_json(run_config_path, default={})
    return payload if isinstance(payload, dict) else {}


def _stage_labels_for_test(test_case: Any) -> List[str]:
    expected_trace = test_case.metadata.get("expected_trace", ["retrieve", "compose", "finalize"])
    return [f"{test_case.intent}:{stage}" for stage in expected_trace]


def _compute_crisk_from_pbg(pbg: PromptBehaviorGraph, edge_lambda: float = 0.5) -> float:
    covered_node_weight = sum(pbg.node_weights.get(node_id, 1.0) for node_id in pbg.covered_nodes)
    total_node_weight = max(sum(pbg.node_weights.values()), 1.0)
    covered_edge_weight = sum(pbg.edge_weights.get(f"{src}->{dst}", 1.0) for src, dst in pbg.covered_edges)
    total_edge_weight = max(sum(pbg.edge_weights.values()), 1.0)
    return round((covered_node_weight + edge_lambda * covered_edge_weight) / (total_node_weight + edge_lambda * total_edge_weight), 6)


def _covered_stage_map(pbg: PromptBehaviorGraph) -> Dict[str, set[str]]:
    stage_map: Dict[str, set[str]] = {}
    for node_id, node in pbg.nodes.items():
        if node_id not in pbg.covered_nodes:
            continue
        for step_id in node.member_step_ids:
            parts = step_id.split(":")
            if len(parts) < 2:
                continue
            test_id, stage = parts[0], parts[1]
            stage_map.setdefault(test_id, set()).add(stage)
    return stage_map


def _bucket_name(risk: int) -> str:
    if risk >= 4:
        return "high"
    if risk == 3:
        return "medium"
    return "low"


def compute_coverage_by_risk(test_catalog: Path, pbg: PromptBehaviorGraph) -> Dict[str, Any]:
    tests = load_tests(test_catalog)
    covered_stage_map = _covered_stage_map(pbg)
    counters: Dict[str, Dict[str, int]] = {
        "high": {"covered": 0, "total": 0},
        "medium": {"covered": 0, "total": 0},
        "low": {"covered": 0, "total": 0},
    }
    per_test: List[Dict[str, Any]] = []

    for test_case in tests:
        labels = _stage_labels_for_test(test_case)
        expected_stages = [label.split(":", 1)[1] for label in labels]
        covered = bool(expected_stages) and all(stage in covered_stage_map.get(test_case.test_id, set()) for stage in expected_stages)
        bucket = _bucket_name(test_case.risk)
        counters[bucket]["total"] += 1
        counters[bucket]["covered"] += int(covered)
        per_test.append(
            {
                "test_id": test_case.test_id,
                "risk": test_case.risk,
                "risk_bucket": bucket,
                "covered": covered,
                "required_labels": labels,
            }
        )

    coverage_by_risk = {
        bucket: round(values["covered"] / max(values["total"], 1), 4)
        for bucket, values in counters.items()
    }
    return {
        "coverage_by_risk": coverage_by_risk,
        "risk_bucket_counts": counters,
        "per_test": per_test,
    }


def compute_coverage_efficiency(crisk: float, tests_executed: float) -> float:
    if tests_executed <= 0:
        return 0.0
    return round(crisk / tests_executed, 6)


def build_budget_curve(run_dirs: Sequence[Path]) -> List[Dict[str, Any]]:
    dataset: List[Dict[str, Any]] = []
    for run_dir in run_dirs:
        summary = _load_summary_from_run_dir(run_dir)
        config = _load_run_config(run_dir)
        runtime_budget_ms = int(config.get("budget_runtime_ms", summary.get("budget_available", {}).get("max_runtime_ms", 0) or 0))
        row = {
            "run_id": summary.get("run_id", run_dir.name),
            "configuration": summary.get("configuration", config.get("mode", run_dir.name)),
            "budget": runtime_budget_ms,
            "runtime_budget_ms": runtime_budget_ms,
            "energy_budget_wh": float(config.get("budget_energy_wh", summary.get("budget_available", {}).get("max_energy_wh", 0.0) or 0.0)),
            "cost_budget_usd": float(config.get("budget_cost_usd", summary.get("budget_available", {}).get("max_cost_usd", 0.0) or 0.0)),
            "Crisk": float(summary.get("crisk", 0.0)),
            "runtime_ms": float(summary.get("runtime_ms", 0.0)),
            "energy_wh": float(summary.get("energy_wh", 0.0)),
            "cost_usd": float(summary.get("cost_usd", 0.0)),
            "tests_executed": float(summary.get("tests_executed", 0.0)),
        }
        dataset.append(row)
    dataset.sort(key=lambda item: (item["budget"], item["configuration"], item["run_id"]))
    return dataset


def maybe_generate_plots(analysis_payload: Dict[str, Any] | None, budget_curve: Sequence[Dict[str, Any]], plot_dir: Path) -> List[str]:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return []

    ensure_dir(plot_dir)
    artifact_paths: List[str] = []

    if budget_curve:
        sorted_curve = sorted(budget_curve, key=lambda item: item["budget"])
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot([item["budget"] for item in sorted_curve], [item["Crisk"] for item in sorted_curve], marker="o")
        ax.set_xlabel("Runtime budget (ms)")
        ax.set_ylabel("Crisk")
        ax.set_title("Coverage vs budget")
        ax.grid(True, alpha=0.3)
        output_path = plot_dir / "coverage_vs_budget.png"
        fig.tight_layout()
        fig.savefig(output_path, dpi=200)
        plt.close(fig)
        artifact_paths.append(str(output_path))

    if analysis_payload is not None:
        risk_values = analysis_payload.get("coverage_by_risk", {})
        if risk_values:
            labels = ["high", "medium", "low"]
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(labels, [risk_values.get(label, 0.0) for label in labels], color=["#c0392b", "#f39c12", "#2980b9"])
            ax.set_ylim(0.0, 1.0)
            ax.set_ylabel("Coverage")
            ax.set_title("Coverage by risk bucket")
            output_path = plot_dir / "coverage_by_risk.png"
            fig.tight_layout()
            fig.savefig(output_path, dpi=200)
            plt.close(fig)
            artifact_paths.append(str(output_path))

    return artifact_paths


def main() -> None:
    args = parse_args()

    analysis_payload: Dict[str, Any] | None = None
    if args.coverage_file is not None:
        pbg = _load_pbg(args.coverage_file)
        run_summary = _load_summary_from_run_dir(args.run_dir[0]) if args.run_dir else {}
        risk_payload = compute_coverage_by_risk(args.test_catalog, pbg)
        crisk = float(run_summary.get("crisk", _compute_crisk_from_pbg(pbg)))
        tests_executed = float(run_summary.get("tests_executed", 0.0))
        analysis_payload = {
            **risk_payload,
            "coverage_efficiency": compute_coverage_efficiency(crisk, tests_executed),
            "crisk": crisk,
            "tests_executed": tests_executed,
            "coverage_file": str(args.coverage_file),
        }
        save_json(args.output, analysis_payload)
        print(f"Saved coverage analysis to {args.output}")

    budget_curve = build_budget_curve(args.run_dir) if args.run_dir else []
    if budget_curve:
        save_json(args.budget_output, budget_curve)
        print(f"Saved coverage-vs-budget data to {args.budget_output}")
        if analysis_payload is None:
            save_json(args.output, {"coverage_vs_budget": budget_curve})
            print(f"Saved aggregate coverage analysis to {args.output}")

    plot_paths = maybe_generate_plots(analysis_payload, budget_curve, args.plot_dir)
    if plot_paths:
        print("Saved plots:")
        for path in plot_paths:
            print(f"- {path}")


if __name__ == "__main__":
    main()


