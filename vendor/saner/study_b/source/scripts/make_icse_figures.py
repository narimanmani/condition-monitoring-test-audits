from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from _common import ROOT
from app.utils import ensure_dir


PLOT_METHODS = [
    "structural_cdm",
    "retrieval_only",
    "semantic_only",
    "monolithic_fusion",
    "domain_adaptive_fusion",
    "agent_consensus",
    "agent_graph",
]


def _save_empty(path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.text(0.5, 0.5, "No data available", ha="center", va="center")
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() and path.stat().st_size > 0 else pd.DataFrame()


def recall_curve(budget_df: pd.DataFrame, output_dir: Path) -> None:
    path = output_dir / "recall_at_budget_by_method.png"
    if budget_df.empty:
        _save_empty(path, "Recall@budget by method")
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    subset = budget_df[budget_df["predictor"].isin(PLOT_METHODS)].copy()
    for predictor, group in subset.groupby("predictor"):
        grouped = group.groupby("budget_k")["recall_at_budget"].mean().reset_index()
        ax.plot(grouped["budget_k"], grouped["recall_at_budget"], marker="o", label=predictor)
    ax.set_xlabel("Budget K")
    ax.set_ylabel("Recall@budget")
    ax.set_title("Recall@budget by method")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def risk_weighted_curve(budget_df: pd.DataFrame, output_dir: Path) -> None:
    path = output_dir / "risk_weighted_recall_at_budget.png"
    if budget_df.empty:
        _save_empty(path, "Risk-weighted recall@budget")
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    subset = budget_df[budget_df["predictor"].isin(PLOT_METHODS)].copy()
    for predictor, group in subset.groupby("predictor"):
        grouped = group.groupby("budget_k")["risk_weighted_recall_at_budget"].mean().reset_index()
        ax.plot(grouped["budget_k"], grouped["risk_weighted_recall_at_budget"], marker="o", label=predictor)
    ax.set_xlabel("Budget K")
    ax.set_ylabel("Risk-weighted recall@budget")
    ax.set_title("Risk-weighted recall@budget by method")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def candidate_vs_selected(result_df: pd.DataFrame, output_dir: Path) -> None:
    path = output_dir / "candidate_view_vs_selected_view.png"
    if result_df.empty:
        _save_empty(path, "Candidate-view vs selected-view")
        return
    subset = result_df[result_df["predictor"].isin(PLOT_METHODS)].copy()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(subset["candidate_reduction"], subset["recall_at_budget"])
    for _, row in subset.iterrows():
        ax.annotate(row["predictor"], (row["candidate_reduction"], row["recall_at_budget"]), fontsize=7)
    ax.set_xlabel("Candidate reduction")
    ax.set_ylabel("Recall@budget")
    ax.set_title("Candidate reduction vs selected recall")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def failure_modes(failure_df: pd.DataFrame, output_dir: Path) -> None:
    path = output_dir / "failure_modes_by_domain.png"
    if failure_df.empty:
        _save_empty(path, "Failure modes by domain")
        return
    value_cols = [col for col in failure_df.columns if col not in {"failure_mode_code", "failure_mode", "description", "total"}]
    plot_df = failure_df.set_index("failure_mode_code")[value_cols]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_df.T.plot(kind="bar", stacked=True, ax=ax)
    ax.set_xlabel("System")
    ax.set_ylabel("False-negative count")
    ax.set_title("False-negative modes by system")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def graph_adjustments(graph_df: pd.DataFrame, output_dir: Path) -> None:
    path = output_dir / "graph_recovery_and_adjustments.png"
    if graph_df.empty:
        _save_empty(path, "Graph recovery and adjustments")
        return
    grouped = graph_df.groupby("system")[["graph_adjustments", "recovered_false_negatives", "introduced_false_positives"]].mean()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    grouped.plot(kind="bar", ax=ax)
    ax.set_ylabel("Mean per cycle")
    ax.set_title("Graph adjustments and recovery")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def service_results(service_df: pd.DataFrame, output_dir: Path) -> None:
    path = output_dir / "service_level_microservice_results.png"
    if service_df.empty:
        _save_empty(path, "Service-level microservice results")
        return
    subset = service_df[service_df["method"].isin(["Dependency Only", "Monolithic", "TRACE-SELECT", "Agent Team + Graph"])].copy()
    grouped = subset.groupby(["service", "method"])["f1"].mean().reset_index()
    pivot = grouped.pivot(index="service", columns="method", values="f1")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("Mean F1")
    ax.set_title("Microservice F1 by service")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ICSE paper figures from generated tables.")
    parser.add_argument("--run-id", default="icse_extended_matrix_b30")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--tables-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    run_root = args.results_dir / args.run_id
    tables_dir = args.tables_dir or (run_root / "icse_tables")
    output_dir = ensure_dir(args.output_dir or (run_root / "icse_figures"))
    budget_df = _read(run_root / "budget_sensitivity" / "budget_sensitivity.csv")
    result_df = _read(tables_dir / "table4_recall_f1_by_system.csv")
    failure_df = _read(run_root / "failure_analysis" / "failure_mode_summary.csv")
    graph_df = _read(run_root / "graph_analysis" / "graph_trace_metrics.csv")
    service_df = _read(run_root / "per_service_results.csv")

    recall_curve(budget_df, output_dir)
    risk_weighted_curve(budget_df, output_dir)
    candidate_vs_selected(result_df, output_dir)
    failure_modes(failure_df, output_dir)
    graph_adjustments(graph_df, output_dir)
    service_results(service_df, output_dir)
    print(f"[OK] ICSE figures -> {output_dir}")


if __name__ == "__main__":
    main()


