from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from _common import ROOT
from app.utils import ensure_dir


def save_runtime_vs_crisk(main_results: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(main_results['runtime_ms_mean'], main_results['crisk_mean'])
    for _, row in main_results.iterrows():
        ax.annotate(row['configuration'], (row['runtime_ms_mean'], row['crisk_mean']))
    ax.set_xlabel('Runtime mean (ms)')
    ax.set_ylabel('Crisk mean')
    ax.set_title('Runtime vs Crisk')
    fig.tight_layout()
    fig.savefig(output_dir / 'runtime_vs_crisk.png', dpi=200)


def save_cost_vs_failures(main_results: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(main_results['cost_usd_mean'], main_results['critical_failures_mean'])
    for _, row in main_results.iterrows():
        ax.annotate(row['configuration'], (row['cost_usd_mean'], row['critical_failures_mean']))
    ax.set_xlabel('Cost mean (USD)')
    ax.set_ylabel('Critical failures mean')
    ax.set_title('Cost vs critical failures')
    fig.tight_layout()
    fig.savefig(output_dir / 'cost_vs_failures.png', dpi=200)


def save_ttfcd(cycle_results: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    if cycle_results.empty:
        ax.text(0.5, 0.5, 'No drift_eval data available', ha='center', va='center')
        ax.axis('off')
    else:
        for run_label, group in cycle_results.groupby('run_label'):
            ax.plot(group['cycle_index'], group['ttfcd_ms'], marker='o', label=run_label)
        ax.legend(loc='best')
        ax.set_xlabel('Cycle')
        ax.set_ylabel('TTFCD (ms)')
        ax.set_title('TTFCD across drift cycles')
    fig.tight_layout()
    fig.savefig(output_dir / 'ttfcd_comparison.png', dpi=200)


def save_ablation_bar(main_results: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(main_results['configuration'], main_results['scheduled_tests_mean'])
    ax.set_ylabel('Scheduled tests mean')
    ax.set_title('Ablation scheduled-test comparison')
    ax.tick_params(axis='x', rotation=20)
    fig.tight_layout()
    fig.savefig(output_dir / 'ablation_bar_chart.png', dpi=200)


def main() -> None:
    parser = argparse.ArgumentParser(description='Build paper-ready figures.')
    parser.add_argument('--tables-dir', type=Path, default=ROOT / 'results' / 'paper_tables')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results' / 'paper_figures')
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    main_results = pd.read_csv(args.tables_dir / 'main_results.csv')
    cycle_results_path = args.tables_dir / 'cycle_results.csv'
    cycle_results = pd.read_csv(cycle_results_path) if cycle_results_path.exists() else pd.DataFrame()

    save_runtime_vs_crisk(main_results, args.output_dir)
    save_cost_vs_failures(main_results, args.output_dir)
    save_ttfcd(cycle_results, args.output_dir)
    save_ablation_bar(main_results, args.output_dir)
    print(f'Wrote figures to {args.output_dir}')


if __name__ == '__main__':
    main()


