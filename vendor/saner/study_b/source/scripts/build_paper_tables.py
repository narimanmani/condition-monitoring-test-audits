from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from _common import ROOT
from app.utils import ensure_dir


def extract_snapshot_id(manifest: dict) -> str | None:
    snapshot = manifest.get('snapshot')
    if not isinstance(snapshot, dict):
        return None
    return snapshot.get('snapshot_id')


def collect_runs(results_dir: Path) -> pd.DataFrame:
    rows = []
    for summary_path in results_dir.glob('*/**/summary.json'):
        if 'bundles' in summary_path.parts:
            continue
        manifest_path = summary_path.parent / 'manifest.json'
        if not manifest_path.exists():
            continue
        summary = json.loads(summary_path.read_text())
        manifest = json.loads(manifest_path.read_text())
        rows.append({
            'configuration': manifest['configuration'],
            'run_id': manifest['run_id'],
            'run_label': manifest['run_label'],
            'backend': manifest['backend'],
            'experiment_mode': manifest['experiment_mode'],
            'snapshot_id': extract_snapshot_id(manifest),
            **summary,
        })
    return pd.DataFrame(rows)


def aggregate(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    subset = df[df['experiment_mode'] == mode].copy()
    if subset.empty:
        return subset
    numeric_cols = [
        'tests_executed', 'candidate_tests', 'impacted_tests', 'scheduled_tests', 'pass_rate', 'runtime_ms',
        'energy_wh', 'cost_usd', 'ttfcd_ms', 'critical_failures', 'cv', 'ce', 'crisk', 'ranking_stability',
        'coverage_delta_cv', 'coverage_delta_ce', 'coverage_delta_crisk', 'detected_drift_event_count', 'failures_found',
    ]
    numeric_cols = [col for col in numeric_cols if col in subset.columns]
    grouped = subset.groupby('configuration')[numeric_cols].agg(['mean', 'std', 'min', 'max'])
    grouped.columns = [f'{metric}_{agg}' for metric, agg in grouped.columns]
    grouped = grouped.reset_index()
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser(description='Build paper-ready summary tables.')
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results' / 'paper_tables')
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    df = collect_runs(args.results_dir)
    if df.empty:
        raise SystemExit('No structured run summaries found under results/.')

    main_results = aggregate(df, 'static_snapshot_eval')
    ablation_results = main_results.copy()
    cycle_results = df[df['experiment_mode'] == 'drift_eval'].sort_values(['run_label', 'cycle_index'])

    main_results.to_csv(args.output_dir / 'main_results.csv', index=False)
    ablation_results.to_csv(args.output_dir / 'ablation_results.csv', index=False)
    cycle_results.to_csv(args.output_dir / 'cycle_results.csv', index=False)
    print(f'Wrote tables to {args.output_dir}')


if __name__ == '__main__':
    main()


