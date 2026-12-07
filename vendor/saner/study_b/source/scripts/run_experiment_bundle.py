from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from _common import ROOT
from app.utils import ensure_dir, save_json, utc_timestamp
from trace_select.experiment import create_snapshot, load_snapshot

CONFIGURATIONS = [
    ("baseline", "none", "baseline"),
    ("trace_select", "none", "trace_select"),
    ("ablation", "cdm", "ablation_cdm"),
    ("ablation", "rpe", "ablation_rpe"),
    ("ablation", "ras", "ablation_ras"),
]


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compatibility wrapper around scripts/run_experiment.py.")
    parser.add_argument("--backend", choices=["simple", "haystack"], default="simple")
    parser.add_argument("--docs-dir", type=Path, default=ROOT / "data" / "docs")
    parser.add_argument("--catalog", type=Path, default=ROOT / "testsuite" / "test_catalog.json")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--state-root", type=Path, default=ROOT / "state")
    parser.add_argument("--model-version", default="local-generator-v1")
    parser.add_argument("--baseline-model-version", default="baseline-generator-v1")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=7)
    parser.add_argument("--bundle-id", default=None)
    parser.add_argument(
        "--experiment-mode",
        choices=["static_snapshot_eval", "drift_eval"],
        default="drift_eval",
        help="Run independent one-cycle snapshot comparisons or a multi-cycle drift evaluation bundle.",
    )
    parser.add_argument("--evaluate-oracle", type=parse_bool, default=True)
    parser.add_argument("--ground-truth", type=Path, default=ROOT / "testsuite" / "oracle_ground_truth.json")
    return parser.parse_args()


def run_static_snapshot_bundle(args: argparse.Namespace, experiment_id: str) -> None:
    snapshot_root = ensure_dir(args.state_root / "snapshots")
    snapshot_dir = create_snapshot(
        snapshot_root=snapshot_root,
        docs_dir=args.docs_dir,
        catalog_path=args.catalog,
        model_version=args.model_version,
        backend=args.backend,
        snapshot_label=f"{experiment_id}_snapshot",
    )
    snapshot_manifest = load_snapshot(snapshot_dir)
    if snapshot_manifest is None:
        raise RuntimeError(f"Failed to create snapshot at {snapshot_dir}")

    manifest = []
    for repeat_index in range(args.repeats):
        seed = args.seed_start + repeat_index
        for mode, ablation_target, label in CONFIGURATIONS:
            run_id = f"{experiment_id}_{label}_rep{repeat_index + 1:02d}"
            model_version = args.baseline_model_version if mode == "baseline" else args.model_version
            state_dir = args.state_root / experiment_id / label / f"rep_{repeat_index + 1:02d}"
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "run_ci_cycle.py"),
                "--mode",
                mode,
                "--ablation-target",
                ablation_target,
                "--cycles",
                "1",
                "--budget-runtime-ms",
                "180000",
                "--budget-energy-wh",
                "120.0",
                "--budget-cost-usd",
                "8.0",
                "--model-version",
                model_version,
                "--index-version",
                f"static-snapshot-seed-{seed}",
                "--corpus-path",
                snapshot_manifest["docs_dir"],
                "--test-catalog",
                snapshot_manifest["catalog_path"],
                "--output-dir",
                str(args.results_dir),
                "--state-dir",
                str(state_dir),
                "--seed",
                str(seed),
                "--backend",
                args.backend,
                "--run-id",
                run_id,
            ]
            cmd.extend(["--evaluate-oracle", str(args.evaluate_oracle).lower(), "--ground-truth", str(args.ground_truth)])
            subprocess.run(cmd, check=True)
            manifest.append(
                {
                    "mode": mode,
                    "ablation_target": ablation_target,
                    "repeat_index": repeat_index + 1,
                    "seed": seed,
                    "run_id": run_id,
                    "snapshot_id": snapshot_manifest["snapshot_id"],
                    "oracle_ground_truth_metrics": str(args.results_dir / run_id / "oracle_ground_truth_metrics.json"),
                }
            )

    bundle_dir = ensure_dir(args.results_dir / experiment_id)
    save_json(
        bundle_dir / "experiment_manifest.json",
        {
            "experiment_id": experiment_id,
            "experiment_mode": "static_snapshot_eval",
            "snapshot": snapshot_manifest,
            "runs": manifest,
        },
    )
    print(f"Completed static snapshot bundle: {bundle_dir}")


def run_drift_bundle(args: argparse.Namespace, experiment_id: str) -> None:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_experiment.py"),
        "--cycles",
        str(args.repeats),
        "--model-version",
        args.model_version,
        "--baseline-model-version",
        args.baseline_model_version,
        "--index-version",
        f"bundle-index-seed-{args.seed_start}",
        "--corpus-path",
        str(args.docs_dir),
        "--test-catalog",
        str(args.catalog),
        "--output-dir",
        str(args.results_dir),
        "--state-dir",
        str(args.state_root),
        "--seed",
        str(args.seed_start),
        "--backend",
        args.backend,
        "--run-id",
        experiment_id,
    ]
    cmd.extend(["--evaluate-oracle", str(args.evaluate_oracle).lower(), "--ground-truth", str(args.ground_truth)])
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    experiment_id = args.bundle_id or f"experiment_{utc_timestamp()}"
    if args.experiment_mode == "static_snapshot_eval":
        run_static_snapshot_bundle(args, experiment_id)
    else:
        run_drift_bundle(args, experiment_id)


if __name__ == "__main__":
    main()


