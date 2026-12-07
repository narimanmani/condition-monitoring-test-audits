from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from _common import ROOT
from app.utils import load_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot summary metrics from results/")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "summary_plot.png")
    args = parser.parse_args()

    summaries = []
    for summary_path in sorted(args.results_dir.glob("*/summary.json")):
        payload = load_json(summary_path, default=None)
        if payload:
            payload["run_name"] = summary_path.parent.name
            summaries.append(payload)

    if not summaries:
        raise SystemExit("No summary.json files found under results/")

    run_names = [item["run_name"] for item in summaries]
    crisk = [item.get("crisk", 0.0) for item in summaries]
    runtime = [item.get("runtime_ms", 0.0) / 1000.0 for item in summaries]

    plt.figure(figsize=(10, 5))
    plt.plot(run_names, crisk, marker="o", label="Crisk")
    plt.plot(run_names, runtime, marker="o", label="Runtime (s)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.legend()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()


