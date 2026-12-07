"""Execute the review experiment with the wall clock and frozen verdicts."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import platform
import random
from statistics import median
from tempfile import TemporaryDirectory

from revision_data import (
    HERE, ROOT, OUTPUT, cache_key, fixture, inputs, phase_schedule, reference, schedule,
)
from common import digest, file_hash, read_json, seed, write_json
from scheduler import History, POLICIES, Settings, execute, make_plan


def frozen_inputs() -> dict:
    paths = [
        HERE / "design.json", HERE / "PROTOCOL.md", HERE / "revision_data.py",
        HERE / "scheduler.py", HERE / "run_revision.py",
        ROOT / "outputs" / "freeze.json", ROOT / "outputs" / "pilot_ingress" / "timing_estimates.json",
        ROOT / "inputs" / "metropt3-windows.json",
        ROOT / "src" / "common.py", ROOT / "src" / "policies.py", ROOT / "src" / "subjects.py",
    ]
    return {path.relative_to(ROOT).as_posix(): file_hash(path) for path in paths}


def append(file, row) -> None:
    file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def measure_overhead(design: dict, source_config: dict, data: dict, estimates: dict) -> dict:
    development = phase_schedule("pilot", source_config, data)
    measured = {}
    for subject, histories in development.items():
        samples = defaultdict(list)
        for history in histories:
            catalog_samples(history, data, estimates[subject], design, samples)
        measured[subject] = {
            name: {
                "rank_ns": round(median(sample[0] for sample in durations)),
                "planning_ns": round(median(sample[1] for sample in durations)),
                "samples": durations,
            }
            for name, durations in samples.items()
        }
    return measured


def catalog_samples(history, data, estimates, design, samples) -> None:
    for scenario in history:
        with TemporaryDirectory(prefix="hgrs-revision-calibration-") as folder:
            app = fixture(scenario, data, Path(folder))
            for policy in POLICIES:
                for _ in range(3):
                    plan = make_plan(
                        policy, scenario.view, app.specs, estimates["test_cost_ns"], History(),
                        estimates["budget_ns"], Settings(), False, design["audit_draw_seed"],
                    )
                    samples[policy.name].append((plan.rank_ns, plan.planning_ns))


def wall_decisions(
    scenario, app, histories, design, estimates, repeat, reference_cache, files,
) -> int:
    specs = {test.name: test for test in app.specs}
    cost, budget = estimates["test_cost_ns"], estimates["budget_ns"]
    view = scenario.view
    settings = Settings()
    case_header = {
        "case": view.case, "sequence": scenario.sequence, "window": scenario.window,
        "subject": view.subject, "route": view.route, "change": view.index, "repeat": repeat,
        "budget_ns": budget,
    }
    stages = ("checkpoint", "ordinary") if view.index % settings.stride == 0 else ("ordinary",)
    pending = []
    for stage in stages:
        order = list(POLICIES)
        random.Random(seed("revision method order", view.case, repeat, stage)).shuffle(order)
        for position, policy in enumerate(order):
            plan = make_plan(
                policy, view, app.specs, cost, histories[policy.name], budget, settings,
                stage == "checkpoint", design["audit_draw_seed"],
            )
            header = {**case_header, "stage": stage, "policy": policy.name, "order": position}
            encoded_plan = asdict(plan)
            signature = digest(encoded_plan)
            append(files["commits"], {"case": view.case, "r": repeat, "s": stage, "p": policy.name, "sha": signature})
            files["commits"].flush()
            observations, charged = execute(
                plan, policy, cost, budget, lambda name: app.run(specs[name]).failed, modeled=False,
            )
            pending.append((header, plan, encoded_plan, signature, observations, charged))

    key = cache_key(scenario)
    if key not in reference_cache:
        failed, status = reference(scenario, app)
        reference_cache[key] = (failed, status)
        append(files["oracles"], {
            "scenario": scenario.record(), "key": key, "failed_tests": sorted(failed), "status": status,
        })
    failed, status = reference_cache[key]
    for header, plan, encoded_plan, signature, observations, charged in pending:
        if any(execution.failed != (execution.name in failed) for execution in observations):
            raise RuntimeError(f"Reference mismatch in {view.case}, {header['policy']}")
        row = {
            **header, "plan": encoded_plan, "commit": signature, "charged_ns": charged,
            "seeded": status["seeded"], "revealed": len(status["revealed"]),
            "executed": [asdict(execution) for execution in observations],
        }
        append(files["decisions"], row)
        if header["stage"] == "ordinary":
            histories[header["policy"]].observe(view, observations)
    return len(pending)


def run_wall(destination: Path) -> None:
    design, source_config, data, estimates = inputs()
    schedules = schedule("wall", design, source_config, data)
    if destination.exists():
        raise FileExistsError(f"Use a fresh output directory: {destination}")
    destination.mkdir(parents=True)
    freeze = frozen_inputs()
    write_json(destination / "freeze.json", freeze)
    write_json(destination / "manifest.json", {
        "design": design, "platform": platform.platform(),
        "schedule_sha": digest({k: [[case.record() for case in h] for h in v] for k, v in schedules.items()}),
        "deadline_ns": {subject: value["budget_ns"] for subject, value in estimates.items()},
        "policies": [policy.name for policy in POLICIES],
    })
    print("Measuring scheduler overhead on development changes", flush=True)
    write_json(destination / "overhead.json", measure_overhead(design, source_config, data, estimates))
    reference_cache = {}
    count = 0
    with (
        gzip.open(destination / "decisions.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as decisions,
        (destination / "commits.jsonl").open("w", encoding="utf-8") as commits,
        (destination / "oracles.jsonl").open("w", encoding="utf-8") as oracles,
    ):
        files = {"decisions": decisions, "oracles": oracles, "commits": commits}
        for repeat in range(design["wall_repetitions"]):
            for subject, sequences in schedules.items():
                for scenarios in sequences:
                    histories = {policy.name: History() for policy in POLICIES}
                    for scenario in scenarios:
                        with TemporaryDirectory(prefix="hgrs-revision-wall-") as folder:
                            app = fixture(scenario, data, Path(folder))
                            count += wall_decisions(
                                scenario, app, histories, design, estimates[subject], repeat, reference_cache, files,
                            )
                    print(f"Wall {repeat + 1}/{design['wall_repetitions']}: {scenarios[0].sequence}", flush=True)
    if frozen_inputs() != freeze:
        raise RuntimeError("Frozen input changed during the experiment.")
    write_json(destination / "completion.json", {
        "decisions": count, "unique_changes": len(reference_cache),
        "hashes": {name: file_hash(destination / name) for name in
                   ("decisions.jsonl.gz", "commits.jsonl", "oracles.jsonl", "manifest.json", "overhead.json")},
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "wall")
    args = parser.parse_args()
    run_wall(args.output)


if __name__ == "__main__":
    main()
