"""Run the independently calibrated timed experiment and save reproducible evidence."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import gzip
import io
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "review_revision"))
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from revision_data import ROOT, extended_history, fixture, inputs, reference, schedule
from common import digest, file_hash, read_json, seed, write_json
from policies import archived_rank
from prepare_data import CSV_MEMBER
from subjects import document_items, monitoring_items

from deadline_runner import Clock, StopAtDeadline, evaluate_stage, run_test
from prioritization import BY_NAME, Learner, conditions


def quantile(data, q):
    values = sorted(data)
    position = (len(values) - 1) * q
    lower = int(position)
    return round(values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (position - lower))


def prepare_development(path, design, data):
    source = ROOT / "inputs" / "metropt3.zip"
    if file_hash(source) != data["archive_sha256"]:
        raise ValueError("The MetroPT-3 archive differs from the source used in the original study")
    windows = {}
    for name, pair in design["development_traces"].items():
        for kind, text in zip(("recorded", "comparison"), pair, strict=True):
            start = datetime.fromisoformat(text)
            windows[f"{name}/{kind}"] = (text, str(start + timedelta(hours=design["development_window_hours"])))
    ordered = sorted((begin, end, name) for name, (begin, end) in windows.items())
    first_evaluation = min(record["first"] for record in data["inventory"].values())
    if ordered[-1][1] >= first_evaluation or any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
        raise ValueError("Development windows must be disjoint from each other and the original panels")
    traces = {name: [] for name in windows}
    with ZipFile(source).open(CSV_MEMBER) as raw:
        rows = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
        cursor = 0
        for row in rows:
            stamp = row["timestamp"]
            while cursor < len(ordered) and stamp >= ordered[cursor][1]:
                cursor += 1
            if cursor == len(ordered):
                break
            if stamp >= ordered[cursor][0]:
                traces[ordered[cursor][2]].append([stamp, *(float(row[name]) for name in data["channels"])])
    if any(len(trace) < 1050 for trace in traces.values()):
        raise ValueError(f"Short development trace: { {name: len(trace) for name, trace in traces.items()} }")
    inventory = {name: {"planned_range": windows[name], "rows": len(trace),
                        "first": trace[0][0], "last": trace[-1][0], "content_sha256": digest(trace)}
                 for name, trace in traces.items()}
    write_json(path, {"source": data["source"], "doi": data["dataset_doi"], "license": data["license"],
                      "channels": data["channels"], "inventory": inventory, "traces": traces,
                      "source_sha256": data["archive_sha256"]})
    return inventory


def development_panel(design, archive_design, data):
    probability = archive_design["profile_probability"]
    steps = design["development_changes_per_sequence"]
    return {
        "monitoring": [
            extended_history(monitoring_items(data["channels"]), "monitoring", f"development-{name}",
                             steps, probability, name)
            for name in design["development_traces"]
        ],
        "document": [
            extended_history(document_items(), "document", number, steps, probability)
            for number in design["development_document_seeds"]
        ],
    }


def keep_full_lengths(scenario, app):
    if scenario.view.subject == "monitoring":
        for index, spec in enumerate(app.specs):
            expected = (360, 700, 1050)[(index // 2) % 3]
            if len(app.packets[spec.name]) != expected:
                raise ValueError(f"{scenario.view.case}/{spec.name} has a truncated trace")


def measure_test(app, spec, design, budget=10_000_000_000):
    start = perf_counter_ns()
    clock = Clock(start, budget, 0)
    try:
        verdict = run_test(app, spec, clock, design["alarm_cancel_chunk_rows"], reference=True)
    except StopAtDeadline:
        verdict = None
    finished = perf_counter_ns()
    return verdict, finished - start, clock.observed - start if clock.observed is not None else None


def calibrate(destination, design, archive_design, data, original):
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    development_path = destination / "development-traces.json"
    inventory = prepare_development(development_path, design, data)
    traces = read_json(development_path)["traces"]
    development = {**data, "traces": {**data["traces"], **traces}}
    panel = development_panel(design, archive_design, data)
    timing = {}
    stops = {}
    for subject, sequences in panel.items():
        durations = defaultdict(list)
        rank_samples = []
        probes = []
        for sequence in sequences:
            for scenario in sequence:
                with TemporaryDirectory(prefix="sensors-timing-dev-") as scratch:
                    app = fixture(scenario, development, Path(scratch))
                    keep_full_lengths(scenario, app)
                    # Warm both versions and cross-check completed cancellable verdicts.
                    reference(scenario, app)
                    for trial in range(design["pilot_samples_per_case"]):
                        started = perf_counter_ns()
                        archived_rank(scenario.view, app.specs)
                        rank_samples.append(perf_counter_ns() - started)
                        order = list(app.specs)
                        random.Random(seed("development timing", design["order_seed"], scenario.view.case, trial)).shuffle(order)
                        for spec in order:
                            verdict, elapsed, stopped = measure_test(app, spec, design)
                            if stopped is not None or verdict != app.run(spec, reference=True):
                                raise ValueError(f"Inconsistent completed verdict for {scenario.view.case}/{spec.name}")
                            durations[spec.name].append(elapsed)
                    # Force stops across the first and last replay sizes with the live backend.
                    for spec in (app.specs[0], app.specs[5], app.specs[-1]):
                        budget = max(1, round(median(durations[spec.name]) * 0.5))
                        for _ in range(3):
                            verdict, elapsed, stopped = measure_test(app, spec, design, budget)
                            probes.append({"case": scenario.view.case, "test": spec.name, "deadline_ns": budget,
                                           "stop_observed_ns": stopped, "return_ns": elapsed,
                                           "completed": verdict is not None})
        stopping = [row["return_ns"] - row["deadline_ns"] for row in probes if row["stop_observed_ns"] is not None]
        if not stopping:
            raise ValueError(f"Cooperative cancellation did not occur on development for {subject}")
        guard = max(design["guard_floor_ns"], quantile(stopping, .99) + design["guard_pad_ns"])
        p50 = {name: quantile(values, .50) for name, values in durations.items()}
        p95 = {name: quantile(values, design["conservative_quantile"]) for name, values in durations.items()}
        rank = quantile(rank_samples, .50)
        relative = round(rank + .50 * sum(p50.values()))
        absolute = original[subject]["budget_ns"]
        if guard >= min(relative, absolute):
            raise ValueError(f"Cutoff guard exhausts the budget for {subject}")
        timing[subject] = {
            "p50": p50, "p95": p95, "rank_samples_ns": rank_samples, "test_samples_ns": dict(durations),
            "relative_ns": relative, "absolute_ns": absolute, "guard_ns": guard, "median_rank_ns": rank,
            "development_cases": sum(len(sequence) for sequence in sequences),
        }
        stops[subject] = probes
        print(f"Calibrated {subject}: {relative / 1e6:.3f} ms relative, {absolute / 1e6:.3f} ms absolute, "
              f"{guard / 1e6:.3f} ms guard, {len(stopping)} development cancellations", flush=True)
    write_json(destination / "development-cases.json",
               {subject: [[case.record() for case in seq] for seq in sequences] for subject, sequences in panel.items()})
    write_json(destination / "timing.json", timing)
    write_json(destination / "forced-stops.json", stops)
    write_json(destination / "calibration.json",
               {"method": design, "inventory": inventory,
                "sha256": {p.name: file_hash(p) for p in destination.iterdir() if p.is_file()}})


def fingerprints():
    paths = [HERE / name for name in ("design.json", "PROTOCOL.md", "prioritization.py",
                                    "deadline_runner.py", "run_experiment.py")]
    paths += [ROOT / path for path in ("src/subjects.py", "src/policies.py", "src/common.py",
                                      "review_revision/design.json", "review_revision/revision_data.py",
                                      "review_revision/scheduler.py", "inputs/metropt3-windows.json")]
    return {path.relative_to(ROOT).as_posix(): file_hash(path) for path in paths}


def write_row(stream, data):
    stream.write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")


def run_wall(destination, calibration_path, design, archive_design, config, data):
    calibration = read_json(calibration_path / "calibration.json")
    if calibration["method"] != design:
        raise ValueError("The frozen design differs from calibration")
    for name, expected in calibration["sha256"].items():
        if file_hash(calibration_path / name) != expected:
            raise ValueError(f"Calibration file changed: {name}")
    development = read_json(calibration_path / "development-cases.json")
    development_ids = {case["view"]["case"] for group in development.values() for seq in group for case in seq}
    timing = read_json(calibration_path / "timing.json")
    panel = schedule("wall", archive_design, config, data)
    if any(case.view.case in development_ids for sequences in panel.values()
           for sequence in sequences for case in sequence):
        raise ValueError("A development change is present in the evaluation panel")
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    frozen = fingerprints()
    manifest = {
        "source_hashes": frozen, "calibration_hashes": calibration["sha256"],
        "deadline_ns": {subject: {"absolute": t["absolute_ns"], "relative": t["relative_ns"]}
                        for subject, t in timing.items()},
        "control_guard_ns": {subject: t["guard_ns"] for subject, t in timing.items()},
        "design": design, "conditions": {subject: conditions(subject) for subject in panel},
        "platform": platform.platform(), "python": platform.python_version(),
        "processor": platform.processor(), "started_utc": datetime.now(timezone.utc).isoformat(),
        "panel_hash": digest({subject: [[case.record() for case in seq] for seq in sequences]
                              for subject, sequences in panel.items()}),
    }
    write_json(destination / "manifest.json", manifest)
    oracle_cache = {}
    decisions = 0
    with gzip.open(destination / "decisions.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as out, (
        destination / "oracles.jsonl"
    ).open("w", encoding="utf-8", newline="\n") as reference_out:
        for repeat in range(1, design["wall_repetitions"] + 1):
            blocks = [(subject, seq) for subject, sequences in panel.items() for seq in sequences]
            random.Random(seed("timed sequence order", design["order_seed"], repeat)).shuffle(blocks)
            for block, (subject, seq) in enumerate(blocks, 1):
                treatments = conditions(subject)
                histories = {key: Learner.start(key[0]) for key in treatments}
                t = timing[subject]
                for scenario in seq:
                    with TemporaryDirectory(prefix="sensors-timing-case-") as scratch:
                        app = fixture(scenario, data, Path(scratch))
                        keep_full_lengths(scenario, app)
                        specs = {test.name: test for test in app.specs}
                        stages = ("checkpoint", "ordinary") if scenario.view.index % design["checkpoint_stride"] == 0 else ("ordinary",)
                        observations = []
                        for stage in stages:
                            order = list(treatments)
                            random.Random(seed("timed policy order", design["order_seed"], repeat,
                                               scenario.view.case, stage)).shuffle(order)
                            for index, key in enumerate(order):
                                name, budget, admission = key
                                enforce = admission != "admission_only"
                                guard = t["guard_ns"] if enforce else 0
                                budget_ns = t[f"{budget}_ns"]
                                costs = t["p95"] if admission == "p95" else t["p50"]
                                rng = random.Random(seed("timed retecs action", design["audit_seed"],
                                                         repeat, scenario.view.case, stage))
                                clock = Clock(perf_counter_ns(), budget_ns, guard, enabled=enforce)
                                result = evaluate_stage(BY_NAME[name], histories[key], app, specs, costs, t["p50"],
                                                        clock, design, stage == "checkpoint", rng)
                                end = perf_counter_ns()
                                plan = asdict(result["plan"]) if result["plan"] is not None else None
                                row = {
                                    **result, "plan": plan,
                                    "executed": [asdict(item) for item in result["executed"]],
                                    "policy": name, "budget": budget, "admission": admission,
                                    "feedback": BY_NAME[name].feedback, "budget_ns": budget_ns,
                                    "guard_ns": guard, "return_ns": end - clock.start,
                                    "stop_observed_ns": clock.observed - clock.start if clock.observed is not None else None,
                                    "repeat": repeat, "stage": stage, "order": index, "block": block,
                                    "case": scenario.view.case, "subject": subject, "sequence": scenario.sequence,
                                }
                                observations.append(row)
                        if scenario.view.case not in oracle_cache:
                            failed, status = reference(scenario, app)
                            labels = {name: specs[name].item for name in specs}
                            oracle_cache[scenario.view.case] = failed, labels
                            write_row(reference_out, {"scenario": scenario.record(), "failed_tests": sorted(failed),
                                                      "items": labels, "status": status})
                        failed, _ = oracle_cache[scenario.view.case]
                        for row in observations:
                            if any(obs["failed"] != (obs["name"] in failed) for obs in row["executed"]):
                                raise ValueError(f"Live verdict differs from the reference for {row['case']}, {row['policy']}")
                            write_row(out, row)
                        decisions += len(observations)
                print(f"Repeat {repeat}/{design['wall_repetitions']} block {block}/{len(blocks)} "
                      f"passed ({decisions:,} decisions)", flush=True)
    if frozen != fingerprints():
        raise ValueError("An experiment file changed during the timed run")
    write_json(destination / "completion.json", {
        "decisions": decisions, "unique_changes": len(oracle_cache),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": {p.name: file_hash(p) for p in destination.iterdir() if p.is_file()},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "evaluate"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    design = read_json(HERE / "design.json")
    review, config, data, original = inputs()
    if args.mode == "calibrate":
        calibrate(args.output, design, review, data, original)
    else:
        if args.calibration is None:
            parser.error("Evaluation requires --calibration")
        run_wall(args.output, args.calibration, design, review, config, data)


if __name__ == "__main__":
    main()
