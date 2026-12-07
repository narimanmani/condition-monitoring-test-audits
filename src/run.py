from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

# Set worker limits before importing NumPy or the vendored backend.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from common import ROOT, VENDOR, Scenario, digest, file_hash, make_sequence, read_json, seed, write_json
from policies import METHODS, History, archived_rank, decide, execute
from subjects import AlarmFixture, DocumentFixture, document_items, monitoring_items

CONFIG_PATH = ROOT / "experiment.json"
DATA_PATH = ROOT / "inputs" / "metropt3-windows.json"
FROZEN_PATH = ROOT / "outputs" / "freeze.json"
PILOT_PATH = ROOT / "outputs" / "pilot_ingress"
CALIBRATION_PATH = ROOT / "outputs" / "saner_calibration"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def phase_schedule(phase: str, config: dict, data: dict) -> dict[str, list]:
    pilot = phase == "pilot"
    doc_keys = config["pilot_document_seeds" if pilot else "evaluation_document_seeds"]
    doc_steps = config["pilot_steps" if pilot else "document_steps"]
    windows = [config["pilot_monitoring_window"]] if pilot else config["evaluation_monitoring_windows"]
    case_steps = config["pilot_steps" if pilot else "monitoring_steps"]
    doc = [make_sequence(document_items(), "document", key, doc_steps, phase) for key in doc_keys]
    monitor = [make_sequence(monitoring_items(data["channels"]), "monitoring", key, case_steps, phase, key)
               for key in windows]
    return {"document": doc, "monitoring": monitor}


def fixture(scenario: Scenario, data: dict, scratch: Path):
    if scenario.view.subject == "document":
        return DocumentFixture(scenario, document_items(), scratch)
    return AlarmFixture(scenario, monitoring_items(data["channels"]), data)


def compare_archive(out: Path) -> dict:
    observed = CALIBRATION_PATH / "heldout_summary.csv"
    reference = VENDOR.parents[1] / "study_c" / "expected_execution" / "heldout_summary.csv"
    with observed.open(encoding="utf-8-sig", newline="") as file:
        new = list(csv.DictReader(file))
    with reference.open(encoding="utf-8-sig", newline="") as file:
        old = list(csv.DictReader(file))
    checks = read_json(CALIBRATION_PATH / "checks.json")
    result = {"rows": len(new), "exact_row_match": new == old,
              "fresh_sha256": file_hash(observed), "archived_sha256": file_hash(reference),
              "validation": checks}
    write_json(out, result)
    if not result["exact_row_match"]:
        raise RuntimeError("SANER calibration summary differs from the archived rows")
    return result


def check_fixture(sc: Scenario, app) -> tuple[dict, dict]:
    """Compute experimental reference labels separately from policy feedback."""
    rows = {}
    good_bad = []
    unexpected = []
    for spec in app.specs:
        good = app.run(spec, reference=True)
        changed = app.run(spec)
        rows[spec.name] = {"item": spec.item, "healthy_passed": not good.failed,
                           "changed_failed": changed.failed, "expected": changed.expected,
                           "healthy_observed": good.observed, "changed_observed": changed.observed}
        if good.failed:
            good_bad.append(spec.name)
        if changed.failed and spec.item not in sc.seeded:
            unexpected.append(spec.name)
    revealed = {row["item"] for row in rows.values() if row["healthy_passed"] and row["changed_failed"]}
    status = {"seeded": len(sc.seeded), "revealed": sorted(revealed),
              "unrevealed": sorted(set(sc.seeded) - revealed),
              "reference_failures": good_bad, "unplanned_failures": unexpected}
    return rows, status


def calibrate(schedule: dict, data: dict, config: dict) -> dict:
    estimates = {}
    for subject, sequences in schedule.items():
        samples = defaultdict(list)
        ranking_samples = []
        for scenarios in sequences:
            for sc in scenarios:
                with TemporaryDirectory(prefix="hgrs-") as directory:
                    app = fixture(sc, data, Path(directory))
                    _, status = check_fixture(sc, app)
                    if status["reference_failures"] or status["unplanned_failures"]:
                        raise RuntimeError(f"Pilot oracle failed on {sc.view.case}: {status}")
                    start = perf_counter_ns()
                    archived_rank(sc.view, app.specs)
                    ranking_samples.append(perf_counter_ns() - start)
                    for spec in app.specs:
                        for _ in range(3):
                            start = perf_counter_ns()
                            app.run(spec, reference=True)
                            samples[spec.name].append(perf_counter_ns() - start)
        cost = {name: max(1, round(median(times))) for name, times in samples.items()}
        scorer = round(median(ranking_samples))
        budget = round(scorer + sum(cost.values()) * config["suite_time_fraction"])
        estimates[subject] = {"budget_ns": budget, "pilot_median_saner_ranking_ns": scorer,
                              "pilot_sum_test_medians_ns": sum(cost.values()), "test_cost_ns": cost,
                              "pilot_cost_observations": {name: len(times) for name, times in samples.items()},
                              "pilot_saner_ranking_samples_ns": ranking_samples,
                              "pilot_cost_samples_ns": samples}
    return estimates


def jsonl(handle, item: dict) -> None:
    handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")


def evaluate_scenario(sc: Scenario, app, histories, costs: dict, config: dict, repeat: int,
                      phase: str, outputs: dict) -> list[dict]:
    specs = {spec.name: spec for spec in app.specs}
    budget = costs["budget_ns"]
    pending = []
    checkpoint_due = sc.view.index % config["checkpoint_stride"] == 0
    stages = ("checkpoint", "ordinary") if checkpoint_due else ("ordinary",)
    for stage in stages:
        order = list(METHODS)
        random.Random(seed("method order", sc.view.case, repeat, stage)).shuffle(order)
        for order_index, method in enumerate(order):
            decision = decide(method, sc.view, app.specs, costs["test_cost_ns"], histories[method],
                              budget, config, repeat, checkpoint=stage == "checkpoint")
            row = {"case": sc.view.case, "sequence": sc.sequence, "route": sc.view.route,
                   "change": sc.view.index, "window": sc.window, "subject": sc.view.subject,
                   "repeat": repeat, "phase": phase, "stage": stage, "method": method,
                   "budget_ns": budget, "order": order_index}
            commitment = dict(row, decision=digest(decision.__dict__))
            jsonl(outputs["commits"], commitment)
            # Log outside the elapsed test-stage measurements.
            outputs["commits"].flush()
            record = execute(decision, specs, app.run, budget, costs["test_cost_ns"])
            if record["decision_sha256"] != commitment["decision"]:
                raise RuntimeError("Decision changed after its commit")
            pending.append((row, record))

    outcomes, status = check_fixture(sc, app)
    jsonl(outputs["oracles"], {"case": sc.view.case, "subject": sc.view.subject, "phase": phase,
                              "sequence": sc.sequence, "repeat": repeat, "window": sc.window,
                              "versioned_change": sc.record(), "setup_elapsed_ns": app.setup_ns,
                              "validation": status, "test_verdicts": outcomes})
    if status["reference_failures"] or status["unplanned_failures"]:
        raise RuntimeError(f"Invalid oracle on {sc.view.case}: {status}")
    run_rows = []
    for row, record in pending:
        primary, audit = set(), set()
        primary_tests, audit_tests = 0, 0
        for execution in record["executed"]:
            offline = outcomes[execution["test"]]
            if execution["fault"] != offline["changed_failed"]:
                raise RuntimeError(f"Nonrepeatable test oracle {sc.view.case} {execution['test']}")
            if execution["in_time"]:
                if execution["kind"] == "primary":
                    primary_tests += 1
                else:
                    audit_tests += 1
                if offline["changed_failed"]:
                    (primary if execution["kind"] == "primary" else audit).add(offline["item"])
        row |= {"seeded": len(sc.seeded), "revealed": len(status["revealed"]),
                "primary_defects": len(primary), "detected_defects": len(primary | audit),
                "detected_items": sorted(primary | audit), "primary_items": sorted(primary),
                "audit_items": sorted(audit), "primary_tests": primary_tests, "audit_tests": audit_tests,
                "charged_ns": record["charged_ns"], "overrun_ns": record["overrun_ns"],
                "planned_audit": record["decision"]["audit"] is not None,
                "audit_focus": record["decision"]["focus_pool_size"],
                "action": record["decision"]["action"], "stage_blocked": record["decision"]["stage_blocked"],
                "ranking_disagreement": record["decision"]["suitable_disagreements"],
                "history_seen": record["decision"]["prior_observations"]}
        jsonl(outputs["decisions"], {"summary": row, **record})
        if row["stage"] == "ordinary":
            histories[row["method"]].update(sc.view, record)
        run_rows.append(row)
    return run_rows


def generate_run(phase: str, dest: Path, schedule: dict, data: dict, budgets: dict, config: dict,
                 repetitions: int) -> None:
    if (dest / "run_manifest.json").exists():
        raise FileExistsError(f"Use a new directory to retain the old evidence: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    flat = [sc.record() for sequences in schedule.values() for group in sequences for sc in group]
    write_json(dest / "scenarios.json", flat)
    metadata = {"started_utc": now(), "phase": phase, "repetitions": repetitions,
                "schedule_sha256": digest(flat), "platform": platform.platform(),
                "python": sys.version, "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
                "dependencies": {p: importlib.metadata.version(p) for p in
                                 ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl", "networkx")},
                "config_sha256": file_hash(CONFIG_PATH),
                "freeze_sha256": file_hash(FROZEN_PATH) if phase == "evaluation" else None,
                "budgets_ns": {k: v["budget_ns"] for k, v in budgets.items()},
                "clock": "elapsed monotonic ranking plus sequential elapsed execution; fixture build and artifact I/O outside the test stage"}
    write_json(dest / "run_manifest.json", metadata)
    rows = []
    with (dest / "decisions.jsonl").open("w", encoding="utf-8") as decisions, \
         (dest / "commits.jsonl").open("w", encoding="utf-8") as commits, \
         (dest / "oracles.jsonl").open("w", encoding="utf-8") as oracles:
        handles = {"decisions": decisions, "commits": commits, "oracles": oracles}
        for repeat in range(repetitions):
            for subject, sequences in schedule.items():
                for scenarios in sequences:
                    history = {method: History() for method in METHODS}
                    for sc in scenarios:
                        with TemporaryDirectory(prefix="hgrs-") as directory:
                            app = fixture(sc, data, Path(directory))
                            rows.extend(evaluate_scenario(sc, app, history, budgets[subject], config,
                                                          repeat, phase, handles))
                    print(f"{phase}: {sc.sequence} [{repeat + 1}/{repetitions}] ({len(scenarios)} changes)", flush=True)

    with (dest / "measures.csv").open("w", encoding="utf-8", newline="") as file:
        fields = list(rows[0])
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, list) else value for key, value in row.items()})
    write_json(dest / "completion.json",
               {"finished_utc": now(), "rows": len(rows), "unique_changes": len(flat),
                "planned_audits": Counter(row["method"] for row in rows if row["planned_audit"]),
                "observed_audits": Counter({method: sum(row["audit_tests"] for row in rows if row["method"] == method)
                                              for method in METHODS}),
                "no_unplanned_or_reference_failures": True})


def freeze(config: dict, data: dict) -> None:
    if FROZEN_PATH.exists():
        raise FileExistsError("The protocol freeze already exists")
    calibration = compare_archive(ROOT / "outputs" / "saner_calibration_check.json")
    pilot = read_json(PILOT_PATH / "completion.json")
    if not pilot["no_unplanned_or_reference_failures"] or not pilot["observed_audits"]["focused_audit"]:
        raise RuntimeError("Pilot did not validate the oracles and focused auditing")
    paths = [CONFIG_PATH, DATA_PATH, ROOT / "PROTOCOL.md", PILOT_PATH / "timing_estimates.json",
             PILOT_PATH / "completion.json", ROOT / "inputs" / "SANER2027_Anonymous_Reproducibility.zip",
             ROOT / "inputs" / "metropt3.zip", ROOT / "requirements.txt"]
    paths += sorted((ROOT / "src").glob("*.py")) + sorted(VENDOR.rglob("*.py"))
    paths += sorted((ROOT / "tests").glob("*.py"))
    flat = [sc.record() for seqs in phase_schedule("evaluation", config, data).values()
            for sequence in seqs for sc in sequence]
    write_json(FROZEN_PATH, {"frozen_utc": now(), "heldout_schedule_sha256": digest(flat),
                            "expected_unique_changes": len(flat), "calibration": calibration,
                            "files_sha256": {path.relative_to(ROOT).as_posix(): file_hash(path) for path in paths}})
    print(f"Evaluation frozen before execution: {file_hash(FROZEN_PATH)}")


def verify_freeze(config: dict, schedule: dict) -> None:
    frozen = read_json(FROZEN_PATH)
    mismatch = [name for name, expected in frozen["files_sha256"].items() if file_hash(ROOT / name) != expected]
    if mismatch:
        raise RuntimeError(f"Frozen inputs changed: {mismatch}")
    flat = [sc.record() for groups in schedule.values() for group in groups for sc in group]
    if digest(flat) != frozen["heldout_schedule_sha256"]:
        raise RuntimeError("Evaluation membership differs from the freeze")


def main() -> None:
    parser = argparse.ArgumentParser(description="Timed history-guided software regression test-selection experiment")
    parser.add_argument("operation", choices=("archive", "pilot", "freeze", "evaluate"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.operation == "archive":
        print(compare_archive(args.output or ROOT / "outputs" / "saner_calibration_check.json"))
        return
    config = read_json(CONFIG_PATH)
    data = read_json(DATA_PATH)
    if args.operation == "freeze":
        freeze(config, data)
        return
    phase = "pilot" if args.operation == "pilot" else "evaluation"
    schedule = phase_schedule(phase, config, data)
    if phase == "pilot":
        destination = args.output or PILOT_PATH
        if (destination / "run_manifest.json").exists():
            raise FileExistsError(f"Use a new pilot output directory: {destination}")
        budgets = calibrate(schedule, data, config)
        write_json(destination / "timing_estimates.json", budgets)
        generate_run(phase, destination, schedule, data, budgets, config, repetitions=1)
    else:
        verify_freeze(config, schedule)
        budgets = read_json(PILOT_PATH / "timing_estimates.json")
        generate_run(phase, args.output or ROOT / "outputs" / "evaluation", schedule, data, budgets, config,
                     repetitions=config["timing_repetitions"])


if __name__ == "__main__":
    main()
