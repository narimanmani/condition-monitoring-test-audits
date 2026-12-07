"""Verify the revised runs and produce traceable summaries and intervals."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import random
from statistics import mean

from revision_data import OUTPUT, ROOT, inputs, schedule, test_catalogs
from common import digest, file_hash, read_json, seed, write_json
from analyze_archive import TYPES, load_lines
from run_revision import frozen_inputs
from scheduler import BY_NAME, POLICIES, Settings, audit_draws
import numpy as np

PAIRINGS = (
    ("reclaim_focused", "fixed_focused"),
    ("reclaim_uniform", "fixed_uniform"),
    ("reclaim_focused", "selected_only"),
    ("reclaim_uniform", "selected_only"),
    ("reclaim_focused", "reclaim_uniform"),
)


def intervals(differences: list[tuple[str | None, float]], design: dict) -> dict:
    values = defaultdict(list)
    for window, delta in differences:
        values[window].append(delta)
    count = len(differences)
    generator = np.random.default_rng(design["bootstrap_seed"])
    draws = np.zeros(design["bootstrap_draws"])
    group_means = {}
    for window, deltas in sorted(values.items(), key=lambda item: str(item[0])):
        data = np.array(deltas)
        samples = generator.integers(0, len(data), size=(design["bootstrap_draws"], len(data)))
        draws += data[samples].sum(axis=1)
        if window:
            group_means[window] = float(data.mean())
    bounds = np.quantile(draws / count, [0.025, 0.975]).tolist()
    return {
        "mean": mean(delta for _, delta in differences), "interval_95": bounds,
        "histories": count, "by_cohort": group_means,
    }


def pair(history: dict, cohorts: dict, subject: str, left: str, right: str, stage: str, design: dict) -> dict:
    by_window = []
    for (kind, sequence, candidate_stage, policy), left_value in sorted(history.items()):
        if (kind, candidate_stage, policy) == (subject, stage, left):
            right_value = history[(kind, sequence, candidate_stage, right)]
            by_window.append((cohorts[sequence], left_value - right_value))
    return intervals(by_window, design)


def archive_intervals(design: dict) -> dict:
    source = ROOT / "outputs" / "evaluation" / "decisions.jsonl"
    totals = defaultdict(Counter)
    for record in load_lines(source):
        row = record["summary"]
        if row["subject"] == "document":
            totals[(row["stage"], row["sequence"], row["method"])][row["repeat"]] += row["detected_defects"]
    comparisons = [
        ("focused_audit", "uniform_audit"), ("focused_audit", "selected_only"),
        ("uniform_audit", "selected_only"), ("focused_audit", "saner_scoring"),
        ("focused_stage", "focused_audit"),
    ]
    summary = {}
    for a, b in comparisons:
        summary[f"{a}_vs_{b}"] = {}
        for stage in ("ordinary", "checkpoint"):
            differences = []
            for (which, history, policy), counts in sorted(totals.items()):
                if (which, policy) == (stage, a):
                    difference = mean(counts.values()) - mean(totals[stage, history, b].values())
                    differences.append((None, difference))
            summary[f"{a}_vs_{b}"][stage] = intervals(differences, design)
    return summary


def check_hashes(folder: Path, names: dict) -> None:
    for name, sha in names.items():
        if file_hash(folder / name) != sha:
            raise RuntimeError(f"Saved artifact hash differs: {folder / name}")


def wall_stats(records: list[dict]) -> dict:
    def ms(values):
        return (np.quantile(values, [0.10, 0.50, 0.90]) / 1e6).tolist()

    times = [execution["duration_ns"] for row in records for execution in row["executed"]]
    audit_rows = [execution for row in records for execution in row["executed"] if execution["stage"] == "audit"]
    rows = len(records)
    return {
        "runs":rows,
        "ranking_ms_p10_p50_p90": ms([row["plan"]["rank_ns"] for row in records]),
        "planning_ms_p10_p50_p90": ms([row["plan"]["planning_ns"] for row in records]),
        "test_ms_p10_p50_p90": ms(times) if times else None,
        "stage_ms_p10_p50_p90": ms([row["charged_ns"] for row in records]),
        "overrun_runs": sum(row["charged_ns"] > row["budget_ns"] for row in records),
        "planned_primary_mean": mean(len(row["plan"]["primary"]) for row in records),
        "planned_audit_mean": mean(len(row["plan"]["audit"]) for row in records),
        "completed_mean": mean(sum(x["in_time"] for x in row["executed"]) for row in records),
        "attempted_mean": mean(len(row["executed"]) for row in records),
        "continued_mean": mean(sum(x["in_time"] and x["stage"] == "continuation" for x in row["executed"]) for row in records),
        "audit_execution_mean_ms": sum(row["duration_ns"] for row in audit_rows) / rows / 1e6,
        "audit_completed": sum(row["in_time"] for row in audit_rows),
        "alternative_runs": sum(row["plan"]["action"] == "alternative" for row in records),
    }


def summarize_wall(wall: Path, design: dict, cfg: dict, data: dict, timing: dict) -> dict:
    completion = read_json(wall / "completion.json")
    if read_json(wall / "freeze.json") != frozen_inputs():
        raise RuntimeError("Revision experiment inputs differ from the freeze")
    check_hashes(wall, completion["hashes"])
    manifest = read_json(wall / "manifest.json")
    checkpoints = design["old_checkpoint_stride"]
    schedules = schedule("wall", design, cfg, data)
    flat = {sc.view.case: sc for histories in schedules.values() for h in histories for sc in h}
    expected = {
        (sc.view.case, repeat, stage, policy.name)
        for sc in flat.values() for repeat in range(design["wall_repetitions"])
        for stage in (("ordinary", "checkpoint") if sc.view.index % checkpoints == 0 else ("ordinary",))
        for policy in POLICIES
    }
    if digest({k: [[sc.record() for sc in h] for h in v] for k, v in schedules.items()}) != manifest["schedule_sha"]:
        raise RuntimeError("Wall schedule membership changed")
    commits = {(r["case"], r["r"], r["s"], r["p"]): r["sha"] for r in load_lines(wall / "commits.jsonl")}
    reference = {r["scenario"]["view"]["case"]: r for r in load_lines(wall / "oracles.jsonl")}
    if set(reference) != set(flat) or set(commits) != expected:
        raise RuntimeError("Scheduled, reference, and committed decision keys differ")
    specs = {s: {t.name: t for t in catalog} for s, catalog in test_catalogs(data).items()}

    metrics = defaultdict(Counter)
    histories = defaultdict(Counter)
    stage_rows = defaultdict(list)
    cohorts = {sc.sequence: sc.window for sc in flat.values()}
    pool_checked = 0
    family_reference = defaultdict(Counter)
    family_detection = defaultdict(Counter)
    seen = set()
    for case, entry in reference.items():
        sc = flat[case]
        if entry["key"] != digest(sc.record()) or entry["scenario"] != json.loads(json.dumps(sc.record())):
            raise RuntimeError(f"Reference scenario changed: {case}")
        if sc.view.subject == "monitoring":
            row = entry["status"]
            by_family = family_reference[TYPES[sc.view.route]]
            by_family["seeded"] += row["seeded"]
            by_family["revealed"] += len(row["revealed"])
    with gzip.open(wall / "decisions.jsonl.gz", "rt", encoding="utf-8") as file:
        for row in map(json.loads, file):
            case, repeat, stage, policy = (row[x] for x in ("case", "repeat", "stage", "policy"))
            plan = row["plan"]
            key = (case, repeat, stage, policy)
            if key in seen or commits[key] != row["commit"] or digest(plan) != row["commit"]:
                raise RuntimeError(f"Commitment mismatch: {key}")
            seen.add(key)
            status = reference[case]
            failed = set(status["failed_tests"])
            timed, off_audit, audits = set(), set(), set()
            attempted = set()
            subject = row["subject"]
            last_finish = plan["rank_ns"] + plan["planning_ns"]
            for trial in row["executed"]:
                name = trial["name"]
                if name in attempted or trial["failed"] != (name in failed) or trial["finish_ns"] < last_finish:
                    raise RuntimeError(f"Execution mismatch: {key}, {name}")
                if trial["in_time"] and trial["finish_ns"] > row["budget_ns"]:
                    raise RuntimeError(f"Late verdict counted: {key}, {name}")
                attempted.add(name)
                last_finish = trial["finish_ns"]
                if trial["in_time"] and trial["failed"]:
                    item = specs[subject][name].item
                    timed.add(item)
                    (audits if trial["stage"] == "audit" else off_audit).add(item)
            if last_finish > row["charged_ns"]:
                raise RuntimeError(f"Execution elapsed exceeds charged clock: {key}")
            reserved = plan["reserve_ns"]
            if stage == "checkpoint" and (reserved or plan["audit"] or plan["continuation"]):
                raise RuntimeError(f"Checkpoint spent time on auditing: {key}")
            if reserved:
                cost = timing[subject]["test_cost_ns"]
                pool = sorted(name for name in cost if name not in plan["primary"] and cost[name] <= reserved)
                diff = set(plan["base"]) ^ set(plan["alternative"])
                picks, probabilities = audit_draws(
                    pool, diff, cost, reserved, Settings().focus if BY_NAME[policy].audit == "focused" else 0,
                    Settings().cap, random.Random(seed("revision audit draw", design["audit_draw_seed"], case)),
                )
                if list(picks) != plan["audit"] or list(probabilities) != plan["probabilities"]:
                    raise RuntimeError(f"Saved audit draw is not reproducible: {key}")
                pool_checked += 1
            histories[(subject, row["sequence"], stage, policy)][repeat] += len(timed)
            metrics[(subject, policy, stage)][repeat] += len(timed)
            if stage == "ordinary":
                stage_rows[(subject, policy)].append(row)
                if subject == "monitoring":
                    family_detection[TYPES[row["route"]]][policy] += len(timed)
    if seen != expected or len(seen) != completion["decisions"]:
        raise RuntimeError("Wall decisions are incomplete")
    means = {key: mean(values.values()) for key, values in histories.items()}
    pairs = {
        subject: {f"{a}_vs_{b}": {
            stage: pair(means, cohorts, subject, a, b, stage, design)
            for stage in ("ordinary", "checkpoint")
        } for a, b in PAIRINGS} for subject in schedules
    }
    tables = {}
    for subject in schedules:
        tables[subject] = {
            policy.name: {
                **wall_stats(stage_rows[subject, policy.name]),
                **{stage: mean(metrics[(subject, policy.name, stage)].values()) for stage in ("ordinary", "checkpoint")},
                **{f"{stage}_by_repeat": dict(metrics[(subject, policy.name, stage)])
                   for stage in ("ordinary", "checkpoint")},
            } for policy in POLICIES
        }
    return {
        "rows_checked": len(seen), "audit_draws_checked": pool_checked,
        "unique_changes": {kind: sum(len(h) for h in value) for kind, value in schedules.items()},
        "histories": {kind: len(value) for kind, value in schedules.items()}, "repeats": design["wall_repetitions"],
        "timing": tables, "paired": pairs,
        "monitoring_families": {name: {
            **counts, "ordinary_per_repeat": {
                p: n / design["wall_repetitions"] for p, n in family_detection[name].items()
            },
        } for name, counts in family_reference.items()},
    }


def summarize_model(model: Path, design: dict) -> dict:
    manifest = read_json(model / "completion.json")
    check_hashes(model, manifest["hashes"])
    rows = load_lines(model / "history_totals.jsonl")
    if len(rows) != manifest["history_records"]:
        raise RuntimeError("Missing modeled history totals")
    by_setting = defaultdict(list)
    for row in rows:
        by_setting[(row["parameter"], row["value"], row["subject"])].append(row)
    table = []
    main_pairs = {}
    for (parameter, value, subject), group in by_setting.items():
        n_by_policy = Counter(row["policy"] for row in group)
        mean_by_policy = defaultdict(Counter)
        for row in group:
            for measure in ("ordinary", "checkpoint", "ordinary_changes", "checkpoint_changes",
                            "ordinary_revealed", "checkpoint_revealed", "audits", "unique_audit_defects"):
                mean_by_policy[row["policy"]][measure] += row.get(measure, 0) / n_by_policy[row["policy"]]
        focused = mean_by_policy["reclaim_focused"]
        uniform = mean_by_policy["reclaim_uniform"]
        only = mean_by_policy["selected_only"]
        source_rows = [row for row in group if row["policy"] == "reclaim_focused"]
        recurrence = defaultdict(int)
        for row in source_rows:
            for name, change in row["profile_recurrence"].items():
                recurrence[name] += change
        table.append({
            "parameter": parameter, "value": value, "subject": subject, "histories": len(source_rows),
            "checkpoint_focused_minus_uniform": focused["checkpoint"] - uniform["checkpoint"],
            "ordinary_focused_minus_selected": focused["ordinary"] - only["ordinary"],
            "ordinary_focused_minus_fixed": focused["ordinary"] - mean_by_policy["fixed_focused"]["ordinary"],
            "ordinary_focused_minus_uniform": focused["ordinary"] - uniform["ordinary"],
            "unique_audit_defects_per_history": focused["unique_audit_defects"],
            "audit_executions_per_history": focused["audits"],
            "profile_recurrence": dict(recurrence),
            "policy_means": {policy: dict(metrics) for policy, metrics in mean_by_policy.items()},
        })
        if parameter == "main":
            cohorts = {row["sequence"]: row["window"] for row in group}
            history = {
                (subject, row["sequence"], stage, row["policy"]): row.get(stage, 0)
                for stage in ("ordinary", "checkpoint") for row in group
            }
            for k, value_ in history.items():
                _, sequence, stage, policy = k
                oracle = history[(subject, sequence, stage, "retrospective_oracle")]
                if value_ > oracle:
                    raise RuntimeError(f"Modeled detection exceeds the attainable reference: {k}")
            main_pairs[subject] = {f"{a}_vs_{b}": {
                stage: pair(history, cohorts, subject, a, b, stage, design)
                for stage in ("ordinary", "checkpoint")
            } for a, b in PAIRINGS}
    return {"histories_checked": len(rows), "settings": table, "paired": main_pairs}


def write_timing_csv(path: Path, data: dict) -> None:
    names = ["subject", "policy", "runs", "overrun_runs", "planned_primary_mean", "planned_audit_mean", "attempted_mean",
             "completed_mean", "continued_mean", "audit_completed", "audit_execution_mean_ms"]
    time_fields = ["ranking_ms", "planning_ms", "test_ms", "stage_ms"]
    names += [f"{label}_{point}" for label in time_fields for point in ("p10", "p50", "p90")]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=names)
        writer.writeheader()
        for subject, group in data.items():
            for policy, entry in group.items():
                row = {"subject": subject, "policy": policy}
                row.update({name: entry[name] for name in names if name in entry})
                for label in time_fields:
                    for point, value in zip(("p10", "p50", "p90"), entry[f"{label}_p10_p50_p90"], strict=True):
                        row[f"{label}_{point}"] = value
                writer.writerow(row)


def main() -> None:
    design, config, data, timing = inputs()
    wall = summarize_wall(OUTPUT / "wall", design, config, data, timing)
    model = summarize_model(OUTPUT / "model", design)
    archive = archive_intervals(design)
    write_timing_csv(OUTPUT / "wall_timing.csv", wall["timing"])
    write_json(OUTPUT / "review_results.json", {"wall": wall, "model": model, "archive_intervals": archive})
    print(f"Verified {wall['rows_checked']} wall decisions, {wall['audit_draws_checked']} audit draws, and "
          f"{model['histories_checked']} modeled setting histories.")


if __name__ == "__main__":
    main()
