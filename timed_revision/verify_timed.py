"""Check the archived timed runs and recompute their numerical results."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def check_hashes(folder, hashes):
    for name, expected in hashes.items():
        with (folder / name).open("rb") as handle:
            require(hashlib.file_digest(handle, "sha256").hexdigest() == expected, f"File changed: {name}")


def content_hash(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def quantile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    return round(ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (position - lower))


def distribution(values, percentiles=(.5, .95, .99, 1)):
    out = {"count": len(values)}
    if values:
        out.update({f"p{round(q * 100)}_ns": quantile(values, q) for q in percentiles})
    return out


def check_calibration(directory, manifest):
    calibration = read_json(directory / "calibration.json")
    design = manifest["design"]
    require(calibration["method"] == design, "Calibration and evaluation method differ")
    require(calibration["sha256"] == manifest["calibration_hashes"], "Evaluation used different pilot files")
    check_hashes(directory, calibration["sha256"])
    traces = read_json(directory / "development-traces.json")
    cases = read_json(directory / "development-cases.json")
    timing = read_json(directory / "timing.json")
    stops = read_json(directory / "forced-stops.json")
    planned = {}
    for prefix, starts in design["development_traces"].items():
        for role, start in zip(("recorded", "comparison"), starts, strict=True):
            end = datetime.fromisoformat(start) + timedelta(hours=design["development_window_hours"])
            planned[f"{prefix}/{role}"] = [start, str(end)]
    require(planned.keys() == traces["traces"].keys() == calibration["inventory"].keys(), "Missing pilot windows")
    windows = []
    for name, entry in calibration["inventory"].items():
        data = traces["traces"][name]
        first, last = entry["planned_range"]
        require([first, last] == planned[name], f"Pilot window differs from the protocol: {name}")
        require(len(data) == entry["rows"] >= 1050, f"Truncated development window: {name}")
        require(first <= data[0][0] <= data[-1][0] < last, f"Invalid development window: {name}")
        require(content_hash(data) == entry["content_sha256"], f"Window changed: {name}")
        windows.append((first, last))
    windows.sort()
    require(len(windows) == 6 and all(a[1] <= b[0] for a, b in zip(windows, windows[1:])),
            "Development windows overlap")
    case_ids = set()
    metrics = {}
    for subject, numbers in timing.items():
        identifiers = {record["view"]["case"] for seq in cases[subject] for record in seq}
        require(len(identifiers) == numbers["development_cases"] == 30, f"Wrong pilot size: {subject}")
        case_ids.update(identifiers)
        samples = numbers["test_samples_ns"]
        for name, observations in samples.items():
            require(len(observations) == 90 and min(observations) > 0, f"Wrong timing sample size: {subject}/{name}")
            require(quantile(observations, .5) == numbers["p50"][name], f"Median differs: {subject}/{name}")
            require(quantile(observations, design["conservative_quantile"]) == numbers["p95"][name],
                    f"Upper estimate differs: {subject}/{name}")
        require(len(samples) == 36 and len(numbers["rank_samples_ns"]) == 90, f"Missing pilot timings: {subject}")
        ranking = quantile(numbers["rank_samples_ns"], .5)
        require(ranking == numbers["median_rank_ns"], f"Incorrect ranking calibration: {subject}")
        relative = round(ranking + .5 * sum(numbers["p50"].values()))
        require(relative == numbers["relative_ns"] == manifest["deadline_ns"][subject]["relative"],
                f"Incorrect relative deadline: {subject}")
        require(numbers["absolute_ns"] == manifest["deadline_ns"][subject]["absolute"],
                f"Incorrect absolute deadline: {subject}")
        cancelled = [probe for probe in stops[subject] if probe["stop_observed_ns"] is not None]
        require(len(stops[subject]) == 270, f"Missing forced-stop probes: {subject}")
        require(all(probe["case"] in identifiers and probe["test"] in samples for probe in stops[subject]),
                f"Stop probed outside the pilot: {subject}")
        require(all(probe["deadline_ns"] <= probe["stop_observed_ns"] <= probe["return_ns"]
                    and not probe["completed"] for probe in cancelled), f"Invalid stop clock: {subject}")
        delays = [probe["return_ns"] - probe["deadline_ns"] for probe in cancelled]
        guard = max(design["guard_floor_ns"], quantile(delays, .99) + design["guard_pad_ns"])
        require(guard == numbers["guard_ns"] == manifest["control_guard_ns"][subject],
                f"Incorrect guard interval: {subject}")
        metrics[subject] = {
            "absolute_ns": numbers["absolute_ns"], "relative_ns": relative, "guard_ns": guard,
            "median_rank_ns": ranking, "development_cases": len(identifiers), "attempted_stops": len(stops[subject]),
            "forced_stops_total_delay": distribution(delays),
            "forced_stops_poll_delay": distribution([p["stop_observed_ns"] - p["deadline_ns"] for p in cancelled]),
            "forced_stops_unwind": distribution([p["return_ns"] - p["stop_observed_ns"] for p in cancelled]),
        }
        if subject == "monitoring":
            metrics[subject]["comparison_test_costs"] = {}
            names = sorted(samples)
            for offset, length in enumerate((360, 700, 1050)):
                group = names[2 * offset + 1::6]
                require(len(group) == 6 and all(name.endswith("-1") for name in group), "Wrong trace group")
                metrics[subject]["comparison_test_costs"][str(length)] = {
                    quantile_name: quantile([numbers[quantile_name][name] for name in group], .5)
                    for quantile_name in ("p50", "p95")
                }
    return case_ids, metrics, calibration["inventory"]


def defect_set(observations, items):
    return {items[obs["name"]] for obs in observations if obs["failed"]}


def check_stage(row, oracle, manifest, histories, ordering):
    case, repeat, stage = row["case"], row["repeat"], row["stage"]
    subject, sequence = row["subject"], row["sequence"]
    treatment = (row["policy"], row["budget"], row["admission"])
    scenario = oracle["scenario"]
    view = scenario["view"]
    require((subject, sequence) == (view["subject"], scenario["sequence"]), f"Incorrect case labels: {case}")
    require(1 <= repeat <= manifest["design"]["wall_repetitions"], f"Wrong repeat: {case}")
    expected_stages = {"ordinary"}
    if view["index"] % manifest["design"]["checkpoint_stride"] == 0:
        expected_stages.add("checkpoint")
    require(stage in expected_stages, f"Unexpected checkpoint: {case}")
    require(list(treatment) in manifest["conditions"][subject], f"Unexpected condition: {treatment}")
    require(row["order"] not in ordering[repeat, case, stage], f"Duplicate order: {case}")
    ordering[repeat, case, stage].add(row["order"])
    feedback = "phase" if row["policy"] == "dual_phase" else "overall"
    require(row["feedback"] == feedback, f"Wrong history rule: {case}")
    deadline = manifest["deadline_ns"][subject][row["budget"]]
    guard = 0 if row["admission"] == "admission_only" else manifest["control_guard_ns"][subject]
    require(row["budget_ns"] == deadline and row["guard_ns"] == guard, f"Wrong deadline: {case}")
    observed = row["stop_observed_ns"]
    if observed is None:
        require(row["stopped_during"] is None and row["unfinished_test"] is None, f"Missing stop time: {case}")
    else:
        require(guard > 0 and deadline - guard <= observed <= row["return_ns"],
                f"Invalid stop time: {case}")
        require(row["stopped_during"] in ("planning", "primary", "audit", "continuation"),
                f"Invalid stop phase: {case}")
    items = oracle["items"]
    plan = row["plan"]
    attempted = set()
    previous_finish = 0
    available, phase = [], []
    for result in row["executed"]:
        name, part = result["name"], result["stage"]
        elapsed = result["finish_ns"]
        require(name in items and name not in attempted, f"Invalid completed test: {case}/{name}")
        attempted.add(name)
        require(plan is not None and name in plan[part], f"Unscheduled completed test: {case}/{name}")
        require(0 < result["duration_ns"] <= elapsed - previous_finish and elapsed <= row["return_ns"],
                f"Invalid execution times: {case}/{name}")
        require(result["failed"] == (name in oracle["failed_tests"]), f"Incorrect verdict: {case}/{name}")
        require(result["in_time"] == (elapsed <= deadline), f"Wrong overall credit: {case}/{name}")
        if part != "audit":
            cutoff = deadline - plan["reserve_ns"] if part == "primary" else deadline
            require(result["in_phase"] == (elapsed <= cutoff), f"Wrong phase credit: {case}/{name}")
        else:
            require(not result["in_phase"] or result["in_time"], f"Wrong audit phase credit: {case}/{name}")
        previous_finish = elapsed
        if result["in_time"]:
            available.append(result)
            if result["in_phase"]:
                phase.append(result)
    unfinished = row["unfinished_test"]
    if unfinished is not None:
        require(plan is not None and observed is not None and unfinished not in attempted
                and unfinished in plan[row["stopped_during"]], f"Invalid partial test: {case}")
    key = (repeat, sequence, treatment)
    history = histories[key]
    require(row["history_before"] == sum(history.values()), f"Wrong starting history: {case}")
    keep = available if feedback == "overall" else phase
    updates = [] if stage == "checkpoint" else [result["name"] for result in keep]
    require(row["history_updates"] == updates, f"Incorrect verdict retention: {case}")
    if stage == "checkpoint":
        require(not plan or not plan["audit"] and plan["reserve_ns"] == 0, f"Checkpoint audited a test: {case}")
    else:
        history.update(updates)
    require(row["history_after"] == sum(history.values()), f"Wrong resulting history: {case}")
    return available, phase


def stage_metrics(row, items, available, phase):
    detected = defect_set(available, items)
    audit_failures = [obs for obs in available if obs["stage"] == "audit" and obs["failed"]]
    others = defect_set([obs for obs in available if obs["stage"] != "audit"], items)
    on_time = row["return_ns"] <= row["budget_ns"]
    return {
        "stages": 1, "defects": len(detected), "phase_defects": len(defect_set(phase, items)),
        "returned_on_time": int(on_time), "returned_on_time_defects": len(detected) if on_time else 0,
        "returned_on_time_and_detected": int(on_time and bool(detected)),
        "overruns": int(not on_time), "verdicts": len(available), "failed_verdicts": sum(t["failed"] for t in available),
        "phase_late": len(available) - sum(t["in_phase"] for t in available),
        "phase_late_retained": len(set(row["history_updates"]) & {t["name"] for t in available if not t["in_phase"]}),
        "overall_late": len(row["executed"]) - len(available), "updates": len(row["history_updates"]),
        "audit_runs": sum(t["stage"] == "audit" for t in available), "audit_failures": len(audit_failures),
        "audit_only_defects": len(defect_set(audit_failures, items) - others),
        "stop_signals": int(row["stop_observed_ns"] is not None), "partial_tests": int(row["unfinished_test"] is not None),
        "zero_verdict_stages": int(not available),
    }


def treatment_summary(totals, times, budget, design):
    repeats = design["wall_repetitions"]
    result = dict(totals)
    result.update({
        "defects_per_repeat": totals["defects"] / repeats,
        "defects_in_on_time_stages_per_repeat": totals["returned_on_time_defects"] / repeats,
        "overrun_rate": totals["overruns"] / totals["stages"],
        "return_delay": distribution(times["return"]),
        "overrun_delay": distribution([elapsed - budget for elapsed in times["return"] if elapsed > budget]),
        "stop_signal_to_return": distribution(times["stop_return"]),
        "stop_check_delay": distribution(times["stop_check"]),
    })
    return result


def bootstrap(delta, design):
    rng = np.random.default_rng(design["bootstrap_seed"])
    grouped = defaultdict(list)
    for cohort, value in delta:
        grouped[cohort].append(value)
    simulated = np.zeros(design["bootstrap_draws"])
    for _, values in sorted(grouped.items()):
        data = np.array(values)
        indices = rng.integers(len(values), size=(len(simulated), len(values)))
        simulated += data[indices].sum(axis=1)
    return {
        "mean": mean(value for _, value in delta),
        "interval_95": np.quantile(simulated / len(delta), (.025, .975)).tolist(),
        "sequences": len(delta), "by_cohort": {cohort: mean(group) for cohort, group in sorted(grouped.items())},
    }


def paired(left, right, sequence, repeats, subject, stage, budget, cohort, design):
    outcomes = ("defects", "returned_on_time_defects", "returned_on_time")
    contrasts = defaultdict(list)
    for name in sorted(sequence):
        row = []
        for treatment in (left, right):
            group = [repeats[(subject, budget, *treatment, stage, name, repeat)]
                     for repeat in range(1, design["wall_repetitions"] + 1)]
            row.append({k: mean(values[k] if k != "returned_on_time" else 100 * values[k] / values["stages"]
                                for values in group) for k in outcomes})
        for outcome in outcomes:
            contrasts[outcome].append((cohort[name], row[0][outcome] - row[1][outcome]))
    return {outcome: bootstrap(delta, design) for outcome, delta in contrasts.items()}


def comparison_pairs(subject):
    strongest = "greedy" if subject == "monitoring" else "inherited"
    pairs = {}
    for control in ("dual_primary", "greedy", "inherited"):
        prefix = "dual" if control == "dual_primary" else control
        pairs[f"{prefix}_focused_vs_plain"] = ((f"{prefix}_focused", "p95"), (control, "p95"))
        pairs[f"{prefix}_uniform_vs_plain"] = ((f"{prefix}_uniform", "p95"), (control, "p95"))
        pairs[f"{prefix}_focused_vs_uniform"] = ((f"{prefix}_focused", "p95"), (f"{prefix}_uniform", "p95"))
    pairs["overall_vs_phase_feedback"] = (("dual_focused", "p95"), ("dual_phase", "p95"))
    pairs["retecs_vs_strongest"] = (("retecs", "p95"), (strongest, "p95"))
    for policy in ("dual_primary", "dual_focused", strongest, f"{strongest}_focused"):
        pairs[f"{policy}_p95_vs_p50"] = ((policy, "p95"), (policy, "p50"))
    for policy in ("dual_primary", "dual_focused"):
        pairs[f"{policy}_stop_vs_admission"] = ((policy, "p50"), (policy, "admission_only"))
    for prefix, control in (("dual", "dual_primary"), (strongest, strongest)):
        pairs[f"{prefix}_focused_vs_plain_p50"] = ((f"{prefix}_focused", "p50"), (control, "p50"))
    pairs["dual_focused_vs_plain_admission_only"] = (("dual_focused", "admission_only"),
                                                    ("dual_primary", "admission_only"))
    return pairs


def analyze(run, calibration):
    completion = read_json(run / "completion.json")
    check_hashes(run, completion["sha256"])
    manifest = read_json(run / "manifest.json")
    design = manifest["design"]
    dev_ids, pilot, windows = check_calibration(calibration, manifest)
    oracles, sequences, cohort = {}, defaultdict(set), {}
    for oracle in json_lines(run / "oracles.jsonl"):
        scenario = oracle["scenario"]
        view = scenario["view"]
        case, sequence = view["case"], scenario["sequence"]
        require(case not in oracles and case not in dev_ids, f"Duplicate or development case: {case}")
        require(len(oracle["items"]) == 36 and set(oracle["failed_tests"]) <= set(oracle["items"]),
                f"Invalid oracle catalog: {case}")
        status = oracle["status"]
        require(not status["reference_failures"] and not status["unplanned_failures"], f"Invalid oracle: {case}")
        require({oracle["items"][name] for name in oracle["failed_tests"]} == set(status["revealed"]),
                f"Invalid defect labels: {case}")
        require(set(status["revealed"]) | set(status["unrevealed"]) == set(scenario["seeded"]),
                f"Incomplete defect labels: {case}")
        oracles[case] = oracle
        sequences[view["subject"]].add(sequence)
        cohort[sequence] = scenario["window"] or "document"
    require({subject: len(names) for subject, names in sequences.items()} == {"monitoring": 18, "document": 12},
            "Missing evaluation sequences")
    expected = set()
    for case, oracle in oracles.items():
        view = oracle["scenario"]["view"]
        for repeat in range(1, design["wall_repetitions"] + 1):
            for name, deadline, method in manifest["conditions"][view["subject"]]:
                expected.add((case, repeat, "ordinary", name, deadline, method))
                if view["index"] % design["checkpoint_stride"] == 0:
                    expected.add((case, repeat, "checkpoint", name, deadline, method))
    ordering, histories, by_repeat = defaultdict(set), defaultdict(Counter), defaultdict(Counter)
    totals = defaultdict(Counter)
    times = defaultdict(lambda: defaultdict(list))
    unique, indices, latest = set(), defaultdict(set), defaultdict(int)
    for row in json_lines(run / "decisions.jsonl.gz"):
        case, repeat, stage = row["case"], row["repeat"], row["stage"]
        subject, budget, policy, method = row["subject"], row["budget"], row["policy"], row["admission"]
        identity = (case, repeat, stage, policy, budget, method)
        require(identity in expected and identity not in unique, f"Unexpected or duplicate stage: {identity}")
        unique.add(identity)
        index = oracles[case]["scenario"]["view"]["index"]
        timeline = (repeat, row["sequence"], policy, budget, method)
        require(index == latest[timeline] + 1, f"Chronology changed: {identity}")
        if stage == "ordinary":
            latest[timeline] = index
        indices[row["sequence"]].add(index)
        available, phase = check_stage(row, oracles[case], manifest, histories, ordering)
        amounts = stage_metrics(row, oracles[case]["items"], available, phase)
        key = (subject, budget, policy, method, stage)
        totals[key].update(amounts)
        by_repeat[(*key, row["sequence"], repeat)].update(amounts)
        times[key]["return"].append(row["return_ns"])
        stop = row["stop_observed_ns"]
        if stop is not None:
            times[key]["stop_return"].append(row["return_ns"] - stop)
            times[key]["stop_check"].append(stop - (row["budget_ns"] - row["guard_ns"]))
    require(len(unique) == len(expected) == completion["decisions"] == 34680, "Missing timed decisions")
    require(len(oracles) == completion["unique_changes"] == 408, "Missing evaluation changes")
    for subject, names in sequences.items():
        steps = 12 if subject == "monitoring" else 16
        require(all(indices[name] == set(range(1, steps + 1)) for name in names), "Incomplete change sequences")
    require(all(order == set(range(34)) for order in ordering.values()), "Missing randomized policy positions")
    metrics, contrasts = {}, {}
    for subject, names in sorted(sequences.items()):
        metrics[subject], contrasts[subject] = {}, {}
        for budget in ("absolute", "relative"):
            metrics[subject][budget], contrasts[subject][budget] = {}, {}
            for stage in ("ordinary", "checkpoint"):
                metrics[subject][budget][stage], contrasts[subject][budget][stage] = {}, {}
                for policy, candidate_budget, method in manifest["conditions"][subject]:
                    if budget == candidate_budget:
                        key = (subject, budget, policy, method, stage)
                        result = treatment_summary(totals[key], times[key], manifest["deadline_ns"][subject][budget], design)
                        result["defects_by_repeat"] = [
                            sum(by_repeat[(*key, seq, repeat)]["defects"] for seq in names)
                            for repeat in range(1, design["wall_repetitions"] + 1)
                        ]
                        metrics[subject][budget][stage][f"{policy}/{method}"] = result
                for label, (left, right) in comparison_pairs(subject).items():
                    contrasts[subject][budget][stage][label] = paired(
                        left, right, names, by_repeat, subject, stage, budget, cohort, design
                    )
    return {
        "verified_decisions": len(unique), "verified_changes": len(oracles),
        "repeats": design["wall_repetitions"], "development_windows": windows,
        "calibration": pilot, "timed": metrics, "paired": contrasts,
    }


def manuscript_values(report):
    """Numerical cells for the four tables presenting the new timed results."""
    outcomes = ("defects_per_repeat", "defects_in_on_time_stages_per_repeat", "overruns")
    detection, audit, admission, checkpoint = {}, {}, {}, {}
    for subject, budgets in report["timed"].items():
        detection[subject], audit[subject], admission[subject], checkpoint[subject] = {}, {}, {}, {}
        strongest = "greedy" if subject == "monitoring" else "inherited"
        for budget, experiments in budgets.items():
            ordinary = experiments["ordinary"]
            detection[subject][budget] = {
                treatment.split("/")[0]: [values[outcome] for outcome in outcomes]
                for treatment, values in ordinary.items() if treatment.endswith("/p95")
            }
            admission[subject][budget] = {}
            for policy in ("dual_primary", "dual_focused", strongest, f"{strongest}_focused"):
                admission[subject][budget][policy] = {
                    method: [ordinary[f"{policy}/{method}"][field] for field in ("defects_per_repeat", "overruns")]
                    for method in ("admission_only", "p50", "p95") if f"{policy}/{method}" in ordinary
                }
            comparisons = report["paired"][subject][budget]
            audit_names = [f"{prefix}_focused_vs_plain" for prefix in ("dual", "greedy", "inherited")]
            audit_names += [f"{strongest}_uniform_vs_plain", "retecs_vs_strongest"]
            checkpoint_names = ["dual_focused_vs_plain", "dual_uniform_vs_plain",
                                f"{strongest}_focused_vs_plain", "overall_vs_phase_feedback"]
            for values, stage, names in ((audit, "ordinary", audit_names), (checkpoint, "checkpoint", checkpoint_names)):
                effects = {name: comparisons[stage][name]["defects"] for name in names}
                values[subject][budget] = {
                    name: [effect["mean"], *effect["interval_95"]]
                    for name, effect in effects.items()
                }
    return {"rerun-detection": detection, "rerun-audit-effects": audit,
            "rerun-admission": admission, "rerun-checkpoints": checkpoint}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--expected", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = analyze(args.run, args.calibration)
    if args.expected:
        require(report == read_json(args.expected), "Recomputed timed results differ from the reference")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Verified {report['verified_decisions']:,} timed decisions on {report['verified_changes']} changes.")


if __name__ == "__main__":
    main()
