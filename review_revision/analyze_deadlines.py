"""Re-score archived executions without changing recorded selections or histories."""

from collections import Counter, defaultdict
from datetime import datetime
import gzip
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from revision_data import OUTPUT, ROOT, fixture, inputs, schedule, test_catalogs
from analyze_archive import TYPES, load_lines
from common import read_json, write_json
from report_review import check_hashes, pair
from run import check_fixture
from subjects import _observed_alarm, _specified_alarm


GAP_SECONDS = 60
CONTRASTS = (
    ("reclaim_focused", "selected_only"),
    ("reclaim_uniform", "selected_only"),
    ("reclaim_focused", "reclaim_uniform"),
    ("reclaim_focused", "fixed_focused"),
    ("reclaim_uniform", "fixed_uniform"),
    ("greedy", "reclaim_focused"),
)


def gap_lengths(rows):
    timestamps = [datetime.fromisoformat(row[0]) for row in rows]
    return [(right - left).total_seconds() for left, right in zip(timestamps, timestamps[1:])]


def replay_windows(data):
    windows = {}
    for cohort in ("april", "may", "june", "july"):
        for kind in ("recorded", "comparison"):
            key = f"{cohort}/{kind}"
            windows[key] = {
                **data["inventory"][key],
                "max_gap_seconds": max(gap_lengths(data["traces"][key])),
            }
    return windows


def reset_onsets(app, spec, breaks):
    """Reapply the same alarm rules separately inside each contiguous row block."""
    rows = app.segments[spec.name]
    packets = app.packets[spec.name]
    bounds = [0, *breaks, len(rows)]
    expected, observed = [], []
    for first, last in zip(bounds, bounds[1:]):
        expected.extend(_specified_alarm(app.rules[spec.item], rows[first:last], app.positions)["alarms"])
        observed.extend(_observed_alarm(app.applied[spec.item], packets[first:last])["alarms"])
    return expected, observed


def alarm_witnesses(histories, data, oracles):
    witnesses = {}
    taxonomy, gap_effects = defaultdict(Counter), defaultdict(Counter)
    with TemporaryDirectory(prefix="sensors-alarm-witnesses-") as directory:
        for history in histories:
            for scenario in history:
                case = scenario.view.case
                app = fixture(scenario, data, Path(directory))
                rows, status = check_fixture(scenario, app)
                failed = {name for name, row in rows.items() if row["changed_failed"]}
                if status != oracles[case]["status"] or failed != set(oracles[case]["failed_tests"]):
                    raise ValueError(f"Rebuilt oracle differs for {case}")

                alarm_tests = set()
                gaps = gap_effects[scenario.window]
                for spec in app.specs:
                    row = rows[spec.name]
                    expected = row["expected"]["alarms"]
                    observed = row["changed_observed"]["alarms"]
                    breaks = [i for i, gap in enumerate(gap_lengths(app.segments[spec.name]), 1)
                              if gap > GAP_SECONDS]
                    gaps["tests"] += 1
                    seeded = spec.item in scenario.seeded
                    gaps["seeded_tests"] += seeded
                    alarm_changed = expected != observed
                    if alarm_changed:
                        alarm_tests.add(spec.name)
                    if breaks:
                        after_expected, after_observed = reset_onsets(app, spec, breaks)
                        gaps["tests_with_gap"] += 1
                        different_lists = (expected, observed) != (after_expected, after_observed)
                        gaps["different_onset_lists"] += different_lists
                        gaps["different_seeded_onset_lists"] += different_lists and seeded
                        gaps["different_onset_verdicts"] += alarm_changed != (after_expected != after_observed)
                if not alarm_tests <= failed:
                    raise ValueError(f"Alarm witness is missing from the combined oracle for {case}")
                witnesses[case] = alarm_tests
                found = {rows[name]["item"] for name in alarm_tests}
                family = taxonomy[TYPES[scenario.view.route]]
                family["alarm_output"] += len(found)
                family["numeric_only"] += len(set(status["revealed"]) - found)
                family["missed"] += len(status["unrevealed"])
    return witnesses, dict(taxonomy), dict(gap_effects)


def on_time_results(wall, oracles, catalogs, witnesses):
    totals = {endpoint: {cutoff: defaultdict(Counter) for cutoff in ("phase", "overall")}
              for endpoint in ("combined", "alarm_only")}
    runs = {endpoint: {cutoff: defaultdict(Counter) for cutoff in ("phase", "overall")}
            for endpoint in totals}
    added = defaultdict(lambda: defaultdict(Counter))
    records = 0
    with gzip.open(wall / "decisions.jsonl.gz", "rt", encoding="utf-8") as source:
        for row in map(json.loads, source):
            records += 1
            subject, case, repeat, stage, policy = (row[key] for key in
                ("subject", "case", "repeat", "stage", "policy"))
            spec_items = catalogs[subject]
            failed = set(oracles[case]["failed_tests"])
            phase, overall = set(), set()
            for test in row["executed"]:
                name = test["name"]
                if test["failed"] != (name in failed):
                    raise ValueError(f"Recorded verdict differs for {case}, {name}")
                if test["finish_ns"] <= row["budget_ns"]:
                    overall.add(name)
                    if not test["in_time"]:
                        added[subject][policy][f"extra_{stage}_{test['stage']}_tests"] += 1
                if test["in_time"]:
                    phase.add(name)
            if not phase <= overall or (stage == "checkpoint" and phase != overall):
                raise ValueError(f"Inconsistent deadline flags for {case}, {policy}, {stage}")

            outcomes = {"combined": failed}
            if subject == "monitoring":
                outcomes["alarm_only"] = witnesses[case]
            for endpoint, tests in outcomes.items():
                key = (subject, row["sequence"], stage, policy)
                counts = {cutoff: len({spec_items[name] for name in names & tests})
                          for cutoff, names in (("phase", phase), ("overall", overall))}
                for cutoff, count in counts.items():
                    totals[endpoint][cutoff][key][repeat] += count
                    runs[endpoint][cutoff][(subject, stage, policy)][repeat] += count
                added[subject][policy][f"extra_{stage}_{endpoint}_detections"] += counts["overall"] - counts["phase"]
    return totals, runs, added, records


def estimates(totals, runs, cohorts, design):
    report = {}
    for endpoint, cutoff_runs in runs.items():
        report[endpoint] = {}
        for cutoff, by_policy in cutoff_runs.items():
            totals_per_repeat, contrasts = defaultdict(dict), defaultdict(dict)
            histories = {key: mean(values.values()) for key, values in totals[endpoint][cutoff].items()}
            for (subject, stage, policy), counts in by_policy.items():
                totals_per_repeat[subject].setdefault(policy, {})[stage] = mean(counts.values())
            for subject in totals_per_repeat:
                for left, right in CONTRASTS:
                    contrasts[subject][f"{left}_vs_{right}"] = {
                        stage: pair(histories, cohorts, subject, left, right, stage, design)
                        for stage in ("ordinary", "checkpoint")
                    }
            report[endpoint][cutoff] = {"totals_per_repeat": totals_per_repeat, "paired": contrasts}
    return report


def main():
    design, config, data, _ = inputs()
    wall = OUTPUT / "wall"
    completion = read_json(wall / "completion.json")
    check_hashes(wall, completion["hashes"])
    oracles = {row["scenario"]["view"]["case"]: row for row in load_lines(wall / "oracles.jsonl")}
    cohorts = {row["scenario"]["sequence"]: row["scenario"]["window"] for row in oracles.values()}
    catalogs = {subject: {spec.name: spec.item for spec in catalog}
                for subject, catalog in test_catalogs(data).items()}
    histories = schedule("wall", design, config, data)["monitoring"]
    witnesses, taxonomy, gap_effects = alarm_witnesses(histories, data, oracles)
    totals, runs, added, records = on_time_results(wall, oracles, catalogs, witnesses)
    if records != completion["decisions"] or len(oracles) != completion["unique_changes"]:
        raise ValueError("Archived wall-clock panel is incomplete")
    rescore = estimates(totals, runs, cohorts, design)

    baseline = read_json(OUTPUT / "review_results.json")["wall"]
    for subject, by_policy in rescore["combined"]["phase"]["totals_per_repeat"].items():
        for policy, by_stage in by_policy.items():
            for stage, count in by_stage.items():
                if count != baseline["timing"][subject][policy][stage]:
                    raise ValueError(f"Phase-qualified totals changed for {subject}, {policy}, {stage}")
    for subject, contrasts in rescore["combined"]["phase"]["paired"].items():
        for contrast, result in contrasts.items():
            saved = baseline["paired"][subject].get(contrast)
            if saved and result != saved:
                raise ValueError(f"Phase-qualified contrast changed for {subject}, {contrast}")

    write_json(OUTPUT / "deadline_sensitivity.json", {
        "rescore": rescore,
        "additional_by_overall_cutoff": added,
        "alarm_fault_outcomes": taxonomy,
        "gap_reset_seconds": GAP_SECONDS,
        "gap_sensitivity_by_cohort": gap_effects,
        "replay_windows": replay_windows(data),
    })
    print(f"Re-scored {records:,} archived decisions and checked {len(witnesses)} alarm version pairs.")


if __name__ == "__main__":
    main()
