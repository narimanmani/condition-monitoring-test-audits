"""Check the wall-clock replay-length mismatch and run a matched-length cost sensitivity."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import gzip
from io import StringIO
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "review_revision"))

from analyze_archive import load_lines
from common import read_json, write_json
from report_review import check_hashes, pair
from revision_data import OUTPUT, fixture, inputs, phase_schedule, schedule, test_catalogs
from run_model import costs_from_pilot, models_for_sequences, simulations
from scheduler import AUDIT_COMPARISON, Settings


SUBJECT = "monitoring"
CONTRASTS = (
    ("reclaim_focused", "selected_only"),
    ("reclaim_focused", "reclaim_uniform"),
    ("reclaim_focused", "fixed_focused"),
)


def comparison_lengths(design, config, data, comparisons):
    def lengths(change):
        with TemporaryDirectory(prefix="replay-length-check-") as directory:
            app = fixture(change, data, Path(directory))
            return {test.name: len(app.segments[test.name]) for test in comparisons}

    development = phase_schedule("pilot", config, data)[SUBJECT][0][0]
    panel = schedule("wall", design, config, data)[SUBJECT]
    by_cohort = {sequence[0].window: lengths(sequence[0]) for sequence in panel}
    held_out = next(iter(by_cohort.values()))
    if any(value != held_out for value in by_cohort.values()):
        raise ValueError("Comparison slice lengths differ across evaluation cohorts")
    return lengths(development), held_out


def wall_diagnostics(inputs_path, catalog, lengths, pilot, design):
    duration_samples = defaultdict(list)
    late_primary = Counter()
    repeat_detections = defaultdict(Counter)
    by_test = {spec.name: spec.item for spec in catalog}
    with gzip.open(inputs_path / "decisions.jsonl.gz", "rt", encoding="utf-8") as records:
        for row in map(json.loads, records):
            if (row["subject"], row["stage"]) != (SUBJECT, "ordinary"):
                continue
            policy, repeat = row["policy"], row["repeat"]
            tests = row["executed"]
            if policy == "full_suite":
                for test in tests:
                    if test["name"] in lengths:
                        duration_samples[lengths[test["name"]]].append(test["duration_ns"])
            if policy in ("selected_only", "reclaim_focused"):
                available = [test for test in tests if test["finish_ns"] <= row["budget_ns"]]
                repeat_detections[repeat][policy] += len({
                    by_test[test["name"]] for test in available if test["failed"]
                })
                if policy == "reclaim_focused":
                    for test in available:
                        if test["stage"] == "primary" and not test["in_time"]:
                            late_primary[lengths.get(test["name"], "event")] += 1

    if set(repeat_detections) != set(range(design["wall_repetitions"])):
        raise ValueError("Timed repeats are incomplete")
    estimates_by_length = defaultdict(list)
    for name, length in lengths.items():
        estimates_by_length[length].append(pilot["test_cost_ns"][name])
    return {
        "comparison_test_cost_by_held_out_length": {
            length: {"pilot_median_estimate_ns": median(estimates),
                     "full_suite_median_observed_ns": median(duration_samples[length]),
                     "full_suite_executions": len(duration_samples[length]),
                     "late_primary_by_phase_but_not_overall": late_primary[length]}
            for length, estimates in sorted(estimates_by_length.items())
        },
        "total_late_primary_by_phase_but_not_overall": sum(late_primary.values()),
        "overall_detection_by_repeat": [
            {"repeat": repeat + 1, **counts, "focused_minus_primary": counts["reclaim_focused"] - counts["selected_only"]}
            for repeat, counts in sorted(repeat_detections.items())
        ],
    }


def model_sensitivity(design, config, data, specs, estimates, overhead):
    model = OUTPUT / "model"
    cache = {row["key"]: row for path in (OUTPUT / "wall", model)
             for row in load_lines(path / "oracles.jsonl")}
    frozen = {
        (row["sequence"], row["policy"]): row for row in load_lines(model / "history_totals.jsonl")
        if (row["parameter"], row["value"], row["subject"]) == ("main", "default", SUBJECT)
    }
    panel = {SUBJECT: schedule("model", design, config, data)[SUBJECT]}
    pilot = estimates[SUBJECT]
    costs = dict(pilot["test_cost_ns"])
    paired_event = {test.item: test.name for test in specs[SUBJECT] if test.variant == 0}
    for test in specs[SUBJECT]:
        if test.variant == 1:
            costs[test.name] = pilot["test_cost_ns"][paired_event[test.item]]

    result = {}
    for mode, model_costs in (("original_pilot", pilot["test_cost_ns"]), ("paired_april_event", costs)):
        instance = {SUBJECT: {**pilot, "test_cost_ns": model_costs,
                              "pilot_sum_test_medians_ns": sum(model_costs.values())}}
        # Keep the original absolute deadline even when the modeled suite cost changes.
        deadline = pilot["budget_ns"]
        fraction = (deadline - pilot["pilot_median_saner_ranking_ns"]) / sum(model_costs.values())
        settings = replace(Settings(), budget_fraction=fraction)
        new_oracles = StringIO()
        compiled = models_for_sequences(panel, specs, instance, data, cache, new_oracles)
        if new_oracles.getvalue():
            raise ValueError("Expected the fixed-cost panel to use only its archived oracles")
        cohorts, detections = {}, {}
        for row in simulations(compiled, settings, AUDIT_COMPARISON, specs, instance, overhead, design,
                               "calibration_sensitivity", mode):
            sequence, policy = row["sequence"], row["policy"]
            if row["budget_ns"] != deadline:
                raise ValueError("Modeled deadline changed during calibration sensitivity")
            cohorts[sequence] = row["window"]
            for stage in ("ordinary", "checkpoint"):
                detections[(SUBJECT, sequence, stage, policy)] = row[stage]
                if mode == "original_pilot" and row[stage] != frozen[(sequence, policy)][stage]:
                    raise ValueError(f"Could not reproduce archived {stage} outcome for {sequence}, {policy}")
        result[mode] = {
            "suite_cost_sum_ns": sum(model_costs.values()),
            "paired_contrasts": {
                f"{left}_vs_{right}": {
                    stage: pair(detections, cohorts, SUBJECT, left, right, stage, design)
                    for stage in ("ordinary", "checkpoint")
                }
                for left, right in CONTRASTS
            },
        }
    return {"budget_ns": pilot["budget_ns"], "length_matched_test_cost_ns": costs, "settings": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write a JSON report to this path")
    args = parser.parse_args()
    design, config, data, estimates = inputs()
    wall = OUTPUT / "wall"
    for source in (wall, OUTPUT / "model"):
        check_hashes(source, read_json(source / "completion.json")["hashes"])
    specs = test_catalogs(data)
    calibration_lengths, panel_lengths = comparison_lengths(
        design, config, data, [test for test in specs[SUBJECT] if test.variant == 1],
    )
    result = wall_diagnostics(wall, specs[SUBJECT], panel_lengths, estimates[SUBJECT], design)
    result["comparison_replay_rows"] = {
        "calibration": sorted(set(calibration_lengths.values())),
        "timed_panel": sorted(set(panel_lengths.values())),
    }
    result["fixed_cost_sensitivity"] = model_sensitivity(
        design, config, data, specs, estimates, costs_from_pilot(read_json(wall / "overhead.json")),
    )
    if args.out:
        write_json(args.out, result)
    else:
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
