"""Fixed-cost sensitivity experiments with independently seeded histories."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import itertools
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from revision_data import HERE, OUTPUT, cache_key, fixture, inputs, reference, schedule, test_catalogs
from common import digest, file_hash, read_json, write_json
from policies import archived_rank, greedy_rank
from run_revision import append, frozen_inputs
from scheduler import AUDIT_COMPARISON, POLICIES, History, Settings, execute, make_plan, model_oracle


def costs_from_pilot(overhead: dict) -> dict:
    result = {}
    for subject, rows in overhead.items():
        common = [
            sample for policy in AUDIT_COMPARISON if policy.audit
            for sample in rows[policy.name]["samples"]
        ]
        shared_audit = tuple(round(median(pair[index] for pair in common)) for index in range(2))
        result[subject] = {
            policy.name: {
                "ordinary": shared_audit if policy.audit else (
                    rows[policy.name]["rank_ns"], rows[policy.name]["planning_ns"],
                ),
                "checkpoint": (
                    rows["selected_only" if policy.audit else policy.name]["rank_ns"],
                    rows["selected_only" if policy.audit else policy.name]["planning_ns"],
                ),
            } for policy in POLICIES
        }
    return result


def presets(design: dict):
    base = Settings()
    yield "main", "default", base, POLICIES
    grids = (
        ("reserve", "audit_reserves"), ("focus", "focus_weights"), ("prior", "historical_priors"),
        ("margin", "switching_margins"), ("cap", "audit_caps"),
        ("stride", "checkpoint_strides"), ("budget_fraction", "budget_fractions"),
    )
    for parameter, field in grids:
        for value in design[field]:
            settings = replace(base, **{parameter: value})
            yield parameter, value, settings, AUDIT_COMPARISON


def models_for_sequences(schedules, specs, estimates, data, cache, oracles):
    result = {}
    for subject, sequences in schedules.items():
        rows = []
        for sequence in sequences:
            entries = []
            for scenario in sequence:
                key = cache_key(scenario)
                if key not in cache:
                    print_progress = len(cache) % 100 == 0
                    with TemporaryDirectory(prefix="hgrs-revision-model-") as folder:
                        app = fixture(scenario, data, Path(folder))
                        failed, status = reference(scenario, app)
                    record = {
                        "scenario": scenario.record(), "key": key, "failed_tests": sorted(failed),
                        "status": status,
                    }
                    cache[key] = record
                    append(oracles, record)
                    if print_progress:
                        print(f"Prepared {len(cache)} reproducible reference fixtures", flush=True)
                entry = cache[key]
                rankings = (
                    archived_rank(scenario.view, specs[subject])[0],
                    greedy_rank(scenario.view, specs[subject], estimates[subject]["test_cost_ns"]),
                )
                entries.append((scenario, set(entry["failed_tests"]), len(entry["status"]["revealed"]), rankings))
            rows.append(entries)
        result[subject] = rows
    return result


def population_counts(sequence: list) -> dict:
    previous = {}
    recurrence, profile_matches, shared_seeds, seeded_pairs = 0, 0, 0, 0
    for scenario, *_ in sequence:
        route = scenario.view.route
        if route in previous:
            recurrence += 1
            other = previous[route]
            profile_matches += other.view.group == scenario.view.group
            if scenario.seeded and other.seeded:
                seeded_pairs += 1
                shared_seeds += bool(set(scenario.seeded).intersection(other.seeded))
        previous[route] = scenario
    return {
        "same_group": profile_matches, "consecutive_route_pairs": recurrence,
        "shared_seeded_items": shared_seeds, "both_nonbenign_pairs": seeded_pairs,
    }


def simulations(
    compiled, settings: Settings, policies, specs, estimates, overhead, design,
    parameter: str, value, details=None,
):
    for subject, sequences in compiled.items():
        costs = estimates[subject]["test_cost_ns"]
        budget = round(
            estimates[subject]["pilot_median_saner_ranking_ns"]
            + estimates[subject]["pilot_sum_test_medians_ns"] * settings.budget_fraction
        )
        catalog = specs[subject]
        by_test = {item.name: item for item in catalog}
        for sequence in sequences:
            histories = {policy.name: History() for policy in policies}
            sums = {policy.name: Counter() for policy in policies}
            headroom = Counter()
            for scenario, truths, revealed, ranking_cache in sequence:
                view = scenario.view
                at_checkpoint = view.index % settings.stride == 0
                stages = ("checkpoint", "ordinary") if at_checkpoint else ("ordinary",)
                for stage in stages:
                    if parameter == "main":
                        headroom[stage] += model_oracle(truths, by_test, costs, budget)
                    for policy in policies:
                        history = histories[policy.name]
                        plan = make_plan(
                            policy, view, catalog, costs, history, budget, settings,
                            stage == "checkpoint", design["audit_draw_seed"],
                            ranking_cache=ranking_cache, calibrated_overhead=tuple(overhead[subject][policy.name][stage]),
                        )
                        outcomes, consumed = execute(plan, policy, costs, budget, truths.__contains__, modeled=True)
                        detected = {by_test[x.name].item for x in outcomes if x.in_time and x.failed}
                        off_audit = {by_test[x.name].item for x in outcomes
                                     if x.in_time and x.failed and x.stage != "audit"}
                        count = sums[policy.name]
                        count[stage] += len(detected)
                        count[f"{stage}_changes"] += 1
                        count[f"{stage}_revealed"] += revealed
                        if stage == "ordinary":
                            count["audits"] += sum(x.in_time and x.stage == "audit" for x in outcomes)
                            count["unique_audit_defects"] += len(detected - off_audit)
                            count["audit_eligible_disagreement"] += plan.focus_pool > 0
                            count["audit_ns"] += sum(x.duration_ns for x in outcomes if x.stage == "audit")
                            count["alternative"] += plan.action == "alternative"
                            count["time_ns"] += consumed
                            history.observe(view, outcomes)
                        if details is not None:
                            append(details, {
                                "case": view.case, "sequence": scenario.sequence, "window": scenario.window,
                                "subject": subject, "stage": stage, "policy": policy.name, "detections": sorted(detected),
                                "tested": [x.name for x in outcomes if x.in_time], "action":plan.action,
                                "audit_tests": [x.name for x in outcomes if x.in_time and x.stage == "audit"],
                                "overrun": consumed > budget, "duration": consumed, "reference_revealed": revealed,
                            })
            first = sequence[0][0]
            common = {
                "parameter": parameter, "value": value, "subject": subject, "window": first.window,
                "sequence": first.sequence, "budget_ns": budget, "profile_recurrence": population_counts(sequence),
            }
            for name, totals in sums.items():
                yield {**common, "policy": name, **dict(totals)}
            if parameter == "main":
                yield {
                    **common, "policy": "retrospective_oracle", **dict(headroom),
                    "ordinary_changes": len(sequence),
                    "checkpoint_changes": sum(item[0].view.index % settings.stride == 0 for item in sequence),
                }


def subset(compiled, design):
    result = {"document": compiled["document"][:design["persistence_subset_document_histories"]], "monitoring": []}
    count = Counter()
    for sequence in compiled["monitoring"]:
        cohort = sequence[0][0].window
        if count[cohort] < design["persistence_subset_monitor_per_cohort"]:
            result["monitoring"].append(sequence)
            count[cohort] += 1
    return result


def run_model(wall: Path, destination: Path) -> None:
    design, source_config, data, estimates = inputs()
    if destination.exists():
        raise FileExistsError(f"Use a fresh output directory: {destination}")
    if not (wall / "completion.json").exists() or read_json(wall / "freeze.json") != frozen_inputs():
        raise RuntimeError("The wall-clock artifact is incomplete or its frozen inputs differ.")
    destination.mkdir(parents=True)
    overhead = costs_from_pilot(read_json(wall / "overhead.json"))
    model_path = Path(__file__).resolve()
    write_json(destination / "freeze.json", {
        "wall_run_sha": file_hash(wall / "completion.json"), "code_sha": file_hash(model_path),
        "policy_overheads_ns": overhead, "design": design,
        "model_rule": "The dual audit policies share pooled development overhead. "
                      "Checkpoint runs charge the selected-only overhead. "
                      "Test costs are the original development medians.",
    })
    with (wall / "oracles.jsonl").open(encoding="utf-8") as file:
        cache = {row["key"]: row for row in map(json.loads, file)}
    specs = test_catalogs(data)
    with (
        (destination / "oracles.jsonl").open("w", encoding="utf-8") as oracles,
        (destination / "history_totals.jsonl").open("w", encoding="utf-8") as results,
        (destination / "main_decisions.jsonl").open("w", encoding="utf-8") as details,
    ):
        compiled = models_for_sequences(schedule("model", design, source_config, data), specs, estimates, data, cache, oracles)
        print("Running main fixed-cost comparison and one-factor sensitivities", flush=True)
        count = 0
        for parameter, value, settings, policies in presets(design):
            for row in simulations(compiled, settings, policies, specs, estimates, overhead, design,
                                   parameter, value, details if parameter == "main" else None):
                append(results, row)
                count += 1
        for profile in design["profile_sensitivity"]:
            cases = subset(compiled, design) if profile == design["profile_probability"] else models_for_sequences(
                schedule("persistence", design, source_config, data, profile), specs, estimates, data, cache, oracles,
            )
            for row in simulations(cases, Settings(), AUDIT_COMPARISON, specs, estimates, overhead, design,
                                   "profile_probability", profile):
                append(results, row)
                count += 1
    if file_hash(model_path) != read_json(destination / "freeze.json")["code_sha"]:
        raise RuntimeError("The model code changed during evaluation.")
    write_json(destination / "completion.json", {
        "history_records": count, "reference_cases_in_cache": len(cache),
        "hashes": {name: file_hash(destination / name) for name in
                   ("history_totals.jsonl", "main_decisions.jsonl", "oracles.jsonl", "freeze.json")},
    })
    print(f"Validated {count} summary records across the fixed-cost comparisons", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wall", type=Path, default=OUTPUT / "wall")
    parser.add_argument("--output", type=Path, default=OUTPUT / "model")
    args = parser.parse_args()
    run_model(args.wall, args.output)


if __name__ == "__main__":
    main()
