"""Diagnose selection and alarm outcomes in the original timed artifact."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from itertools import groupby
from math import isfinite
from statistics import mean, median
from tempfile import TemporaryDirectory

from revision_data import HERE, ROOT, OUTPUT, fixture, inputs, phase_schedule
from common import ChangeView, write_json
from policies import History, METHODS
from scipy.stats import spearmanr

ORIGINAL = ROOT / "outputs" / "evaluation"
DEVELOPMENT = ROOT / "outputs" / "pilot_ingress"
TYPES = {"contract": "channel_mapping", "corpus": "normalization", "policy": "persistence"}
LEARNERS = ("selected_only", "uniform_audit", "focused_audit")


def load_lines(path: Path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def development_prevalence() -> dict:
    counts = defaultdict(Counter)
    for row in load_lines(DEVELOPMENT / "oracles.jsonl"):
        verdicts = row["test_verdicts"].values()
        counts[row["subject"]]["positive"] += sum(x["changed_failed"] for x in verdicts)
        counts[row["subject"]]["tests"] += len(verdicts)
    return {subject: row["positive"] / row["tests"] for subject, row in counts.items()}


def set_of_defects(tests: list[str], truth: dict) -> set[str]:
    return {truth[t]["item"] for t in tests if truth[t]["changed_failed"]}


def brier(records, baseline: float) -> dict:
    cells = defaultdict(Counter)
    for risk, label, observed in records:
        for group in ("all", "executed" if observed else "unobserved"):
            totals = cells[group]
            totals["n"] += 1
            totals["sum_risk"] += risk
            totals["sum_labels"] += label
            totals["squares"] += (risk - label) ** 2
            totals["base_squares"] += (baseline - label) ** 2
    result = {}
    for group, sums in cells.items():
        result[group] = {
            "n": sums["n"], "mean_prediction": sums["sum_risk"] / sums["n"],
            "positive_fraction": sums["sum_labels"] / sums["n"], "brier": sums["squares"] / sums["n"],
            "development_constant_brier": sums["base_squares"] / sums["n"],
        }
    groups = [(0, 0.05), (0.05, 0.15), (0.15, 0.30), (0.30, 0.50), (0.50, 1.01)]
    bins = []
    for low, high in groups:
        inside = [(prob, label) for prob, label, _ in records if low <= prob < high]
        if inside:
            bins.append({
                "low": low, "high": min(high, 1), "n": len(inside),
                "mean_prediction": mean(x[0] for x in inside), "positive_fraction": mean(x[1] for x in inside),
            })
    result["bins"] = bins
    return result


def policy_diagnosis(records: list, oracles: dict) -> dict:
    history, without_audit, prior_audits = defaultdict(History), defaultdict(History), defaultdict(set)
    calibration, yield_pairs, metrics, disagreements = (defaultdict(list), defaultdict(list),
                                                        defaultdict(Counter), defaultdict(list))
    previous_actions = {}
    for row in records:
        summary, plan = row["summary"], row["decision"]
        policy, subject, stage = summary["method"], summary["subject"], summary["stage"]
        if policy not in LEARNERS:
            continue
        key = (summary["sequence"], summary["repeat"], policy)
        group = (subject, policy)
        oracle = oracles[summary["case"]]
        view = ChangeView(**oracle["versioned_change"]["view"])
        truth = oracle["test_verdicts"]
        base, alternative = set(plan["base"]), set(plan["alternative"])
        disagree = base ^ alternative
        observed = [x for x in row["executed"] if x["in_time"]]
        risks = {name: history[key].estimate(view.route, name) for name in truth}
        counter = metrics[group]
        if history[key].observed != plan["prior_observations"]:
            raise RuntimeError(f"History replay differs for {summary['case']}, {policy}")
        delta = sum(risks[name] for name in sorted(alternative - base))
        delta -= sum(risks[name] for name in sorted(base - alternative))
        action = bool(alternative and history[key].observed and delta > .025)
        if action != (plan["action"] == "alternative") or abs(delta - plan["expected_delta"]) > 1e-10:
            raise RuntimeError(f"Ranking decision replay differs for {summary['case']}, {policy}")
        if stage == "ordinary":
            counter["ordinary"] += 1
            counter["eligible_disagreement"] += plan["focus_pool_size"] > 0
            counter["ordinary_switches"] += action
            if key in previous_actions:
                counter["ordinary_adjacent"] += 1
                counter["ordinary_action_changes"] += previous_actions[key] != action
            previous_actions[key] = action
            counter["eligible_audit"] += plan["audit_pool_size"] > 0
            disagreements[group].append(len(disagree))
            audit = [x for x in observed if x["kind"] == "audit"]
            counter["completed_audits"] += len(audit)
            counter["failed_audits"] += sum(x["fault"] for x in audit)
            counter["unique_audit_defects"] += len(set(summary["audit_items"]) - set(summary["primary_items"]))
            seen_now = {x["test"] for x in observed}
            calibration[group].extend(
                (risks[name], test["changed_failed"], name in seen_now) for name, test in truth.items()
            )
            history[key].update(view, row)
            without_audit[key].update(view, {**row, "executed": [x for x in observed if x["kind"] != "audit"]})
            prior_audits[key].update(x["test"] for x in audit)
        else:
            counter["checkpoint"] += 1
            counter["checkpoint_switches"] += action
            counter["prior_audit_in_disagreement"] += bool(disagree.intersection(prior_audits[key]))
            shadow = without_audit[key]
            delta_without = sum(shadow.estimate(view.route, name) for name in sorted(alternative - base))
            delta_without -= sum(shadow.estimate(view.route, name) for name in sorted(base - alternative))
            shadow_action = bool(alternative and shadow.observed and delta_without > .025)
            counter["choice_changed_without_audit"] += shadow_action != action
            candidate_yield = len(set_of_defects(plan["alternative"], truth)) - len(set_of_defects(plan["base"], truth))
            yield_pairs[group].append((delta, candidate_yield))

    prevalence = development_prevalence()
    result = defaultdict(dict)
    for (subject, policy), counts in sorted(metrics.items()):
        points = yield_pairs[(subject, policy)]
        coefficient = float(spearmanr([x[0] for x in points], [x[1] for x in points]).statistic)
        result[subject][policy] = {
            **counts,
            "median_disagreement": median(disagreements[(subject, policy)]),
            "development_positive_fraction": prevalence[subject],
            "predictions": brier(calibration[(subject, policy)], prevalence[subject]),
            "paired_checkpoint_yield_spearman": coefficient if isfinite(coefficient) else None,
            "pairs_predicted_higher_actual_lower": sum(delta > .025 and truth < 0 for delta, truth in points),
        }
    return dict(result)


def paired_ties(records, oracle, subject):
    pairs = defaultdict(dict)
    for row in records:
        info = row["summary"]
        if info["subject"] == subject and info["stage"] == "checkpoint" and info["method"] in LEARNERS[1:]:
            pairs[(info["case"], info["repeat"])][info["method"]] = row
    result = Counter()
    overlaps = []
    for rows in pairs.values():
        left, right = rows["focused_audit"], rows["uniform_audit"]
        left_tests = {x["test"] for x in left["executed"] if x["in_time"]}
        right_tests = {x["test"] for x in right["executed"] if x["in_time"]}
        union = left_tests | right_tests
        overlaps.append(len(left_tests & right_tests) / len(union) if union else 1)
        l_items, r_items = (set(entry["summary"]["detected_items"]) for entry in (left, right))
        if len(l_items) > len(r_items):
            result["wins"] += 1
        elif len(l_items) < len(r_items):
            result["losses"] += 1
        elif left_tests == right_tests:
            result["identical_tests"] += 1
        elif l_items == r_items:
            result["different_tests_same_defects"] += 1
        else:
            result["same_count_different_defects"] += 1
    return {**result, "pairs": len(pairs), "median_completed_test_jaccard": median(overlaps)}


def monitoring_taxonomy(records, oracles):
    families = defaultdict(Counter)
    counts = defaultdict(Counter)
    unresolved = []
    candidates = []
    for case, oracle in oracles.items():
        if oracle["subject"] != "monitoring":
            continue
        scenario = oracle["versioned_change"]
        family = TYPES[scenario["view"]["route"]]
        status = oracle["validation"]
        families[family]["seeded"] += status["seeded"]
        families[family]["revealed"] += len(status["revealed"])
        alarms_by_item = set()
        for row in oracle["test_verdicts"].values():
            if row["changed_failed"] and row["expected"]["alarms"] != row["changed_observed"]["alarms"]:
                alarms_by_item.add(row["item"])
        families[family]["alarm_changing"] += len(alarms_by_item)
        for item in status["unrevealed"]:
            variants = {
                test: {
                    "intended_rule": entry["expected"]["rule"],
                    "changed_rule": entry["changed_observed"]["rule"],
                    "expected_alarms": entry["expected"]["alarms"],
                    "actual_alarms": entry["changed_observed"]["alarms"],
                    "normalized_sum_delta": entry["changed_observed"]["normalized_sum"] - entry["expected"]["normalized_sum"],
                }
                for test, entry in oracle["test_verdicts"].items() if entry["item"] == item
            }
            unresolved.append({"case": case, "item": item, "family": family, "variants": variants})
    ordinary = defaultdict(dict)
    for rec in records:
        row = rec["summary"]
        if row["subject"] == "monitoring" and row["stage"] == "ordinary":
            ordinary[(row["case"], row["repeat"])][row["method"]] = rec
            counts[TYPES[row["route"]]][row["method"]] += len(row["detected_items"])
    for (case, repeat), policies in sorted(ordinary.items()):
        oracle = oracles[case]
        for policy in ("focused_audit", "uniform_audit", "focused_stage"):
            record = policies[policy]
            primary = set(record["summary"]["primary_items"])
            reference = set(policies["selected_only"]["summary"]["detected_items"])
            for run in record["executed"]:
                if run["kind"] != "audit" or not (run["in_time"] and run["fault"]):
                    continue
                test = run["test"]
                verdict = oracle["test_verdicts"][test]
                if verdict["item"] in primary or verdict["expected"]["alarms"] == verdict["changed_observed"]["alarms"]:
                    continue
                candidates.append({
                    "case": case, "repeat": repeat + 1, "policy": policy, "test": test, "item": verdict["item"],
                    "family": TYPES[record["summary"]["route"]], "not_caught_by_selected_only": verdict["item"] not in reference,
                    "expected_alarms": verdict["expected"]["alarms"], "changed_alarms": verdict["changed_observed"]["alarms"],
                    "expected_rule": verdict["expected"]["rule"], "changed_rule": verdict["changed_observed"]["rule"],
                    "samples": verdict["expected"]["samples"], "audit_ns": run["runtime_ns"],
                })
    candidates.sort(key=lambda x: (not x["not_caught_by_selected_only"], x["case"], x["repeat"], x["policy"]))
    return {
        "families": {name: {
            **total, "only_numeric_check": total["revealed"] - total["alarm_changing"],
            "ordinary_detections_per_repeat": {key: value / 2 for key, value in counts[name].items()},
        } for name, total in families.items()},
        "unrevealed": unresolved, "audited_alarm_witnesses": candidates,
    }


def check_persistence_witnesses(taxonomy: dict) -> None:
    design, config, data, _ = inputs()
    by_case = {sc.view.case: sc for sequence in phase_schedule("evaluation", config, data)["monitoring"] for sc in sequence}
    for row in taxonomy["unrevealed"]:
        if row["family"] != "persistence":
            continue
        scenario = by_case[row["case"]]
        with TemporaryDirectory(prefix="hgrs-miss-") as folder:
            app = fixture(scenario, data, Path(folder))
            for name, output in row["variants"].items():
                rule = app.rules[row["item"]]
                values = [packet[app.positions[rule.field]] * rule.multiplier for packet in app.segments[name]]
                qualifies = [x >= rule.threshold if rule.high else x <= rule.threshold for x in values]
                longest = max((sum(1 for _ in group) for passing, group in groupby(qualifies) if passing), default=0)
                output["longest_qualifying_run"] = longest


def main() -> None:
    decisions = load_lines(ORIGINAL / "decisions.jsonl")
    oracles = {}
    for row in load_lines(ORIGINAL / "oracles.jsonl"):
        if row["case"] in oracles and oracles[row["case"]]["test_verdicts"] != row["test_verdicts"]:
            raise RuntimeError("Reference changed across original repetitions")
        oracles[row["case"]] = row
    taxonomy = monitoring_taxonomy(decisions, oracles)
    check_persistence_witnesses(taxonomy)
    result = {
        "learners": policy_diagnosis(decisions, oracles),
        "ties": {subject: paired_ties(decisions, oracles, subject) for subject in ("document", "monitoring")},
        "monitoring": taxonomy,
    }
    write_json(OUTPUT / "archive_diagnosis.json", result)
    print(json.dumps({
        "ties": result["ties"], "families": taxonomy["families"],
        "unrevealed": len(taxonomy["unrevealed"]), "alarm_audit_examples": len(taxonomy["audited_alarm_witnesses"]),
    }, indent=2))


if __name__ == "__main__":
    main()
