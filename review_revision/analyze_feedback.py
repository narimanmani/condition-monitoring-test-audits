"""Derive research-question diagnostics from the saved review experiments."""

from collections import Counter, defaultdict
import gzip
from itertools import groupby
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from scipy.stats import spearmanr

from analyze_archive import brier, development_prevalence, load_lines
from common import ChangeView, Scenario, read_json, write_json
from report_review import check_hashes, pair
from revision_data import OUTPUT, fixture, inputs, test_catalogs
from scheduler import Execution, History, Settings


COMPARISONS = (
    ("reclaim_focused", "selected_only"),
    ("reclaim_uniform", "selected_only"),
    ("reclaim_focused", "reclaim_uniform"),
)
LEARNERS = frozenset(name for comparison in COMPARISONS for name in comparison)


def detected(tests, failures, items):
    return {items[name] for name in tests if name in failures}


def difference(base, alternative, scores):
    added = sum(scores[name] for name in sorted(alternative - base))
    removed = sum(scores[name] for name in sorted(base - alternative))
    return added - removed


def scores_at(history, route, names, prior):
    return {name: history.predict(route, name, prior) for name in names}


def checkpoint_contrasts(observed, cohorts, design, reference):
    contrasts = {}
    for subject in ("monitoring", "document"):
        contrasts[subject] = {}
        for a, b in COMPARISONS:
            name = f"{a}_vs_{b}"
            estimate = pair(observed, cohorts, subject, a, b, "checkpoint", design)
            saved = reference[subject][name]["checkpoint"]
            if (
                estimate["histories"] != saved["histories"]
                or not isclose(estimate["mean"], saved["mean"], abs_tol=1e-12)
                or any(not isclose(x, y, abs_tol=1e-12)
                       for x, y in zip(estimate["interval_95"], saved["interval_95"], strict=True))
            ):
                raise RuntimeError(f"Checkpoint summary mismatch for {subject}, {name}")
            contrasts[subject][name] = estimate
    return contrasts


def checkpoint_ties(sets_by_case):
    summary = defaultdict(Counter)
    for (subject, _, _), by_policy in sets_by_case.items():
        if set(by_policy) != LEARNERS:
            raise RuntimeError("Incomplete checkpoint pair in revised timings")
        left_tests, left_defects = by_policy["reclaim_focused"]
        right_tests, right_defects = by_policy["reclaim_uniform"]
        count = summary[subject]
        count["pairs"] += 1
        if len(left_defects) > len(right_defects):
            count["focused_wins"] += 1
        elif len(left_defects) < len(right_defects):
            count["focused_losses"] += 1
        elif left_tests == right_tests:
            count["identical_tests"] += 1
        elif left_defects == right_defects:
            count["different_tests_same_defects"] += 1
            count["different_tests_same_nonempty_defects"] += bool(left_defects)
        else:
            count["same_count_different_defects"] += 1
    return {subject: dict(count) for subject, count in summary.items()}


def revised_diagnostics(wall: Path, design, data, reference):
    completion = read_json(wall / "completion.json")
    check_hashes(wall, completion["hashes"])
    oracles = {
        row["scenario"]["view"]["case"]: row for row in load_lines(wall / "oracles.jsonl")
    }
    catalogs = {
        subject: {spec.name: spec.item for spec in specs}
        for subject, specs in test_catalogs(data).items()
    }
    views = {case: ChangeView(**row["scenario"]["view"]) for case, row in oracles.items()}
    failures = {case: set(row["failed_tests"]) for case, row in oracles.items()}
    cohorts = {r["scenario"]["sequence"]: r["scenario"]["window"] for r in oracles.values()}

    history, without_audit = defaultdict(History), defaultdict(History)
    calibration, yield_pairs = defaultdict(list), defaultdict(list)
    metrics = defaultdict(Counter)
    completed, sets_by_case = defaultdict(Counter), defaultdict(dict)
    settings = Settings()
    reviewed = 0
    rows = 0
    with gzip.open(wall / "decisions.jsonl.gz", "rt", encoding="utf-8") as file:
        for row in map(json.loads, file):
            rows += 1
            policy, subject = row["policy"], row["subject"]
            if policy not in LEARNERS:
                continue
            reviewed += 1
            case, seq, repeat = row["case"], row["sequence"], row["repeat"]
            stage, plan, view = row["stage"], row["plan"], views[case]
            record_key, group = (seq, repeat, policy), (subject, policy)
            items, truth = catalogs[subject], failures[case]
            tests = [Execution(**x) for x in row["executed"] if x["in_time"]]
            if any(test.failed != (test.name in truth) for test in tests):
                raise RuntimeError(f"Completed test differs from the oracle for {case}, {policy}")
            observed_names = {test.name for test in tests}
            risk = scores_at(history[record_key], view.route, items, settings.prior)
            base, alternative = set(plan["base"]), set(plan["alternative"])
            delta = difference(base, alternative, risk)
            switched = bool(alternative and history[record_key].seen and delta > settings.margin)
            if not isclose(delta, plan["score_delta"], abs_tol=1e-12) or switched != (plan["action"] == "alternative"):
                raise RuntimeError(f"Historical decision could not be reconstructed for {case}, {policy}")
            count = metrics[group]
            if stage == "ordinary":
                calibration[group].extend((risk[name], name in truth, name in observed_names) for name in items)
                audits = [test for test in tests if test.stage == "audit"]
                non_audits = [test for test in tests if test.stage != "audit"]
                primary = {items[test.name] for test in tests if test.stage == "primary" and test.failed}
                found_by_audit = {items[test.name] for test in audits if test.failed}
                other_defects = {items[test.name] for test in non_audits if test.failed}
                count["completed_audits"] += len(audits)
                count["failing_audits"] += sum(test.failed for test in audits)
                count["audit_defects_already_found_by_primary"] += len(found_by_audit & primary)
                count["audit_only_defects"] += len(found_by_audit - other_defects)
                history[record_key].observe(view, tests)
                without_audit[record_key].observe(view, non_audits)
            else:
                if stage != "checkpoint" or any(test.stage != "primary" for test in tests):
                    raise RuntimeError(f"Unexpected testing stage in {case}, {policy}")
                defects = detected(observed_names, truth, items)
                completed[(subject, seq, stage, policy)][repeat] += len(defects)
                sets_by_case[(subject, repeat, case)][policy] = (observed_names, defects)
                shadow = without_audit[record_key]
                shadow_scores = scores_at(shadow, view.route, base | alternative, settings.prior)
                shadow_delta = difference(base, alternative, shadow_scores)
                shadow_switched = bool(alternative and shadow.seen and shadow_delta > settings.margin)
                count["checkpoint"] += 1
                count["changed_choice_without_audit"] += switched != shadow_switched
                true_gain = len(detected(alternative, truth, items)) - len(detected(base, truth, items))
                yield_pairs[group].append((delta, true_gain))

    if rows != completion["decisions"] or len(oracles) != completion["unique_changes"]:
        raise RuntimeError("The revised timing panel is incomplete")
    prevalence = development_prevalence()
    criteria = defaultdict(dict)
    for (subject, policy), count in sorted(metrics.items()):
        scores, distinct = zip(*yield_pairs[(subject, policy)], strict=True)
        rho = float(spearmanr(scores, distinct).statistic)
        criteria[subject][policy] = {
            **count,
            "predictions": brier(calibration[(subject, policy)], prevalence[subject]),
            "predicted_vs_distinct_spearman": rho if isfinite(rho) else None,
        }
    pooled = {key: mean(repeats.values()) for key, repeats in completed.items()}
    return {
        "timed_decision_records_reviewed": reviewed,
        "checkpoint_contrasts": checkpoint_contrasts(pooled, cohorts, design, reference),
        "checkpoint_ties": checkpoint_ties(sets_by_case),
        "feedback_diagnostics": dict(criteria),
        "missed_persistence_faults": persistence_boundaries(oracles, views, data),
    }


def persistence_boundaries(oracles, views, data):
    records = []
    for case, oracle in sorted(oracles.items()):
        unrevealed = oracle["status"]["unrevealed"]
        if not unrevealed:
            continue
        view, raw = views[case], oracle["scenario"]
        if view.subject != "monitoring" or view.route != "policy":
            raise RuntimeError(f"Unexpected unrevealed fault in {case}")
        scenario = Scenario(view, raw["sequence"], raw["window"], tuple(raw["affected"]), tuple(raw["seeded"]))
        with TemporaryDirectory(prefix="hgrs-rq-persistence-") as folder:
            app = fixture(scenario, data, Path(folder))
            for item in unrevealed:
                rule, mutated = app.rules[item], app.applied[item]
                variants = {}
                for test in (spec for spec in app.specs if spec.item == item):
                    verdict = app.run(test)
                    if verdict.failed:
                        raise RuntimeError(f"Replay membership changed for {case}, {test.name}")
                    index = app.positions[rule.field]
                    values = [row[index] * rule.multiplier for row in app.segments[test.name]]
                    qualifies = [x >= rule.threshold if rule.high else x <= rule.threshold for x in values]
                    longest = max((sum(1 for _ in segment) for yes, segment in groupby(qualifies) if yes), default=0)
                    variants[test.name] = {
                        "longest_qualifying_run": longest,
                        "reference_onsets": len(verdict.expected["alarms"]),
                        "changed_onsets": len(verdict.observed["alarms"]),
                    }
                records.append({
                    "case": case, "cohort": raw["window"], "item": item, "channel": rule.field,
                    "intended_samples": rule.dwell, "changed_samples": mutated.dwell, "trace_tests": variants,
                })
    return records


def modeled_checkpoint_contrasts(model: Path, design, reference):
    check_hashes(model, read_json(model / "completion.json")["hashes"])
    history, cohorts = Counter(), {}
    for row in load_lines(model / "main_decisions.jsonl"):
        if row["stage"] == "checkpoint" and row["policy"] in LEARNERS:
            history[(row["subject"], row["sequence"], row["stage"], row["policy"])] += len(row["detections"])
            cohorts[row["sequence"]] = row["window"]
    return checkpoint_contrasts(history, cohorts, design, reference)


def main():
    design, _, data, _ = inputs()
    saved = read_json(OUTPUT / "review_results.json")
    result = revised_diagnostics(OUTPUT / "wall", design, data, saved["wall"]["paired"])
    result["modeled_checkpoint_contrasts"] = modeled_checkpoint_contrasts(
        OUTPUT / "model", design, saved["model"]["paired"],
    )
    write_json(OUTPUT / "rq_feedback_diagnostics.json", result)
    print(
        f"Reconstructed {result['timed_decision_records_reviewed']:,} timed learner decisions, "
        f"{sum(x['pairs'] for x in result['checkpoint_ties'].values())} checkpoint pairs, and "
        f"{len(result['missed_persistence_faults'])} missed persistence faults."
    )


if __name__ == "__main__":
    main()
