"""Post-run report verification and descriptive review of the alarm case."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from analyze import analyze, lines
from common import ROOT, file_hash, read_json, write_json
from run import CONFIG_PATH, DATA_PATH, FROZEN_PATH, phase_schedule, verify_freeze


def main() -> None:
    run = ROOT / "outputs" / "evaluation"
    out = ROOT / "outputs" / "report"
    config, data = read_json(CONFIG_PATH), read_json(DATA_PATH)
    verify_freeze(config, phase_schedule("evaluation", config, data))
    artifact_names = ("report.json", "method_summary.csv")
    with TemporaryDirectory(prefix="hgrs-report-check-") as temp:
        regenerated = Path(temp)
        analyze(run, regenerated)
        identical = {name: file_hash(regenerated / name) == file_hash(out / name) for name in artifact_names}
        if not all(identical.values()):
            raise ValueError("Recreating the published local tables changed their content")
        report_text = (regenerated / "RESULTS.md").read_text(encoding="utf-8")

    by_case = defaultdict(set)
    all_revealed = defaultdict(set)
    untriggered = Counter()
    for oracle in lines(run / "oracles.jsonl"):
        if oracle["subject"] != "monitoring" or oracle["repeat"] != 0:
            continue
        case = oracle["case"]
        untriggered.update({case: len(oracle["validation"]["unrevealed"])})
        for row in oracle["test_verdicts"].values():
            if row["changed_failed"]:
                all_revealed[case].add(row["item"])
                if row["expected"]["alarms"] != row["changed_observed"]["alarms"]:
                    by_case[case].add(row["item"])

    caught = Counter()
    for record in lines(run / "decisions.jsonl"):
        row = record["summary"]
        if row["subject"] == "monitoring" and row["stage"] == "ordinary":
            caught.update({row["method"]: len(set(row["detected_items"]) & by_case[row["case"]])})

    report = read_json(out / "report.json")
    case = report["case_example"]
    alarm_faults = sum(len(items) for items in by_case.values())
    all_faults = sum(len(items) for items in all_revealed.values())
    repeat = report["repetitions"]
    verification = {
        "freeze_verified": True,
        "regenerated_artifacts_identical": identical,
        "archived_calibration_matches": report["archive"]["exact_row_match"],
        "saved_decisions_checked": report["decision_records"],
        "monitoring_alarm_changing_defects": alarm_faults,
        "monitoring_other_revealed_defects": all_faults - alarm_faults,
        "monitoring_unrevealed_defects": sum(untriggered.values()),
        "monitoring_ordinary_alarm_changing_defects_caught_per_repeat": {k: v / repeat for k, v in caught.items()},
        "raw_logs_sha256": {name: file_hash(run / name)
                            for name in ("decisions.jsonl", "commits.jsonl", "oracles.jsonl", "scenarios.json")},
        "result_artifacts_sha256": {name: file_hash(out / name) for name in artifact_names},
        "guide_note": "Replay alarm counts are software conformance outputs, not estimates of equipment diagnostic accuracy.",
    }
    if case:
        row = case["row"]
        incident, variant = case["window"], int(case["test"].rsplit("-", 1)[1])
        comparison = "comparison" if variant else "recorded"
        actual_start = row["changed_observed"]["first_sample"]
        selected_window = data["inventory"][f"{incident}/{comparison}"]
        if not selected_window["first"] <= actual_start <= selected_window["last"]:
            raise ValueError("Run example timestamps do not match the recorded window manifest")
        old = f"{case['case']} ({incident} incident window), test {case['test']}."
        new = (f"{case['case']}, test {case['test']}, uses the {comparison} segment for the {incident} "
               f"incident cohort. This test's first recorded sample was {actual_start}.")
        if old not in report_text:
            raise ValueError("Expected walkthrough anchor is absent")
        report_text = report_text.replace(old, new, 1)
        expected = row["expected"]
        observed = row["changed_observed"]
        selected_window_label = f"{incident}/{comparison}"
        policies_caught = sum(row["item"] in method["detected_items"] for method in case["ordinary"])
        case_text = [
            "# Condition-monitoring case study", "",
            f"The reference suite exposed {all_faults} of 90 seeded alarm-workflow defects across 36 version "
            f"pairs. {alarm_faults} of those exposed defects changed an alarm timestamp or the alarm count. "
            f"The remaining {all_faults - alarm_faults} exposed a measurement or normalization mismatch.",
            "",
            f"The first retained pressure-mapping example is {case['case']} ({case['test']}). This case belongs "
            f"to the {incident} incident cohort, and the particular test used the {selected_window_label} "
            f"replay segment beginning at {actual_start}. The workflow expected {expected['rule']['field']}; "
            f"the changed version read {observed['rule']['field']} instead.",
            "", "## Alarm timestamps", "",
            "- Reference expected and healthy version: " + ", ".join(expected["alarms"]) + ".",
            "- Changed version: " + ", ".join(observed["alarms"]) + ".",
            "",
            f"{policies_caught} of {len(case['ordinary'])} policies detected this seeded defect in the first ordinary run. "
            "This walkthrough describes the test and its oracle.",
            "",
            "## Ordinary-run detections among defects that changed alarms", "",
            "| Policy | Distinct defects detected per repetition |", "|---|---:|",
        ]
        case_text.extend(f"| {method} | {value/repeat:g} |" for method, value in sorted(caught.items()))
        (out / "CASE_STUDY.md").write_text("\n".join(case_text) + "\n", encoding="utf-8")
    report_text += ("\n## Audit time utilization\n\n"
                    "Both audit policies receive the same allocated audit time and can run one audit per change. "
                    "The allocated time can exceed the cost of that one audit. The policy does not reassign the unused "
                    "audit allocation to primary tests. Ordinary-run differences therefore describe this fixed-reserve "
                    "implementation. The later audit-free checkpoint is the prespecified learning comparison.\n")
    (out / "RESULTS.md").write_text(report_text, encoding="utf-8")
    write_json(out / "verification.json", verification)
    print(verification)


if __name__ == "__main__":
    main()
