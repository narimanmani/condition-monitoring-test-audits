from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from common import ROOT, digest, file_hash, read_json, write_json
from policies import AUDITORS, METHODS

LABELS = {
    "saner_scoring": "SANER scoring",
    "recent_failure": "Recent failure + duration",
    "greedy_artifacts": "Greedy artifact coverage",
    "selected_only": "Selected-only feedback",
    "uniform_audit": "Uniform audits",
    "focused_audit": "Disagreement audits",
    "focused_stage": "Disagreement + exclusion location",
}
SUBJECTS = ("document", "monitoring")


def lines(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def filtered(rows: list[dict], **criteria) -> list[dict]:
    return [row for row in rows if all(row[key] == value for key, value in criteria.items())]


def validate(run: Path) -> tuple[list[dict], dict, dict]:
    manifest = read_json(run / "run_manifest.json")
    complete = read_json(run / "completion.json")
    if manifest["phase"] == "evaluation" and manifest["freeze_sha256"] != file_hash(ROOT / "outputs" / "freeze.json"):
        raise ValueError("Run does not match the published local freeze")
    if digest(read_json(run / "scenarios.json")) != manifest["schedule_sha256"]:
        raise ValueError("Saved scenarios differ from the run manifest")
    positive_truth = {}
    unique_cases = {}
    for oracle in lines(run / "oracles.jsonl"):
        key = oracle["case"], oracle["repeat"]
        if key in positive_truth:
            raise ValueError("Repeated oracle case/repetition")
        status = oracle["validation"]
        if status["reference_failures"] or status["unplanned_failures"]:
            raise ValueError(f"Invalid saved oracle for {key}")
        positive_truth[key] = {name: row["item"] for name, row in oracle["test_verdicts"].items()
                               if row["healthy_passed"] and row["changed_failed"]}
        previous = unique_cases.setdefault(oracle["case"], status)
        if previous != status:
            raise ValueError(f"Oracle changed across timing repeats: {key}")
    states = Counter()
    rows = []
    pairs = set()
    for commitment, record in zip(lines(run / "commits.jsonl"), lines(run / "decisions.jsonl"), strict=True):
        row = record["summary"]
        decision = record["decision"]
        assert digest(decision) == record["decision_sha256"] == commitment["decision"]
        assert all(row[key] == value for key, value in commitment.items() if key != "decision")
        pair = row["case"], row["stage"], row["method"], row["repeat"]
        if pair in pairs:
            raise ValueError(f"Duplicate decision {pair}")
        pairs.add(pair)
        phase = row["sequence"], row["method"], row["repeat"]
        if decision["prior_observations"] != states[phase]:
            raise ValueError(f"History exposes outcomes outside the committed sequence: {pair}")
        truth = positive_truth[row["case"], row["repeat"]]
        if row["stage"] == "checkpoint" or row["method"] not in AUDITORS:
            assert decision["audit_reserved_ns"] == 0 and decision["audit"] is None
        if decision["audit"] is not None:
            assert decision["audit"] not in decision["primary"]
            assert 0 < decision["audit_draw_probability"] <= 1
        primary, audited = set(), set()
        actual_tests = set()
        for event in record["executed"]:
            name = event["test"]
            assert name not in actual_tests
            actual_tests.add(name)
            assert (name in decision["primary"]) if event["kind"] == "primary" else (name == decision["audit"])
            assert event["fault"] == (name in truth)
            assert 0 < event["runtime_ns"] <= event["finish_ns"] <= row["charged_ns"]
            if event["in_time"]:
                assert event["finish_ns"] <= row["budget_ns"]
                if row["stage"] == "ordinary":
                    states[phase] += 1
                if event["fault"]:
                    (primary if event["kind"] == "primary" else audited).add(truth[name])
        assert sorted(primary) == row["primary_items"]
        assert sorted(primary | audited) == row["detected_items"]
        assert len(primary | audited) == row["detected_defects"]
        assert len(primary) == row["primary_defects"]
        assert row["overrun_ns"] == max(0, row["charged_ns"] - row["budget_ns"])
        row["audit_execution_ns"] = sum(event["runtime_ns"] for event in record["executed"] if event["kind"] == "audit")
        rows.append(row)
    if len(rows) != complete["rows"] or len(unique_cases) != complete["unique_changes"]:
        raise ValueError("Run receipt disagrees with raw decision logs")
    unit_counts = Counter((row["case"], row["repeat"], row["stage"]) for row in rows)
    if any(count != len(METHODS) for count in unit_counts.values()):
        raise ValueError("Study comparisons do not share identical scenario coverage")
    return rows, unique_cases, manifest


def tables(rows: list[dict], repetitions: int) -> list[dict]:
    output = []
    for subject in SUBJECTS:
        for method in METHODS:
            ordinary = filtered(rows, subject=subject, stage="ordinary", method=method)
            checkpoints = filtered(rows, subject=subject, stage="checkpoint", method=method)
            if not ordinary or not checkpoints:
                continue
            output.append({
                "subject": subject, "method": method,
                "checkpoint_defects": sum(row["primary_defects"] for row in checkpoints) / repetitions,
                "trajectory_defects": sum(row["detected_defects"] for row in ordinary) / repetitions,
                "trajectory_primary_defects": sum(row["primary_defects"] for row in ordinary) / repetitions,
                "audits_evaluated": sum(row["audit_tests"] for row in ordinary) / repetitions,
                "audit_failure_detections": sum(len(row["audit_items"]) for row in ordinary) / repetitions,
                "median_ms": median(row["charged_ns"] for row in ordinary) / 1e6,
                "mean_audit_ms_per_change": mean(row["audit_execution_ns"] for row in ordinary) / 1e6,
                "overruns": sum(row["overrun_ns"] > 0 for row in ordinary) / repetitions,
                "rankings_disagreed": sum(row["ranking_disagreement"] > 0 for row in ordinary) / repetitions,
                "alternative_runs": sum(row["action"] == "alternative" for row in ordinary) / repetitions,
                "stage_blocks": sum(row["stage_blocked"] for row in ordinary) / repetitions,
            })
    return output


def paired(rows: list[dict], subject: str, stage: str, left: str, right: str,
           repetitions: int) -> dict:
    metric = "primary_defects" if stage == "checkpoint" else "detected_defects"
    keys = grouped_outcomes(rows, subject, stage, left, right)
    by_sequence = defaultdict(list)
    by_repeat = Counter()
    recovered = displaced = 0
    wins = ties = losses = 0
    item_key = "primary_items" if stage == "checkpoint" else "detected_items"
    for (seq, _, repeat), record in sorted(keys.items()):
        difference = record[left][metric] - record[right][metric]
        by_sequence[seq].append(difference)
        by_repeat[repeat] += difference
        l_items, r_items = set(record[left][item_key]), set(record[right][item_key])
        recovered += len(l_items - r_items)
        displaced += len(r_items - l_items)
        wins += difference > 0
        ties += difference == 0
        losses += difference < 0
    return {"left": left, "right": right, "subject": subject, "stage": stage,
            "blocks": {key: sum(values) / repetitions for key, values in sorted(by_sequence.items())},
            "difference_by_repeat": dict(by_repeat), "recovered_per_repeat": recovered / repetitions,
            "displaced_per_repeat": displaced / repetitions,
            "decision_pairs_win_tie_loss": [wins, ties, losses]}


def grouped_outcomes(rows: list[dict], subject: str, stage: str, left: str, right: str) -> dict:
    keys = defaultdict(dict)
    for row in filtered(rows, subject=subject, stage=stage):
        if row["method"] in {left, right}:
            keys[row["sequence"], row["case"], row["repeat"]][row["method"]] = row
    return keys


def percentile(sorted_values: list[float], q: float) -> float:
    at = (len(sorted_values) - 1) * q
    lower = int(at)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = at - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction


def bootstrap(blocks: list[float], config: dict) -> list[float]:
    rng = random.Random(config["bootstrap_seed"])
    results = sorted(mean(rng.choices(blocks, k=len(blocks))) for _ in range(config["bootstrap_draws"]))
    return [percentile(results, .025), percentile(results, .975)]


def find_case(run: Path, rows: list[dict]) -> dict | None:
    # First archived contract case, by incident order and change, with a visible pressure alarm difference.
    for oracle in lines(run / "oracles.jsonl"):
        if (oracle["subject"] != "monitoring" or oracle["repeat"] != 0 or
                oracle["versioned_change"]["view"]["route"] != "contract"):
            continue
        for name, record in sorted(oracle["test_verdicts"].items()):
            expected, changed = record["expected"], record["changed_observed"]
            if (record["healthy_passed"] and record["changed_failed"] and expected["alarms"] != changed["alarms"]
                    and expected["rule"]["field"] in {"TP2", "TP3"}):
                return {"case": oracle["case"], "window": oracle["window"], "test": name, "row": record,
                        "ordinary": filtered(rows, case=oracle["case"], repeat=0, stage="ordinary")}
    return None


def render_report(out: Path, report: dict) -> None:
    primary = report["primary"]
    stage = report["stage"]
    replicate_diffs = ", ".join(f"{value:+.0f}" for _, value in sorted(primary["difference_by_repeat"].items()))
    text = [
        "# Timed regression test-selection results", "",
        "## Scope and reproducibility", "",
        f"Archived SANER Study C reproduced exactly in {report['archive']['rows']} summary rows. "
        f"The new run contains {report['unique_changes']} version pairs and {report['repetitions']} timing repetitions. "
        f"Validated {report['decision_records']:,} decisions, including chronology and oracle agreement.",
        "",
        "The document study uses generated version pairs on the SANER TF-IDF backend. "
        "The monitoring case uses an authored offline alarm workflow and real MetroPT-3 recordings. "
        "All study software defects are seeded. Equipment failure reports locate input windows only.",
        "",
        "## Detection and cost", "",
        "Counts sum distinct revealed defects per software change and average over the two timing repetitions. "
        "The same defect instance caught by several tests in one change counts once. "
        "Checkpoint runs have no audit reserve. Ordinary runs charge selection, tests, and audits.",
        "",
        "| Subject | Policy | Checkpoint detections | Ordinary detections incl. audits | Audits run | Mean audit ms/change | Median ordinary ms | Budget overruns |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["tables"]:
        text.append(f"| {r['subject']} | {LABELS[r['method']]} | {r['checkpoint_defects']:g} | "
                    f"{r['trajectory_defects']:g} | {r['audits_evaluated']:g} | "
                    f"{r['mean_audit_ms_per_change']:.3f} | {r['median_ms']:.3f} | {r['overruns']:g} |")
    bounds = primary["bootstrap_95pct"]
    text.extend([
        "", "## Primary comparison", "",
        f"Disagreement audits minus uniform audits on later document checkpoints: mean "
        f"{primary['mean_per_sequence']:+.3f} detected software defects per generated history "
        f"(95% block bootstrap interval {bounds[0]:+.3f} to {bounds[1]:+.3f}; "
        f"{len(primary['blocks'])} generated histories on one backend). "
        f"Total checkpoint contrasts by timing repetition: {replicate_diffs}. "
        f"The frozen practical target was +{report['practical_target']:g} per history.", "",
        f"Across ordinary document runs, disagreement audits minus uniform audits: "
        f"{sum(report['ordinary']['blocks'].values()):+g} detected defects per repetition. "
        f"Adding the exclusion-location restriction changed the later checkpoint total by "
        f"{sum(stage['blocks'].values()):+g} defects per repetition.",
        "",
        "The block interval describes the generated sequence design and timing repetitions. "
        "The monitoring windows are descriptive case results.",
        "", "## Oracle coverage", "",
        "| Subject | Version pairs | Seeded defects | Revealed defects |",
        "|---|---:|---:|---:|"
    ])
    for subject, counts in report["oracle_coverage"].items():
        text.append(f"| {subject} | {counts['changes']} | {counts['seeded']} | {counts['revealed']} |")
    example = report.get("case_example")
    if example:
        row = example["row"]
        text.extend([
            "", "## Monitoring walkthrough", "",
            f"{example['case']} ({example['window']} incident window), test {example['test']}. "
            f"The expected field was {row['expected']['rule']['field']}. The changed software used "
            f"{row['changed_observed']['rule']['field']}. The reference test passed. "
            f"The expected output included {len(row['expected']['alarms'])} alarms and the changed output "
            f"contained {len(row['changed_observed']['alarms'])} alarms. The full alarm records and method "
            "outcomes are in the accompanying JSON report and oracle log."
        ])
    text.extend(["", "## Boundaries", "",
                 "The experiment is an offline post-build serial test-stage simulation with measured ranking and test execution. "
                 "It does not measure deployment, live fault diagnosis, or deployment-wide CI savings. "
                 "Estimated test durations are fixed from development; actual tests that miss the deadline are logged and withheld from feedback. "
                 "The time comparison excludes shared fixture construction and exhaustive oracle scoring, both logged separately.",
                 ""])
    (out / "RESULTS.md").write_text("\n".join(text), encoding="utf-8")


def analyze(run: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rows, truth, manifest = validate(run)
    config = read_json(ROOT / "experiment.json")
    repeat = manifest["repetitions"]
    primary = paired(rows, "document", "checkpoint", "focused_audit", "uniform_audit", repeat)
    primary["mean_per_sequence"] = mean(primary["blocks"].values())
    primary["bootstrap_95pct"] = bootstrap(list(primary["blocks"].values()), config)
    counts = defaultdict(Counter)
    for name, status in truth.items():
        subject = name.split("-", 1)[0]
        counts[subject].update({"changes": 1, "seeded": status["seeded"], "revealed": len(status["revealed"])})
    report = {
        "experiment": run.name,
        "archive": read_json(ROOT / "outputs" / "saner_calibration_check.json"),
        "unique_changes": len(truth), "repetitions": repeat, "decision_records": len(rows),
        "practical_target": config["practical_delta_per_document_sequence"],
        "primary": primary,
        "ordinary": paired(rows, "document", "ordinary", "focused_audit", "uniform_audit", repeat),
        "stage": paired(rows, "document", "checkpoint", "focused_stage", "focused_audit", repeat),
        "monitoring": paired(rows, "monitoring", "checkpoint", "focused_audit", "uniform_audit", repeat),
        "monitoring_ordinary": paired(rows, "monitoring", "ordinary", "focused_audit", "uniform_audit", repeat),
        "oracle_coverage": counts, "tables": tables(rows, repeat),
        "case_example": find_case(run, rows),
    }
    write_json(out / "report.json", report)
    with (out / "method_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(report["tables"][0]))
        writer.writeheader()
        writer.writerows(report["tables"])
    render_report(out, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the experiment logs and recreate all result tables")
    parser.add_argument("--run", type=Path, default=ROOT / "outputs" / "evaluation")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "report")
    args = parser.parse_args()
    report = analyze(args.run, args.out)
    print(json.dumps({"decisions_verified": report["decision_records"],
                      "primary_mean": report["primary"]["mean_per_sequence"],
                      "primary_interval": report["primary"]["bootstrap_95pct"]}, indent=2))


if __name__ == "__main__":
    main()
