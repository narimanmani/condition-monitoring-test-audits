"""Generate manuscript tables from the verified revision summaries."""

import argparse
from pathlib import Path

from revision_data import OUTPUT, ROOT
from common import read_json

SUBJECTS = ("monitoring", "document")
NAMES = {"monitoring": "Alarm replay", "document": "Document queries"}
POLICIES = {
    "inherited": "Inherited ranking",
    "recent": "Recent failure",
    "greedy": "Greedy artifact coverage",
    "random": "Random",
    "duration": "Duration only",
    "full_suite": "Fixed-order suite",
    "history_only": "Historical score only",
    "selected_only": "Primary-only",
    "fixed_uniform": "Uniform, fixed reserve",
    "fixed_focused": "Focused, fixed reserve",
    "reclaim_uniform": "Uniform, time returned",
    "reclaim_focused": "Focused, time returned",
}
OLD = {"selected_only": "Primary-only", "uniform_audit": "Uniform", "focused_audit": "Focused"}


def num(value, digits=2):
    if value is None:
        return "--"
    text = f"{float(value):.{digits}f}"
    if digits:
        text = text.rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def signed(value, digits=2):
    return "$" + num(value, digits) + "$"


def interval(result, digits=2):
    return signed(result["mean"], digits) + r"\,[" + ", ".join(
        signed(n, digits) for n in result["interval_95"]
    ) + "]"


def table(out, name, caption, spec, header, rows, size=r"\small", wide=False, position="!htbp"):
    header_text = "\\\\\n".join(header)
    row_text = "\\\\\n".join(" & ".join(str(x) for x in row) for row in rows)
    left = "\\begin{adjustwidth}{-\\extralength}{0cm}\n" if wide else ""
    right = "\\end{adjustwidth}\n" if wide else ""
    (out / (name + ".tex")).write_text(
        f"\\begin{{table}}[{position}]\n"
        f"\\caption{{{caption}}}\n\\label{{tab:{name}}}\n{left}\\centering\n{size}\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header_text}\\\\\n\\midrule\n"
        f"{row_text}\\\\\n\\bottomrule\n\\end{{tabular}}\n{right}\\end{{table}}\n",
        encoding="utf-8",
    )


def wall_tables(out, wall, deadline):
    table(
        out, "wall",
        "Phase-qualified distinct-defect detections, averaged over four timed repetitions. "
        "Each repetition has 216 alarm changes with 54 audit-free checkpoints and 192 document changes "
        "with 48 audit-free checkpoints. At checkpoints and for the fixed-order suite, the phase cutoff "
        "is the overall deadline.",
        "@{}lrrrr@{}",
        [" & \\multicolumn{2}{c}{Alarm replay} & \\multicolumn{2}{c}{Document queries}",
         "Policy & Ordinary & Checkpoint & Ordinary & Checkpoint"],
        [
            [label] + [num(wall["timing"][subject][policy][stage])
                       for subject in SUBJECTS for stage in ("ordinary", "checkpoint")]
            for policy, label in POLICIES.items()
        ],
    )
    effects = [
        ("reclaim_focused_vs_selected_only", "Focused audit vs. primary-only"),
        ("reclaim_uniform_vs_selected_only", "Uniform audit vs. primary-only"),
        ("reclaim_focused_vs_reclaim_uniform", "Focused vs. uniform audit"),
        ("reclaim_focused_vs_fixed_focused", "Time returned vs. fixed, focused"),
        ("reclaim_uniform_vs_fixed_uniform", "Time returned vs. fixed, uniform"),
    ]
    combined = deadline["rescore"]["combined"]
    table(
        out, "effects",
        "Paired differences in ordinary-run distinct defects per change sequence, with 95\\% bootstrap "
        "intervals over whole sequences. Phase counts verdicts meeting their execution-phase cutoff. "
        "Overall re-scores the same executions against the overall deadline. Audits in the first three rows "
        "return unused time. The last two rows compare reserve schedules within each audit policy.",
        "@{}lrrrr@{}",
        [r" & \multicolumn{2}{c}{Alarm replay} & \multicolumn{2}{c}{Document queries}",
         "Contrast & Phase & Overall & Phase & Overall"],
        [[label] + [interval(combined[cutoff]["paired"][subject][key]["ordinary"], 3)
                    for subject in SUBJECTS for cutoff in ("phase", "overall")] for key, label in effects],
        r"\scriptsize", wide=True,
    )
    for subject in SUBJECTS:
        rows = []
        for policy, label in POLICIES.items():
            stats = wall["timing"][subject][policy]
            elapsed = ["/".join(num(v, 3) for v in stats[f"{key}_ms_p10_p50_p90"])
                       for key in ("ranking", "planning", "test", "stage")]
            counts = "/".join(num(stats[f], 1) for f in ("planned_primary_mean","planned_audit_mean","completed_mean"))
            rows.append([label, *elapsed, f"{stats['overrun_runs']}/{stats['runs']}", counts])
        table(
            out, f"timing-{subject}",
            f"Ordinary-run timing for {NAMES[subject].lower()}. Times give the 10th, 50th, and 90th percentiles "
            "in milliseconds. Test times pool attempted executions. Overruns counts stages exceeding the overall "
            "deadline. Tests gives mean counts of planned primary, planned audit, and phase-qualified tests.",
            "@{}lrrrrrr@{}", ["Policy & Ranking & Planning & Test & Stage & Overruns & Tests"], rows, r"\scriptsize", wide=True,
        )



def revised_checkpoint_table(out, feedback):
    rows = []
    comparisons = (
        ("reclaim_focused_vs_selected_only", "Focused audit vs. primary-only"),
        ("reclaim_uniform_vs_selected_only", "Uniform audit vs. primary-only"),
        ("reclaim_focused_vs_reclaim_uniform", "Focused vs. uniform"),
    )
    for label, key in (
        ("Timed", "checkpoint_contrasts"),
        ("Fixed cost", "modeled_checkpoint_contrasts"),
    ):
        for index, (comparison, desc) in enumerate(comparisons):
            estimates = [interval(feedback[key][s][comparison], 3) for s in SUBJECTS]
            rows.append([label if index == 0 else "", desc, *estimates])
    table(
        out, "checkpoint-effects",
        "Paired differences in distinct defects per sequence at audit-free checkpoints, with 95\\% bootstrap "
        "intervals over whole sequences. The selector used the full deadline and each policy's complete acquired "
        "history. The timed alarm and document panels have 18 sequences with three checkpoints and 12 sequences "
        "with four checkpoints, respectively. At default fixed costs, the corresponding panels have 36 and 24 "
        "sequences with the same checkpoints per sequence.",
        "@{}llrr@{}", ["Experiment & Earlier feedback & Alarm replay & Document queries"], rows,
    )


def revised_feedback_table(out, feedback):
    rows = []
    for subject in SUBJECTS:
        for policy, label in (("reclaim_focused", "Focused"), ("reclaim_uniform", "Uniform")):
            entry = feedback["feedback_diagnostics"][subject][policy]
            rows.append([
                NAMES[subject], label, entry["completed_audits"], entry["failing_audits"],
                entry["audit_defects_already_found_by_primary"], entry["audit_only_defects"],
                f"{entry['changed_choice_without_audit']}/{entry['checkpoint']}",
            ])
    table(
        out, "revised-feedback",
        "Phase-qualified audit outcomes for schedules that returned unused time, pooled over four timed repetitions. "
        "Primary counts audited defects also exposed by the initial primary tests. Audit only counts detections "
        "missed by all other phase-qualified tests in the run. Changed choice counts checkpoint ranking choices "
        "that change when earlier audit verdicts are removed while candidate sets and other verdicts are held fixed.",
        "@{}llrrrrr@{}",
        ["Subject & Audit & Completed & Failing & Primary & Audit only & Changed choice"],
        rows,
    )


def diagnostics_tables(out, archived, wall, feedback, deadline):
    learning, scores = [], []
    for subject in SUBJECTS:
        for policy, label in OLD.items():
            entry = archived["learners"][subject][policy]
            predictions = entry["predictions"]
            scores.append([
                f"Original {NAMES[subject].lower()}", label,
                *(num(predictions[k]["brier"], 3) for k in ("executed", "unobserved", "all")),
                num(predictions["all"]["development_constant_brier"], 3),
                signed(entry["paired_checkpoint_yield_spearman"]),
            ])
            if policy != "selected_only":
                learning.append([
                    NAMES[subject], label, num(entry["median_disagreement"]),
                    f"{entry.get('eligible_disagreement',0)}/{entry['ordinary']}",
                    f"{entry.get('failed_audits',0)}/{entry['completed_audits']}",
                    entry.get("unique_audit_defects", 0), f"{entry['checkpoint_switches']}/{entry['checkpoint']}",
                    entry.get("prior_audit_in_disagreement", 0), entry.get("choice_changed_without_audit", 0),
                ])
    table(
        out, "feedback",
        "Audit diagnostics pooled across the two original timed repetitions. Disagree gives the median size of the "
        "symmetric difference of the packed test sets. Eligible counts runs with an affordable omitted test in that "
        "difference. Failures gives failing out of completed audits. Audit only counts distinct detections credited "
        "only to audits. Switches counts choices of the alternative ranking at checkpoints. Prior counts checkpoints "
        "with an earlier audited test in the disagreement set. Changed counts choices that differ after removing "
        "earlier audit verdicts.",
        "@{}llrrrrrrr@{}", ["Subject & Audit & Disagree & Eligible & Failures & Audit only & Switches & Prior & Changed"],
        learning, r"\scriptsize",
    )
    for subject in SUBJECTS:
        revised = feedback["feedback_diagnostics"][subject]["reclaim_focused"]
        predictions = revised["predictions"]
        scores.append([
            f"Revised {NAMES[subject].lower()}", "Focused",
            *(f"{predictions[key]['brier']:.3f}" for key in ("executed", "unobserved", "all")),
            f"{predictions['all']['development_constant_brier']:.3f}",
            signed(revised["predicted_vs_distinct_spearman"]),
        ])
    table(
        out, "calibration",
        "Prediction error and ranking diagnostics. Original rows cover two timed repetitions. Revised rows "
        "cover four repetitions of focused auditing with unused time returned. Brier scores use predictions "
        "before ordinary runs and a constant forecast based on development failure prevalence. Executed denotes "
        "phase-qualified tests. At checkpoints, the Spearman correlation relates predicted differences in failing "
        "tests to reference differences in distinct defects.",
        "@{}llrrrrr@{}", [r"Subject & Feedback & Executed & Unobserved & All & Constant & $\rho$"], scores,
    )
    rows = []
    for family, label in (
        ("channel_mapping", "Wrong channel mapping"), ("normalization", "Stale scaling"),
        ("persistence", "Changed persistence"),
    ):
        original = archived["monitoring"]["families"][family]
        revised = wall["monitoring_families"][family]
        rows.append([
            label, f"{original['revealed']}/{original['seeded']}", original["alarm_changing"],
            f"{revised['revealed']}/{revised['seeded']}", deadline["alarm_fault_outcomes"][family]["alarm_output"],
            *(num(revised["ordinary_per_repeat"][p]) for p in ("selected_only", "reclaim_uniform","reclaim_focused")),
        ])
    table(
        out, "faults",
        "Seeded software defects by family. Combined gives full-suite detections out of all seeded defects. "
        "Onset counts defects that changed the alarm onset list. Revised ordinary columns give phase-qualified "
        "combined detections averaged over four repetitions. Both audit policies return unused time.",
        "@{}lrr|rr|rrr@{}", [
            r" & \multicolumn{2}{c|}{Original suite} & \multicolumn{2}{c|}{Revised suite}"
            r" & \multicolumn{3}{c}{Revised ordinary}",
            "Software defect & Combined & Onset & Combined & Onset & Primary-only & Uniform & Focused",
        ], rows, r"\scriptsize",
    )


def replay_table(out, windows):
    rows = []
    for cohort in ("april", "may", "june", "july"):
        for kind in ("recorded", "comparison"):
            entry = windows[f"{cohort}/{kind}"]
            rows.append([cohort.title(), "Event" if kind == "recorded" else "Comparison",
                         entry["rows"], entry["first"], entry["last"],
                         num(entry["median_gap_seconds"]), num(entry["max_gap_seconds"])])
    table(
        out, "replay-windows",
        "Retained MetroPT-3 rows in the planned five-hour windows. Times use the timestamps as stored. "
        "April supplies development data. The May, June, and July cohorts are held out from development. "
        "Median and maximum gaps are seconds between adjacent rows within the retained window.",
        "@{}llrllrr@{}",
        ["Cohort & Window & Rows & First timestamp & Last timestamp & Median gap & Max. gap"],
        rows, r"\scriptsize", wide=True,
    )


def model_tables(out, model, alarm_steps, document_steps):
    lookup = {(r["parameter"], r["value"], r["subject"]): r for r in model["settings"]}
    by_subject = {s: lookup["main","default",s]["policy_means"] for s in SUBJECTS}
    table(
        out, "modeled",
        "Mean distinct defects per change sequence at the default fixed costs. Alarm sequences have 12 changes "
        "and document sequences have 16. The fixed-order suite row counts detections by the deadline. "
        "The retrospective ceiling uses all current verdicts and charges no ranking cost.",
        "@{}lrrrr@{}", [
            r" & \multicolumn{2}{c}{Alarm replay} & \multicolumn{2}{c}{Document queries}",
            "Policy & Ordinary & Checkpoint & Ordinary & Checkpoint",
        ], [
            [label] + [num(by_subject[s][p][stage]) for s in SUBJECTS for stage in ("ordinary", "checkpoint")]
            for p, label in {**POLICIES,"retrospective_oracle":"Retrospective ceiling"}.items()
        ],
    )
    rows = []
    for param, label in (
        ("reserve","Reserve"), ("focus","Focused draw weight"), ("prior","Prior mean"),
        ("margin","Switch margin"), ("cap","Audit cap"),
        ("budget_fraction","Test-cost fraction"), ("profile_probability","Profile probability"),
    ):
        levels = sorted({val for name, val, _ in lookup if name == param})
        for val in levels:
            value = num(val * 100) + r"\%" if param in ("reserve","budget_fraction") else num(val, 3)
            cells = [
                signed(lookup[param,val,s][key])
                for s in SUBJECTS for key in ("ordinary_focused_minus_selected","checkpoint_focused_minus_uniform")
            ]
            rows.append([label if val == levels[0] else "", value, *cells])
    table(
        out, "sensitivity",
        "One-factor sensitivity of distinct-defect detection at fixed costs. Ordinary compares focused auditing with "
        "primary-only testing. Later compares focused with uniform auditing at checkpoints. Both audit policies return "
        "unused time. Values are mean differences per sequence. Profile probability uses the smaller matched panel.",
        "@{}llrrrr@{}", [
            r" & & \multicolumn{2}{c}{Alarm replay} & \multicolumn{2}{c}{Document queries}",
            "Parameter & Setting & Ordinary & Later & Ordinary & Later",
        ], rows, r"\scriptsize", position="H",
    )
    spacing_rows = []
    for stride in sorted(v for p, v, s in lookup if p == "stride" and s == "monitoring"):
        cells = [stride]
        for subject, steps in zip(SUBJECTS, (alarm_steps, document_steps), strict=True):
            count = steps // stride
            entry = lookup["stride", stride, subject]
            later = entry["checkpoint_focused_minus_uniform"]
            cells.extend([count, signed(entry["ordinary_focused_minus_selected"]),
                          signed(later, 3), signed(later / count, 3)])
        spacing_rows.append(cells)
    table(
        out, "checkpoint-spacing",
        "Fixed-cost sensitivity to checkpoint spacing. Checkpoints gives the number per sequence. "
        "Ordinary compares focused auditing with primary-only testing per sequence. The other two contrasts "
        "compare focused with uniform auditing at checkpoints, first per sequence and then per checkpoint. "
        "Both audit policies return unused time.",
        "@{}lrrrrrrrr@{}",
        [r" & \multicolumn{4}{c}{Alarm replay} & \multicolumn{4}{c}{Document queries}",
         "Spacing & Checkpoints & Ordinary & Per seq. & Per check & Checkpoints & Ordinary & Per seq. & Per check"],
        spacing_rows, r"\scriptsize", wide=True, position="H",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = read_json(OUTPUT / "review_results.json")
    archived = read_json(OUTPUT / "archive_diagnosis.json")
    feedback = read_json(OUTPUT / "rq_feedback_diagnostics.json")
    deadline = read_json(OUTPUT / "deadline_sensitivity.json")
    config = read_json(ROOT / "experiment.json")
    wall_tables(args.out, result["wall"], deadline)
    revised_checkpoint_table(args.out, feedback)
    revised_feedback_table(args.out, feedback)
    diagnostics_tables(args.out, archived, result["wall"], feedback, deadline)
    replay_table(args.out, deadline["replay_windows"])
    model_tables(args.out, result["model"], config["monitoring_steps"], config["document_steps"])


if __name__ == "__main__":
    main()
